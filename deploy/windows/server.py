"""本机双目 OCC 预览，支持相机、照片和同步双目录像。"""
import argparse
import base64
import gzip
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from occ.data_b import normalize
from occ.joint_b import DEPTH_BINS, DEPTH_STEP_M, JointB
from recording_cache import RecordingCache


MODELS = {"best_fp": "Stereo OCC · 1.92 m"}
PRODUCTION = "best_fp"
SEMANTIC_MODELS = {PRODUCTION}
SEMANTIC_CLASSES = ("floor", "fixed_structure", "furniture_equipment", "loose_items")
MODEL_SIZE = (640, 360)
CAPTURES = HERE / "captures"
RECORDING_ID = "recording"


class StereoCamera:
    def __init__(self, calibration, target_camera=None):
        with np.load(calibration, allow_pickle=False) as data:
            width, height = map(int, data["image_size"])
            r1, r2, p1, p2, *_ = cv2.stereoRectify(
                data["K1"], data["D1"], data["K2"], data["D2"], (width, height),
                data["R"], data["T"], flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0, newImageSize=MODEL_SIZE)
            baseline = float(-p2[0, 3] / p2[0, 0] / 1000)
            if target_camera is not None:
                if (tuple(target_camera["image_size"]) != MODEL_SIZE or
                        not math.isclose(target_camera["baseline_m"], baseline, rel_tol=1e-4)):
                    raise ValueError("生产模型的图像尺寸或双目基线与当前标定不匹配")
                # 保留实拍相机的校正旋转，使用训练记录的虚拟相机内参。
                calibrated_matrix = np.asarray(target_camera["K_rectified"], dtype=np.float64)
                p1 = p2 = calibrated_matrix
            self.maps = [
                cv2.initUndistortRectifyMap(data[f"K{i}"], data[f"D{i}"], rotation,
                                            projection, MODEL_SIZE, cv2.CV_32FC1)
                for i, rotation, projection in ((1, r1, p1), (2, r2, p2))
            ]
        self.eye_size = (width, height)
        self.native_size = (width * 2, height)
        self.camera = dict(K_rectified=p1[:3, :3].tolist(),
                           baseline_m=baseline,
                           image_size=list(MODEL_SIZE))
        self.rgb_valid = [(x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
                          for x, y in self.maps]
        z, x, y = np.indices((32, 64, 80))
        forward = (x + .5) * .03
        u = p1[0, 2] - p1[0, 0] * ((y + .5) * .03 - 1.2) / forward
        v = p1[1, 2] - p1[1, 1] * ((z + .5) * .03 - .48) / forward
        self.fov = ((u >= 0) & (u < MODEL_SIZE[0]) & (v >= 0) & (v < MODEL_SIZE[1])).astype(np.uint8)

    def rectify(self, frame):
        width, height = self.native_size
        if frame.shape[:2] != (height, width):
            h, w = frame.shape[:2]
            raise ValueError(f"收到 {w}×{h}，标定需要 {width}×{height} 左右拼接图")
        return self.rectify_pair(*np.split(frame, 2, axis=1))

    def rectify_pair(self, left, right):
        width, height = self.eye_size
        for label, eye in zip(("左目", "右目"), (left, right)):
            if eye.shape[:2] != (height, width):
                h, w = eye.shape[:2]
                raise ValueError(f"{label}收到 {w}×{h}，标定需要 {width}×{height}")
        return [cv2.remap(eye, mx, my, cv2.INTER_LINEAR)
                for eye, (mx, my) in zip((left, right), self.maps)]

    def frames(self, index, backend, stop):
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                raise ValueError(f"无法打开摄像头 {index}，请接上 USB 双目或关闭占用相机的应用")
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.native_size[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.native_size[1])
            capture.set(cv2.CAP_PROP_FPS, 30)
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("摄像头读取失败，请检查 USB 连接")
                yield self.rectify(frame)
        finally:
            capture.release()


class StereoRecording:
    # 左右文件使用同一零基帧号，顺序播放时复用解码器。
    def __init__(self, left, right, eye_size):
        self.paths = (left, right)
        self.captures = [cv2.VideoCapture(str(path), cv2.CAP_FFMPEG) for path in (left, right)]
        self.next_frame = None
        try:
            if not all(cap.isOpened() for cap in self.captures):
                raise ValueError("无法打开同步双目录像")
            counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in self.captures]
            rates = [cap.get(cv2.CAP_PROP_FPS) for cap in self.captures]
            sizes = [(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                     for cap in self.captures]
            if counts[0] <= 0 or counts[0] != counts[1] or not all(
                    math.isfinite(rate) and rate > 0 for rate in rates
            ) or not math.isclose(rates[0], rates[1], abs_tol=1e-3):
                raise ValueError("左右录像的帧数或帧率不一致")
            if any(size != eye_size for size in sizes):
                raise ValueError(f"录像尺寸与标定不匹配，每目需要 {eye_size[0]}×{eye_size[1]}")
        except Exception:
            self.close()
            raise
        self.info = dict(id=RECORDING_ID, label="12 月 16 日 14:24:57 · 实拍双目录像",
                         frames=counts[0], fps=rates[0], width=eye_size[0], height=eye_size[1])

    def close(self):
        for cap in self.captures:
            cap.release()

    def validate_frame(self, frame):
        if type(frame) is not int or not 0 <= frame < self.info["frames"]:
            raise ValueError(f"帧号须在 0 到 {self.info['frames'] - 1} 之间")

    def read(self, frame):
        self.validate_frame(frame)
        seek = self.next_frame != frame
        self.next_frame = None
        eyes = []
        for label, cap in zip(("左目", "右目"), self.captures):
            if seek and not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                raise ValueError(f"{label}无法跳到第 {frame + 1} 帧")
            ok, eye = cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError(f"{label}无法读取第 {frame + 1} 帧")
            eyes.append(eye)
        self.next_frame = frame + 1
        return eyes


def b64(data):
    return base64.b64encode(data).decode("ascii")


def jpeg(bgr):
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return "data:image/jpeg;base64," + b64(encoded)


def depth_jpeg(depth, valid, far):
    normalized = 1 - np.clip(np.where(valid, depth, far) / far, 0, 1)
    image = cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = (30, 25, 22)
    return jpeg(image)


class Live:
    def __init__(self, args):
        self.calibration = args.calibration
        self.stereo = StereoCamera(args.calibration)
        self.weights = args.weights
        self.sample = args.sample
        self.backend = cv2.CAP_DSHOW if args.backend == "dshow" else cv2.CAP_MSMF
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.thread = None
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.recordings = {}
        if args.recording_left.is_file() and args.recording_right.is_file():
            try:
                self.recordings[RECORDING_ID] = StereoRecording(
                    args.recording_left, args.recording_right, self.stereo.eye_size)
            except ValueError as exc:
                print(f"双目录像无法加载：{exc}", flush=True)
        self.sequence = 0
        self.packet = None
        self.state = dict(state="idle", message="选择来源并开始预览")
        self.period = 1 / args.fps
        self.centers = (torch.arange(DEPTH_BINS, device=self.device) + .5) * DEPTH_STEP_M
        self.recording_cache = RecordingCache(self, args.recording_cache, args.calibration)

    def available(self):
        return {key: dict(label=label, ready=(self.weights / f"{key}.pt").is_file(),
                          metric=(key != "disparity"), semantic=key in SEMANTIC_MODELS,
                          single_head=key == PRODUCTION)
                for key, label in MODELS.items()}

    def load(self, key):
        path = self.weights / f"{key}.pt"
        revision = path.stat().st_mtime_ns
        if key in self.models and self.models[key][0] == revision:
            return self.models[key][1]
        saved = torch.load(path, weights_only=True, map_location="cpu")
        cfg = saved["cfg"]
        classes = tuple(entry["name"] for entry in (cfg.get("semantic") or {}).get("classes", []))
        expected = SEMANTIC_CLASSES if key in SEMANTIC_MODELS else ()
        if (bool(cfg.get("depth_net")) != (key != "disparity") or classes != expected or
                bool(cfg.get("single_head")) != (key == PRODUCTION)):
            raise ValueError(f"权重与选定模型不匹配：{path.name}")
        if key == PRODUCTION and cfg.get("forward_cells") != 64:
            raise ValueError("生产模型必须使用 1.92 m 投影范围")
        stereo = StereoCamera(self.calibration, saved["camera"]) if key == PRODUCTION else self.stereo
        model = JointB(cfg, stereo.camera, checkpoint=None)
        model.load_state_dict(saved["model"])
        result = (model.to(self.device, memory_format=torch.channels_last).eval(), saved["epoch"], stereo)
        self.models[key] = revision, result
        return result

    def stereo_for(self, keys):
        return self.load(PRODUCTION)[2] if PRODUCTION in keys else self.stereo

    @torch.inference_mode()
    def infer(self, eyes, keys):
        pair = torch.from_numpy(np.stack([cv2.cvtColor(eye, cv2.COLOR_BGR2RGB)
                                         for eye in eyes])).permute(0, 3, 1, 2)
        left, right = normalize(pair[None].to(self.device))
        results = []
        for key in keys:
            model, epoch, stereo = self.load(key)
            start = time.perf_counter()
            dtype = (torch.bfloat16 if key == PRODUCTION and self.device.type == "cuda" and
                     torch.cuda.is_bf16_supported() else torch.float16)
            with torch.autocast(self.device.type, dtype=dtype, enabled=self.device.type == "cuda"):
                output = model(left, right)
            occ, _, disparity = output[:3]
            volume = occ.argmax(1)[0].byte().cpu().numpy()
            disp = disparity[0].float().cpu().numpy()
            finite = np.isfinite(disp) & (disp > 1e-4)
            rows, cols = np.indices(disp.shape)
            right_u = np.rint(cols - np.where(finite, disp, 0)).astype(int)
            valid = finite & (right_u >= 0) & (right_u < MODEL_SIZE[0]) & stereo.rgb_valid[0]
            valid &= stereo.rgb_valid[1][rows, right_u.clip(0, MODEL_SIZE[0]-1)]
            depth = np.divide(model.bf, disp, out=np.zeros_like(disp), where=valid)
            if len(output) > 3:
                logits = output[3][0].float()
                in_range = logits.softmax(0)[-1] < .5
                metric = (logits[:-1].softmax(0) * self.centers[:, None, None]).sum(0).cpu().numpy()
                metric_valid = in_range.cpu().numpy() & stereo.rgb_valid[0][::4, ::4]
            ms = round(1000 * (time.perf_counter() - start), 1)
            samples = np.where(valid, depth, 0)[::4, ::4]
            mm = np.clip(np.rint(samples * 1000), 0, 65535).astype("<u2")
            result = dict(key=key, epoch=epoch, ms=ms, occ=b64(volume),
                          depth=depth_jpeg(depth, valid, 4), depth_mm=b64(mm))
            if len(output) > 3:
                metric_mm = np.rint(np.where(metric_valid, metric, 0) * 1000).astype("<u2")
                result.update(metric=depth_jpeg(metric, metric_valid, 1.92), metric_mm=b64(metric_mm))
            if key == "semantic4":
                semantic = output[-1].argmax(1)[0].byte().cpu().numpy()
                result["semantic"] = b64(semantic)
            elif key == PRODUCTION:
                # 与训练评估一致，先合并三类障碍判定是否占用，再选障碍子类。
                subtype = output[-1][0, 1:].argmax(0).byte().cpu().numpy() + 1
                result["semantic"] = b64(np.where(volume == 2, subtype, np.uint8(0)))
            results.append(result)
        packet = dict(left=jpeg(eyes[0]), right=jpeg(eyes[1]), models=results)
        if PRODUCTION in keys:
            stereo = self.load(PRODUCTION)[2]
            packet.update(camera=stereo.camera, fov=b64(stereo.fov))
        return packet

    def run(self, source, index, keys):
        try:
            with self.inference_lock:
                stereo = self.stereo_for(keys)
            if source == "sample":
                frame = cv2.imread(str(self.sample))
                if frame is None:
                    raise ValueError("找不到用于离线检查的双目照片")
                stream = iter([stereo.rectify(frame)])
            else:
                stream = stereo.frames(index, self.backend, self.stop)
            previous = 0
            try:
                for eyes in stream:
                    start = time.monotonic()
                    with self.inference_lock:
                        packet = self.infer(eyes, keys)
                    now = time.monotonic()
                    self.sequence += 1
                    self.packet = dict(packet, sequence=self.sequence, source=source,
                                       fps=round(1 / (now - previous), 1) if previous else None)
                    previous = now
                    self.state = dict(state="live" if source == "camera" else "sample",
                                      message="实时采集" if source == "camera" else "本地实拍样例")
                    if self.stop.wait(max(0, self.period - (now - start))):
                        break
            finally:
                if source == "camera":
                    stream.close()
        except Exception as exc:
            print(f"推理或采集错误：{exc}", flush=True)
            self.state = dict(state="error", message=str(exc))
            self.packet = None

    def stop_now(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop.set()
            self.thread.join(timeout=4)
            if self.thread.is_alive():
                raise ValueError("摄像头正在释放，请稍后再试")
        self.packet = None
        self.state = dict(state="idle", message="预览已停止")

    def start(self, source, index, keys):
        if source not in {"camera", "sample"} or type(index) is not int or not 0 <= index <= 9:
            raise ValueError("来源或摄像头编号无效")
        self.validate_models(keys)
        self.stop_now()
        self.stop.clear()
        self.state = dict(state="starting", message="正在打开来源并加载模型")
        self.thread = threading.Thread(target=self.run, args=(source, index, keys), daemon=True)
        self.thread.start()

    def validate_models(self, keys):
        if not isinstance(keys, list) or not keys or any(
                not isinstance(key, str) or key not in MODELS for key in keys
        ) or len(keys) != len(set(keys)):
            raise ValueError("模型选择无效")
        if PRODUCTION in keys and len(keys) != 1:
            raise ValueError("Prod E 192 使用单独的校正画面，请单独选择该模型")
        available = self.available()
        missing = [MODELS[key] for key in keys if not available[key]["ready"]]
        if missing:
            raise ValueError("权重尚未就绪：" + "、".join(missing))

    def recording(self, recording_id):
        recording = self.recordings.get(recording_id)
        if recording is None:
            raise ValueError("找不到这组同步录像")
        return recording

    def infer_recording(self, recording_id, frame, keys):
        recording = self.recording(recording_id)
        # 解码与推理串行，两个浏览器请求也不会交错读取左右帧。
        with self.inference_lock:
            stereo = self.stereo_for(keys)
            eyes = stereo.rectify_pair(*recording.read(frame))
            packet = self.infer(eyes, keys)
        return dict(packet, source="recording", recording=dict(recording.info, frame=frame))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE / "web"), **kwargs)

    def log_message(self, *args):
        pass

    def json(self, code, data, *, compressed=False):
        payload = data if compressed else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        live = self.server.live
        if url.path == "/api/info":
            return self.json(200, dict(models=live.available(), device=str(live.device),
                                       camera=live.stereo.camera, fov=b64(live.stereo.fov)))
        if url.path == "/api/recordings":
            return self.json(200, dict(recordings=[item.info for item in live.recordings.values()]))
        if url.path == "/api/frame":
            packet = live.packet
            query = parse_qs(url.query)
            after = query.get("after", ["0"])[0]
            if packet is not None and str(packet["sequence"]) == after:
                packet = None
            return self.json(200, dict(**live.state, packet=packet))
        return super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in {"/api/start", "/api/stop", "/api/recording/infer", "/api/recording/prepare",
                        "/api/recording/status", "/api/recording/frame"}:
            return self.json(404, dict(message="接口不存在"))
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.json(403, dict(message="仅接受本机页面请求"))
        live = self.server.live
        try:
            if path != "/api/stop":
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("请求需要 JSON")
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 2048:
                    raise ValueError("请求长度无效")
                request = json.loads(self.rfile.read(size))
            if path.startswith("/api/recording/"):
                return self.recording_request(live, path, request)
            with live.lock:
                if path == "/api/start":
                    live.start(request["source"], request["index"], request["models"])
                else:
                    live.stop_now()
        except (ValueError, KeyError, TypeError) as exc:
            return self.json(400, dict(message=str(exc)))
        except (RuntimeError, OSError, cv2.error) as exc:
            print(f"预览失败：{exc}", flush=True)
            return self.json(500, dict(message="推理失败，请查看本机服务日志"))
        self.json(200, live.state)

    def recording_request(self, live, path, request):
        keys = request["models"]
        live.validate_models(keys)
        recording = live.recording(request["id"])
        cache = live.recording_cache
        if path == "/api/recording/prepare":
            return self.json(200, cache.prepare(recording, keys))
        if path == "/api/recording/status":
            return self.json(200, cache.status(recording, keys))
        frame = request["frame"]
        recording.validate_frame(frame)
        if path == "/api/recording/infer":
            return self.json(200, live.infer_recording(recording.info["id"], frame, keys))
        packets = cache.packets(recording, keys, frame)
        if packets is None:
            return self.json(409, dict(message="请先完成录像推理"))
        if len(packets) == 1 and "gzip" in self.headers.get("Accept-Encoding", ""):
            return self.json(200, packets[0], compressed=True)
        combined = json.loads(gzip.decompress(packets[0]))
        for packet in packets[1:]:
            combined["models"].extend(json.loads(gzip.decompress(packet))["models"])
        return self.json(200, combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--backend", choices=["dshow", "msmf"], default="dshow")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--calibration", type=Path, default=HERE / "stereo_calibration.npz")
    parser.add_argument("--sample", type=Path, default=CAPTURES / "sample.png")
    parser.add_argument("--recording-left", type=Path, default=CAPTURES / f"{RECORDING_ID}_left_raw.mp4")
    parser.add_argument("--recording-right", type=Path, default=CAPTURES / f"{RECORDING_ID}_right_raw.mp4")
    parser.add_argument("--recording-cache", type=Path, default=HERE / "recording_cache")
    parser.add_argument("--weights", type=Path, default=HERE.parents[1] / "weights")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps 必须大于零")
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.live = Live(args)
        print(f"http://127.0.0.1:{args.port}/ | {server.live.device}", flush=True)
        try:
            server.serve_forever()
        finally:
            for recording in server.live.recordings.values():
                recording.close()


if __name__ == "__main__":
    main()
