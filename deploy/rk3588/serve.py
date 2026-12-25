"""从板载双目相机发布校正左图和同帧 OCC 体素。"""
import argparse
import gzip
import io
import os
import struct
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Thread
from urllib.parse import urlsplit

from PIL import Image

RAW_BYTES = 2560 * 720 * 3
RGB_BYTES = 640 * 360 * 3
VOXELS = 32 * 64 * 80
lock = Condition()
latest = None
result = None


# 采集线程持续读相机，推理线程每次取最新帧，延迟不会随相机帧率积累。
def capture(camera):
    global latest
    sequence = 0
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "v4l2",
               "-input_format", "mjpeg", "-video_size", "2560x720", "-framerate", "30",
               "-threads", "2", "-i", camera, "-an", "-filter_threads", "1",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    while True:
        with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
            while len(frame := proc.stdout.read(RAW_BYTES)) == RAW_BYTES:
                sequence += 1
                with lock:
                    latest = sequence, frame
                    lock.notify_all()
        time.sleep(1)


# 一帧数据同时包含 JPEG 与模型的五类体素，网页按帧号同步更新。
def predict(core):
    global result
    sequence = 0
    while True:
        with subprocess.Popen(["taskset", "-c", "4-7", "./occ_live", str(core)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                while True:
                    with lock:
                        lock.wait_for(lambda: latest and latest[0] > sequence)
                        sequence, raw = latest
                    proc.stdin.write(raw)
                    proc.stdin.flush()
                    output = proc.stdout.read(4 + RGB_BYTES + VOXELS)
                    if len(output) != 4 + RGB_BYTES + VOXELS:
                        break
                    ms, = struct.unpack_from("<f", output)
                    image = Image.frombytes("RGB", (640, 360), output[4:4 + RGB_BYTES])
                    jpeg = io.BytesIO()
                    image.save(jpeg, format="JPEG", quality=86)
                    body = gzip.compress(output[4 + RGB_BYTES:] + jpeg.getvalue(), compresslevel=1)
                    with lock:
                        result = sequence, time.monotonic(), ms, body
                        lock.notify_all()
            except BrokenPipeError:
                pass
        time.sleep(1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/frame":
            last = url.query.removeprefix("after=")
            after = int(last) if last.isdecimal() else 0
            with lock:
                lock.wait_for(lambda: result and result[0] != after and time.monotonic() - result[1] < 2,
                              timeout=2)
                snapshot = result
            if not snapshot or snapshot[0] == after or time.monotonic() - snapshot[1] >= 2:
                self.send_blob(204, b"", "application/octet-stream")
                return
            sequence, _, ms, body = snapshot
            self.send_blob(200, body, "application/octet-stream",
                           {"Content-Encoding": "gzip", "X-Frame": str(sequence), "X-Inference-Ms": f"{ms:.1f}"})
            return

        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/camera.json": ("camera.json", "application/json"),
                  "/preview.js": ("preview.js", "text/javascript; charset=utf-8"),
                  "/three.min.js": ("three.min.js", "text/javascript"),
                  "/voxel-visibility.js": ("voxel-visibility.js", "text/javascript")}
        if url.path not in static:
            self.send_error(404)
            return
        name, ctype = static[url.path]
        self.send_blob(200, Path(name).read_bytes(), ctype)

    def send_blob(self, code, data, ctype, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8794)
    parser.add_argument("--core", type=int, default=1, choices=(1, 2, 4))
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(OMP_NUM_THREADS="4", OMP_PROC_BIND="close")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    Thread(target=capture, args=(args.camera,), daemon=True).start()
    Thread(target=predict, args=(args.core,), daemon=True).start()
    server.serve_forever()
