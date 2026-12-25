"""按录像、标定和权重版本持久化每一帧的推理结果。"""
import gzip
import hashlib
import json
from queue import Queue
import sqlite3
from threading import Lock, Thread


class RecordingCache:
    def __init__(self, live, directory, calibration):
        self.live = live
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.calibration = calibration
        self.lock = Lock()
        self.jobs = {}
        self.queue = Queue()
        self.worker = Thread(target=self._work, daemon=True)
        self.worker.start()

    def _path(self, recording, model):
        # 录像、校正或权重变更时使用新缓存，避免播放上一版预测。
        stamp = ["occ-recording-v1", model]
        for path in (*recording.paths, self.calibration, self.live.weights / f"{model}.pt"):
            stat = path.stat()
            stamp.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
        digest = hashlib.sha256(repr(stamp).encode()).hexdigest()[:20]
        return self.directory / f"{recording.info['id']}_{model}_{digest}.sqlite3"

    @staticmethod
    def _saved_frames(path):
        if not path.is_file():
            return 0
        with sqlite3.connect(path) as db:
            table = db.execute("SELECT 1 FROM sqlite_master WHERE name='frames'").fetchone()
            return db.execute("SELECT count(*) FROM frames").fetchone()[0] if table else 0

    def status(self, recording, keys):
        total = recording.info["frames"]
        output = {}
        for key in keys:
            path = self._path(recording, key)
            with self.lock:
                job = self.jobs.get(path)
                progress = dict(job) if job else None
            if progress is None:
                saved = self._saved_frames(path)
                progress = dict(state="ready" if saved == total else "idle", done=saved)
            output[key] = dict(progress, total=total)
        return output

    def prepare(self, recording, keys):
        total = recording.info["frames"]
        for key in keys:
            path = self._path(recording, key)
            with self.lock:
                current = self.jobs.get(path)
                if current and current["state"] != "error":
                    continue
                saved = self._saved_frames(path)
                self.jobs[path] = dict(state="ready" if saved == total else "queued", done=saved)
                if saved < total:
                    self.queue.put((recording, key, path, saved))
        return self.status(recording, keys)

    def _set(self, path, **fields):
        with self.lock:
            self.jobs[path].update(fields)

    def _work(self):
        while True:
            work = self.queue.get()
            if work is None:
                return
            recording, key, path, done = work
            try:
                self._set(path, state="running")
                with sqlite3.connect(path) as db:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.execute("CREATE TABLE IF NOT EXISTS frames (frame INTEGER PRIMARY KEY, packet BLOB NOT NULL)")
                    for frame in range(done, recording.info["frames"]):
                        packet = self.live.infer_recording(recording.info["id"], frame, [key])
                        data = gzip.compress(json.dumps(packet, separators=(",", ":"),
                                                        ensure_ascii=False).encode(), compresslevel=1)
                        db.execute("INSERT INTO frames VALUES (?, ?)", (frame, data))
                        if (frame + 1) % 16 == 0:
                            db.commit()
                            self._set(path, done=frame + 1)
                    db.commit()
                self._set(path, state="ready", done=recording.info["frames"])
            except Exception as exc:
                print(f"录像预处理失败 {key}：{exc}", flush=True)
                self._set(path, state="error", message=str(exc), done=self._saved_frames(path))

    def packets(self, recording, keys, frame):
        # 播放只读取完整缓存。单模型可直接传输已经压缩好的 JSON。
        if not all(v["state"] == "ready" for v in self.status(recording, keys).values()):
            return None
        items = []
        for key in keys:
            with sqlite3.connect(self._path(recording, key)) as db:
                row = db.execute("SELECT packet FROM frames WHERE frame=?", (frame,)).fetchone()
                if row is None:
                    raise ValueError("找不到缓存帧")
                items.append(row[0])
        return items
