"""Bounded video prefetch, telemetry and adaptive plate sampling for Smart Traffic."""

import json
import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from queue import Queue

import cv2


@contextmanager
def prefetched(cap):
    """One producer owns VideoCapture. Keep only two future frames in memory."""
    q = Queue(2)
    stop = threading.Event()

    def read():
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                q.put((cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, frame))
        except Exception as error:
            q.put(error)
        finally:
            q.put(None)

    def consume():
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    try:
        yield consume()
    finally:
        stop.set()
        while worker.is_alive():
            while not q.empty():
                q.get_nowait()
            worker.join(0.025)


def scan_due(i, tracks, width, height, line, stride):
    """Sample distant traffic sparsely and scan every frame around the yellow line."""
    if not tracks:
        return False
    if stride == 1 or i % 4 == 0:
        return True
    (x0, y0), (x1, y1) = line
    if x1 <= x0:
        return i % 2 == 0
    for _, _, x, _, r, b in tracks:
        u = (x + r) / (2 * width)
        if not x0 - 0.05 <= u <= x1 + 0.05:
            continue
        gap = abs(b / height - (y0 + (u - x0) * (y1 - y0) / (x1 - x0)))
        if gap <= 0.025 or (gap <= 0.07 and i % 2 == 0):
            return True
    return False


class Meter:
    def __init__(self):
        self.start = time.perf_counter()
        self.device = "CPU"
        self.gpu_percent = None
        self.gpu_name = None
        self.stop = threading.Event()
        self.phases = {}
        self.last = -1
        self.phase = ""

    def use_gpu(self, name):
        self.device = "CUDA"
        self.gpu_name = name
        exe = shutil.which("nvidia-smi")
        if not exe or os.environ.get("CUDA_VISIBLE_DEVICES", "0") not in ("0", ""):
            return

        def sample():
            while not self.stop.is_set():
                try:
                    raw = subprocess.check_output(
                        [
                            exe,
                            "-i",
                            "0",
                            "--query-gpu=utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=2,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    self.gpu_percent = int(raw.strip())
                except (ValueError, OSError, subprocess.SubprocessError):
                    self.gpu_percent = None
                    return
                self.stop.wait(2)

        threading.Thread(target=sample, daemon=True).start()

    def begin(self, phase):
        self.phase = phase
        self.since = time.perf_counter()
        self.last = -1
        self.update(0, 0)

    def update(self, done, total):
        now = time.perf_counter()
        if done != total and now - self.last < 0.55:
            return
        self.last = now
        seconds = now - self.since
        rate = done / seconds if seconds > 0 and done else 0
        eta = (total - done) / rate if rate and total >= done >= 5 else None
        payload = dict(
            phase=self.phase,
            done=done,
            total=total,
            fps=round(rate, 2),
            eta=round(eta) if eta is not None else None,
            device=self.device,
            gpu=self.gpu_percent,
        )
        print("@progress " + json.dumps(payload), flush=True)

    def end(self):
        self.phases[self.phase] = round(time.perf_counter() - self.since, 3)

    def report(self):
        self.stop.set()
        return dict(
            elapsed_s=round(time.perf_counter() - self.start, 2),
            device=self.device,
            gpu_name=self.gpu_name,
            phases_s=self.phases,
        )
