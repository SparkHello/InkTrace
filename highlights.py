"""Preserve bright markings on 10-bit pens before reducing to an 8-bit proxy."""

import shutil
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

# A fixed luminance mapping keeps optical tracking independent of the number of
# saturated pixels in each frame. It deliberately sacrifices some shadow detail.
LUMA = np.interp(
    np.arange(1024),
    [0, 80, 300, 465, 550, 685, 763, 833, 940, 1023],
    [0, 6, 39, 77, 94, 129, 163, 206, 254, 255],
).astype(np.uint8)


def high_depth(capture):
    pixel = int(capture.get(cv.CAP_PROP_CODEC_PIXEL_FORMAT)) & 0xFFFFFFFF
    code = pixel.to_bytes(4, "little")
    return (code[:2] in (b"Y3", b"Y1") and code[3] in (10, 12, 16)) or code in (b"P010", b"P016")


def render(buf, w, h):
    n = w * h
    arr = np.frombuffer(buf, "<u2")
    y = LUMA[arr[:n].reshape(h, w)].astype("f")
    cb, cr = [
        cv.resize(a, (w, h), interpolation=cv.INTER_LINEAR).astype("f") - 512
        for a in arr[n:].reshape(2, h // 2, w // 2)
    ]
    return np.clip(
        cv.merge([y + cb * 0.79, y - cb * 0.069 - cr * 0.24, y + cr * 0.693]), 0, 255
    ).astype("uint8")


class HighlightReader:
    def __init__(self, path, width, height, prepare, native_orientation=False):
        self.queue = deque()
        self.pool = None
        self.prepare = prepare
        self.finished = False
        ff = shutil.which("ffmpeg")
        self.width = width
        self.height = height
        self.w = width + (width % 2)
        self.h = height + (height % 2)
        self.child = None
        if ff is None:
            return
        cmd = [
            ff,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-threads",
            "5",
            *(["-noautorotate"] if native_orientation else []),
            "-i",
            str(Path(path).resolve()),
            "-map",
            "0:v:0",
            "-an",
            "-fps_mode",
            "passthrough",
            "-vf",
            f"scale={self.w}:{self.h}:flags=area,format=yuv420p10le",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        try:
            self.child = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            self.child = None

    def convert(self, data):
        return self.prepare(render(data, self.w, self.h)[: self.height, : self.width], 96)

    def read(self):
        if self.child is None:
            return None
        # Keep conversion and JPEG encoding off the timestamp reader's thread.
        # The bounded FIFO preserves decode order even if workers finish early.
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=3)
        n = self.w * self.h * 3
        while not self.finished and len(self.queue) < 5:
            data = self.child.stdout.read(n)
            if len(data) != n:
                self.finished = True
            else:
                self.queue.append(self.pool.submit(self.convert, data))
        if self.queue:
            return self.queue.popleft().result()
        self.close()
        return None

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
            self.queue.clear()
        p = self.child
        if p is not None:
            self.child = None
            p.stdout.close()
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
