"""Media I/O. No network is used. Decode by frame, preserve presentation times.
Preview proxies are JPEGs at a fixed scale. Analysis uses these same images.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from highlights import HighlightReader, high_depth

cv.setNumThreads(2)


def rotate(image, turns):
    k = int(turns) % 4
    return (
        cv.rotate(
            image, [0, cv.ROTATE_90_CLOCKWISE, cv.ROTATE_180, cv.ROTATE_90_COUNTERCLOCKWISE][k]
        )
        if k
        else image
    )


def robust_scale(a, lo=12, hi=93, minrange=1e-5):
    a = np.asarray(a, dtype="f")
    if not a.size:
        return a
    v, w = np.percentile(a, [lo, hi])
    return np.clip((a - v) / max(w - v, minrange), 0, 1)


def gaussian(x, sigma):
    a = np.asarray(x, dtype="d")
    if sigma < 0.05 or len(a) <= 1:
        return a.copy()
    r = max(1, int(math.ceil(3 * sigma)))
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    g /= g.sum()
    return cv.filter2D(
        a.reshape(len(a), -1), cv.CV_64F, g[:, None], borderType=cv.BORDER_REPLICATE
    ).reshape(a.shape)


def audio_features(path, t):
    """Per-frame high band friction cue. Optional command-line FFmpeg."""
    ff = shutil.which("ffmpeg")
    if not ff or not os.path.isfile(ff):
        return None
    try:
        cmd = [
            ff,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(Path(path).resolve()),
            "-map",
            "0:a:0",
            "-vn",
            "-t",
            str(round(t[-1] + 0.4, 3)),
            "-ac",
            "1",
            "-ar",
            "32000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        q = subprocess.run(
            cmd,
            capture_output=True,
            timeout=65,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if q.returncode:
            return None
        samples = np.frombuffer(q.stdout, dtype="<f4")
        if len(samples) < 800 or np.quantile(abs(samples), 0.999) < 0.000001:
            return None
        out = []
        for sub in np.array_split(t, max(1, math.ceil(len(t) / 1000))):
            i = np.rint(32000 * sub).astype(int)
            idx = i[:, None] + np.arange(-400, 400)
            wav = samples[idx.clip(0, len(samples) - 1)] * np.hanning(800)[None, :]
            sp = abs(np.fft.rfft(wav, axis=1)) ** 2
            low = sp[:, 12:100].mean(axis=1)
            hi = sp[:, 147:375].mean(axis=1)
            h = 10 * np.log10(hi + 1.0e-11)
            v = 10 * np.log10(low + 1.0e-11)
            out.extend(h - 0.10 * v)
        a = np.nan_to_num(np.array(out), nan=-100.0)
        if np.ptp(a) < 1.0:
            return None
        return a.round(3)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def jpeg(a, quality=93):
    ok, buf = cv.imencode(".jpg", a, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("无法生成预览帧。")
    return buf.tobytes()


def proxy_frame(im, quality):
    thumb = cv.cvtColor(cv.resize(im, (104, 104), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
    return jpeg(im, quality), thumb


class Video:
    def __init__(self, path, progress=None, cancel=None, maxside=1360, review=None):
        self.path = Path(path)
        self.frames = []
        self.filename = self.path.name
        progress = progress or (lambda *a: None)
        c = cv.VideoCapture(str(self.path.resolve()), cv.CAP_FFMPEG)
        if not c.isOpened():
            raise ValueError("无法解码这段视频。请确认文件完整，或改用 H.264 编码的 MP4 / MOV。")
        reader = None
        self.near = None
        self.highlights = False
        self.proxy_turn = 0
        self.high_depth = high_depth(c)
        try:
            fps = c.get(cv.CAP_PROP_FPS)
            self.fps = float(fps if np.isfinite(fps) and 0.5 < fps < 300 else 30)
            expected = c.get(cv.CAP_PROP_FRAME_COUNT)
            expected = int(expected) if np.isfinite(expected) and 0 < expected < 1e7 else 0
            if expected > 18000:
                raise ValueError("片段较长。请先截取一段较短的书写视频再分析。")
            self.metadata_rotation = int(c.get(cv.CAP_PROP_ORIENTATION_META) or 0)
            timestamps = []
            dif = []
            previous = None
            byte_size = 0
            while True:
                if cancel and cancel.is_set():
                    raise InterruptedError("已取消。")
                if not c.grab():
                    break
                packed = None
                if reader is not None:
                    packed = reader.read()
                    if packed is None:
                        raise ValueError("高位深视频解码不完整，请更新本机 FFmpeg 后重试。")
                else:
                    ok, im = c.retrieve()
                    if not ok:
                        break
                    h, w = im.shape[:2]
                    if not self.frames:
                        if min(w, h) < 60:
                            raise ValueError("视频尺寸过小，无法定位笔杆。")
                        self.original = (w, h)
                        scale = min(1.0, maxside / max(w, h))
                        self.w = round(w * scale)
                        self.h = round(h * scale)
                        if self.high_depth:
                            # Preserve the sensor grid when only display metadata changes.
                            # Rotating a 4:2:0 image before scaling, odd-size cropping and
                            # JPEG compression changes the measured edges of a white shaft.
                            turn = 0
                            if self.metadata_rotation % 90 == 0 and c.get(
                                cv.CAP_PROP_ORIENTATION_AUTO
                            ):
                                turn = (self.metadata_rotation // 90) % 4
                            native = (self.h, self.w) if turn % 2 else (self.w, self.h)
                            reader = HighlightReader(
                                self.path, *native, proxy_frame, native_orientation=bool(turn)
                            )
                            packed = reader.read()
                            self.highlights = packed is not None
                            if self.highlights:
                                self.proxy_turn = turn
                            else:
                                reader = None
                    if packed is None:
                        if (w, h) != (self.w, self.h):
                            im = cv.resize(im, (self.w, self.h), interpolation=cv.INTER_AREA)
                        packed = proxy_frame(im, 92)
                buf, thumb = packed
                j = len(self.frames)
                t = c.get(cv.CAP_PROP_POS_MSEC) / 1000
                if not np.isfinite(t):
                    t = j / self.fps
                if not j:
                    offset = t
                t = max(0, t - offset)
                if j and t <= timestamps[-1] + 0.0001:
                    t = timestamps[-1] + 1 / self.fps
                timestamps.append(t)
                self.frames.append(buf)
                byte_size += len(self.frames[-1])
                if byte_size > 620 * 1024 * 1024 or j >= 18000:
                    raise ValueError("视频预览超过内存预算。请将视频按几行一段拆分后再试。")
                if j:
                    d = cv.absdiff(thumb, previous)
                    dif.append(np.percentile(d, 93) * 0.45 + np.mean(d) * 0.55)
                else:
                    dif.append(0)
                previous = thumb
                if not j % 10:
                    progress(min(0.54, j / max(expected, 1) * 0.54), "读取画面 · %d 帧" % (j + 1))
            if len(timestamps) < 3:
                raise ValueError("视频不足三帧，无法分析。")
        finally:
            c.release()
            if reader is not None:
                reader.close()
        self.t = np.array(timestamps)
        self.fps = 1 / max(0.002, np.median(np.diff(self.t)))
        self.motion = robust_scale(dif, 10, 96)
        progress(0.55, "提取纸笔摩擦声")
        self.audio = audio_features(self.path, self.t)
        self.n = len(self.t)
        self.clips = self.propose()
        self.preview_turn = None
        if self.can_preview(review):
            # Only reuse the stored presentation when opening the same video.
            # Any tracking request runs a fresh scan on the video pixels.
            self.preview_turn = review["turn"]
            self.clips = review["proposals"]
        else:
            self.track(lambda x, msg: progress(0.56 + 0.43 * x, msg), cancel)
        progress(1.0, "视频就绪")

    def fingerprint(self):
        samples = (self.frames[round((self.n - 1) * k / 6)] for k in range(7))
        # The project stores coordinates in display orientation.
        turn = getattr(self, "proxy_turn", 0)
        prefix = bytes([turn]) if turn else b""
        return hashlib.blake2s(prefix + b"".join(samples), digest_size=12).hexdigest()

    def can_preview(self, hint):
        if not isinstance(hint, dict) or hint.get("closeup") is not True:
            return False
        if (
            hint.get("frames") != self.n
            or hint.get("fingerprint") != self.fingerprint()
            or type(hint.get("turn")) is not int
            or hint["turn"] not in range(4)
        ):
            return False
        ranges = hint.get("proposals")
        return (
            isinstance(ranges, list)
            and 1 <= len(ranges) <= 50
            and all(
                isinstance(p, list)
                and len(p) == 2
                and all(type(x) is int for x in p)
                and 0 <= p[0] < p[1] < self.n
                for p in ranges
            )
        )

    def track(self, progress, cancel=None):
        from closeup import scan

        progress(0.0, "判断笔尾和拍摄角度")
        near = scan(self, progress, cancel)
        clips = self.propose() if self.preview_turn is not None else self.clips
        if near is not None:
            ranges = near.proposals(self.fps)
            if ranges and len(ranges) <= 50 and sum(b - a for a, b in ranges) >= 0.27 * self.n:
                clips = ranges
        self.near = near
        self.clips = clips
        self.preview_turn = None

    def decode(self, i, turns=0):
        b = self.frames[int(np.clip(i, 0, self.n - 1))]
        decoded = cv.imdecode(np.frombuffer(b, dtype=np.uint8), cv.IMREAD_COLOR)
        return rotate(decoded, int(turns) + getattr(self, "proxy_turn", 0))

    def frame(self, i, turns=0):
        if not (int(turns) + getattr(self, "proxy_turn", 0)) % 4:
            return self.frames[int(np.clip(i, 0, self.n - 1))]
        return jpeg(self.decode(i, turns), 90)

    def envelope(self):
        if self.audio is None:
            return np.zeros_like(self.t)
        return robust_scale(self.audio, 16, 92, 4.0)

    def propose(self):
        # Suggest separated bouts of writing. Keep them editable; a strong
        # shift of camera or a very long pause also creates a break.
        v = gaussian(self.motion, self.fps * 0.1)
        a = gaussian(self.envelope(), self.fps * 0.095)
        m = 0.69 * v + 0.31 * a if self.audio is not None else v
        if np.ptp(m) < 0.05:
            return [[0, self.n - 1]]
        # Large, sustained motion is often a move to the next character.
        # Separate these cuts from ordinary short lifts within a character.
        scene = gaussian(self.motion, self.fps * 0.075)
        supra = np.flatnonzero(scene > max(0.29, float(np.median(scene)) * 1.7))
        zones = []
        if len(supra):
            groups = np.split(supra, np.where(np.diff(supra) > max(2, self.fps * 0.36))[0] + 1)
            for g in groups:
                if len(g) / self.fps > 0.29 and g[-1] - g[0] < self.n * 0.58:
                    zones.append((int(g[0]), int(g[-1])))
        if zones:
            ranges = []
            i = 0
            for u, r in zones + [(self.n - 1, self.n)]:
                if u - i >= self.fps * 0.66:
                    ranges.append([i, u])
                i = r + 1
            if len(ranges) > 1 and sum(b - a for a, b in ranges) > 0.39 * self.n:
                return ranges[:50]
        on = m > max(0.10, np.percentile(m, 20) * 0.9)
        ids = np.flatnonzero(on)
        if len(ids) < 5:
            return [[0, self.n - 1]]
        chunks = np.split(ids, np.nonzero(np.diff(self.t[ids]) > max(0.83, 5 / self.fps))[0] + 1)
        pad = int(self.fps * 0.13)
        runs = [
            [max(0, int(g[0]) - pad), min(self.n - 1, int(g[-1]) + pad)]
            for g in chunks
            if self.t[g[-1]] - self.t[g[0]] > 0.35
        ]
        return runs[:50] or [[0, self.n - 1]]

    def describe(self):
        return {
            "name": self.filename,
            "highDepth": bool(getattr(self, "high_depth", False)),
            "highlights": bool(getattr(self, "highlights", False)),
            "closeup": getattr(self, "near", None) is not None
            or getattr(self, "preview_turn", None) is not None,
            "width": self.w,
            "height": self.h,
            "original": list(self.original),
            "frames": self.n,
            "fps": round(self.fps, 3),
            "times": self.t.round(6).tolist(),
            "motion": self.motion.round(3).tolist(),
            "audio": self.envelope().round(3).tolist() if self.audio is not None else None,
            "proposals": self.clips,
            "synthetic": bool(getattr(self, "synthetic", False)),
            "fingerprint": self.fingerprint(),
        }
