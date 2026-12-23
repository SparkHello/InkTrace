"""Close side view reconstruction when the tip is outside the image.
The short side is normalised to 765 pixels. A joint test of the dimple,
button and two shaft edges gates this profile before doing a dense pass.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np

import button
import camera
import cylinder
from barrel import units
from media import gaussian


class Canonical:
    def __init__(self, video, rotation=0):
        self.v = video
        self.rotation = rotation
        self.height, self.width = (video.w, video.h) if rotation % 2 else (video.h, video.w)
        self.h = 765
        self.sc = self.height / self.h
        self.w = round(self.width / self.sc)
        self.ct = np.array([self.w, self.h]) * 0.5
        self.db = list(button.bank((self.h // 8, self.w // 8)))

    def decode(self, i):
        c = self.v.decode(i, self.rotation)
        if self.sc != 1.0:
            c = cv.resize(
                c,
                (self.w, self.h),
                interpolation=cv.INTER_AREA if self.sc > 1.0 else cv.INTER_LINEAR,
            )
        return c

    def probable(self):
        n = self.v.n
        hits = 0
        for i in np.linspace(0.035 * n, 0.97 * n, 11, dtype=int):
            im = self.decode(i)
            g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            matches = button.guess(g, self.db)
            if not len(matches) or matches[0, 4] > 16.5:
                continue
            p = matches[0]
            seed = p[:2] - units(p[2]) * p[3] * 0.174
            h = button.centerhole(g, seed, np.clip(p[3] * 1.22, 61, 92), p[2])
            if h[2] < 3:
                continue
            axis = button.first(im, h[:2])
            hits += int(axis[3] > 6.1 and axis[4] > 3.5)
            if hits >= 5:
                return True
        return False

    def candidates(self, i):
        """Retain several local matches for the temporal path search."""
        g = cv.cvtColor(self.decode(i), cv.COLOR_BGR2GRAY)
        d = button.options(g)[:12]
        t = button.guess(g, self.db)
        holes = np.zeros((12, 5))
        holes[: len(d)] = d
        templates = np.zeros((10, 5))
        templates[:, 4] = 100.0
        templates[: len(t)] = t
        return holes, templates

    def measure(self, job):
        i, p = job
        im = self.decode(i)
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        h = button.centerhole(g, p[:2], np.clip(p[3], 61, 92), p[2])
        r = button.first(im, h[:2])
        axis = button.refine(im, h[:2], *r[:3])
        g, points = camera.make_bg(im, h[:2], r[0], r[1])
        return h, axis, g, points, r


@dataclass
class Observations:
    centers: np.ndarray
    axes: np.ndarray
    shifts: np.ndarray
    strength: np.ndarray
    appearance: np.ndarray
    rotation: int = 0

    def transforms(self, start, end, kind=0):
        return camera.cumul(self.shifts[start:end, kind])

    def proposals(self, fps):
        h = self.centers
        n = len(h)
        T = self.transforms(0, n - 1)
        pos = camera.apply(np.linalg.inv(T), h[:, :2])
        # A transition has to be bigger than an ordinary pen-up movement.
        # Compensate for zoom and the local time step.
        step = max(1, round(fps / 30))
        if step >= n:
            return []
        speed = np.linalg.norm(pos[step:] - pos[:-step], axis=1) * np.sqrt(
            np.abs(np.linalg.det(T[:-step, :2, :2]))
        )
        threshold = max(39.5 * min(1.25, 30 * step / fps), np.median(speed) * 3.8)
        large = np.flatnonzero(speed > threshold)
        splits = []
        if len(large):
            groups = np.split(large, np.flatnonzero(np.diff(large) > 0.34 * fps) + 1)
            splits = [(int(g[0]), int(g[-1]) + step) for g in groups]
        ranges = []
        a = 0
        for b, next_a in splits + [(n - 1, n)]:
            if b - a >= max(9, 0.64 * fps):
                ranges.append([a, b])
            a = next_a
        trimmed = []
        for start, end in ranges:
            pts = self.centers[start : end + 1, :2]
            stable = [
                camera.stabilize(pts, self.transforms(start, end, k), len(pts) // 2) for k in (0, 1)
            ]
            pos = approach(0.4 * stable[0] + 0.6 * stable[1], fps)
            trimmed.append([start + pos, end])
        return trimmed


def cancelled(cancel):
    if cancel and cancel.is_set():
        raise InterruptedError("已取消。")


def scan(video, progress=None, cancel=None, force=False):
    short, long = sorted((video.w, video.h))
    if long < 1.23 * short or long > 2.6 * short or short < 360 or video.n < 15:
        return None
    orientations = (0, 2) if video.w >= video.h else (3, 1)
    for rotation in orientations:
        cancelled(cancel)
        view = Canonical(video, rotation)
        if force or view.probable():
            break
    else:
        return None
    n = video.n

    def report(x, text):
        if progress:
            progress(x, text)

    def bounded(pool, fn, inputs):
        for k in range(0, len(inputs), 12):
            cancelled(cancel)
            yield from pool.map(fn, inputs[k : k + 12])

    with ThreadPoolExecutor(4) as pool:
        candidates = []
        for i, data in enumerate(bounded(pool, view.candidates, range(n))):
            if not i % 10:
                report(0.4 * i / n, "比对笔尾与笔夹 · %d / %d" % (i + 1, n))
            candidates.append(data)
        seeds = button.sequence(*[np.stack(a) for a in zip(*candidates)])
        centers, axes, shifts, strength, appearance = [], [], [], [], []
        jobs = list(enumerate(seeds))
        prev = pts = None
        for i, (hole, ax, g, points, r) in enumerate(bounded(pool, view.measure, jobs)):
            cancelled(cancel)
            if not i % 10:
                report(0.4 + 0.60 * i / n, "测量笔杆和镜头位移 · %d / %d" % (i + 1, n))
            if prev is not None:
                aff, proj, q = camera.pair(prev, g, pts)
                shifts.append([aff, proj])
                strength.append(q)
            centers.append(hole)
            axes.append(ax)
            appearance.append([r[3], r[4], seeds[i, 4]])
            prev, pts = g, points
    out = Observations(*map(np.array, (centers, axes, shifts, strength, appearance)))
    out.rotation = rotation
    if not force and np.mean((out.appearance[:, 0] > 6.0) & (out.centers[:, 2] > 1)) < 0.33:
        return None
    return out


def approach(P, fps):
    n = len(P)
    if n < 8:
        return 0
    unit = np.clip(fps / 30, 0.45, 5.0)
    z = gaussian(P, 1.15 * unit)
    D = np.diff(z, axis=0)
    sp = np.linalg.norm(D, axis=1)
    moves = []
    for i in range(round(0.42 * n)):
        for j in range(i + max(3, round(4 * unit)), min(round(0.56 * n) + 1, i + round(19 * unit))):
            delta = z[j] - z[i]
            d = np.linalg.norm(delta)
            if d < 70 or d < 6.5 * (j - i) / unit or d < 0.882 * sp[i:j].sum():
                continue
            u = delta / d
            if np.min(D[i:j] @ u) < 2.65 / unit:
                continue
            if D[j - 1] @ u < 4.3 / unit or D[i] @ u < 4.3 / unit:
                continue
            moves.append((i, j, round(d)))
    pos = 0
    if moves:
        peak = max(d for i, j, d in moves)
        i, j, _ = max((m for m in moves if m[2] > 0.47 * peak), key=lambda x: x[1])
        u = z[j] - z[i]
        u /= np.linalg.norm(u)
        while j < len(D) and D[j] @ u > 2.6 / unit:
            j += 1
        pos = max(0, j - round(3.5 * unit))
    elif np.percentile(sp[: round(10 * unit)], 72) < 3.55 / unit:
        active = np.where(sp > 4.4 / unit)[0]
        if len(active) and active[0] < n * 0.4:
            pos = int(max(0, active[0] - 2.0 * unit))
    return pos


def screen(points, w, h, turns):
    xy = points.copy()
    for _ in range(int(turns) % 4):
        xy = np.stack([h - 1 - xy[..., 1], xy[..., 0]], axis=-1)
        w, h = h, w
    return xy


def fit_poses(view, start, end, progress=None, cancel=None, focal=1.35):
    obs = view.v.near
    seq = slice(start, end + 1)
    initial = cylinder.guess_pose(obs.centers[seq], obs.axes[seq], view.ct)
    visible = (view.h - initial[:, 1]) / initial[:, 3]
    # With no visible seam most constraints come from the button, clip and
    # a short strip of outer shell. Give that partial view its own roll seed.
    short = np.median(visible) < 5.2
    if short:
        initial[:, 5] = -0.46
    n = len(initial)
    window = 124
    left = 0
    out = np.empty_like(initial)
    while left < n:
        cancelled(cancel)
        right = min(n, left + window)
        if n - right < 14:
            right = n
        win = slice(left, right)

        class Frames:
            def decode(self, idx):
                cancelled(cancel)
                return view.decode(idx + start)

        views, G = cylinder.prep(Frames(), np.arange(left, right), initial)
        count = 4

        def tick(level, it):
            cancelled(cancel)
            if progress:
                progress(
                    0.06 + 0.90 * (left + (right - left) * (level + it / count) / 3) / n,
                    "联合拟合笔尾、笔夹与笔杆",
                )

        poses = cylinder.fit(
            views,
            G,
            initial[win],
            view.ct,
            view.h * focal,
            steps=(1, 2, 3, 5, 9),
            strength=2.0,
            smooth=0.82,
            sigmas=(5.15, 3.15, 1.85),
            niter=count,
            cb=tick,
        )
        if not np.isfinite(poses).all() or np.any(poses[:, 3] < 15):
            raise ValueError("笔杆尺度变化过大，请检查片段。")
        if left > 0:
            weight = np.linspace(0, 1, 12)[:, None]
            poses[:12] = out[left : left + 12] * (1 - weight) + poses[:12] * weight
        out[win] = poses
        if right == n:
            break
        left = right - 12
    return out


def extract(video, config, progress=None, cancel=None, poses=None):
    from estimate import strengths
    from media import robust_scale

    conf = dict(config)
    a, b, turn = [int(conf.get(key, 0)) for key in ("start", "end", "turn")]
    if a < 0 or b >= video.n or not 3 <= b - a + 1 <= 2400:
        raise ValueError("请检查笔杆分析范围。")
    obs = video.near
    view = Canonical(video, obs.rotation)
    focal = float(np.clip(conf.get("focal", 1.35), 0.75, 3.5))
    length = float(np.clip(conf.get("diameters", 14.85), 8, 27)) * 2
    if poses is None:
        poses = fit_poses(view, a, b, progress, cancel, focal)
    n = len(poses)
    tip, z = cylinder.tips(poses, view.ct, focal * view.h, length)
    h = poses[:, :2]
    d = units(poses[:, 2])
    # Expect the whole label (the last ring of the model) to be in frame
    # with at least one radius of context through most of the segment.
    label, _ = cylinder.tips(poses, view.ct, focal * view.h, 11.04)
    clearance = np.minimum(label, 2 * view.ct - label).min(1) / poses[:, 3]
    model = "detailed" if np.percentile(clearance, 20) >= 1.0 else "limited"
    visible = (view.h - h[:, 1]) / np.maximum(0.45, d[:, 1]) / poses[:, 3]
    ref = n // 2
    T = [obs.transforms(a, b, k) for k in (0, 1)]
    scarce = np.mean(obs.strength[a:b] < 8)

    def stable(pos):
        q0, q1 = [camera.stabilize(pos, t, ref) for t in T]
        return q0 + 0.69 * (q1 - q0)

    def plane(q):
        # Mild projective skew of the paper plane in side views.
        x, y = -q[:, 1], q[:, 0]
        coord = np.c_[x + 0.25 * y, (y - 0.045 * x) * 1.15]
        return screen(coord, 0, 0, turn - 1 - obs.rotation)

    origin = plane(stable(h))
    raw = plane(h)
    track = plane(stable(tip))
    raw_track = plane(tip)
    extent = np.clip(
        np.minimum((view.h - 8 - h[:, 1]) / np.maximum(0.5, d[:, 1]), 4.0 * poses[:, 3]), 0, 510
    )
    along = h + d * extent[:, None]
    arr = screen(
        np.stack([h, along], axis=1) * view.sc, view.width, view.height, turn - obs.rotation
    )
    shape = obs.appearance[a : b + 1, 0]
    pitch = obs.axes[a : b + 1, 3]
    hole = obs.centers[a : b + 1, 2]
    certainty = (
        0.4 * np.clip((shape - 4.0) / 5, 0, 1)
        + 0.25 * np.clip(pitch / 1.8, 0, 1)
        + 0.17 * np.clip((hole + 3) / 15, 0, 1)
        + 0.18 * np.clip((visible - 1.6) / 4, 0, 1)
    )
    quality = certainty * np.clip(0.54 + 0.081 * visible, 0.48, 1.0)
    quality[visible < 1.25] *= 0.42
    if not np.isfinite(track).all():
        raise ValueError("无法投影笔尖，请缩短片段。")
    ref0 = int(np.argmax(quality - 0.19 * np.abs(np.linspace(-1, 1, n))))
    conf.update(
        mode="barrel",
        profile="closeup",
        start=a,
        end=b,
        turn=turn,
        ref=a + ref0,
        points=arr[ref0].round(2).tolist(),
        focal=focal,
        diameters=length / 2,
        size=1.0,
    )
    cues = strengths(video, track, None, "barrel", conf)
    height = z + gaussian(tip, 0.6) @ [0.006, 0.015]
    cues["depth"] = robust_scale(
        gaussian(height - gaussian(height, max(4.0, video.fps * 0.175)), 0.52), 10, 88, 0.10
    )
    warnings = []
    if np.median(visible) < 5.2:
        warnings.append("只看得到很短的笔杆，笔尖外推容易偏移。请优先核对分笔和笔画方向。")
    elif model == "limited":
        warnings.append("笔杆标签有时超出画面，短笔和交叉处可能有偏差。")
    if np.mean(quality < 0.42) > 0.08:
        warnings.append("部分画面丢失笔尾或笔杆边缘，请核对橙色区间。")
    if scarce > 0.22:
        warnings.append("背景参照较少，镜头移动可能影响结果。")
    if video.audio is None:
        warnings.append("未获得音轨，分笔只使用画面。")
    return dict(
        config=conf,
        time=video.t[a : b + 1],
        anchors=arr,
        base=origin,
        vector=track - origin,
        rawBase=raw,
        rawVector=raw_track - raw,
        quality=quality,
        gain=1.0,
        warnings=warnings,
        meta=dict(
            profile="closeup",
            strokeModel=model,
            stabilization=1.0,
            visibleRadii=round(float(np.median(visible)), 2),
        ),
        hasSound=video.audio is not None,
        **cues,
    )


def locate(video, a, b, turn):
    obs = video.near
    s = slice(a, b + 1)
    h = obs.centers[s]
    axes = obs.axes[s]
    # Select an observed reference, keeping both anchors within the image.
    strength = np.clip(h[:, 2] / 25.0, 0.0, 1.0) + np.clip(axes[:, 3] / 2.0, 0.0, 1.0)
    strength += np.clip((765 - h[:, 1]) / 360.0, 0.0, 1.0) - 0.28 * np.abs(
        np.linspace(-1, 1, len(h))
    )
    i = int(strength.argmax())
    if strength[i] < 1.15:
        return None
    d = units(axes[i, 0])
    length = min(axes[i, 1] * 4.0, (757 - h[i, 1]) / max(0.5, d[1]))
    if length < 32:
        return None
    height, width = (video.w, video.h) if obs.rotation % 2 else (video.h, video.w)
    pts = np.stack([h[i, :2], h[i, :2] + d * length]) * (height / 765.0)
    pts = screen(pts, width, height, turn - obs.rotation)
    return dict(
        mode="barrel",
        profile="closeup",
        start=a,
        end=b,
        turn=turn,
        ref=a + i,
        points=pts.round(2).tolist(),
        focal=1.35,
        diameters=14.85,
        size=1.0,
        score=90.0,
    )
