"""Image-space trackers. All algorithms work on arbitrary frame ranges.

Direct marker tracking combines normalized patch tracking, optional saturated
color segmentation, and a motion prior. No information is taken from the
demonstration project or from a source filename.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from media import gaussian


def subpixel(v, left, right):
    den = left + right - 2 * v
    return np.clip(0.5 * (left - right) / (den + 1.0e-9), -0.85, 0.85)


def peak(z):
    _, val, _, (x, y) = cv.minMaxLoc(z)
    fx = x + subpixel(val, z[y, x - 1], z[y, x + 1]) if 0 < x < z.shape[1] - 1 else x
    fy = y + subpixel(val, z[y - 1, x], z[y + 1, x]) if 0 < y < z.shape[0] - 1 else y
    return np.array([fx, fy], float), float(val)


def view(img, c, r):
    x, y = np.rint(c).astype(int)
    x0 = max(0, x - r)
    y0 = max(0, y - r)
    return img[y0 : y + r + 1, x0 : x + r + 1], np.array([x0, y0], float)


def patch(img, c, r):
    return cv.getRectSubPix(img, (2 * r + 1, 2 * r + 1), tuple(np.float32(c)))


def cap_snap(gray, xy, scale, dist=15.0):
    r = int(max(22, round(scale * 66)))
    g = patch(gray, xy, r).astype("f")
    p = cv.GaussianBlur(g, (0, 0), max(2.0, 16.0 * scale)) - cv.GaussianBlur(
        g, (0, 0), max(1.0, 4.7 * scale)
    )
    v = int(min(r - 2, max(4, round(dist * scale))))
    p = p[r - v : r + v + 1, r - v : r + v + 1]
    pos, score = peak(p)
    if score < 5.0:
        return np.asarray(xy), 0.0
    return np.asarray(xy) + pos - v, min(1.0, score / 19.0)


class Marker:
    def __init__(self, frame, p, kind="patch", size=1.0, search=1.0):
        self.h, self.w = frame.shape[:2]
        self.s = min(self.w, self.h) / 1080.0
        self.kind = kind
        self.search = search
        self.size = size
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        self.xy = np.array(p, float)
        if not self.inside(self.xy):
            raise ValueError("定位点必须放在画面内。")
        if kind == "cap":
            self.xy, _ = cap_snap(gray, self.xy, self.s * size, 31.0)
        self.r = max(
            6, min(110, round(self.s * size * dict(cap=76, patch=34, paper=38, color=24)[kind]))
        )
        self.vel = np.zeros(2)
        self.bad = 0
        self.obj = None
        if kind == "color":
            roi = patch(frame, self.xy, max(2, round(3 * self.s)))
            pixel = cv.cvtColor(roi, cv.COLOR_BGR2HSV).reshape(-1, 3)
            valid = (pixel[:, 1] > 66) & (pixel[:, 2] > 45)
            if valid.sum() < 0.22 * len(valid):
                raise ValueError("彩色标记需要鲜明的颜色。请点在色带中央，或改选“纹理双点”。")
            angle = np.mean(np.exp(pixel[valid, 0] * (2j * np.pi / 180)))
            self.hue = (np.angle(angle) * 90 / np.pi) % 180
            self.min_sat = max(55.0, float(np.median(pixel[valid, 1])) * 0.44)
            self.area = None
            q = self.color_pos(frame, self.xy, True)
            if not q:
                raise ValueError("未找出独立色块。请点红、蓝等颜色鲜明的小贴纸中央。")
            self.xy = q[0]
        self.ref = patch(gray, self.xy, self.r)
        self.prev = self.ref
        self.quality = 1.0
        if self.kind != "color" and np.std(self.ref) < 2.2:
            raise ValueError("定位点附近缺少纹理。请选择小孔、印字、接缝或纸面上的清晰标记。")

    def inside(self, x):
        return 0 <= x[0] < self.w and 0 <= x[1] < self.h

    def color_pos(self, im, near, initial=False):
        r = max(66, round(self.s * (222 + min(self.bad, 4) * 164) * self.search))
        if self.bad >= 4:
            img = im
            offset = np.array([0.0, 0.0])
        else:
            img, offset = view(im, near, r)
        if img.size == 0:
            return
        hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
        hue = abs(hsv[:, :, 0].astype("f") - self.hue)
        mask = (
            (np.minimum(hue, 180 - hue) <= 13.0)
            & (hsv[:, :, 1] >= self.min_sat)
            & (hsv[:, :, 2] > 42)
        ).astype("uint8")
        if self.s > 0.4:
            mask = cv.morphologyEx(
                mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
            )
        n, _, stats, cent = cv.connectedComponentsWithStats(mask)
        best = None
        for i in range(1, n):
            sz = float(stats[i, cv.CC_STAT_AREA])
            if sz < max(5.0, 5 * self.s**2) or sz > 0.075 * self.w * self.h:
                continue
            # If motion crosses a crop boundary the visible crescent biases the centroid.
            x, y, w, h, _ = stats[i]
            if not initial and (x == 0 or y == 0 or x + w >= img.shape[1] or y + h >= img.shape[0]):
                continue
            pt = cent[i] + offset
            dist = float(np.linalg.norm(pt - near))
            darea = 0 if self.area is None else abs(np.log(sz / self.area))
            if darea > 2.2:
                continue
            if initial and dist > max(12.0, np.sqrt(sz) * 0.89):
                continue
            err = dist / max(22.0, 130 * self.s) + 0.55 * darea
            if best is None or err < best[0]:
                best = (err, pt, sz)
        if best is None:
            if not initial and self.bad < 4:
                state = self.bad
                self.bad = 4
                try:
                    return self.color_pos(im, near)
                finally:
                    self.bad = state
            return
        if initial:
            self.area = best[2]
        if best[0] < 0.75:
            self.area = 0.9 * self.area + 0.1 * best[2]
        return best[1], float(np.clip(1.0 - 0.24 * best[0], 0.48, 1))

    def matching(self, gray, pred):
        r = self.r
        n = self.kind
        margin = max(15, int((52 if n == "paper" else 109) * self.s * self.search))
        margin += round(min(self.bad, 6) * self.s * 52)
        region, offset = view(gray, pred, r + margin)
        if region.size == 0 or min(region.shape) < r * 2 + 4:
            return

        def run(img, tmpl):
            z = cv.matchTemplate(img, tmpl, cv.TM_CCOEFF_NORMED)
            q, s = peak(z)
            return q + r + offset, s

        # Search at coarse scale, then match the best local patch at full resolution.
        if (region.shape[0] - r * 2) > 120 and r >= 15:
            k = 0.5 if r < 42 else 0.4
            a = cv.resize(region, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
            b = cv.resize(self.ref, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
            z = cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)
            if self.quality > 0.65:
                pr = cv.resize(self.prev, (b.shape[1], b.shape[0]), interpolation=cv.INTER_AREA)
                z = 0.57 * z + 0.43 * cv.matchTemplate(a, pr, cv.TM_CCOEFF_NORMED)
            loc, _ = peak(z)
            ctr = offset + (loc + np.array(b.shape[::-1]) * 0.5) / k
            region, offset = view(gray, ctr, r + 14)
        if min(region.shape) < 2 * r + 3:
            return
        z = cv.matchTemplate(region, self.ref, cv.TM_CCOEFF_NORMED)
        if self.quality > 0.57 and n != "paper":
            old = cv.matchTemplate(region, self.prev, cv.TM_CCOEFF_NORMED)
            v = 0.57 * z + 0.43 * old if n == "cap" else 0.40 * z + 0.60 * old
            loc, score = peak(v)
        else:
            loc, score = peak(z)
        pt = loc + r + offset
        if n == "cap":
            fine, qual = cap_snap(gray, pt, self.s * self.size, 24)
            if qual > 0.42:
                pt = fine
            score = score * 0.82 + qual * 0.18
        return pt, float(min(1.0, score))

    def step(self, img, gray):
        pred = np.clip(self.xy + self.vel * 0.54, [0, 0], [self.w - 1, self.h - 1])
        match = self.color_pos(img, pred) if self.kind == "color" else self.matching(gray, pred)
        pt, quality = match if match else (pred, 0.0)
        floor = 0.40 if self.kind != "paper" else 0.48
        if quality < floor or not self.inside(pt):
            self.bad += 1
            self.vel *= 0.30
            self.quality = min(0.24, max(0.0, quality))
        else:
            self.vel = 0.74 * (pt - self.xy) + 0.12 * self.vel if not self.bad else np.zeros(2)
            self.xy = pt
            self.quality = quality
            self.bad = 0
            if quality > 0.54 and self.kind != "color":
                self.prev = patch(gray, pt, self.r)
        return self.xy.copy(), self.quality


def fix_short(tr, good):
    a = np.asarray(tr, float).copy()
    ok = np.asarray(good, bool)
    if not ok.all() and ok.any():
        for j in range(a.shape[1]):
            a[:, j] = np.interp(np.arange(len(a)), np.flatnonzero(ok), a[ok, j])
    return a


def stabilize(points, c, d, ref, weight=1.0):
    if c is None or weight == 0:
        return points.copy()
    c = gaussian(c, 0.64)
    if d is None:
        return points - (c - c[ref]) * weight
    v = gaussian(d, 0.64) - c
    z = v[:, 0] + 1j * v[:, 1]
    if abs(z[ref]) < 25:
        raise ValueError("两个纸面参照点太近。请尽量选在纸张的不同位置。")
    ratio = z[ref] / np.where(abs(z) > 1, z, z[ref])
    # Avoid excessively large corrections if one reference point leaves the scene.
    valid = (abs(abs(ratio) - 1) < 0.18) & (abs(np.angle(ratio)) < 0.38)
    ratio = np.where(valid, ratio, 1.0 + 0j)
    v = points - c
    q = (v[:, 0] + 1j * v[:, 1]) * ratio
    res = np.c_[q.real, q.imag] + c[ref]
    return points * (1.0 - weight) + res * weight


def track_anchors(video, conf, report, cancel):
    a, b, ref = int(conf["start"]), int(conf["end"]), int(conf["ref"])
    turns = conf.get("turn", 0)
    n = b - a + 1
    if not (0 <= a <= ref <= b < video.n) or n < 3 or n > 2400:
        raise ValueError("请在有效片段内选择定位帧。单次分析支持 3 至 2,400 帧。")
    pts = np.asarray(conf.get("points", []), dtype=float)
    mode = conf.get("mode", "dual")
    use = {
        "direct": ["patch"],
        "color1": ["color"],
        "dual": ["patch", "patch"],
        "color": ["color", "color"],
        "barrel": ["cap"],
    }.get(mode)
    if not use:
        raise ValueError("请选择一种跟踪方式。")
    k = 2 if mode == "barrel" else len(use)
    if (
        pts.ndim != 2
        or pts.shape[1] != 2
        or not k <= len(pts) <= k + 2
        or not np.isfinite(pts).all()
    ):
        raise ValueError("请先添加定位点。")
    if k == 2 and np.linalg.norm(pts[0] - pts[1]) < 16:
        raise ValueError("两个笔杆点距离过近，请沿笔杆方向拉开。")
    anchors = [(i, t) for i, t in enumerate(use)] + [(j, "paper") for j in range(k, len(pts))]
    scale = float(np.clip(conf.get("size", 1.0), 0.35, 2.75))
    r = ref - a
    arr = np.zeros((n, len(pts), 2))
    scores = np.ones((n, len(pts)))
    base = video.decode(ref, turns)
    if np.any(pts < 0) or np.any(pts >= np.array(base.shape[1::-1])):
        raise ValueError("坐标超出画面。")
    done = 0
    for direction in [1, -1]:
        objects = [(i, Marker(base, pts[i], kind, scale if i < k else 1.0)) for i, kind in anchors]
        for i, obj in objects:
            arr[r, i] = obj.xy
        for j in range(r + direction, n if direction == 1 else -1, direction):
            if cancel and cancel.is_set():
                raise InterruptedError("已取消。")
            im = video.decode(a + j, turns)
            g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            for i, obj in objects:
                xy, s = obj.step(im, g)
                arr[j, i] = xy
                scores[j, i] = s
            done += 1
            if not done % 4:
                report(done / n, "跟踪定位点 · %d / %d" % (done, n))
    for jj in range(len(pts)):
        arr[:, jj] = fix_short(arr[:, jj], scores[:, jj] > 0.35)
    if mode in ("color", "dual"):
        # A small occlusion often hides only one point. Interpolate the shaft
        # vector between the closest good frames, not the lost point in space.
        # Keep the low quality flags: these frames are still estimates.
        ok = scores[:, :2] > 0.35
        both = ok.all(1)
        if both.sum() >= max(3.0, n * 0.38):
            axis = fix_short(arr[:, 1] - arr[:, 0], both)
            one = ok[:, 0] & ~ok[:, 1]
            two = ok[:, 1] & ~ok[:, 0]
            arr[one, 1] = arr[one, 0] + axis[one]
            arr[two, 0] = arr[two, 1] - axis[two]
    return arr, scores, base
