"""Red (A, rear) and blue (B, front) seeds for an intentionally marked pen."""

import cv2 as cv
import numpy as np


def red_and_blue(im):
    h, w = im.shape[:2]
    hue, sat, val = cv.split(cv.cvtColor(im, cv.COLOR_BGR2HSV))
    bright = (sat >= 94) & (val >= 55)

    def parts(mask):
        mask = (bright & mask).astype(np.uint8)
        if min(h, w) >= 420:
            mask = cv.morphologyEx(
                mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
            )
        n, _, stats, xy = cv.connectedComponentsWithStats(mask)
        points = []
        for i in range(1, n):
            x, y, dx, dy, area = map(int, stats[i])
            if min(dx, dy) < 3 or not max(9, h * w * 0.00001) <= area <= h * w * 0.024:
                continue
            if min(x, y, w - x - dx, h - y - dy) < 1 or min(dx, dy) < max(dx, dy) * 0.17:
                continue
            fill = area / (dx * dy)
            if fill < 0.30:
                continue
            u, v = np.rint(xy[i]).astype(int)
            if not mask[v, u]:
                continue
            weight = (
                fill + 0.36 * min(dx, dy) / max(dx, dy) + 0.25 * min(1.0, area / (0.00042 * h * w))
            )
            points.append((weight, xy[i], area))
        return sorted(points, key=lambda t: -t[0])[:8]

    red = parts((hue <= 9) | (hue >= 171))
    blue = parts((hue >= 94) & (hue <= 133))
    pairs = []
    for wr, a, r in red:
        for wb, b, s in blue:
            d = np.linalg.norm(a - b)
            if d < max(18.0, min(w, h) * 0.087) or d < 1.5 * np.sqrt(r + s):
                continue
            score = wr + wb - 0.32 * abs(np.log(r / s)) + 0.33 * min(1, d / min(w, h) / 0.48)
            if score > 1.82:
                pairs.append((float(score), a, b))
    return sorted(pairs, key=lambda t: -t[0])[:6]


def locate_color(video, start, end, turn=0, gain=2.0, require_motion=False):
    """Pick a sharp frame near the middle. Reject static background objects in auto mode."""
    frames = sorted(
        set(round(start + (end - start) * f) for f in [0.14, 0.26, 0.38, 0.50, 0.62, 0.74, 0.86])
    )
    pool = [(i, red_and_blue(video.decode(i, turn))) for i in frames]
    scale = min(video.w, video.h)
    opts = []
    for i, pairs in pool:
        for q, a, b in pairs:
            axis = b - a
            d = max(1, np.linalg.norm(axis))
            motion = []
            support = 0
            for k, other in pool:
                if k == i:
                    continue
                valid = []
                for v, x, y in other:
                    z = y - x
                    if (
                        not 0.72 < np.linalg.norm(z) / d < 1.36
                        or z @ axis / (d * np.linalg.norm(z)) < 0.76
                    ):
                        continue
                    if max(np.linalg.norm(x - a), np.linalg.norm(y - b)) > 0.66 * scale:
                        continue
                    valid.append(
                        (
                            v - 0.5 * np.linalg.norm(z - axis) / d,
                            float(np.linalg.norm(0.5 * (x + y - a - b))),
                        )
                    )
                if valid:
                    support += 1
                    motion.append(max(valid)[1])
            if require_motion and (
                support < min(len(frames) - 1, 2) or max(motion + [0]) < 0.008 * scale
            ):
                continue
            score = (
                q
                + 0.11 * support
                + 0.32 * min(1, max(motion + [0]) / (scale * 0.035))
                - 0.25 * abs((i - start) / (end - start) - 0.5)
            )
            opts.append((score, i, a, b))
    if not opts:
        return None
    q, i, a, b = max(opts, key=lambda obj: obj[0])
    if q < 2.32:
        return None
    return dict(
        mode="color",
        ref=int(i),
        points=[a.tolist(), b.tolist()],
        size=1.0,
        turn=int(turn),
        start=int(start),
        end=int(end),
        gain=float(np.clip(gain, 1.0, 7.0)),
        score=round(q * 34, 2),
    )
