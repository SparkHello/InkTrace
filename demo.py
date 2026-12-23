"""Small procedural calibration example. No recording or personal data.
The labelled paths below generate a camera fixture only. The recognizer
receives pixels or measured points and has no access to the labelled paths.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from media import Video, jpeg, robust_scale

PATTERNS = {
    "水": [
        [(47, 5), (48, 12), (49, 89), (44, 94), (33, 87)],
        [(9, 38), (35, 34), (30, 48), (22, 62), (7, 76)],
        [(82, 23), (70, 36), (57, 47)],
        [(49, 31), (64, 56), (78, 70), (96, 78)],
    ],
    "山": [
        [(48, 8), (50, 12), (49, 79)],
        [(13, 34), (15, 43), (14, 82), (83, 79)],
        [(84, 32), (87, 37), (84, 87)],
    ],
    "十": [[(5, 43), (17, 44), (78, 36), (95, 36)], [(48, 4), (51, 11), (49, 96)]],
    "木": [
        [(11, 33), (88, 27)],
        [(47, 4), (50, 8), (50, 95)],
        [(48, 34), (34, 53), (7, 76)],
        [(52, 37), (71, 61), (94, 74)],
    ],
    "人": [
        [(46, 6), (48, 11), (43, 41), (32, 64), (10, 89)],
        [(47, 28), (68, 67), (83, 82), (93, 87)],
    ],
    "中": [
        [(11, 23), (16, 29), (17, 68)],
        [(15, 28), (81, 24), (86, 29), (80, 62)],
        [(17, 63), (78, 60)],
        [(47, 4), (50, 10), (49, 95)],
    ],
    "日": [
        [(23, 10), (25, 15), (25, 92)],
        [(26, 15), (72, 10), (79, 16), (78, 92)],
        [(26, 48), (66, 43)],
        [(26, 86), (76, 82)],
    ],
    "王": [[(18, 17), (78, 10)], [(23, 46), (74, 40)], [(48, 14), (49, 81)], [(6, 87), (95, 78)]],
}


def fixture(label="水", fps=30):
    # Reference coordinates are only used to simulate a moving pen.
    points = PATTERNS[label]
    seq = []
    bounds = []

    def slide(points, intervals):
        q = np.array(points, dtype=float)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        d = (1.0 - np.cos(np.linspace(0, np.pi, intervals + 1))) * length[-1] * 0.5
        return np.column_stack([np.interp(d, length, z) for z in q.T])

    seq.extend([points[0][0]] * round(0.3 * fps))
    for i, p in enumerate(points):
        if i:
            seq.extend([seq[-1]] * max(1, round(0.052 * fps)))
            seq.extend(slide([seq[-1], p[0]], max(2, round(0.115 * fps))))
            seq.extend([seq[-1]] * max(1, round(0.06 * fps)))
        n = max(3, round((0.10 + 0.0029 * sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) * fps))
        start = len(seq)
        seq.extend(slide(p, n))
        bounds.append([start, len(seq) - 1])
    seq.extend([seq[-1]] * round(0.22 * fps))
    return np.array(seq), bounds


def make_demo(label="水", floating=True, shake=True, audio=True, fps=30):
    seq, bounds = fixture(label, fps)
    v = Video.__new__(Video)
    v.filename = "双标记练习"
    v.synthetic = True
    v.fps = fps
    v.w = 780
    v.h = 540
    v.n = len(seq)
    v.original = (780, 540)
    v.t = np.arange(v.n) / v.fps
    v.frames = []
    v.motion = []
    pen = []
    yy, xx = np.indices((540, 780))
    base = np.zeros((540, 780, 3), np.uint8)
    base[:] = [225, 235, 241]
    level = 6.0 * np.sin(xx / 430.0) - 7.0 * np.cos(yy / 230.0)
    base = np.clip(base.astype(float) + level[:, :, None], 0, 255).astype("uint8")
    for k in range(20, 540, 32):
        cv.line(base, (0, k), (779, k), (216, 229, 233), 1, cv.LINE_AA)
    for k in range(20, 780, 32):
        cv.line(base, (k, 0), (k, 539), (219, 230, 236), 1, cv.LINE_AA)
    for i, xy in enumerate(seq):
        paper = (
            np.array([np.sin(0.073 * i) * 7.0, np.cos(i * 0.078) * 5.0]) if shake else np.zeros(2)
        )
        im = cv.warpAffine(
            base, np.column_stack([np.eye(2), paper]), (780, 540), borderMode=cv.BORDER_REPLICATE
        )
        ref = np.rint([698, 455] + paper).astype(int)
        cv.drawMarker(im, tuple(ref), (118, 111, 89), cv.MARKER_CROSS, 24, 3, cv.LINE_AA)
        cv.circle(im, tuple(ref), 23, (143, 131, 104), 1, cv.LINE_AA)
        tip = (xy - [50, 50]) * 1.74 + np.array([-152 if floating else 180, 334]) + paper
        rot = -0.30 + 0.0015 * (xy[1] - 50) - 0.00095 * (xy[0] - 50) + 0.013 * np.cos(i * 0.11)
        shaft = np.array([np.cos(rot), np.sin(rot)]) * (712 if floating else 514)
        cap = tip + shaft
        mid = tip + shaft * 0.5
        pen.append([cap, mid, ref, tip])

        def P(q):
            return tuple(np.rint(q).astype(int))

        p0 = P(tip + 0.042 * shaft)
        p1 = P(cap + 0.038 * shaft)
        cv.line(
            im, P(tip + [5, 13]), P(cap + 0.04 * shaft + [5, 13]), (195, 211, 220), 33, cv.LINE_AA
        )
        cv.line(im, P(tip), p0, (64, 69, 68), 9, cv.LINE_AA)
        for w, d, col in [
            (39, 0, (58, 71, 67)),
            (31, -3, (79, 95, 88)),
            (14, -8, (109, 126, 118)),
            (3, -12, (130, 147, 133)),
        ]:
            cv.line(im, (p0[0], p0[1] + d), (p1[0], p1[1] + d), col, w, cv.LINE_AA)
        for q, col in [(cap, (49, 74, 219)), (mid, (215, 107, 29))]:
            cv.circle(im, P(q), 15, (235, 238, 225), -1, cv.LINE_AA)
            cv.circle(im, P(q), 12, col, -1, cv.LINE_AA)
        v.frames.append(jpeg(im, 94))
    v.motion = robust_scale(np.linalg.norm(np.gradient(seq, axis=0), axis=1))
    if audio:
        v.audio = np.full(len(seq), -46.0)
        for u, r in bounds:
            v.audio[u : r + 1] = -23.0 + v.motion[u : r + 1] * 11.0
    else:
        v.audio = None
    v.clips = [[0, v.n - 1]]
    marks = np.array(pen)
    at = v.n // 2
    pts = marks[at, :3].tolist() if floating else marks[at, [3, 2]].tolist()
    c = dict(
        mode="color" if floating else "direct",
        turn=0,
        points=pts,
        ref=at,
        start=0,
        end=v.n - 1,
        gain=2.0,
    )
    return v, c, marks, bounds
