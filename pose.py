"""Local photometric fitting when a tip and even the front seam leave the image.

This is a profile for a translucent push pen, not a universal 3-D solution.
Shaft radii are the physical unit. Fit a five-parameter pose and a clip
rotation by minimizing robust brightness residuals across nearby frames.
"""

import cv2 as cv
import numpy as np

from barrel import median3, units
from media import gaussian


def grid(a, b, c):
    return np.stack(
        np.meshgrid(np.atleast_1d(a), np.atleast_1d(b), np.atleast_1d(c), indexing="ij"), axis=-1
    ).reshape(-1, 3)


def rings(s, t, r):
    a, b, c = grid(s, t, r).T
    return np.c_[a, c * np.sin(b), c * np.cos(b)]


def surface():
    # Axial grooves are rotationally symmetric. The push-clip is not.
    parts = [
        (2.0, 0.0, grid(0.0, np.linspace(-0.24, 0.24, 8), np.linspace(-0.26, 0.26, 8))),
        (1.2, 0.0, rings(0.064, np.linspace(1.32, 4.92, 36), [0.435, 0.485, 0.54])),
        (0.8, 0.0, rings(np.arange(0.08, 0.93, 0.066), [-1.51, 1.51], [0.436, 0.481, 0.524])),
        (
            0.64,
            0.0,
            rings(
                1.13,
                np.r_[np.linspace(1.0, 2.52, 19), np.linspace(-2.5, -1.08, 19)],
                [0.88, 0.97, 1.046],
            ),
        ),
        (
            1.1,
            0.0,
            rings(
                np.linspace(2.46, 4.7, 41),
                np.r_[np.linspace(-1.06, -0.89, 4), np.linspace(0.31, 1.07, 10)],
                1.0,
            ),
        ),
        (0.38, 1.0, rings(np.linspace(1.3, 2.55, 18), np.linspace(-0.83, 0.41, 17), 0.93)),
        (0.64, 1.0, grid(np.linspace(2.38, 4.0, 22), np.linspace(1.32, 1.60, 7), 0.492)),
        (0.81, 1.0, grid(1.725, np.linspace(1.31, 1.595, 9), np.linspace(-0.48, 0.53, 15))),
        (0.54, 1.0, grid(np.linspace(1.85, 3.9, 24), [1.32, 1.575], [-0.505, 0.505])),
        (0.93, 0.0, rings(np.linspace(1.5, 5.51, 38), [1.48, -1.48], [0.97, 1.015, 1.06])),
    ]
    pts = np.vstack([q for _, _, q in parts])
    w = np.concatenate([np.full(len(q), w) for w, _, q in parts])
    rotation = np.concatenate([np.full(len(q), r) for _, r, q in parts])
    return pts, w, rotation


PTS, W, ROT = surface()


def unit(v):
    return v / max(np.linalg.norm(v), 1.0e-9)


def basis(h, theta, scale, p, center, f):
    d = units(theta)
    n = d[::-1] * [-1.0, 1.0]
    H = h + (p[0] * d + p[1] * n) * scale
    theta = theta + p[2] / 500.0
    d = units(theta)
    n = d[::-1] * [-1.0, 1.0]
    R = max(10.0, scale * (p[3] + 0.4 * p[4]))
    k = p[4] * 0.001 / R
    q = H - center
    z = f * np.sqrt(1 + (q @ n / f) ** 2) / R
    Q = np.r_[q, f] * (z / f)
    A = unit(np.r_[d, 0] + k * f / z * Q)
    N = unit(np.cross(Q, A))
    E = np.cross(N, A)
    return Q, np.stack([A, N, E])


def project(geom, p):
    h, theta, scale, center, f, transform = geom
    Q, J = basis(h, theta, scale, p, center, f)
    a, b, c = PTS.T
    roll = ROT * p[5] * 0.01
    co = np.cos(roll)
    si = np.sin(roll)
    z = np.column_stack([a, b * co - c * si, b * si + c * co])
    world = Q + z @ J
    pix = (world[:, :2] * f / world[:, 2:]) - h + center
    return pix @ transform + [71, 212]


def rect(im, h, theta, scale, center, f):
    d = units(theta)
    n = d[::-1] * [-1.0, 1.0]
    rot = np.stack([d, -n]).T
    M = np.column_stack([rot * scale, h - rot @ [71, 212] * scale])
    q = cv.warpAffine(im, M, (587, 378), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    return cv.cvtColor(q, cv.COLOR_BGR2GRAY), (h, theta, scale, center, f, rot / scale)


def derivatives(a, sig):
    b = cv.GaussianBlur(a.astype("f"), (0, 0), sig)
    dx = cv.Sobel(b, cv.CV_32F, 1, 0, scale=0.125)
    dy = cv.Sobel(b, cv.CV_32F, 0, 1, scale=0.125)
    return cv.merge([b, dx, dy])


def extract(im, geom, p):
    uv = project(geom, p)
    patch = cv.remap(im, uv[:, None, :].astype("f"), None, cv.INTER_LINEAR)[:, 0, :]
    h = 0.055
    J = np.stack([(project(geom, p + step) - uv) / h for step in np.eye(6) * h], axis=-1)
    return patch, J


def fit(views, init, refine, callback=None):
    n = len(init)
    pose = init.copy()
    scale = np.array([1.15, 0.93, 1.54, 0.94, 5.0, 3.2])
    pri = np.tile(1.0 / (scale**2), n)
    steps = [1, 2, 4, 7] if refine else [1, 2, 5]
    pairs = [(i, i + t) for i in range(n) for t in steps if i + t < n]
    sigmas = [4.1, 2.4, 1.5] if refine else [3.1, 1.65]
    for level, sig in enumerate(sigmas):
        ims = [derivatives(v[0], sig) for v in views]
        for it in range(3 if refine else 2):
            if callback:
                callback((level + it / (3 if refine else 2)) / len(sigmas))
            samples = [extract(im, v[1], p) for v, p, im in zip(views, pose, ims)]
            H = np.diag(pri)
            b = pri * (init - pose).ravel()
            for i, j in pairs:
                u, ju = samples[i]
                v, jv = samples[j]
                d = u[:, 0] - v[:, 0]
                g = (u[:, 1:] + v[:, 1:]) * 0.5
                mag = (g**2).sum(1)
                sim = (u[:, 1:] * v[:, 1:]).sum(1)
                ok = (u[:, 0] > 62) & (v[:, 0] > 62) & (u[:, 0] < 248) & (v[:, 0] < 248)
                gap = j - i
                var = 4.0 + (0.72 + 0.35 * sig + gap * 0.044) ** 2 * mag
                w = ok * W * 0.145 * np.clip((sim + 2.0) / (mag + 2.0), 0.0, 1.0) / var
                w *= ((1.0 + (d * d) / (var * 2.7)) ** (-1.45)) / (1 + gap / 4.0)
                # Eliminate all pixels for the local 6x6 blocks before solving.
                lhs = g[:, 0, None] * ju[:, 0] + g[:, 1, None] * ju[:, 1]
                rhs = -g[:, 0, None] * jv[:, 0] - g[:, 1, None] * jv[:, 1]
                x = slice(i * 6, i * 6 + 6)
                y = slice(j * 6, j * 6 + 6)
                w1 = lhs.T * w
                w2 = rhs.T * w
                H[x, x] += w1 @ lhs
                H[y, y] += w2 @ rhs
                tmp = w1 @ rhs
                H[x, y] += tmp
                H[y, x] += tmp.T
                b[x] -= w1 @ d
                b[y] -= w2 @ d
            update = np.linalg.solve(H, b).reshape(n, 6)
            pose += np.clip(update, [-2, -2, -3, -2, -7, -5], [2, 2, 3, 2, 7, 5])
    return pose


def solve_sequence(
    video, conf, h, theta, sc, center, f, r4, sl, pen_length, limited, progress, cancel
):
    p = np.zeros((len(h), 6))
    p[:, 3] = np.clip(r4 + 0.47, 54.0, 121.0)
    p[:, 4] = np.clip(-sl * 1000.0 - 3.8 - 6.0 * limited, 24.0, 123.0)
    for j, allowed in [(3, 4.0), (4, 9.0)]:
        tmp = median3(p[:, j], 3)
        p[:, j] = gaussian(np.where(abs(tmp - p[:, j]) > allowed, tmp, p[:, j]), 0.55)
    p[:, 5] = -16.0
    N = len(h)
    result = np.zeros_like(p)
    sums = np.zeros(N)
    block = 72
    start = 0
    end = 0
    prev = 0
    while end < N:
        end = min(N, start + block)
        if N - end < 20:
            end = N
        views = []
        for j in range(start, end):
            if cancel and cancel.is_set():
                raise InterruptedError("已取消。")
            views.append(
                rect(
                    video.decode(conf["start"] + j, conf.get("turn", 0)),
                    h[j],
                    theta[j],
                    sc,
                    center,
                    f,
                )
            )

        def report(t):
            if cancel and cancel.is_set():
                raise InterruptedError("已取消。")
            progress((prev + (end - prev) * t) / N, "拟合笔杆姿态 · %d / %d" % (end, N))

        refined = fit(views, p[start:end], True, report)
        w = np.ones(end - start)
        if prev > start:
            overlap = prev - start
            delta = result[start:prev] / sums[start:prev, None] - refined[:overlap]
            refined += np.median(delta, 0) * np.exp(-np.arange(len(w))[:, None] / 30.0)
            w[:overlap] = np.linspace(0.01, 1.0, overlap)
        if end < N:
            w[-12:] = np.linspace(1.0, 0.01, 12)
        result[start:end] += refined * w[:, None]
        sums[start:end] += w
        prev = end
        start = end - 12
    p = result / sums[:, None]
    tip = []
    for i, params in enumerate(p):
        q, j = basis(h[i], theta[i], sc, params, center, f)
        w = q + j[0] * pen_length
        tip.append([*(center + f * w[:2] / w[2]), w[2]])
    return np.asarray(tip), p
