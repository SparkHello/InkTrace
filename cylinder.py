"""Align observations across frames on a rolling 3-D cylinder.
Robust coarse-to-fine fit using the button, clip, silhouettes, joint and label.
Spatial units are in apparent radius, except image-plane quantities in pixels.
"""

import cv2 as cv
import numpy as np

import pose
from barrel import median3, units
from media import gaussian
from pose import grid, rings


def modelparts():
    parts = [
        # button
        (3.25, 0, grid(0.015, np.linspace(-0.22, 0.22, 8), np.linspace(-0.27, 0.27, 8))),
        (1.4, 0, rings(0.052, np.linspace(1.31, 4.99, 33), [0.425, 0.48, 0.534])),
        (1.25, 0, rings(np.arange(0.055, 0.98, 0.06), [-1.54, 1.54], [0.438, 0.478, 0.525])),
        (
            0.89,
            0,
            rings(
                1.16,
                np.r_[np.linspace(1.02, 2.57, 19), np.linspace(-2.51, -1.03, 19)],
                [0.89, 0.972, 1.047],
            ),
        ),
        # shaft texture
        (
            1.15,
            0,
            rings(
                np.linspace(2.47, 4.83, 38),
                np.r_[np.linspace(-1.10, -0.56, 8), np.linspace(0.35, 1.07, 10)],
                0.997,
            ),
        ),
        (0.38, 1, rings(np.linspace(1.32, 2.56, 15), np.linspace(-0.83, 0.41, 14), 0.93)),
        # clip
        (1.28, 1, grid(np.linspace(2.2, 5.1, 22), 1.57, np.linspace(-0.52, 0.52, 12))),
        (1.02, 1, grid(1.724, np.linspace(1.31, 1.595, 8), np.linspace(-0.5, 0.5, 12))),
        (0.66, 1, grid(np.linspace(1.85, 6.9, 31), [1.32, 1.575], [-0.51, 0.51])),
        (
            0.70,
            1,
            grid([1.769, 1.86, 1.94, 2.36, 2.46], np.linspace(0.98, 1.34, 8), [-0.055, 0.055]),
        ),
        # silhouette
        (1.13, 0, rings(np.linspace(1.5, 5.52, 49), [1.5, -1.5], [0.955, 1.014, 1.066])),
        (1.22, 0, rings(np.linspace(5.5, 11.0, 48), [1.51, -1.51], [0.951, 1.014, 1.084])),
        # seam and label
        (1.46, 0, rings(np.linspace(8.63, 9.22, 9), np.linspace(-1.26, 1.26, 30), 1.008)),
        (1.50, 1, rings(np.linspace(9.25, 11.04, 21), np.linspace(-1.32, 1.32, 27), 1.015)),
        (0.93, 1, grid(np.linspace(7.47, 8.73, 14), np.linspace(1.28, 1.65, 7), [0.48, -0.47])),
    ]
    return parts


def mesh(weights=None, keep=1):
    parts = modelparts()
    if weights is not None:
        parts = [(wgt, rot, s) for wgt, (_, rot, s) in zip(weights, parts)]
    pts = np.vstack([x for w, r, x in parts if w > 0])
    ww = np.concatenate([np.full(len(x), w) for w, r, x in parts if w > 0])
    rot = np.concatenate([np.full(len(x), r) for w, r, x in parts if w > 0])
    # homogeneous points with linear roll basis
    a, b, c = pts.T
    S = np.stack([np.ones(len(pts)), a, (1 - rot) * b, (1 - rot) * c, rot * b, rot * c])
    return np.ascontiguousarray(S.astype("f")[:, ::keep]), ww.astype("f")[::keep]


def rollbasis(pos, ct, f):
    theta, r, m, roll = pos[:, 2:].T
    d = np.column_stack([np.cos(theta), np.sin(theta)])
    n = d[:, ::-1] * [-1.0, 1.0]
    q = pos[:, :2] - ct
    z = f * np.sqrt(1 + ((q * n).sum(1) / f) ** 2) / r
    Q = np.column_stack([q / f, np.ones(len(q))]) * z[:, None]
    A = np.column_stack([d, np.zeros(len(q))]) + (m * f / (r * z))[:, None] * Q
    A /= np.linalg.norm(A, axis=1)[:, None]
    N = np.cross(Q, A)
    N /= np.linalg.norm(N, axis=1)[:, None]
    E = np.cross(N, A)
    co = np.cos(roll)[:, None]
    si = np.sin(roll)[:, None]
    J = np.stack([Q, A, N, E, N * co + E * si, E * co - N * si], 2)
    return J


params = np.diag([1.0, 1.0, 0.002, 1.0, 0.001, 0.01])
params[4, 3] = 0.30


def prep(a, ids, positions, sc=1.0, width=795):
    views = []
    tf = []
    for i in ids:
        pt = positions[i, :2]
        theta = positions[i, 2]
        s = sc  # pixels / canonical pixel
        d = units(theta)
        n = d[::-1] * [1, -1.0]
        M = np.stack([d, n], 1) * s
        trans = np.array([70.0, 196.0]) - np.linalg.solve(M, pt)
        tf.append(np.vstack([np.column_stack([np.linalg.inv(M), trans]), [0.0, 0.0, 1.0]]))
        im = a.decode(i)
        im = cv.warpAffine(
            im,
            np.column_stack([M, pt - M @ [70, 196]]),
            (width, 351),
            flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
        )
        views.append(cv.cvtColor(im, cv.COLOR_BGR2GRAY))
    return views, np.array(tf)


def proj_J(pos, G, params, ct, f, step=0.002):
    # shape (n,3,6)
    T = G @ np.array([[f, 0, ct[0]], [0, f, ct[1]], [0, 0, 1.0]])
    C = T @ rollbasis(pos, ct, f)
    B = np.stack([(T @ rollbasis(pos + ax * step, ct, f) - C) / step for ax in params], 2)
    return C.astype("f"), B.astype("f")


def patch(view, C, B, S):
    x, y, z = C @ S
    u, v = x / z, y / z
    sample = cv.remap(view, u[:, None], v[:, None], cv.INTER_LINEAR)[:, 0, :]
    # intensity Jacobian component wrt either projected coordinate
    a, b, c = B @ S
    return sample, ((a - u * c) / z).T.copy(), ((b - v * c) / z).T.copy()


def calc_system(samples, pairs, weights, sig, prior, delta, alpha):
    """Accumulate the robust photometric normal equations for one window."""
    diag = prior.ravel()
    H = np.diag(diag)
    rhs = -delta.ravel() * diag
    for i, j in pairs:
        u, ju, ku = samples[i]
        v, jv, kv = samples[j]
        d = u[:, 0] - v[:, 0]
        g = (u[:, 1:] + v[:, 1:]) * 0.5
        gx, gy = g.T
        mag = gx**2 + gy**2
        sim = u[:, 1] * v[:, 1] + u[:, 2] * v[:, 2]
        ok = (u[:, 0] > 58) & (v[:, 0] > 58) & (u[:, 0] < 251) & (v[:, 0] < 251)
        gap = abs(j - i)
        var = 3.5 + (0.63 + 0.32 * sig + min(0.6, gap * 0.044)) ** 2 * mag
        w = ok * weights * np.clip((sim + 1.0) / (mag + 1.0), 0.0, 1.0) / var
        w *= ((1.0 + d * d / (var * 3.55)) ** (-1.2)) * alpha / (1.0 + gap / 5.0)
        L = gx[:, None] * ju + gy[:, None] * ku
        R = -gx[:, None] * jv - gy[:, None] * kv
        a = slice(i * 6, i * 6 + 6)
        b = slice(j * 6, j * 6 + 6)
        s = L.T * w
        t = R.T * w
        H[a, a] += s @ L
        H[b, b] += t @ R
        tmp = s @ R
        H[a, b] += tmp
        H[b, a] += tmp.T
        rhs[a] -= s @ d
        rhs[b] -= t @ d
    return H, rhs


def fit(
    views,
    G,
    base,
    ct,
    f,
    weights=None,
    keep=1,
    sigmas=(5.0, 3.0, 1.9),
    niter=4,
    steps=(1, 2, 4, 7),
    strength=0.27,
    alpha=1.0,
    cb=None,
    extra=None,
    init=None,
    params=params,
    smooth=0.0,
):
    n = len(views)
    S, W = mesh(weights, keep)
    prior = np.repeat(
        (strength / np.array([1.0, 1.0, 2.0, 1.5, 5.7, 9.0]) ** 2)[None, :], n, axis=0
    )
    delta = np.zeros_like(base) if init is None else (init - base) @ np.linalg.inv(params)
    # build pairs
    links = [(i, i + k) for i in range(n) for k in steps if i + k < n]
    if extra:
        links += extra
    radius = np.array([2.1, 2.1, 4.0, 2.1, 7.3, 6.8])
    if smooth > 0:
        D = np.diff(np.eye(n), 2, axis=0)
        J = np.kron(D.T @ D, np.diag([0.01, 0.01, 0.13, 0.30, 0.013, 0.04])) * smooth
        inv_params = np.linalg.inv(params)
    for level, sig in enumerate(sigmas):
        ims = []
        for v in views:
            m = pose.derivatives(v, sig)
            size = round(4.7 * sig) + 3
            m[cv.erode(v, np.ones((size, size), "B")) == 0] = 0
            ims.append(m)
        pairs = [
            (i, j) for i, j in links if abs(i - j) <= (4 + level * 5) or level == len(sigmas) - 1
        ]
        for k in range(niter):
            if cb:
                cb(level, k)
            pos = base + delta @ params
            C, B = proj_J(pos, G, params, ct, f)
            samples = [patch(v, c, b, S) for v, c, b in zip(ims, C, B)]
            H, b = calc_system(samples, pairs, W, sig, prior, delta, alpha)
            if smooth > 0:
                H += J
                b -= J @ (pos @ inv_params).ravel()
            update = np.linalg.solve(H, b).reshape(n, 6)
            delta += np.clip(update, -radius, radius)
    return base + delta @ params


def guess_pose(hole, axis, ct):
    h = hole[:, :2].copy() + [1.9, 0.1]
    R = axis[:, 1].copy()
    theta = axis[:, 0].copy()
    ph = axis[:, 2].copy()
    off = axis[:, 6].clip(-6, 6)
    theta = theta + (off + 1.88) * 0.0022
    S1 = np.where((R < 55) | (R > 80) & (h[:, 1] < 200), np.clip(h[:, 1] * 0.067 + 59, 63, 87), R)
    r = gaussian(median3(S1, 3), 2.2)
    m = gaussian(median3(ph, 3), 2.5)
    m = np.clip(
        m * 0.5 + 0.5 * (0.039 + 0.0010 * (r - 69) + 0.000018 * (h[:, 1] - 155)), 0.023, 0.089
    )
    z = np.c_[h, theta, r, m, np.full(len(h), 0.20)]
    for col, jit in [(2, 0.026), (3, 6), (4, 0.009)]:
        med = median3(z[:, col], 2)
        z[:, col] = np.clip(z[:, col], med - jit, med + jit)
    offset = gaussian(z[:, 2] - ((z[:, 0] - ct[0]) * 0.0016), 2)
    trend = offset + (z[:, 0] - ct[0]) * 0.0016
    z[:, 2] = trend + np.clip((z[:, 2] - trend), -0.009, 0.009)
    return z


def tips(P, ct, f, length=29.7):
    B = rollbasis(P, ct, f)
    Q = B[:, :, 0] + length * B[:, :, 1]
    return ct + Q[:, :2] * f / np.maximum(Q[:, 2:], 0.2), Q[:, 2]
