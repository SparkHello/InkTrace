"""Stroke correspondence under motion blur and perspective errors.
The full view uses locally time-warped tangents. A restricted field of view
also uses broader stroke directions and a soft one-to-one assignment.
Nothing here requires a known word, a character count or a target phrase.
"""

import numpy as np

from recognize import align, normalize


def normdir(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True).clip(0.026))


def sinkhorn(cost, w=9.0, reps=5):
    # iterative soft assignment
    K = np.exp((-w) * cost)
    for i in range(reps):
        K /= K.sum(2, keepdims=True).clip(1e-9)
        K /= K.sum(1, keepdims=True).clip(1e-9)
    return (K * cost).sum(1).mean(1)


def lineskip(d, lens, swap=0.04, asp=0.43):
    k, n, m = d.shape
    inf = np.full(k, 1e5, dtype="f")
    oldest = older = None
    lev = 0.38
    prev = [np.full(k, j * lev, dtype="f") for j in range(m + 1)]
    radius = max(3, abs(m - n) + 1)
    for i in range(1, n + 1):
        row = [inf] * (m + 1)
        c = 0.11 + asp * np.clip(lens[:, i - 1] * 1.9, 0.20, 1.10)
        row[0] = prev[0] + c
        for j in range(max(1, i - radius), min(m, i + radius) + 1):
            a = prev[j - 1] + d[:, i - 1, j - 1]
            b = np.minimum(prev[j] + c, row[j - 1] + lev)
            v0 = np.minimum(a, b)
            if i >= 2 and j >= 2:
                val = older[j - 2] + d[:, i - 1, j - 2] + d[:, i - 2, j - 1] + swap
                v0 = np.minimum(v0, val)
            if i >= 3 and j >= 3:
                alt = (
                    oldest[j - 3]
                    + np.minimum(
                        d[:, i - 3, j - 2] + d[:, i - 2, j - 1] + d[:, i - 1, j - 3],
                        d[:, i - 3, j - 1] + d[:, i - 2, j - 3] + d[:, i - 1, j - 2],
                    )
                    + swap * 1.5
                )
                v0 = np.minimum(v0, alt)
            row[j] = v0
        oldest, older, prev = older, prev, row
    return prev[-1] / max(n, m)


def signature(x):
    """Compare local directions even if a corner occurs at a different speed."""
    d = np.diff(x, axis=-2)
    lengths = np.linalg.norm(d, axis=-1).sum(-1)
    directions = normdir(d)
    tangents = normdir(x[..., 2:, :] - x[..., :-2, :])
    angles = 2 * np.pi * np.arange(12) / 12
    basis = np.array([np.cos(angles), np.sin(angles)])
    activation = np.exp(7 * (tangents @ basis - 1)).astype("f")
    t = np.linspace(0.0, 1.0, 7)
    weight = np.stack([np.clip(0.69 - t, 0.05, 1.0), np.clip(t - 0.31, 0.05, 1.0)])
    weight[:, [0, -1]] *= 0.57
    weight = (weight / weight.sum(-1, keepdims=True)).astype("f")
    h = weight @ activation
    h = normdir(h.reshape(*h.shape[:-2], -1))
    corners = 1.0 - (directions[..., 2:, :] * directions[..., :-2, :]).sum(-1)
    turn = np.arccos((tangents[..., 1:, :] * tangents[..., :-1, :]).sum(-1).clip(-1, 1))
    bend = np.stack([corners.max(-1), np.clip(turn.sum(-1), 0, 3.0) / 2], -1)
    return h, bend, tangents, lengths, directions


def time_warp(a, b):
    # Seven samples per stroke, with nonlinear local time correspondence.
    # A blurred endpoint gets lower weight than a clearly visible corner.
    na, nb = len(a), len(b)
    d = (
        (1.0 - (a.reshape(-1, 2) @ b.reshape(-1, 2).T))
        .reshape(na, 7, nb, 7)
        .transpose(1, 3, 0, 2)
        .copy()
    )
    inf = np.full_like(d[0, 0], 1e3)
    prev = [0.0] + [inf] * 7
    for i in range(7):
        row = [inf]
        for j in range(7):
            if abs(i - j) > 3:
                row.append(inf)
                continue
            factor = 0.48 if i in (0, 6) or j in (0, 6) else 1.0
            cost = (np.sqrt(0.02 + d[i, j].clip(0)) - 0.14) * factor
            row.append(
                np.minimum(prev[j] + cost * 2, np.minimum(prev[j + 1], row[j]) + cost + 0.07)
            )
        prev = row
    return prev[-1] / 12


def direction_cost(x, y):
    k, n = x.shape[:2]
    m = len(y)
    a, ca, u, l1, d1 = signature(x)
    b, cb, v, l2, d2 = signature(y)
    hist = 1.0 - (a.reshape(k * n, -1) @ b.T)
    bend = abs(ca.reshape(k * n, 1, 2) - cb[None]).mean(-1)
    warp = time_warp(u.reshape(k * n, 7, 2), v)
    pos = x[..., ::2, :].reshape(k * n, 10)
    query = y[..., ::2, :].reshape(m, 10)
    xy = (pos**2).sum(1)[:, None] + (query**2).sum(1)[None, :] - 2 * pos @ query.T
    loc = np.sqrt(np.maximum(0.0, xy) / 5.0).reshape(k, n, m)
    size = np.abs(l1[:, :, None] - l2) / (l1[:, :, None] + l2 + 0.11)
    fine = 0.46 * loc + 0.23 * size + (0.16 * hist + 0.10 * bend + 0.83 * warp).reshape(k, n, m)
    return fine, loc, size, d1, d2


def coarse_cost(x, y, loc, size, d1, d2):
    def orientation(x):
        end = x[..., 8, :] - x[..., 0, :]
        mid = x[..., 4, :]
        vec = np.stack(
            [x[..., 3, :] - x[..., 0, :], x[..., 6, :] - x[..., 2, :], x[..., 8, :] - x[..., 5, :]],
            axis=-2,
        )
        arc = np.stack([x[..., 0, :] - mid, x[..., 8, :] - mid], axis=-2)
        return normdir(end), normdir(vec), normdir(arc.reshape(*arc.shape[:-2], 4))

    k, n, m = loc.shape
    e1, t1, f1 = orientation(x)
    e2, t2, f2 = orientation(y)

    def sim(u, v):
        return (u.reshape(k * n, -1) @ v.reshape(m, -1).T).reshape(k, n, m)

    raw = 1.0 - sim(e1, e2)
    start = 1.0 - sim(t1[:, :, 0, :], t2[:, 0, :])
    tan = 1.0 - sim(t1, t2) / 3.0
    contour = 1.0 - sim(f1, f2)
    move = 1.0 - sim(d1, d2) / 8
    return (
        0.68 * loc
        + 0.34 * size
        + 0.07 * raw
        + 0.18 * start
        + 0.30 * tan
        + 0.17 * contour
        + 0.12 * move
    )


def normalize_query(raw, limited):
    query = raw.copy()
    query[..., 1] += query[..., 0] * (0.22 if limited else 0.08)
    return normalize(query)


def compare(feats, y, limited):
    x, _, lengths, _ = feats
    n = x.shape[1]
    m = len(y)
    fine, loc, size, d1, d2 = direction_cost(x, y)
    order = abs((0.5 + np.arange(n)[:, None]) / n - (0.5 + np.arange(m)) / m).astype("f")
    pair = fine / (1 + 0.44 * fine) + 0.075 * order
    coverage = 0.52 * pair.min(1).mean(1) + 0.48 * pair.min(2).mean(1)
    cost = (
        0.15 * coverage
        + 0.85 * lineskip(pair, lengths)
        + 0.025 * abs(n - m) / np.sqrt(max(0.5, n * 0.125))
    )
    if not limited:
        return cost
    c = coarse_cost(x, y, loc, size, d1, d2)
    pair = c + 0.60 * order
    coverage = 0.5 * (pair.min(1).mean(1) + pair.min(2).mean(1))
    soft = 0.45 * coverage + 0.55 * sinkhorn(pair)
    ordered = align(c) - 0.51 * abs(m - n) / max(n, m)
    broad = 0.75 * soft + 0.25 * ordered + 0.05 * abs(m - n) / np.sqrt(max(1.0, n * 0.125))
    return 0.38 * cost + 0.62 * broad
