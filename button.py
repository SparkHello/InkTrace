"""Joint button and shaft detection for side views of a small white push button.
All estimates are in canonical pixels (short side 765). Angles are in radians.
"""

import cv2 as cv
import numpy as np

from barrel import band, gradient, units
from tracking import peak, subpixel


def options(gray, seed=None, dec=2):
    h, w = gray.shape
    w0 = round(w / dec)
    h0 = round(h / dec)
    sm = cv.resize(gray, (w0, h0), interpolation=cv.INTER_AREA)
    g = cv.GaussianBlur(sm.astype("f"), (0, 0), 1.0)
    holes = np.argwhere(
        (g == cv.erode(g, np.ones((5, 5), "B")))
        & (g >= 90)
        & (g < 239)
        & (cv.dilate(g, np.ones((9, 9), "B")) > g + 6)
    )[:, ::-1]
    if not len(holes):
        return np.zeros((0, 5))
    co = holes[:, None, :].astype("f")
    ray = units(np.arange(0, 2 * np.pi, 2 * np.pi / 12))
    ring = np.stack(
        [
            cv.remap(
                g,
                (co + ray * scale).astype("f"),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            for scale in [3.75, 6.5]
        ]
    )
    dark = g[holes[:, 1], holes[:, 0]]
    rise = ring - dark[None, :, None]
    q = (
        rise.clip(-9, 22).mean(2) * 1.4
        - 0.23 * rise.clip(-50, 52).std(2)
        + 0.56 * rise.clip(-42, 15).min(2)
        + 0.085 * ring.mean(2)
    ).max(0)
    idx = np.where(q > 16.5)[0]
    if not len(idx):
        return np.zeros((0, 5))
    idx = idx[np.argsort(-q[idx])[:75]]
    th = (np.arange(-5, 6) * 0.114 + np.pi / 2) if seed is None else seed + np.arange(-5, 6) * 0.114
    rads = np.geomspace(0.051, 0.165, 9) * min(w, h) / dec
    d = units(th)
    n = d[:, ::-1] * [-1, 1]
    # features relative to central hole. n positive towards the bright edge
    uv = np.array(
        [
            [0.0, 0.24],
            [0.0, -0.24],
            [0.0, 0.345],
            [0.0, -0.33],
            [0.089, 0.0],
            [-0.073, 0],
            [0.45, 0.34],
            [0.68, 0.343],
            [0.87, 0.34],
            [1.0, 0.34],
            [0.47, -0.18],
            [0.63, -0.17],
            [0.82, -0.17],
            [0.70, 0],
            [0.49, 0.175],
            [0.67, 0.175],
            [0.84, 0.175],
            [1.28, 0],
            [1.45, 0],
            [1.62, 0],
            [1.81, 0],
            [0.56, -0.39],
            [0.78, -0.39],
            [0.65, 0.43],
            [0.52, 0.75],
            [1.9, -0.63],
            [1.85, 0.6],
            [2.45, 0],
            [3.3, 0],
            [4.0, 0],
        ]
    )
    coords = uv[:, 0, None, None] * d + uv[:, 1, None, None] * n
    temp = (coords[:, :, None, :] * rads[None, None, :, None]).astype("f")
    xy = co[idx, 0, None, None, None, :] + temp[None, ...]
    S = cv.remap(
        g,
        xy.reshape(len(idx) * len(uv), -1, 2),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(len(idx), len(uv), len(th), len(rads))
    panel = S[:, :6]
    T = panel.mean(1)
    edge = S[:, 6:10]
    e = edge.mean(1)
    dark = S[:, 10:14]
    b = dark.mean(1)
    mid = S[:, 14:17]
    m = mid.mean(1)
    lower = S[:, 17:21]
    lower_mean = lower.mean(1)
    f = S[:, 25:]
    shaft = f.mean(1)
    z = 0.13 * T + 0.07 * e + 0.13 * lower_mean + 0.05 * shaft + 0.10 * q[idx, None, None]
    z += (
        0.25 * np.minimum(78, e - b)
        + 0.18 * np.minimum(70, T - b)
        + 0.12 * np.minimum(39, lower_mean - b)
    )
    z -= (
        0.42 * panel.std(1)
        + 0.43 * edge.std(1)
        + 0.40 * dark.std(1)
        + 0.25 * mid.std(1)
        + 0.09 * lower.std(1)
    )
    z -= (
        0.18 * np.maximum(0, 190 - T)
        + 0.32 * np.maximum(0, 110 - b)
        + 0.23 * np.maximum(0, 131 - shaft)
        + 0.18 * np.maximum(0, 126 - lower_mean)
        + 0.09 * abs(m - (e * 0.53 + b * 0.47))
    )
    z -= 0.015 * abs(b - 142) + 0.035 * abs(e - 235) + 0.045 * abs(T - 224)
    A = z.reshape(len(idx), -1)
    u, v = np.unravel_index(A.argmax(1), z.shape[1:])
    out = np.column_stack(
        [co[idx, 0, :] * [w / w0, h / h0] + (dec - 1) / 2, th[u], rads[v] * dec, A.max(1)]
    )
    return out[np.argsort(-out[:, 4])]


def filters(angle, r, flip=1):
    d = units(angle)
    n = d[::-1] * [-flip, flip]
    # Button inner walls. Cell coordinates in units of shaft radii
    m = int(r * 1.36 + 0.5)
    xy = np.stack(np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1)), -1) / r
    u = xy @ d
    v = xy @ n
    rim = 0.135 + v * 0.09
    msk = (
        1
        / (1 + np.exp(np.clip(80 * (abs(v) - 0.39), -28, 28)))
        * np.clip((u + 0.10) * 14, 0, 1)
        * np.clip((1.06 + 0.32 * v - u) * 10, 0, 1)
    )
    cap = 1 / (1 + np.exp(np.clip((u - rim) * 22, -28, 28)))
    body = np.interp(
        v,
        [-0.46, -0.38, -0.28, -0.19, -0.1, 0.0, 0.08, 0.175, 0.26, 0.35, 0.45],
        [185, 161, 145, 142, 146, 157, 175, 203, 222, 232, 241],
    )
    tpl = (1 - cap) * body + cap * (
        232 + 9 * v - 15 * np.exp(-0.5 * ((u / 0.056) ** 2 + (v / 0.084) ** 2))
    )
    # use a small soft prior on the material just below the button
    low = (
        np.clip((u - 1.04) * 11, 0, 1)
        * np.clip((1.32 - u) * 10, 0, 1)
        * np.clip((0.38 - abs(v)) * 10, 0, 1)
    )
    wt = msk + 0.18 * low
    tpl = np.where(u > 1.05, 188, tpl)
    wt = wt / wt.sum()
    return np.stack([wt, wt * tpl, (wt * tpl**2)]).astype("f")


def bank(shape, seed=np.pi / 2):
    hw = min(shape)
    for r in np.geomspace(hw * 0.055, hw * 0.145, 6):
        for a in seed + np.linspace(-0.52, 0.52, 8):
            yield r, a, filters(a, r)


def guess(g, bank, ratio=8):
    sm = cv.resize(
        g, (g.shape[1] // ratio, g.shape[0] // ratio), interpolation=cv.INTER_AREA
    ).astype("f")
    best = np.zeros(sm.shape, "f") + 1e7
    labels = np.zeros(sm.shape, "i")
    sm2 = sm * sm
    for j, (r, a, (wt, tmp, c)) in enumerate(bank):
        z = cv.filter2D(sm2, -1, wt) - 2 * cv.filter2D(sm, -1, tmp) + c.sum()
        ok = z < best
        labels[ok] = j
        best[ok] = z[ok]
    cand = np.argwhere((best == cv.erode(best, np.ones((5, 5), "B"))) & (best < 750))
    cand = cand[np.argsort(best[tuple(cand.T)])[:10]]
    out = []
    for y, x in cand:
        r, a, _ = bank[labels[y, x]]
        out.append(
            [
                (x + 0.5) * g.shape[1] / sm.shape[1] - 0.5,
                (y + 0.5) * g.shape[0] / sm.shape[0] - 0.5,
                a,
                r * ratio,
                np.sqrt(max(0, best[y, x])),
            ]
        )
    return np.array(out).reshape(-1, 5)


def sequence(hole, template, sc=1):
    h = hole.copy()
    p = template.copy()
    n = len(h)
    # convert to estimates
    radius = p[:, :, 3:4]
    p[:, :, :2] -= units(p[:, :, 2]) * radius * 0.174
    p[:, :, 3] *= 1.22
    h[:, :, 3] *= 1.20
    nset = np.concatenate([h, p], 1)
    distance = np.linalg.norm(h[:, :, None, :2] - p[:, None, :, :2], axis=-1) / sc
    strength = np.clip((16.2 - p[:, None, :, 4]) / 6.4, 0, 1.0) * np.exp(
        -0.5 * (distance / 19.0) ** 2
    )
    ht = (h[:, :, 4] - 99.0) / 7.0 + 2.5 * np.max(strength, axis=2)
    pt = (16.0 - p[:, :, 4]) / 2.7 + np.max(
        np.clip((h[:, :, None, 4] - 96.0) / 9, 0, 1.0) * np.exp(-0.5 * (distance / 19.0) ** 2),
        axis=1,
    )
    score = np.c_[ht, pt]
    M = score.copy()
    path = np.zeros_like(score, dtype=int)
    for i in range(1, n):
        d = nset[i - 1, :, None, :2] - nset[i, None, :, :2]
        loss = np.linalg.norm(d, axis=-1) / sc
        loss = 0.26 * np.log(1.0 + (loss / 8.0) ** 2) + 0.1 * np.minimum(50.0, loss / 5.0)
        loss += np.clip(np.abs(nset[i - 1, :, None, 3] - nset[i, None, :, 3]) / 86.0, 0, 1)
        loss += np.clip(np.abs(nset[i - 1, :, None, 2] - nset[i, None, :, 2]) * 0.55, 0, 1)
        v = M[i - 1, :, None] - loss
        path[i] = np.argmax(v, axis=0)
        M[i] += v.max(0)
    ans = np.zeros(n, dtype=int)
    ans[-1] = np.argmax(M[-1])
    for i in range(n - 1, 0, -1):
        ans[i - 1] = path[i, ans[i]]
    keys = np.arange(n), ans
    return np.c_[nset[keys][:, :4], score[keys], ans < len(h[0])]


def centerhole(g, h, s, th):
    r = round(s * 0.76)
    y, x = np.indices((2 * r + 1, 2 * r + 1), dtype="f") - r
    roi = cv.getRectSubPix(g, (2 * r + 1, 2 * r + 1), tuple(np.float32(h))).astype("f")
    field = cv.GaussianBlur(roi, (0, 0), 1.6)
    # scan valleys with 2 scales
    ring = units(np.linspace(0, 2 * np.pi, 16, endpoint=False))
    t = th - np.pi / 2
    a = units(t)
    b = np.array([-a[1], a[0]])
    obs = []
    for rs in [0.067, 0.095, 0.126, 0.165]:
        u, v = ring.T
        dx = np.round((u * a[0] * 1.40 + v * b[0]) * s * rs).astype(int)
        dy = np.round((u * a[1] * 1.40 + v * b[1]) * s * rs).astype(int)
        vals = np.stack([np.roll(field, (-j, -i), axis=(0, 1)) for i, j in zip(dx, dy)])
        rise = vals - field
        ln = np.minimum(rise[:8], rise[8:])
        score = (
            0.55 * rise.clip(-24, 38).mean(0)
            + 0.41 * ln.clip(-22, 28).mean(0)
            + 0.24 * rise.clip(-40, 10).min(0)
        )
        score -= 0.69 * np.maximum(0.0, 214.0 - vals.mean(0)) + 0.22 * np.maximum(0, 180.0 - field)
        # put inside the material cylinder, not at its top or behind it
        obs.append(score)
    s1 = np.max(obs, 0)
    z = s1 - 6.0 * ((x / s) ** 2 * 5.1 + (y / s) ** 2 * 4.7)
    smooth = cv.GaussianBlur(roi, (0, 0), max(1.6, s * 0.042))

    def offset(x, y):
        return np.roll(smooth, (-round(y * s), -round(x * s)), axis=(0, 1))

    z -= 0.18 * np.maximum(0, 206.0 - np.minimum(offset(-0.23, 0), offset(0.216, -0.032)))
    z -= 0.13 * np.maximum(0, 197.0 - offset(-0.22, 0.37))
    z -= 0.10 * np.maximum(0, offset(0.18, 0.44) - 177.0)
    z[np.logical_or(abs(x) > s * 0.31, abs(y) > s * 0.52)] = -1e5
    pos, cert = peak(z)
    return np.r_[pos + h - r, cert]


def vals(c):
    g = cv.cvtColor(c, cv.COLOR_BGR2GRAY).astype("f")
    hue = c[:, :, 2].astype("f") - c[:, :, 0]
    return g, hue


def first(c, pt, pre=np.pi / 2, sc=1.0):
    # warp to facing down in canonical coords
    w = 590
    dt = 7
    dmax = 701
    ts = np.arange(25.0, dmax, dt, dtype="f")
    B = band(c, pt, pre, sc, ts[0], dmax, dt, w)
    g, h = vals(B)

    def dif(x):
        y = cv.GaussianBlur(x, (1, 21), 0, sigmaY=3.55)
        return cv.Sobel(y, cv.CV_32F, 0, 1, ksize=1, scale=0.5)

    dg = dif(g)
    dh = dif(h)

    # smooth edge quality
    def edge(side):
        qh = (dh * side).clip(-2.0, 5.0)
        gray = (abs(dg) ** 0.8).clip(0, 5)
        q = 0.51 * gray + 1.1 * qh
        return cv.GaussianBlur(q, (1, 13), 0, sigmaY=2.0)

    W1 = edge(1)
    W2 = edge(-1)
    angles = np.arange(-0.49, 0.481, 0.0128, dtype="f")
    rads = np.arange(50.0, 104.5, 2.5, dtype="f")
    m = np.tan(angles)
    mids = m[:, None] * ts + w
    D = np.sqrt(1 + m**2)
    # slope
    drop = np.clip(0.044 + 0.00077 * (rads - 69.0) + 0.000025 * (pt[1] / sc - 179.0), 0.022, 0.091)
    y = rads[:, None, None] * D[None, :, None] - ts * drop[:, None, None] * D[None, :, None] ** 2
    ia = (mids + y + 0.5).astype("i")
    ib = (mids - y + 0.5).astype("i")
    js = np.arange(len(ts))
    a = W1[ia, js]
    b = W2[ib, js]
    gspan = np.minimum(ts[None, :] / rads[:, None], 8.9)
    good = pt + units(pre) * ts[:, None] * sc
    visible = np.all((good > 5) & (good < np.array(c.shape[1::-1]) - 6), 1)
    valid = (gspan > 1.33) & visible
    span = valid.sum(1)[:, None].clip(1)
    # encourage both edges. emphasize lower uniform cylinder
    S = ((a + b + 0.95 * np.minimum(a, b)) * valid[:, None, :]).sum(2) / (span + 0.5)
    # cap
    cap = (gspan > 0.20) & (gspan < 0.88) & visible
    qa = (mids + y * 0.486 + 0.5).astype("i")
    qb = (mids - y * 0.486 + 0.5).astype("i")
    S1 = ((W1[qa, js] + W2[qb, js]) * cap[:, None, :]).sum(2) / (cap.sum(1)[:, None] + 1)
    # matching along gray left and right edges of front of cap
    L = (mids + y * 0.305 + 0.5).astype("i")
    R = (mids - y * 0.15 + 0.5).astype("i")
    S2 = ((g[L, js] - g[R, js]).clip(0, 110) * cap[:, None, :]).sum(2) / (cap.sum(1)[:, None] + 1)
    score = S + 0.50 * S1 + 0.025 * S2 - 0.00064 * (rads[:, None] - 73.0) ** 2 - 0.51 * abs(angles)
    k, j = np.unravel_index(score.argmax(), score.shape)
    return np.array([pre + angles[j], rads[k], drop[k], score[k, j], S[k, j]])


def refine(c, pt, theta, r0, m, sc=1.0):
    # normalized strip in coordinates of pen
    u = np.arange(16, 711, 4, dtype="f")
    d = units(theta)
    n = d[::-1] * [-1.0, 1]
    h = 163
    B = band(c, pt, theta, sc, u[0], 711, 4, h)
    g, hue = vals(B)
    G = gradient(g, 2.25)
    H = gradient(hue, 3.15)
    t = np.tile(u, 2).astype(float)
    sides = np.repeat([-1.0, 1.0], len(u))
    col = np.tile(np.arange(len(u)), 2)
    cap = t < r0 * 0.91
    shell = (t > r0 * 1.36) & (t < r0 * 10.5)
    ratio = sides * np.where(cap, 0.48, 1.0)
    p0 = np.array([r0 - 300.0 * m, m * 1000, 0.0, 0.0])
    K = np.column_stack([ratio, ratio * (300.0 - t) / 1000.0, t / 500, np.ones_like(t)])
    xy = pt + sc * (t[:, None] * d + (K @ p0)[:, None] * n)
    valid = np.all((xy > 6) & (xy < np.array(c.shape[1::-1]) - 6), 1) & (cap | shell)
    prior = np.array([0.38, 0.145, 0.22, 1.8])
    p = p0.copy()

    def pos(A, width):
        v = K @ p
        sample = np.arange(-width, width + 1, dtype=int)[:, None] + (v + h + 0.5).astype(int)
        sample = sample.clip(2, h * 2 - 2)
        value = A[sample, col]
        return sample, value

    # Left and right colors, material edge polarity
    ED = G.clip(-11, 11)
    for j, width in enumerate([13, 8, 5, 3.75]):
        pred = K @ p
        loc, gl = pos(ED, int(width * 1.6))
        ch = H[loc, col] * sides
        mag = (np.clip(ch, -2.0, 6.0) * 1.7 + abs(gl) ** 0.70 * 0.47).clip(0.0)
        # outermost first on cap. clip effects
        mag[:, cap] = abs(gl[:, cap]) ** 0.74 * 0.68
        prob = mag * np.exp(-0.5 * ((loc - h - pred) / width) ** 2)
        k = np.argmax(prob, 0)
        ixs = k, np.arange(len(k))
        strength = mag[ixs]
        delta = subpixel(
            strength,
            mag[np.maximum(0, k - 1), ixs[1]],
            mag[np.minimum(len(prob) - 1, k + 1), ixs[1]],
        )
        y = loc[ixs] - h + delta
        wt = prob[ixs].clip(0, 7.0) * valid * np.where(cap, 0.71, 1.0)
        for s in [max(width * 0.56, 3.2), max(width * 0.34, 1.7), max(width * 0.21, 1.1)]:
            w = wt * (1 + ((y - K @ p) / s) ** 2) ** (-1.2)
            L = K.T * w
            p = np.linalg.solve(L @ K + np.diag(prior), L @ y + prior * p0)
    quality = w.sum() / max(valid.sum(), 1)
    angle = theta + np.arctan(p[2] / 500.0)
    r = p[0] + 0.30 * p[1]
    off = pt + n * p[3] * sc
    return np.r_[angle, r, p[1] * 0.001, quality, off, p[3]]
