"""Cylinder profile for a translucent pen with a light, dimpled push button.

The two supplied points are the centre of the rear dimple and any point
further along the axis. Only the first is tracked as a point. The angle and
the apparent diameter are measured independently from mirrored edge samples.
"""

import math

import cv2 as cv
import numpy as np

from tracking import subpixel


def units(angle):
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def band(im, pt, theta, scale, first, last, step, width):
    v = units(theta) * scale
    n = v[::-1] * [-1.0, 1.0]
    M = np.array(
        [
            [v[0] * step, n[0], pt[0] + v[0] * first - n[0] * width],
            [v[1] * step, n[1], pt[1] + v[1] * first - n[1] * width],
        ],
        dtype="f",
    )
    out = cv.warpAffine(
        im,
        M,
        (int(math.ceil((last - first) / step)), width * 2 + 1),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REPLICATE,
    )
    return out


def smooth_col(q, s):
    return cv.GaussianBlur(q, (1, 2 * int(s * 3) + 1), 0, sigmaY=s)


def gradient(a, s):
    x = smooth_col(a, s)
    return cv.Sobel(x, cv.CV_32F, 0, 1, ksize=1, scale=0.5)


def coarse(im, pt, angle, scale, fast=False, radius=None):
    t = np.arange(140.0, 841.0, 14.0, dtype="f")
    h = 365
    strip = band(im, pt, angle, scale, 140.0, 841.0, 14.0, h)
    hue = strip[:, :, 2].astype("f") - strip[:, :, 0]
    gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype("f")
    g = gradient(hue, 8.0) - gradient(gray, 8.0) * 0.22
    rads = np.arange(67, 181, 4, dtype="f") if not fast else np.arange(81, 146, 4, dtype="f")
    if radius is not None:
        rads = np.arange(radius - 8.0, radius + 8.1, 2.0, dtype="f")
    angs = (
        np.linspace(-0.365, 0.365, 71, dtype="f")
        if not fast
        else np.linspace(-0.16, 0.16, 35, dtype="f")
    )
    centers = angs[:, None] * t + h
    rad = rads[:, None, None] * np.sqrt(1.0 + angs[None, :, None] ** 2) - 0.061 * t
    col = np.arange(len(t))
    a = g[(centers + rad + 0.5).astype(np.int32).clip(0, h * 2), col].clip(0, 5)
    b = -g[(centers - rad + 0.5).astype(np.int32).clip(0, h * 2), col].clip(-5, 0)
    # Exclude the very back and the clipped far end of the shaft.
    xy = pt + units(angle) * t[:, None] * scale
    good = np.all((xy > 4) & (xy < np.array(im.shape[1::-1]) - 4), axis=1)
    valid = (t > rads[:, None] * 1.88) & good[None, :]
    score = ((a + b + np.minimum(a, b) * 1.6) * valid[:, None, :]).sum(2) / (
        valid.sum(1)[:, None] + 0.5
    )
    score = (
        score
        - 0.65 * abs(angs)
        - (0.000085 if radius is None else 0.0036)
        * (rads[:, None] - (110.0 if radius is None else radius)) ** 2
    )
    i, j = np.unravel_index(score.argmax(), score.shape)
    return angle + np.arctan(angs[j]), float(rads[i]), float(score[i, j])


def refine(im, pt, angle, scale, r0):
    t = np.arange(151, 795, 6, dtype="f")
    h = 217
    bgr = band(im, pt, angle, scale, 151, 795, 6, h)
    hue = bgr[:, :, 2].astype("f") - bgr[:, :, 0]
    g = gradient(hue, 3.4)
    xy = pt + units(angle) * t[:, None] * scale
    good = np.all((xy > 4) & (xy < np.array(im.shape[1::-1]) - 4), axis=1)
    signs = np.repeat([-1.0, 1.0], len(t))
    ts = np.tile(t, 2)
    col = np.tile(np.arange(len(t)), 2)
    mask = np.tile(good, 2) & (ts > 1.95 * r0)
    # Weighted line fit. Intercept is the apparent radius at distance 400.
    P = np.stack([signs, signs * (ts - 400.0), ts / 500.0], axis=1)
    p0 = np.array([r0 - 24.0, -0.060, 0.0])
    p = p0.copy()
    prior = np.array([0.04, 6200.0, 0.12])
    for passid, width in enumerate([23.0, 12.0, 7.0]):
        pred = P @ p
        pos = np.arange(-int(width * 1.65), int(width * 1.65) + 1)[:, None] + np.rint(
            pred + h
        ).astype(int)
        pos = pos.clip(1, h * 2 - 1)
        signal = g[pos, col] * signs
        k = np.argmax(
            signal.clip(0) ** 0.85 * np.exp(-0.5 * ((pos - h - pred) / width) ** 2), axis=0
        )
        ids = pos[k, np.arange(len(col))]
        strength = g[ids, col] * signs
        yy = ids - h + subpixel(strength, g[ids - 1, col] * signs, g[ids + 1, col] * signs)
        valid = (np.clip(strength / 3.8, 0, 1.2) * np.exp(-0.5 * ((yy - pred) / width) ** 2)) * mask
        for sig in [max(4.0, width * 0.5), max(2.35, width * 0.26), max(1.9, width * 0.16)]:
            weights = valid / (1 + ((yy - P @ p) / sig) ** 2) ** 1.25
            pw = P.T * weights
            p = np.linalg.solve(pw @ P + np.diag(prior), pw @ yy + prior * p0)
    score = float(weights.sum() / (mask.sum() + 0.01))
    return angle + np.arctan(p[2] / 500.0), float(p[0]), float(p[1]), score


def seam_curve(im, pt, angle, scale, s_guess, r0):
    width = 51
    start = max(200, round(s_guess * 0.76))
    end = round(s_guess * 1.23)
    strip = band(im, pt, angle, scale, start, end, 1, width)
    gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype("f")
    # Average along an arc, because the seam wraps around a cylinder.
    cols = np.arange(end - start, dtype="f")
    y = np.arange(-width, width + 1, dtype="f")
    radius = max(24.0, r0 - 0.058 * s_guess)
    x = cols + ((np.sqrt(np.maximum(0.0, radius**2 - y**2)) - radius) * 0.52)[:, None]
    xp = pt + units(angle) * (cols[:, None] + start) * scale
    ok = np.all((xp > 4) & (xp < np.array(im.shape[1::-1]) - 4), axis=1)
    ymap = np.broadcast_to((y + width)[:, None], x.shape)
    co = cv.remap(
        gray, x.astype("f"), ymap.astype("f"), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )
    m = np.average(co, axis=0, weights=np.exp(-0.5 * (y / (0.38 * radius)) ** 2))
    s = cv.GaussianBlur(m.astype("f")[None, :], (0, 1), 4.0)[0]
    scores = s - 0.002 * (cols + start - s_guess) ** 2
    scores[~ok] = -10000.0
    j = int(np.clip(np.argmax(scores), 1, len(s) - 2))
    dq = subpixel(s[j], s[j - 1], s[j + 1])
    z = (
        0
        if scores[j] < 80 or not ok[j - 1 : j + 2].all()
        else max(0.0, min(1.0, float(s[j] - 100) / 56.0))
    )
    return float(start + j + dq), z


def measure(im, pt, theta, s, nominalR, guess, wide=True):
    a, rd, cert = coarse(im, pt, theta, s, not wide, nominalR)
    a, r4, sl, q = refine(im, pt, a, s, rd)
    r0 = r4 - 400 * sl
    L, quality = seam_curve(im, pt, a, s, guess, r0)
    return np.array([a, r4, sl, L, q, quality, rd, cert])


def model(h, theta, r4, scale, seam, center, f, s=8.9, pen_length=29.7, offset=0.98):
    """Pinhole projection of a fixed physical length cylinder, radius as unit.
    Solve the perspective gradient using the projected position of a visible
    seam at s radii, accounting for its displacement towards the camera.
    """
    d = units(theta)
    q = h - center
    u = (q * d).sum(1)
    v = (q * d[:, ::-1] * [1.0, -1.0]).sum(1)
    C = np.sqrt(1 + (v / f) ** 2)

    def predict(k):
        r0 = r4 / (1.0 - k * scale * 400.0).clip(0.25)
        zs = f * C / r0.clip(1.0)
        norm = np.sqrt((1.0 + u * k) ** 2 + (k * f * C) ** 2)
        ad = (1.0 + u * k) / norm
        ap = k * f * C / norm
        H = u / f * zs
        P = C * zs
        B = f * C * (H + s * ad + ap * offset) / (P + s * ap - ad * offset) - u
        T = f * C * (H + pen_length * ad) / (P + pen_length * ap) - u
        return B, T, zs, (P + pen_length * ap) / C, r0, ap

    k = np.full(len(h), 0.0005 / scale)
    for _ in range(7):
        dk = 1.0e-6 / scale
        der = (predict(k + dk)[0] - predict(k - dk)[0]) / (2 * dk)
        k = np.clip(
            k - (predict(k)[0] - seam) / np.minimum(-3500 * scale**2, der),
            0.000042 / scale,
            0.00123 / scale,
        )
    return predict(k)


def unwrap_med(theta, base):
    return base + np.arctan2(np.sin(theta - base), np.cos(theta - base))


def median3(x, r=2):
    n = len(x)
    v = np.pad(x, (r, r), mode="edge")
    return np.median(np.stack([v[j : j + n] for j in range(2 * r + 1)]), 0)
