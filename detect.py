"""Automatic seeds for an optional white circular button. If the visual
evidence is weak, return no seed instead of pretending to know the pen.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from barrel import coarse, refine, units
from tracking import cap_snap


def orientation(im):
    h, w = im.shape[:2]
    if w <= h * 1.23:
        return 0
    # Unrotated landscape phone video: the wrist usually enters from below.
    b, g, r = cv.split(cv.resize(im, (128, 92), interpolation=cv.INTER_AREA).astype("f"))
    mask = (r - b > 32) & (r - g > 15) & (r > 81)
    score = np.array(
        [mask[-16:, :].mean(), mask[:, -20:].mean(), mask[:16, :].mean(), mask[:, :20].mean()]
    )
    k = int(np.argmax(score))
    return (
        k
        if k in (1, 3)
        and score[k] > 0.24
        and score[k] > score[0] * 1.28
        and score[k] > score[2] * 1.28
        else 0
    )


def auto_turn(video):
    if getattr(video, "preview_turn", None) is not None:
        return video.preview_turn
    if getattr(video, "near", None) is not None:
        return (video.near.rotation + 1) % 4
    votes = [orientation(video.decode(int(k * (video.n - 1)))) for k in [0.2, 0.45, 0.7, 0.86]]
    return int(np.argmax(np.bincount(votes, minlength=4)))


def seed_candidates(img):
    h, w = img.shape[:2]
    sc = min(h, w) / 510.0
    small = cv.resize(img, (int(w / sc), int(h / sc)), interpolation=cv.INTER_AREA)
    g = cv.cvtColor(small, cv.COLOR_BGR2GRAY).astype("f")
    # A dark recess surrounded by a bright circular button. Exclude printed text
    # by scoring a darker elongated shaft following a bright disc.
    hi = cv.GaussianBlur(g, (0, 0), 2.4)
    lo = cv.GaussianBlur(g, (0, 0), 8.3)
    diff = lo - hi
    peak = (
        (cv.dilate(diff, np.ones((11, 11), "uint8")) == diff)
        & (diff > 9.0)
        & (hi > 98.0)
        & (lo > 152.0)
    )
    ids = np.argwhere(peak)[:, ::-1]
    if not len(ids):
        return []
    ids = ids[np.argsort(-diff[ids[:, 1], ids[:, 0]])[:240]]
    field = cv.GaussianBlur(g, (0, 0), 1.6)
    angles = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    d = units(angles)
    n = d[:, ::-1] * [-1, 1]
    best = []
    # Features are 2-D samples relative to the button centre, in units of diameter.
    u = np.array(
        [
            -0.27,
            -0.26,
            -0.23,
            0.0,
            0.0,
            0.20,
            0.20,
            0.25,
            0.48,
            0.64,
            0.82,
            0.65,
            0.79,
            1.0,
            1.24,
            -0.75,
            -0.72,
            -0.81,
            0.57,
            0.63,
        ]
    )
    v = np.array(
        [
            0.0,
            -0.18,
            0.18,
            -0.305,
            0.305,
            -0.18,
            0.18,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.215,
            0.215,
            0.0,
            0.04,
            0.0,
            -0.3,
            0.3,
            -0.63,
            0.63,
        ]
    )
    for diam in [20.0, 28.0, 37.0, 47.0, 58.0, 73.0, 89.0]:
        shift = diam * (u[:, None, None] * d + v[:, None, None] * n)
        coords = ids[:, None, None, :] + shift[None, :, :, :]
        a = cv.remap(
            field,
            coords.reshape(-1, len(angles), 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).reshape(len(ids), len(u), -1)
        light = a[:, :8].mean(1)
        body = a[:, 8:15].mean(1)
        bg = a[:, 15:18].mean(1)
        hole = hi[ids[:, 1], ids[:, 0]][:, None]
        surround = (a[:, 18] + a[:, 19]) * 0.5
        z = (
            np.minimum(light - hole, 46.0)
            + 0.43 * np.minimum(light - body, 98.0)
            + 0.24 * (surround - body).clip(-40, 72)
        )
        z += 0.32 * np.minimum(bg - body, 85.0) - 0.57 * a[:, :8].std(1) - 0.17 * a[:, 8:15].std(1)
        z -= 0.40 * np.maximum(0, 172.0 - light) + 0.33 * np.maximum(0, 102.0 - body)
        for index in np.argpartition(z.ravel(), -min(5, z.size))[-5:]:
            i, m = np.unravel_index(index, z.shape)
            best.append(
                (
                    float(z[i, m]),
                    (ids[i] + 0.5) * sc - 0.5,
                    float(angles[m]),
                    float(diam * sc / 101.0),
                )
            )
    return sorted(best, key=lambda x: -x[0])


def paper_point(img, A, direction, s):
    h, w = img.shape[:2]
    small = cv.resize(img, (max(5, w // 3), max(5, h // 3)), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    x = cv.goodFeaturesToTrack(gray, 300, 0.003, max(4.0, s * 9.0), blockSize=4)
    if x is None:
        return None
    b, gc, r = cv.split(small.astype("f"))
    chroma = abs(r - b)
    q = round(max(6, 14 * s))
    best = -5
    pt = None
    fallback = None
    bscore = -1
    for p in x[:, 0].astype(int):
        u, v = p
        if min(u, v, gray.shape[1] - u, gray.shape[0] - v) <= q + 2:
            continue
        loc = p * 3.0 + 1
        dif = loc - A
        t = dif @ direction
        dist = np.linalg.norm(dif - direction * max(0, t))
        if dist < min(w, h) * 0.21:
            continue
        window = gray[v - q : v + q + 1, u - q : u + q + 1]
        C = chroma[v - q : v + q + 1, u - q : u + q + 1]
        if window.std() < 4.0:
            continue
        bright = np.percentile(window, 75)
        paper = ((abs(window.astype(float) - bright) < 8) & (C < 22)).mean()
        sp = 1.0 - abs(v * 3 / h - 0.61) * 1.3
        motion_penalty = max(0, 0.22 - v * 3 / h)
        score = 1.5 * sp + paper + min(1.0, window.std() / 19.0) * 0.36 - motion_penalty
        if paper > 0.60 and bright > 160.0 and score > best:
            best = score
            pt = loc
        # Top corners outside the writing surface can act as a camera reference.
        z = window.std() / 50.0 - v * 3 / h
        if v * 3 / h < 0.16 and window.std() > 18 and z > bscore:
            bscore = z
            fallback = loc
    if pt is not None:
        return pt.tolist()
    return None if fallback is None else fallback.tolist()


def suggest(img, paper=True):
    h, w = img.shape[:2]
    base = min(w, h) / 1080.0
    raw = seed_candidates(img)
    if not raw:
        return None
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    used = []
    sol = None
    score0 = -1.0e9
    for score, point, angle, scale in raw:
        if score < 49.0:
            break
        if any(np.linalg.norm(point - p) < base * 20 and abs(angle - a) < 0.45 for p, a in used):
            continue
        if len(used) > 7:
            break
        used.append((point, angle))
        s = np.clip(scale, base * 0.38, base * 2.65)
        center, holeq = cap_snap(gray, point, s)
        if holeq < 0.35:
            continue
        th, rad, q = coarse(img, center, angle, s)
        if not 73 < rad < 172 or q < 0.42:
            continue
        # Recenter the scale to keep all later profiles close to 100 pixels.
        ratio = np.clip(rad / 105.0, 0.77, 1.4)
        s *= ratio
        theta, rd, cert = coarse(img, center, th, s, False, 105.0)
        theta, r4, slope, edgeq = refine(img, center, theta, s, rd)
        d = units(theta)
        t = np.min(
            np.where(
                d > 0, ([w, h] - center) / np.maximum(d, 1.0e-6), -center / np.minimum(d, -1.0e-6)
            )
        )
        quality = score + cert * 6.0 + edgeq * 24.0
        if quality > score0 and t > 225 * s and edgeq > 0.07:
            goal = min(590 * s, t * 0.81)
            B = center + d * goal
            pts = [center.tolist(), B.tolist()]
            sol = dict(
                points=pts,
                size=round(float(s / base), 3),
                strength=round(float(edgeq), 3),
                score=round(quality, 2),
            )
            score0 = quality
    if sol and paper:
        a, b = np.asarray(sol["points"])
        ref = paper_point(img, a, (b - a) / np.linalg.norm(b - a), sol["size"] * base)
        if ref is not None:
            sol["points"].append(ref)
    return sol


def locate(video, start, end, turn=0, paper=True):
    try_at = [0.50, 0.34, 0.70]
    vote = []
    for frac in try_at:
        i = int(round(start + (end - start) * frac))
        sol = suggest(video.decode(i, turn), paper)
        if sol:
            sol["ref"] = i
            vote.append(sol)
            if sol["score"] >= 105.0 and sol["strength"] > 0.25:
                break
    if not vote:
        return None
    out = max(vote, key=lambda v: v["score"])
    out.update(dict(start=int(start), end=int(end), turn=int(turn), mode="barrel"))
    return out
