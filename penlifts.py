"""Segment close-up trajectories. Infer pen-down intervals from turns, speed,
local depth and pauses. This module knows nothing about character identities.
"""

import numpy as np

from media import gaussian


def split(x, z, sensitivity=0.5):
    t = np.asarray(z["time"])
    x = np.asarray(x, float)
    unit = float(np.clip(1 / np.median(np.diff(t)) / 30, 0.5, 5.0))
    q = gaussian(x, 0.54 * unit)
    n = len(x)
    dx = np.diff(q, axis=0)
    mag = np.linalg.norm(dx, axis=1)
    v = mag / np.clip(np.diff(t) * 30, 0.12, 5.0)
    scale = np.percentile(v, 77)
    if scale < 0.49:
        return []
    angle = np.degrees(np.arctan2(dx[:, 1], dx[:, 0]))
    # broad motion envelope, lines downwards, right, or left and down
    eps = 0.25 - 0.31 * (sensitivity - 0.5)
    norm = v / scale
    active = (angle >= -34.0) & (angle <= 137.0) & (norm > eps * 0.5)
    active &= np.asarray(z["quality"])[:-1] > 0.24
    # violent exits, try removing first / last disruptive swings
    active[
        (norm > 2.68) & ((np.arange(n - 1) < unit * 2) | (np.arange(n - 1) >= n - 1 - unit * 2))
    ] = False
    frames = np.where(active)[0]
    if not len(frames):
        return []
    raw = []
    for g in np.split(frames, np.nonzero(np.diff(frames) > 1)[0] + 1):
        a = int(g[0])
        b = int(g[-1]) + 1
        if raw:
            i, r = raw[-1]
            gap = (a - r) / unit
            return_dist = np.sum(mag[r:a]) / scale
            if gap <= 1.15 and return_dist < 0.42 and abs(angle[a] - angle[r - 1]) < 74:
                raw[-1][1] = b
                continue
        raw.append([a, b])

    # A rising flick can end in a much faster airborne return along a similar direction.
    # Require an actual low-speed rest, contact evidence and acceleration.
    for j in range(max(2, round(3 * unit)), len(norm) - 1):
        if not -60 < angle[j] < -29 or not -78 < angle[j + 1] < -42:
            continue
        if (
            np.mean(norm[j - round(2.8 * unit) : j]) > 0.21
            or norm[j] < 0.38
            or norm[j + 1] < 1.55 * norm[j]
        ):
            continue
        if np.mean(z["depth"][j : j + 2]) < 0.4 or any(i <= j <= r for i, r in raw):
            continue
        raw.append([j, j + 2])
    raw.sort()
    final = []
    corners = []
    for a, b in raw:
        last = a
        # A descending left stroke followed by a rightward stroke often
        # has no empty frame between the two when recording at 30 fps.
        for j in range(a + max(2, round(2.2 * unit)), b - max(1, round(1.8 * unit))):
            d0 = x[j] - x[j - 1]
            d = x[j + 1] - x[j]
            if (
                j - last >= 1.8 * unit
                and b - j >= 2.65 * unit
                and d[1] < -0.22 * scale
                and d[0] > 0
                and d0[1] > 0.62 * scale
                and d @ d0 < -0.55 * np.linalg.norm(d0) * np.linalg.norm(d)
                and angle[j + 1] > 22
            ):
                corners.append([last, j])
                last = j + 1
                continue
            if angle[j - 1] > 99 and angle[j] < 7 and angle[j + 1] < 35 and j - last >= 2.0 * unit:
                corners.append([last, j])
                last = j
        corners.append([last, b])
    for a, b in corners:
        if b - a >= round(7 * unit):
            candidates = []
            for k in range(a + max(1, round(3 * unit)), b - round(2.5 * unit)):
                near = np.mean(norm[k - 1 : k + 1])
                m1 = max(norm[a:k])
                m2 = max(norm[k + 1 : b])
                da = q[k] - q[a]
                db = q[b] - q[k]
                co = da @ db / max(0.01, np.linalg.norm(da) * np.linalg.norm(db))
                if near < 0.28 and near < min(m1, m2) * 0.25 and (co < 0.2 or a == 0):
                    candidates.append((near, k))
            if candidates:
                k = min(candidates)[1]
                final.append([a, k])
                a = k + 1
        final.append([a, b])
    kept = []
    for a, b in final:
        # remove weak taper after sharp U-turns
        while b - a > 3 and norm[a] < 0.32 and abs(angle[a] - angle[a + 1]) > 64:
            a += 1
        while b - a > 3 and norm[b - 1] < 0.32 and abs(angle[b - 1] - angle[b - 2]) > 64:
            b -= 1
        if b - a >= 4 and angle[a] - angle[a + 1] > 59 and angle[a] > 72 and angle[a + 1] < 65:
            a += 1
        if b - a >= 3 and angle[b - 2] > 89 and angle[b - 1] < 5 and norm[b - 1] < 0.55:
            b -= 1
        if (
            b - a >= 5
            and angle[a] < 55
            and angle[a + 1] < 55
            and angle[a + 2] > 71
            and z["depth"][a + 1] > 0.83
            and np.mean(z["depth"][b - 2 : b]) < 0.16
        ):
            b = a + 2
        if b - a < max(1.55 * unit, 2):
            continue
        total = mag[a:b].sum() / scale
        peak = max(norm[a:b])
        L = np.linalg.norm(q[b] - q[a]) / scale
        dot = (
            b - a <= 3.5 * unit
            and (np.mean(angle[a:b]) > 28 or np.mean(z["depth"][a:b]) > 0.8)
            and kept
        )
        if a < 0.5 * unit and b < 3.2 * unit and np.mean(angle[a:b]) < -20 and norm[0] > 1.2:
            continue
        if dot:
            if peak < eps * 0.95 or total < eps * 1.55 or L < eps * 1.5:
                continue
        elif peak < eps * 1.22 or total < eps * 3.3 or L < eps * 2.55:
            continue
        if kept:
            # If a quick movement ends just before a much longer one starts
            # in the same direction without a return, prefer the second.
            i, j = kept[-1]
            d = q[j] - q[i]
            e = q[b] - q[a]
            co = d @ e / max(0.01, np.linalg.norm(d) * np.linalg.norm(e))
            if (
                i <= 1.5 * unit
                and a - j <= 3.55 * unit
                and co > 0.61
                and len(kept) == 1
                and np.linalg.norm(d) < 1.4 * np.linalg.norm(e)
            ):
                kept.pop()
        kept.append([a, b])
    tidy = []
    for a, b in kept:
        if tidy:
            i, j = tidy[-1]
            d = q[j] - q[i]
            e = q[b] - q[a]
            c = q[a] - q[j]
            if (
                a - j < 3.5 * unit
                and e @ d > 0.82 * np.linalg.norm(e) * np.linalg.norm(d)
                and np.linalg.norm(c) < 0.33 * np.linalg.norm(d)
                and c @ d < 0
                and np.linalg.norm(e) < 0.51 * np.linalg.norm(d)
            ):
                tidy[-1][1] = b
                continue
        tidy.append([a, b])
    for k, (a, b) in enumerate(tidy):
        if angle[a] < -29 and b - a <= 2.2 * unit and norm[a + 1] > 1.55 * norm[a]:
            tidy[k][1] = a + 1.4
        # Retain small terminal hooks leading into a rest. The video time
        # grid is unchanged even when the boundary lies between frames.
        if (
            b + 1 < n
            and b - a > 4 * unit
            and norm[b - 1] > 0.15
            and norm[b] < 0.17
            and np.linalg.norm(x[b + 1] - x[b]) < 0.45 * scale
            and (k == len(tidy) - 1 or b + 2 < tidy[k + 1][0])
        ):
            tidy[k][1] = b + 1
    return tidy[:40]
