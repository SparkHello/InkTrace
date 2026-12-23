"""Motion/contact inference, editable stroke bounds and candidate ranking."""

from __future__ import annotations

import math

import numpy as np

from media import gaussian
from recognize import get_bank


def path_for(result, gain=None, level=None, correction=1.0, smooth=0.0, vertical=1.0):
    if level is None:
        level = (
            0.21
            if result["config"]["mode"] == "barrel" and result["config"].get("profile") != "closeup"
            else 0.0
        )
    if gain is None:
        gain = result["gain"]
    x0 = np.asarray(result["base"]) + np.asarray(result["vector"]) * gain
    x1 = np.asarray(result["rawBase"]) + np.asarray(result["rawVector"]) * gain
    x = x1 + correction * (x0 - x1)
    x -= np.median(x, axis=0)
    x[:, 1] = (x[:, 1] + x[:, 0] * level) * vertical
    return gaussian(x, smooth)


def trimmed_strokes(x, bounds, sigma=0.50):
    # The UI can place a boundary halfway between two source frames.
    # Interpolate positions, never create phantom timestamps in the video.
    result = []
    for a, b in bounds:
        if not (0 <= a < b <= len(x) - 1):
            continue
        p = np.unique(np.r_[float(a), np.arange(math.ceil(a), int(b) + 1), float(b)])
        v = np.column_stack([np.interp(p, np.arange(len(x)), z) for z in x.T])
        result.append(gaussian(v, sigma))
    return result


def separated_pauses(x, step, sensitivity=0.5):
    """Find deliberate short rests around fast returns in a slow exercise.
    Reject a cadence unless both the timing and motion support alternation.
    Applies only to single- and double-marker tracks, never a barrel pose.
    """
    q = gaussian(x, 0.40 * step)
    movement = np.linalg.norm(np.diff(q, axis=0), axis=1) * step
    v = movement / max(0.7, float(np.percentile(movement, 89)))
    on = np.flatnonzero(v > (0.145 - 0.095 * (sensitivity - 0.5)))
    if len(on) < 3:
        return []
    parts = np.split(on, np.flatnonzero(np.diff(on) > max(1, round(step))) + 1)
    windows = []
    for part in parts:
        a = int(part[0])
        b = int(part[-1]) + 1
        if b - a < 1.20 * step or np.max(v[a:b]) < 0.22:
            continue
        windows.append([a, b])
    if not 3 <= len(windows) <= 79 or len(windows) % 2 == 0:
        return []
    length = np.array([b - a for a, b in windows])
    speed = np.array([np.max(v[a:b]) for a, b in windows])
    wait = np.array([a2 - b for (_, b), (a2, _) in zip(windows, windows[1:])])
    if np.median(wait) < 1.2 * step or np.max(wait) > 14 * step:
        return []
    ink, air = length[::2], length[1::2]
    if np.median(air) > 0.80 * np.median(ink) or np.mean(air) < 1.45 * step:
        return []
    if np.mean(air < np.maximum(ink[1:], ink[:-1])) < 0.72:
        return []
    if np.median(speed[1::2]) < 0.92 * np.median(speed[::2]):
        return []
    if np.count_nonzero(air) > 1 and np.std(air) / np.mean(air) > 0.51:
        return []
    if not 0 <= windows[0][0] <= 16 * step or len(x) - 1 - windows[-1][1] > 16 * step:
        return []
    return windows[::2]


def detect_runs(x, z, sensitivity=0.5, timed=None, detail=False):
    """Soft contact evidence, followed by direction-aware gap bridging.

    A standing pause, a gap with clearly upward motion or a sustained loss
    of paper contact may separate strokes. Low confidence is kept visible.
    """
    if z["config"].get("profile") == "closeup" and not detail:
        from penlifts import split

        return split(x, z, sensitivity)
    t = np.asarray(z["time"])
    fps = float(1.0 / np.median(np.diff(t)))
    n = len(t)
    step = max(0.55, min(5.0, fps / 30.0))
    q = gaussian(x, 0.55 * step)
    dq = np.diff(q, axis=0) / np.maximum(np.diff(t)[:, None] * 30.0, 0.04)
    mag = np.linalg.norm(dq, axis=1)
    if np.percentile(mag, 99) < 0.33 or np.max(np.ptp(x, axis=0)) < 2.0:
        return [] if not detail else ([], np.zeros(n - 1), np.zeros(n - 1))
    v = mag / np.percentile(mag, 89).clip(0.75)
    cos, sin = (dq / np.maximum(0.0001, mag[:, None])).T

    def mid(a):
        a = np.asarray(a)
        return 0.5 * (a[1:] + a[:-1])

    barrel = z["config"]["mode"] == "barrel"
    sound = bool(z.get("hasSound", False))
    audio = mid(z["audio"]) if sound else np.zeros(n - 1) + 0.48
    depth = mid(z["depth"]) if barrel else np.ones(n - 1) * 0.62
    good = mid(z["quality"])
    # Preferred directions. Leftward or upward motions without evidence of
    # pressure are frequently returns, even when their speed is very high.
    down = np.clip((sin + 0.20) / 0.65, 0.0, 1.0)
    right = np.clip((cos - 0.12) / 0.48, 0.0, 1.0)
    valid = np.maximum(right * np.clip((sin + 0.73) / 0.43, 0.0, 1.0), down)
    reverse = (cos < -0.55) & (sin < 0.40)
    valid[reverse] *= 0.055
    if barrel:
        swipe = (cos < -0.58) & (sin > -0.36) & (depth > 0.87)
        valid[swipe] = np.maximum(valid[swipe], 0.83)
    valid = valid * 0.96 + 0.04
    if sound and not barrel:
        # A clean high-band signal can preserve hooks, dots, and corners even
        # when the pen is moving backwards. Only prefer it when two distinct
        # energy groups are present; speech or compression noise often overlap.
        energy = np.asarray(z["audio"])
        separated = np.mean((energy < 0.16) | (energy > 0.58)) > 0.82
        active = energy > (0.46 - 0.28 * (sensitivity - 0.5))
        if (
            separated
            and 0.10 < active.mean() < 0.88
            and np.any(active[1:] & active[:-1])
            and np.mean(v[active[1:] & active[:-1]]) > 0.24
        ):
            high = np.flatnonzero(active)
            pieces = np.split(high, np.where(np.diff(high) > max(1, round(0.033 * fps)))[0] + 1)
            clear = []
            for part in pieces:
                u = int(part[0])
                r = int(part[-1])
                if (
                    r - u >= max(1, round(1.04 * step))
                    and np.max(v[u:r]) > 0.26 - 0.2 * (sensitivity - 0.5)
                    and np.mean(good[u:r]) > 0.30
                ):
                    clear.append([u, r])
            if len(clear) and len(clear) <= 40 and not detail:
                return clear
    if not barrel and not detail:
        pauses = separated_pauses(x, step, sensitivity)
        if pauses:
            return pauses
    if barrel:
        contact = (0.06 + 0.81 * depth + 0.24 * audio).clip(max=1.0)
        contact *= np.minimum(1.0, depth * 2.1 + 0.24)
    else:
        contact = (0.40 + 0.65 * audio) if sound else 0.84
    score = (v.clip(0.0, 1.32) ** 0.84) * valid * contact * np.clip(good * 1.8, 0.0, 1.0)
    score = gaussian(score, 0.45 * step)
    thresh = 0.30 - 0.36 * (sensitivity - 0.5)
    weak = thresh * 0.59
    strong = np.where(score >= weak)[0]
    if not len(strong):
        return [] if not detail else ([], score, v)
    chunks = np.split(strong, np.flatnonzero(np.diff(strong) > 1) + 1)
    groups = []
    for part in chunks:
        u = int(part[0])
        r = int(part[-1]) + 1
        peak = float(score[u:r].max())
        if peak < thresh * 0.67:
            continue
        # Expand towards the nearest resting point in the same direction.
        for side in [0, 1]:
            w = 0.0
            for _ in range(max(1, round(2.7 * step))):
                k = u - 1 if side == 0 else r
                if k < 0 or k >= n - 1 or score[k] > weak:
                    break
                w += v[k]
                if v[k] < 0.065 or valid[k] < 0.32 or w > 0.90 or (barrel and depth[k] < 0.17):
                    break
                if side == 0:
                    u -= 1
                else:
                    r += 1
        # Allow a small outward extension at a line end but stop before
        # a long, backwards return into a preceding column.
        groups.append([u, r, peak, float(score[u:r].sum() / step)])
    merged = []
    for u, r, p, m in groups:
        if merged:
            i, j, pk, ms = merged[-1]
            gap = u - j
            # Allow a corner such as 橫折 to remain a single continuous stroke.
            if gap > 0:
                D = q[u] - q[j]
                L = np.linalg.norm(D)
                direction = D / max(L, 0.01)
                height = np.mean(depth[j:u])
                travel = np.sum(mag[j:u]) / max(0.75, np.percentile(mag, 89)) / step
                back = (
                    direction[1] < -0.38 or (direction[0] < -0.76 and direction[1] < 0.45)
                ) and travel > 0.30
                a1 = q[j] - q[i]
                a2 = q[r] - q[u]
                same = a1 @ a2 / max(0.001, np.linalg.norm(a1) * np.linalg.norm(a2))
            else:
                height = 1.0
                travel = 0.0
                back = False
                same = 1.0
            join = (
                gap <= step * 2.1
                and not back
                and (travel < 0.60 or same > 0.78)
                and (height > 0.33 or same > 0.65)
                and same > -0.43
            )
            join = join or (gap <= step * 1.15 and not back and travel < 0.27)
            if join:
                merged[-1] = [i, r, max(pk, p), ms + m]
                continue
        merged.append([u, r, p, m])
    candidates = []
    for u, r, p, m in merged:
        if r - u < max(1, round(0.86 * step)) or p < thresh or m < thresh * 1.52:
            continue
        if r - u < step * 2.4 and not m > thresh * 2.1:
            continue
        if (
            np.linalg.norm(q[r] - q[u]) < max(1.2, 0.30 * np.percentile(mag, 89) * step)
            and r - u < 4.5 * step
        ):
            continue
        if (
            not barrel
            and r - u < 5.8 * step
            and np.max(v[u:r]) > 1.37
            and (x[r, 0] - x[u, 0]) < -0.50 * np.linalg.norm(x[r] - x[u])
        ):
            continue
        candidates.append([u, r])
    # Reject disruptive entry/exit movements and marginal matches on the frame edge.
    if barrel:
        disruptive = np.flatnonzero(v > 3.15)
        margin = int(3.3 * step)
        left = max([int(i + margin) for i in disruptive if i < n * 0.28] + [-1])
        right = min([int(i - margin) for i in disruptive if i > n * 0.76] + [n])
        candidates = [(u, r) for u, r in candidates if u > left and r < right]
    # If the recording includes an isolated setup motion and a long wait
    # before the actual writing, prefer the contiguous cluster with support.
    if len(candidates) > 2:
        spacing = np.median(
            [t[r[0]] - t[left_run[1]] for left_run, r in zip(candidates, candidates[1:])]
        )
        long_gap = np.clip(2.8 * spacing, 0.48, 0.85)
        blocks = [[candidates[0]]]
        for i in candidates[1:]:
            if t[i[0]] - t[blocks[-1][-1][1]] > long_gap:
                blocks.append([])
            blocks[-1].append(i)
        size = max(len(b) for b in blocks)
        if size >= 2:
            candidates = [k for b in blocks if len(b) >= max(2, size * 0.4) for k in b]
    # A silent approach and a second, nearly coincident movement can be
    # mistaken for two strokes. Suppress the approach only when there is
    # independent evidence of a stronger second touchdown.
    if len(candidates) >= 3 and sound:
        u, r = candidates[0]
        i, j = candidates[1]
        d1 = q[r] - q[u]
        d2 = q[j] - q[i]
        if (
            i - r < step * 6
            and np.max(audio[u:r]) < 0.10
            and np.mean(audio[i:j]) > 0.145
            and d1 @ d2 > 0.46 * np.linalg.norm(d1) * np.linalg.norm(d2)
            and np.linalg.norm(q[u] - q[i]) < 0.80 * max(np.linalg.norm(d1), np.linalg.norm(d2))
        ):
            candidates = candidates[1:]
    if len(candidates) > 40:
        candidates = candidates[:40]
    tidy = []
    for u, r in candidates:
        # A local extremum is a better endpoint than a brief reversal.
        if barrel and r - u >= 4:
            span = min(int((r - u) * 0.43), max(1, round(step * 3)))
            left = np.arange(u, u + span + 1)
            right = np.arange(r - span, r + 1)
            chord = np.linalg.norm(q[left, None] - q[right], axis=-1)
            pen = (left[:, None] - u + r - right) * np.percentile(mag, 89) * 0.035
            w, b = np.unravel_index(np.argmax(chord - pen), chord.shape)
            if chord[w, b] > chord[0, -1] * 1.07:
                u, r = int(left[w]), int(right[b])
        tidy.append([u, r])
    return (tidy, score, v) if detail else tidy


def propose(result, sensitivity=0.5):
    x = path_for(result)
    bounds = detect_runs(x, result, sensitivity)
    return bounds


def complete(result):
    result["bounds"] = propose(result)
    x = path_for(result)
    if result["config"]["mode"] != "barrel" and not result["hasSound"]:
        step = max(0.55, min(5.0, 1.0 / np.median(np.diff(result["time"])) / 30.0))
        if result["bounds"] and result["bounds"] == separated_pauses(x, step):
            result["warnings"].append(
                "检测到规律停顿，按较慢书写与较快移笔交替估算。请用回放核对。"
            )
    result["candidates"] = get_bank().rank(
        trimmed_strokes(x, result["bounds"]), model=result.get("meta", {}).get("strokeModel")
    )
    return result
