"""A sensitivity check, not a probability or a search for a desired text."""

from __future__ import annotations

from collections import Counter

import numpy as np

from recognize import get_bank
from strokes import trimmed_strokes


def alternative_windows(x, bounds):
    """Geometric reasons to inspect adjacent windows, independent of the glyph."""
    n = len(bounds)
    if n < 2:
        return []

    def point(t):
        return np.array([np.interp(t, np.arange(len(x)), col) for col in x.T])

    p = np.array([[point(i), point(j)] for i, j in bounds])
    vec = p[:, 1] - p[:, 0]
    length = np.linalg.norm(vec, axis=1)
    typical = max(0.5, np.median(length))
    options = []
    for i in range(n - 1):
        gap = bounds[i + 1][0] - bounds[i][1]
        duration = max(0.5, bounds[i + 1][1] - bounds[i + 1][0], bounds[i][1] - bounds[i][0])
        similar = vec[i] @ vec[i + 1] / max(0.001, length[i] * length[i + 1])
        rel_dist = np.linalg.norm(p[i, 1] - p[i + 1, 0]) / typical
        centers = np.linalg.norm(p[i].mean(0) - p[i + 1].mean(0)) / typical
        if (
            similar > 0.70
            and centers < 0.48
            and gap < 1.5 * duration
            and np.linalg.norm(p[i, 0] - p[i + 1, 0]) < 0.6 * typical
        ):
            options.append(
                (
                    0.95,
                    "第 %d、%d 笔走向重叠，暂去第 %d 笔" % (i + 1, i + 2, i + 1),
                    bounds[:i] + bounds[i + 1 :],
                )
            )
        if gap < 0.44 * duration and rel_dist < 0.42 and similar > -0.60:
            option = bounds[:i] + [[bounds[i][0], bounds[i + 1][1]]] + bounds[i + 2 :]
            options.append((0.89 - rel_dist, "试合第 %d、%d 笔" % (i + 1, i + 2), option))
    for i in range(n):
        ratio = length[i] / typical
        if i in (0, n - 1) or ratio < 0.48:
            quality = (0.45 if i in (0, n - 1) else 0.10) + 0.32 * max(0.0, 1.0 - ratio)
            options.append(
                (quality, "暂去第 %d 笔，核对是否为移笔" % (i + 1), bounds[:i] + bounds[i + 1 :])
            )
    options.sort(key=lambda q: -q[0])
    return [(label, bb) for _, label, bb in options[:5]]


def compare(req):
    x = np.asarray(req["xy"], float)
    bounds = req["bounds"]
    # Validate separately from the public API. This also bounds the total
    # cost of every trial even when a malformed project is opened.
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not 3 <= len(x) <= 2400
        or not np.isfinite(x).all()
        or np.max(abs(x)) > 1.0e7
        or not isinstance(bounds, list)
        or not 1 <= len(bounds) <= 40
    ):
        raise ValueError("请先分出至少一笔有效笔画。")
    end = -1
    for a, b in bounds:
        if not (0 <= a < b <= len(x) - 1 and end <= a):
            raise ValueError("笔画范围重叠或无效。")
        end = b
    sigma = float(req.get("sigma", 0.5))
    if not 0 <= sigma <= 3:
        raise ValueError("平滑程度超出范围。")
    bank = get_bank()

    def trial(why, p):
        choices = bank.rank(
            trimmed_strokes(x, p, sigma),
            3,
            bool(req.get("exact")),
            bool(req.get("wide")),
            req.get("model"),
        )
        return dict(
            reason=why, bounds=p, top=[{"char": v["char"], "score": v["score"]} for v in choices]
        )

    # Change one group of endpoints by half a frame in each direction, then
    # move or resize the entire set. Never let two contact windows cross.
    base = trial("当前分笔", bounds)
    trials = []
    configs = [
        ("起点提前", -0.5, 0),
        ("起点延后", 0.5, 0),
        ("终点提前", 0, -0.5),
        ("终点延后", 0, 0.5),
        ("整体提前", -0.5, -0.5),
        ("整体延后", 0.5, 0.5),
        ("两端内收", 0.5, -0.5),
        ("两端外扩", -0.5, 0.5),
    ]
    seen = {tuple(map(tuple, bounds))}
    for name, ds, de in configs:
        p = []
        for i, (a, b) in enumerate(bounds):
            u = max(0, a + ds)
            r = min(len(x) - 1, b + de)
            if r - u < 0.5:
                u, r = a, b
            if p and u < p[-1][1]:
                w = bounds[i - 1][1]
                p[-1][1] = min(p[-1][1], w)
                u = max(u, w)
            p.append([u, r])
        key = tuple(map(tuple, p))
        if key in seen or any(u >= r for u, r in p):
            continue
        seen.add(key)
        trials.append(trial(name, p))
    alternatives = []
    for reason, p in alternative_windows(x, bounds):
        key = tuple(map(tuple, p))
        if key in seen:
            continue
        seen.add(key)
        alternatives.append(trial(reason, p))
    votes = Counter(t["top"][0]["char"] for t in trials if t["top"])
    return dict(base=base, trials=trials, alternatives=alternatives, votes=votes.most_common())
