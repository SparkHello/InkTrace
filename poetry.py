"""Optional whole-line evidence, separate from the per-character recognizer.

No text is used to adjust the measured paths, time boundaries, individual
rankings or confirmations. The index contains five- and seven-character lines.
"""

import json
from functools import lru_cache

import numpy as np

from recognize import DATA, align, costs, feature, get_bank, sample


@lru_cache(maxsize=1)
def lines():
    return json.loads((DATA / "verses.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def corpus(n):
    subset = [row for row in lines() if len(row[0]) == n]
    words = sorted(set("".join(r[0] for r in subset)))
    key = {x: i for i, x in enumerate(words)}
    matrix = np.asarray([[key[c] for c in r[0]] for r in subset], dtype=int)
    lut = get_bank().codes
    counts = np.asarray([lut.get(ch, (0, 0))[0] for ch in words], int)
    vectors = {}
    for m in set(counts) - {0}:
        pick = np.flatnonzero(counts == m)
        ids = np.array([lut[words[i]][1] for i in pick])
        arrays = get_bank().by_n[m][1]
        vectors[m] = pick, tuple(x[ids] for x in arrays)
    return subset, words, matrix, counts, vectors


def evidence(strokes, counts, vectors):
    if not isinstance(strokes, list) or len(strokes) > 40:
        raise ValueError("每个字应包含至多 40 笔。")
    if not strokes:
        return np.zeros(len(counts))
    raw = np.stack([sample(s) for s in strokes])
    if np.ptp(raw.reshape(-1, 2), axis=0).max() < 1.0e-4:
        return np.zeros(len(counts))
    q = feature(raw)
    n = len(raw)
    metrics = np.zeros((len(counts), 3))
    for m, (idx, bank) in vectors.items():
        c = costs(bank, q)
        # Ordered and unordered geometry. Tolerate extra returns, missing dots
        # or a connected stroke. Use a softer count prior for longer tracks.
        shape = align(c) - 0.51 * abs(n - m) / max(n, m)
        near = (c.min(2).mean(1) + c.min(1).mean(1)) * 0.5
        diff = abs(m - n) / (0.95 + 0.15 * n)
        metrics[idx] = np.c_[-shape, -near, np.full(len(idx), -min(diff, 3.8))]
    seen = counts > 0
    good = metrics[seen]
    standardized = (good - good.mean(0)) / good.std(0).clip(0.009)
    score = np.zeros(len(counts))
    score[seen] = standardized.clip(-2.6, 4.8) @ [0.5, 0.3, 0.72]
    return score


def score_lines(data, confirmed=None):
    n = len(data)
    if n not in (5, 7):
        return []
    if confirmed is None:
        confirmed = [""] * n
    if (
        not isinstance(confirmed, list)
        or len(confirmed) != n
        or any(not isinstance(c, str) or len(c) > 1 for c in confirmed)
    ):
        raise ValueError("确认字格式有误。")
    subset, words, matrix, counts, vectors = corpus(n)
    votes = []
    mask = np.ones(len(subset), bool)
    for i, strokes in enumerate(data):
        if confirmed[i]:
            if confirmed[i] not in words:
                return []
            mask &= matrix[:, i] == words.index(confirmed[i])
        v = evidence(strokes, counts, vectors)[matrix[:, i]]
        votes.append(((v - v.mean()) / max(0.22, v.std())).clip(-2.6, 4.2))
    if not mask.any():
        return []
    votes = np.stack(votes, axis=1)
    score = votes.sum(axis=1)
    scale = max(0.5, score.std())
    z = (score - score.mean()) / scale
    ordered = np.argsort(-score[mask], kind="stable")
    best = np.flatnonzero(mask)[ordered[:5]]
    return [
        dict(
            line=subset[i][0],
            author=subset[i][1],
            title=subset[i][2],
            support=round(float(z[i]), 3),
            positions=votes[i].round(2).tolist(),
        )
        for i in best
    ]


def suggest(data, confirmed=None):
    """Abstain on weak, incomplete or ambiguous evidence.
    The normalized score and margin are for gating, never a probability.
    """
    if not isinstance(data, list) or len(data) not in (5, 7) or not all(data):
        return None
    ranked = score_lines(data, confirmed)
    if not ranked:
        return None
    best = ranked[0]
    votes = np.array(best["positions"])
    if best["support"] < 5.6 or (len(ranked) > 1 and best["support"] - ranked[1]["support"] < 1.0):
        return None
    if votes.min() <= 0 or np.sum(votes >= 0.90) < len(data) - 1:
        return None
    return {k: best[k] for k in ("line", "author", "title")}
