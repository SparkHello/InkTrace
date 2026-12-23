"""Offline single-character recognizer. Input strokes are lists of (x,y) pixels,
positive y pointing down. All comparisons are geometric, no language prior.
"""

import math
import threading
from pathlib import Path

import numpy as np

NPTS = 9
DATA = Path(__file__).resolve().parent / "data"


def sample(p, n=NPTS):
    q = np.array(p, dtype=np.float32)
    if (
        q.ndim != 2
        or q.shape[1] != 2
        or not 1 <= len(q) <= 12000
        or not np.isfinite(q).all()
        or np.max(abs(q)) > 1e7
    ):
        raise ValueError("笔画坐标无效。每笔需包含有效的二维坐标。")
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0, d[-1], n), d, a) for a in q.T]).astype("f")


def normalize(x):
    # One shared scale for all strokes. Preserve very narrow and flat glyphs.
    lo = x.min(axis=(-3, -2), keepdims=True)
    hi = x.max(axis=(-3, -2), keepdims=True)
    wh = hi - lo
    side = wh.max(axis=-1, keepdims=True).clip(0.001)
    return (x - (lo + hi) * 0.5) / (wh * 0.52 + side * 0.48)


def feature(x):
    xy = normalize(x)
    d = xy[..., 1:, :] - xy[..., :-1, :]
    lengths = np.sqrt((d * d).sum(-1)).sum(-1)
    delta = xy[..., -1, :] - xy[..., 0, :]
    length = np.sqrt((delta * delta).sum(-1, keepdims=True))
    direction = delta / length.clip(0.026)
    # A stroke can have a bend, a hook or both. Keep its two main tangents.
    sub = xy[..., [4, 8], :] - xy[..., [0, 4], :]
    tangents = sub / np.sqrt((sub * sub).sum(-1, keepdims=True)).clip(0.045)
    return xy, direction, lengths, tangents


def costs(bank, q):
    x, dirs, lens, tan = bank
    y, orient, dist, ang = q
    # Fast precomputed vector operations over the dictionary. Per-stroke pair costs.
    u = x.reshape(-1, 18)
    v = y.reshape(len(y), 18)
    loc = np.sqrt(
        np.maximum(0.0, (u * u).sum(1)[:, None] + (v * v).sum(1)[None, :] - 2 * u @ v.T) / 9.0
    )
    loc = loc.reshape(len(x), x.shape[1], -1)
    angle = 1.0 - np.clip((dirs.reshape(-1, 2) @ orient.T).reshape(loc.shape), -1, 1)
    turn = 1.0 - np.clip(
        (tan.reshape(-1, 4) @ ang.reshape(-1, 4).T).reshape(loc.shape) * 0.5, -1, 1
    )
    size = abs(lens[:, :, None] - dist) / (lens[:, :, None] + dist + 0.13)
    return 1.95 * np.minimum(loc, 0.58) + 0.335 * angle + 0.142 * turn + 0.285 * size


def align(c):
    # Ordered edit distance with a local adjacent transposition. An extra short
    # fragment or a missed stroke need not disqualify the whole character.
    k, n, m = c.shape
    inf = np.full(k, 1e5, dtype="f")
    older = None
    prev = [np.full(k, j * 0.51, dtype="f") for j in range(m + 1)]
    radius = max(2, abs(m - n) + 1)
    for i in range(1, n + 1):
        row = [inf] * (m + 1)
        row[0] = np.full(k, i * 0.55, dtype="f")
        for j in range(max(1, i - radius), min(m, i + radius) + 1):
            a = prev[j - 1] + c[:, i - 1, j - 1]
            b = np.minimum(prev[j] + 0.55, row[j - 1] + 0.51)
            v = np.minimum(a, b)
            if i >= 2 and j >= 2:
                swap = older[j - 2] + c[:, i - 1, j - 2] + c[:, i - 2, j - 1] + 0.21
                v = np.minimum(v, swap)
            row[j] = v
        older, prev = prev, row
    order = prev[-1] / max(m, n)
    # Also allow strokes written out of order. Bidirectional coverage penalizes duplicates.
    nearby = (np.min(c, axis=2).mean(1) + np.min(c, axis=1).mean(1)) * 0.5
    return 0.76 * order + 0.24 * nearby + 0.51 * abs(n - m) / max(n, m)


class Bank:
    def __init__(self, path=DATA / "strokes.npz"):
        self.by_n = {}
        self.codes = {}
        self.names = []
        with np.load(path, allow_pickle=False) as data:
            self.notice = str(data["NOTICE"].item())
            n = data["n"].astype(int)
            self.names = list(map(str, data["chars"]))
            raw = data["lines"].astype("f")
        offsets = np.r_[0, n.cumsum()]
        assert offsets[-1] == len(raw) and len(n) == len(self.names)
        for num in sorted(set(n.tolist())):
            ids = np.flatnonzero(n == num)
            lines = np.array([raw[offsets[i] : offsets[i + 1]] for i in ids])
            feats = feature(lines)
            self.by_n[num] = (ids, feats)
            for k, i in enumerate(ids):
                self.codes[self.names[i]] = (num, k)

    def template(self, char):
        if char not in self.codes:
            return []
        n, k = self.codes[char]
        return np.rint((self.by_n[n][1][0][k] + 0.5) * 1000).astype(int).tolist()

    def rank(self, strokes, limit=8, exact=False, expanded=False, model=None):
        if not isinstance(strokes, (list, tuple)) or len(strokes) > 40:
            raise ValueError("请按单个汉字分析，每字不超过 40 笔。")
        if len(strokes) == 0:
            return []
        raw = np.stack([sample(s) for s in strokes])
        if np.ptp(raw.reshape(-1, 2), axis=0).max() < 1.0e-4:
            return []
        close = model in ("detailed", "limited")
        if close:
            import directional

            q = directional.normalize_query(raw, model == "limited")
        else:
            q = feature(raw)
        n = len(raw)
        span = 0 if exact else (2 if n >= 6 else 1)
        if expanded:
            span = max(span, 3)
        results = []
        for m in range(max(1, n - span), min(33, n + span) + 1):
            if m not in self.by_n:
                continue
            ids, bank = self.by_n[m]
            cost = (
                directional.compare(bank, q, model == "limited") if close else align(costs(bank, q))
            )
            idx = np.argsort(cost)[:limit]
            results.extend((float(cost[k]), self.names[int(ids[k])], m) for k in idx)
        results.sort()
        return [
            dict(
                char=ch,
                count=m,
                score=round(100 * math.exp((-2.48 if close else -1.56) * max(0.0, d)), 1),
                shape=self.template(ch),
            )
            for d, ch, m in results[:limit]
        ]


_bank = None
_lock = threading.Lock()


def get_bank():
    global _bank
    with _lock:
        if _bank is None:
            _bank = Bank()
        return _bank
