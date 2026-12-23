import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import make_demo
from pipeline import analyze, get_bank
from strokes import path_for, trimmed_strokes


def test():
    for floating, audio in [(True, True), (True, False), (False, True)]:
        for label in ["水", "山", "十", "木", "人", "中", "日", "王"]:
            if not floating and label not in ["十", "人", "水"]:
                continue
            v, config, m, b = make_demo(label, floating, True, audio)
            z = analyze(v, config)
            y = path_for(z)
            ref = m[:, 3] - m[:, 2]
            err = (y - ref) - np.median(y - ref, 0)
            u = get_bank().rank(trimmed_strokes(y, b))
            print(
                "paired" if floating else "single",
                int(audio),
                label,
                "RMS",
                np.round(np.sqrt((err**2).sum(1).mean()), 2),
                "from contact",
                u[0]["char"] if u else "-",
                "expected",
                b,
                "got",
                z["bounds"],
                "auto",
                "".join(s["char"] for s in z["candidates"][:4]),
                flush=True,
            )


if __name__ == "__main__":
    test()
