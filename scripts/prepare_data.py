"""Convert local hanzi-writer-data 2.0.1 to a small, offline, reusable stroke bank.
Download, if needed, outside the application. The tool itself never fetches data.
"""

import base64
import hashlib
import json
import pathlib
import sys
import tarfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIGEST = "nbQwM+MaryGoq7pBMIZLCd3lFq03nXuJuwku1+6UbjL58uU+9OULVcMkoNvNuJSoIV7f1bbPRfD4D/LQa5S7qg=="
NOTICE = (
    "Modified 2026-12-13 by InkTrace. Derived from hanzi-writer-data 2.0.1 / Make Me a Hanzi. "
    "Only stroke medians kept. Flipped the Y axis, resampled each polyline at equal arc lengths, "
    "and encoded coordinates as int16. Copyright (C) 1999 Arphic Technology Co., Ltd. "
    "Distributed under the Arphic Public License. No warranty. See ARPHICPL.TXT."
)


def sample(pts):
    q = np.array(pts, dtype=float) * [1, -1] + [0, 900]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return (
        np.column_stack([np.interp(np.linspace(0, d[-1], 9), d, a) for a in q.T])
        .round()
        .astype("<i2")
    )


def make(path):
    assert base64.b64encode(hashlib.sha512(path.read_bytes()).digest()).decode() == DIGEST, (
        "Archive digest does not match"
    )
    dest = ROOT / "data"
    dest.mkdir(exist_ok=True)
    symbols = []
    count = []
    med = []
    with tarfile.open(path) as a:
        for item in a:
            name = item.name.split("/")[-1]
            if name.endswith(".json") and len(name) == 6 and item.isfile():
                o = json.load(a.extractfile(item))
                if not o.get("medians"):
                    continue
                symbols.append(name[0])
                count.append(len(o["medians"]))
                med.extend([sample(p) for p in o["medians"]])
        for filename, offset in [
            ("ARPHICPL.TXT", "package/"),
            ("ARPHICPL-zh_CN.txt", "package/APL/zh_CN.UTF-8/"),
        ]:
            (dest / filename).write_bytes(a.extractfile(offset + "ARPHICPL.TXT").read())
    np.savez_compressed(
        dest / "strokes.npz",
        NOTICE=np.array(NOTICE),
        chars=np.array(symbols),
        n=np.array(count, dtype=np.uint8),
        lines=np.array(med),
    )
    print(len(symbols), len(med), max(count), (dest / "strokes.npz").stat().st_size)


if __name__ == "__main__":
    make(pathlib.Path(sys.argv[1]))
