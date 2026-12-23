"""Collect notices from the local Windows packages used for the build."""

import sys
from importlib import metadata
from pathlib import Path

import cv2

root = Path(__file__).resolve().parents[1]


def main():
    docs = [
        """拾笔 / InkTrace 1.1
This software runs locally. No warranty is provided.
The recognizer uses derived stroke data from hanzi-writer-data 2.0.1,
based on Make Me a Hanzi. The stroke data, including modifications, is
available for use, modification and redistribution under the Arphic Public License.
Copyright (C) 1999 Arphic Technology Co., Ltd. All rights reserved except as licensed.
Changes by InkTrace on 2026-12-13: retained only medians, inverted the Y direction,
resampled at equal arc lengths and converted to compressed integer arrays.
The source distribution includes data/strokes.npz, scripts/prepare_data.py
and a verbatim copy of the license in data/ARPHICPL.TXT.
https://github.com/chanind/hanzi-writer-data
https://github.com/skishore/makemeahanzi
https://registry.npmjs.org/hanzi-writer-data/-/hanzi-writer-data-2.0.1.tgz

The optional five- and seven-character line index is derived from the
chinese-poetry Tang anthology. Copyright (c) 2016 JackeyGao, MIT License.
InkTrace extracted and simplified the lines and retained author and title.
https://github.com/chinese-poetry/chinese-poetry/tree/b8594f81a89752241442f2ce267d6f66f96704ee

Bundled program components in the Windows binary include CPython, NumPy, OpenCV,
its video I/O plugin and the PyInstaller bootloader. An external ffmpeg program
is optional and is not distributed in this package.
https://www.python.org/
https://numpy.org/
https://github.com/opencv/opencv-python
https://github.com/opencv/opencv
https://github.com/opencv/opencv_3rdparty
https://ffmpeg.org/
https://pyinstaller.org/
"""
    ]

    def add(title, p):
        docs.append(
            "=" * 72
            + "\n"
            + title
            + "\n"
            + "=" * 72
            + "\n"
            + p.read_text(encoding="utf-8-sig", errors="replace")
        )

    add("Arphic Public License", root / "data" / "ARPHICPL.TXT")
    add("文鼎公众授权书", root / "data" / "ARPHICPL-zh_CN.txt")
    add("Chinese Poetry / MIT", root / "licenses" / "chinese-poetry.txt")
    add("Python " + sys.version.split(" ")[0], Path(sys.base_prefix) / "LICENSE.txt")
    for lib in ("numpy", "pyinstaller"):
        d = metadata.distribution(lib)
        for p in d.files:
            if ".dist-info/licenses/" in str(p) and p.locate().is_file():
                add(lib + " " + d.version + " / " + str(p).split("/licenses/")[-1], p.locate())
    for name in ("LICENSE.txt", "LICENSE-3RD-PARTY.txt"):
        add("OpenCV " + cv2.__version__ + " / " + name, Path(cv2.__file__).parent / name)
    folder = root / "licenses"
    folder.mkdir(exist_ok=True)
    (folder / "NOTICES.txt").write_text("\n\n".join(docs), encoding="utf-8")


if __name__ == "__main__":
    main()
