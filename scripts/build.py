"""Build an offline single-file x64 app with a local Python 3.14 x64 installation."""

import os
import subprocess
import sys
from pathlib import Path

import cv2

here = Path(__file__).resolve().parent
src = here.parent
dest = (Path(sys.argv[1]) if len(sys.argv) > 1 else src / "dist").resolve()
work = src / "build"
dest.mkdir(exist_ok=True, parents=True)
work.mkdir(exist_ok=True, parents=True)
if os.name != "nt":
    raise SystemExit("Use Windows x64 for this build script.")
subprocess.run([sys.executable, str(here / "notices.py")], check=True, cwd=src)
args = [
    sys.executable,
    "-m",
    "PyInstaller",
    "--onefile",
    "--windowed",
    "--noconfirm",
    "--noupx",
    "--clean",
    "--runtime-tmpdir",
    ".",
    "--name",
    "拾笔 1.1",
    "--distpath",
    str(dest),
    "--workpath",
    str(work / "temp"),
    "--specpath",
    str(work),
    "--icon",
    str(here / "icon.ico"),
    "--version-file",
    str(here / "version.txt"),
]
for part in ("web", "data", "licenses"):
    args.extend(["--add-data", str(src / part) + ":" + part])
for dll in Path(cv2.__file__).parent.glob("opencv_videoio_ffmpeg*_64.dll"):
    args.extend(["--add-binary", str(dll) + ":cv2"])
for name in (
    "matplotlib",
    "PIL",
    "scipy",
    "tkinter",
    "pandas",
    "IPython",
    "pytest",
    "setuptools",
    "distutils",
    "charset_normalizer",
    "jupyter",
    "playwright",
    "numpy.tests",
    "numba",
    "torch",
):
    args.extend(["--exclude-module", name])
args.append(str(src / "app.py"))
subprocess.run(args, cwd=src, check=True)
