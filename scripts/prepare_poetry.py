"""Build an optional line index. Run on Windows with an unmodified source file.
https://github.com/chinese-poetry/chinese-poetry/blob/b8594f81a89752241442f2ce267d6f66f96704ee/全唐诗/唐诗三百首.json
Source license in licenses/chinese-poetry.txt
"""

import ctypes
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "d77a145f7470da2ed2f79515944563c062ffc43fceda07f195a36ead66b7e5c7"


def simplify(text):
    if not text:
        return ""
    out = ctypes.create_unicode_buffer(len(text) * 2 + 1)
    count = ctypes.windll.kernel32.LCMapStringEx(
        "zh-CN", 0x02000000, text, -1, out, len(out), None, None, 0
    )
    if not count:
        raise ctypes.WinError()
    return out.value


def prepare(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("源文件版本不符。")
    index = {}
    for poem in json.loads(data):
        author = simplify(poem["author"])
        title = simplify(poem["title"])
        for stanza in poem["paragraphs"]:
            for verse in re.findall(r"[\u3400-\u9fff]+", simplify(stanza)):
                if len(verse) in (5, 7):
                    index.setdefault(verse, [author, title])
    rows = [[key, *value] for key, value in sorted(index.items())]
    out = ROOT / "data" / "verses.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print({n: sum(len(key) == n for key in index) for n in (5, 7)})


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
