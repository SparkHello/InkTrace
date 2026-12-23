"""InkTrace / 拾笔. Run app.py or drag a short local video onto the Windows app."""

from __future__ import annotations

import os

# Bound CPU threads in the BLAS / OpenCV routines used by the local app.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,pipe"
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(8192 * 8192)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from pipeline import VERSION, Video, analyze, automatic, encode, project
from server import VIDEO_EXTS, LocalServer, check_container


def note(text, error=False):
    stream = sys.stderr if error else sys.stdout
    if stream is not None:
        print(text, file=stream, flush=True)
    elif os.name == "nt" and error:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, str(text), "拾笔 · InkTrace", 0x30)


def batch(args):
    src = Path(args.batch).resolve()
    out = Path(args.out).resolve() if args.out else src.with_suffix(".ink.json")
    if src.suffix.lower() not in VIDEO_EXTS:
        raise ValueError("批量模式需要本地视频。")
    if out.suffix.lower() != ".json" or out == src:
        raise ValueError("请指定独立的 .json 输出文件。")
    if out.exists() and not args.force:
        raise ValueError("输出文件已存在。请换一个文件名，或用 --force 允许替换。")
    with src.open("rb") as f:
        check_container(f.read(512))
    last = -20

    def report(f, msg):
        nonlocal last
        if 100 * f >= last + 7 or f == 1:
            last = 100 * f
            note("%3d%%  %s" % (last, msg))

    v = Video(src, report)
    last = -20
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        if isinstance(cfg, dict) and "items" in cfg:
            cfg = [
                i.get("alternate", i)["config"]
                if i["config"]["mode"] == "calibrated"
                else i["config"]
                for i in cfg["items"]
            ]
        if isinstance(cfg, dict):
            cfg = [cfg]
        if not isinstance(cfg, list) or not cfg:
            raise ValueError("配置需为一组有效的定位参数。")
        result = {"items": [analyze(v, i, report) for i in cfg], "errors": []}
    else:
        result = automatic(v, args.turn, progress=report, mode=args.mode, gain=args.gain)
    obj = project(v, result["items"], association=not args.no_association and not result["errors"])
    obj.update(errors=result["errors"], version=VERSION)
    text = encode(obj)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w" if args.force else "x", encoding="utf-8") as f:
        f.write(text)
    for i, item in enumerate(result["items"]):
        note(
            "%d  %d 笔  %s"
            % (
                i + 1,
                len(item["bounds"]),
                "   ".join(k["char"] + " %.1f" % k["score"] for k in item["candidates"][:4]),
            )
        )
    if "association" in obj:
        line = obj["association"]
        note("整句联想　%s · %s《%s》　仅供核对" % (line["line"], line["author"], line["title"]))
    for msg in result["errors"]:
        note(msg)
    note(str(out))
    return 0 if result["items"] else 2


def run(args):
    if args.batch:
        return batch(args)
    with LocalServer() as server:
        s = server.session
        if args.file:
            path = Path(args.file).resolve()
            if args.second:
                paths = [path, Path(args.second).resolve()]
                videos = [p for p in paths if p.suffix.lower() in VIDEO_EXTS]
                projects = [p for p in paths if p.suffix.lower() == ".json"]
                if len(videos) != 1 or len(projects) != 1:
                    raise ValueError("同时打开时，请选择一个原视频和一个工程。")
                path = projects[0]
            if path.suffix.lower() == ".json":
                if path.stat().st_size > 48 * 1024**2:
                    raise ValueError("工程文件太大。")
                initial = json.loads(path.read_text(encoding="utf-8-sig"))
                if args.second:
                    s.begin("open", (videos[0], videos[0].name, initial))
                else:
                    s.initial = initial
            elif path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                s.begin("open", (path, path.name))
            else:
                raise ValueError("请选择本地视频或 .ink.json 工程。")
        if args.url_file:
            Path(args.url_file).write_text(server.url, encoding="utf-8")
        if args.no_browser:
            note(server.url)
        elif not webbrowser.open(server.url, new=2):
            note("无法自动打开浏览器。请在本机浏览器打开以下地址\n" + server.url, True)
        server.run()
    return 0


def main():
    parser = argparse.ArgumentParser(description="拾笔 · 离线视频笔迹还原与汉字候选")
    parser.add_argument("file", nargs="?", help="在界面中打开本地视频或 .ink.json 工程")
    parser.add_argument(
        "second", nargs="?", help="同时打开一个本地视频和一个工程，核对画面指纹后关联"
    )
    parser.add_argument(
        "--no-association", action="store_true", help="批处理仅计算逐字候选，关闭唐诗联想"
    )
    parser.add_argument("--batch", metavar="VIDEO", help="自动分析一个视频并生成 JSON 工程")
    parser.add_argument("--out", metavar="JSON", help="批量模式输出路径")
    parser.add_argument(
        "--config", metavar="JSON", help="批量模式沿用指定跟踪参数或工程中的各段参数"
    )
    parser.add_argument("--turn", type=int, choices=range(4), help="顺时针旋转的 90 度次数")
    parser.add_argument(
        "--mode", choices=("barrel", "color"), default="barrel", help="自动找浅色圆孔笔尾或红蓝点"
    )
    parser.add_argument(
        "--gain", type=float, default=2.0, help="彩色双点时 A 到笔尖与 A 到 B 的距离比"
    )
    parser.add_argument("--force", action="store_true", help="允许替换批量模式的输出文件")
    parser.add_argument(
        "--no-browser", action="store_true", help="只启动回环服务，不启动默认浏览器"
    )
    parser.add_argument(
        "--url-file", metavar="PATH", help="将本次会话的本地地址写入文件，便于自动测试"
    )
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        note("拾笔未能完成操作\n" + str(e), True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
