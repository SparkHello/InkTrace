"""Single-user loopback interface. No access to arbitrary file paths via HTTP."""

from __future__ import annotations

import contextlib
import hmac
import json
import secrets
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse as url
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from colorseed import locate_color
from compare import compare
from demo import make_demo
from pipeline import (
    VERSION,
    Video,
    analyze,
    automatic,
    edit_payload,
    encode,
    get_bank,
    locate,
    summary,
    trimmed_strokes,
)

ROOT = Path(__file__).resolve().parent
MAX_FILE = 2 * 1024**3
VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".webm",
    ".mkv",
    ".avi",
    ".3gp",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".mts",
    ".m2ts",
}
STATIC = {
    "": ("web/index.html", "text/html; charset=utf-8"),
    "index.html": ("web/index.html", "text/html; charset=utf-8"),
    "style.css": ("web/style.css", "text/css; charset=utf-8"),
    "main.js": ("web/main.js", "text/javascript; charset=utf-8"),
    "render.js": ("web/render.js", "text/javascript; charset=utf-8"),
    "logo.svg": ("web/logo.svg", "image/svg+xml"),
    "guide.html": ("web/guide.html", "text/html; charset=utf-8"),
    "licenses": ("licenses/NOTICES.txt", "text/plain; charset=utf-8"),
    "license": ("data/ARPHICPL-zh_CN.txt", "text/plain; charset=utf-8"),
    "arphic": ("data/ARPHICPL.TXT", "text/plain; charset=utf-8"),
}


def check_container(header):
    """Reject plain text / playlists even when they are renamed .mp4."""
    if not (
        header[4:8] in {b"ftyp", b"wide", b"mdat", b"free", b"skip", b"moov", b"pnot", b"uuid"}
        or header[:4] in {b"RIFF", b"\x1aE\xdf\xa3", b"0&\xb2u", b"\0\0\1\xba", b"\0\0\1\xb3"}
        or header[0:1] == b"G"
        and header[188:189] == b"G"
        or header[4:5] == b"G"
        and header[196:197] == b"G"
    ):
        raise ValueError("无法识别视频容器。请选择本地 MP4、MOV、AVI、MKV 或 WebM 视频。")


def stroke_data(payload):
    if not isinstance(payload, dict):
        raise ValueError("分笔数据无效。")
    if "xy" in payload:
        xy = np.asarray(payload["xy"], dtype=float)
        bounds = payload["bounds"]
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or not 3 <= len(xy) <= 2400
            or not np.isfinite(xy).all()
            or np.max(abs(xy)) > 1e7
        ):
            raise ValueError("坐标超出有效范围。")
        if not isinstance(bounds, list) or len(bounds) > 40:
            raise ValueError("每字最多 40 笔。")
        last = -1.0
        for a, b in bounds:
            if not (0 <= a < b <= len(xy) - 1 and last <= a):
                raise ValueError("笔画区间重叠或超出片段。")
            last = b
        sigma = float(payload.get("sigma", 0.50))
        if not 0 <= sigma <= 4:
            raise ValueError("平滑程度超出范围。")
        strokes = trimmed_strokes(xy, bounds, sigma)
    else:
        strokes = payload.get("strokes", [])
    return strokes


def rank(payload):
    exact = bool(payload.get("exact"))
    wide = bool(payload.get("wide")) and not exact
    strokes = stroke_data(payload)
    matches = get_bank().rank(
        strokes, limit=8, exact=exact, expanded=wide, model=payload.get("model")
    )
    return {"candidates": matches, "strokes": strokes}


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.video = self.info = self.initial = self.result = None
        self.job = 0
        self.epoch = 0
        self.busy = False
        self.error = ""
        self.status = "已就绪"
        self.progress = 0.0
        self.cancel = threading.Event()
        self.alive = time.monotonic()
        self.stopping = False

    def state(self, complete=False):
        with self.lock:
            state = dict(
                job=self.job,
                busy=self.busy,
                status=self.status,
                progress=self.progress,
                error=self.error,
                epoch=self.epoch,
            )
            if complete:
                state.update(
                    video=self.info,
                    project=self.initial,
                    version=VERSION,
                    ffmpeg=bool(shutil.which("ffmpeg")),
                )
            return state

    def report(self, x, status):
        with self.lock:
            self.progress = round(float(x), 4)
            self.status = str(status)

    def begin(self, name, data, cleanup=None):
        with self.lock:
            if self.busy or self.stopping:
                raise ValueError("正在处理，请先完成或取消当前任务。")
            self.job += 1
            self.busy = True
            self.result = None
            self.error = ""
            self.cancel.clear()
            self.report(0, "准备处理")
            thread = threading.Thread(target=self.worker, args=(name, data, cleanup), daemon=True)
            thread.start()
            return self.job

    def store_video(self, v, initial=None):
        info = summary(v)
        if self.cancel.is_set():
            raise InterruptedError("已取消。")
        with self.lock:
            self.epoch += 1
            self.video, self.info = v, info
            self.initial = initial
            return {"video": info, "epoch": self.epoch, "project": initial}

    def process(self, name, p):
        if name == "open":
            path, filename = p[:2]
            with open(path, "rb") as f:
                check_container(f.read(512))
            initial = p[2] if len(p) > 2 else None
            review = (
                p[3]
                if len(p) > 3
                else (initial.get("video") if isinstance(initial, dict) else None)
            )
            v = Video(path, self.report, self.cancel, review=review)
            v.filename = filename
            return self.store_video(v, initial)
        if name == "demo":
            self.report(0.08, "生成笔尖在画面外的合成片段")
            video, config, _, _ = make_demo()
            item = analyze(video, config, lambda f, m: self.report(0.25 + 0.72 * f, m), self.cancel)
            item["meta"]["demo"] = True
            result = self.store_video(video)
            result.update(items=[item], errors=[])
            return result
        video = self.video
        if video is None or int(p.get("epoch", -1)) != self.epoch:
            raise ValueError("请先打开对应的原视频，或刷新页面。")
        deferred = getattr(video, "preview_turn", None) is not None
        if deferred:
            video.track(lambda x, s: self.report(x * 0.45, s), self.cancel)
            with self.lock:
                self.info = summary(video)

        def report(x, s):
            self.report(0.45 + 0.55 * x if deferred else x, s)

        if name == "auto":
            return automatic(
                video,
                p.get("turn"),
                p.get("ranges"),
                report,
                self.cancel,
                mode=p.get("mode", "barrel"),
                gain=float(p.get("gain", 2.0)),
            )
        if name == "locate":
            a, b = int(p["start"]), int(p["end"])
            if not 0 <= a < b < video.n:
                raise ValueError("请在原视频内选择有效范围。")
            if p.get("mode") == "color":
                report(0.23, "寻找红蓝标记")
                c = locate_color(video, a, b, int(p.get("turn", 0)) % 4, float(p.get("gain", 2.0)))
                if not c:
                    raise ValueError(
                        "没找到一对红蓝点，可以直接在画面上按 A、B 顺序点选两种鲜艳颜色。"
                    )
                return {"config": c}
            report(0.23, "寻找浅色笔尾小孔")
            if getattr(video, "near", None) is not None:
                from closeup import locate as near_locate

                c = near_locate(video, a, b, int(p.get("turn", 0)) % 4)
            else:
                c = locate(video, a, b, int(p.get("turn", 0)) % 4)
            if not c or c["score"] < 72.0:
                raise ValueError("没找到清晰的浅色小孔笔尾。请手动点选，或换一种跟踪方式。")
            return {"config": c}
        if name == "manual":
            return {"items": [analyze(video, p["config"], report, self.cancel)], "errors": []}
        raise ValueError("未知操作。")

    def worker(self, name, p, cleanup):
        try:
            out = self.process(name, p)
            if self.cancel.is_set() and name not in ("open", "demo"):
                raise InterruptedError("已取消。")
            self.result = encode(out).encode("utf-8")
            self.report(1, "完成")
        except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
            self.error = str(e)[:320] or "处理失败。请更换区间或定位点。"
        except Exception as e:
            self.error = f"分析未完成（{type(e).__name__}）。请检查视频、定位点和选段。"
        finally:
            if cleanup:
                with contextlib.suppress(OSError):
                    cleanup()
            with self.lock:
                self.alive = time.monotonic()
                self.busy = False


class Handler(BaseHTTPRequestHandler):
    server_version = "InkTrace"
    sys_version = ""

    def log_message(self, *args):
        pass

    def reply(self, body, code=200, typ="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = encode(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "X-Frame-Options", "SAMEORIGIN" if self.path.endswith("/guide.html") else "DENY"
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors "
            + ("'self'" if self.path.endswith("/guide.html") else "'none'")
            + "; form-action 'none'; connect-src 'self'",
        )
        self.end_headers()
        self.wfile.write(body)

    def receive(self, size):
        filename = url.unquote(self.headers.get("X-File-Name", ""))
        filename = Path(filename).name
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_EXTS:
            raise ValueError("请选择 MOV、MP4、MKV、WebM 或 AVI 等视频。")
        if size <= 0 or size > MAX_FILE:
            raise ValueError("请选择非空且不超过 2 GB 的视频。")
        d = tempfile.TemporaryDirectory(
            prefix="InkTrace_", ignore_cleanup_errors=True, dir=getattr(sys, "_MEIPASS", None)
        )
        path = Path(d.name) / ("clip" + suffix)
        try:
            with path.open("wb") as f:
                while size:
                    b = self.rfile.read(min(size, 1024 * 1024))
                    if not b:
                        raise ValueError("未读取到完整视频，请重试。")
                    f.write(b)
                    size -= len(b)
            raw = self.headers.get("X-InkTrace-Review", "")
            review = json.loads(raw) if raw and len(raw) < 2048 else None
            return self.server.session.begin("open", (path, filename, None, review), d.cleanup)
        except Exception:
            d.cleanup()
            raise

    def handle_op(self):
        s = self.server.session
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin", self.server.origin) != self.server.origin
        ):
            return self.reply({"error": "仅允许本机窗口访问。"}, 403)
        path = url.urlsplit(self.path)
        pieces = path.path.split("/", 2)
        if len(pieces) != 3 or not hmac.compare_digest(
            pieces[1].encode(), self.server.token.encode()
        ):
            return self.reply({"error": "窗口地址过期，请重新打开工具。"}, 404)
        s.alive = time.monotonic()
        endpoint = pieces[2]
        q = dict(url.parse_qsl(path.query))
        if self.command == "GET":
            if endpoint in STATIC:
                f, mime = STATIC[endpoint]
                return self.reply((ROOT / f).read_bytes(), 200, mime)
            if endpoint in ("state", "status", "ping"):
                return self.reply(s.state(endpoint == "state"))
            if endpoint == "result":
                with s.lock:
                    if s.busy or s.result is None or int(q.get("job", -1)) != s.job:
                        raise ValueError(s.error or "结果已过期。")
                    body = s.result
                return self.reply(body)
            if endpoint == "frame":
                with s.lock:
                    v = s.video
                    if not v or int(q.get("epoch", -1)) != s.epoch:
                        raise ValueError("没有当前视频。")
                return self.reply(v.frame(int(q.get("id", 0))), 200, "image/jpeg")
            if endpoint == "template":
                return self.reply({"shape": get_bank().template(q.get("ch", "")[:1])})
        if self.command == "POST":
            if self.headers.get("X-InkTrace") != "1":
                return self.reply({"error": "无效请求。"}, 403)
            size = int(self.headers.get("Content-Length", "0"))
            if endpoint == "open":
                if s.busy:
                    raise ValueError("正在处理视频。")
                return self.reply({"job": self.receive(size)})
            if size < 0 or size > 4 * 1024**2:
                raise ValueError("请求过长。")
            p = json.loads(self.rfile.read(size)) if size else {}
            if not isinstance(p, dict):
                raise ValueError("请求格式错误。")
            if endpoint in ("auto", "manual", "demo", "locate"):
                return self.reply({"job": s.begin(endpoint, p)})
            if endpoint == "rank":
                return self.reply(rank(p))
            if endpoint == "association":
                from poetry import suggest

                batch = p.get("items")
                if not isinstance(batch, list) or len(batch) not in (5, 7):
                    raise ValueError("仅可比对五字或七字片段。")
                return self.reply(
                    {"association": suggest([stroke_data(it) for it in batch], p.get("confirmed"))}
                )
            if endpoint == "compare":
                return self.reply(compare(p))
            if endpoint == "segment":
                return self.reply({"bounds": edit_payload(p)})
            if endpoint == "cancel":
                s.cancel.set()
                return self.reply({"ok": True})
            if endpoint == "close":
                s.cancel.set()
                try:
                    return self.reply({"ok": True})
                finally:
                    s.stopping = True
        return self.reply({"error": "请求无效。"}, 404)

    def dispatch(self):
        try:
            self.handle_op()
        except (BrokenPipeError, ConnectionError, TimeoutError):
            return
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as ex:
            self.reply({"error": str(ex)[:240] or "输入有误。"}, 400)
        except OSError:
            self.reply({"error": "读取文件失败，请检查可用空间。"}, 400)
        except Exception:
            self.reply({"error": "无法处理这组数据。"}, 500)

    do_GET = do_POST = dispatch


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.token = secrets.token_urlsafe(24)
        self.host = "127.0.0.1:%s" % self.server_port
        self.origin = "http://" + self.host
        self.url = self.origin + "/" + self.token + "/"
        self.session = Session()
        self.timeout = 0.6

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(120)
        return sock, addr

    def run(self):
        s = self.session
        while not s.stopping and (s.busy or time.monotonic() - s.alive < 240):
            self.handle_request()
        if s.busy:
            s.cancel.set()
            until = time.monotonic() + 12
            while s.busy and time.monotonic() < until:
                time.sleep(0.1)
