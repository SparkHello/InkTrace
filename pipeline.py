"""Reusable entry points for the graphical app and batch mode."""

from __future__ import annotations

import json

import numpy as np

from colorseed import locate_color
from detect import auto_turn, locate
from estimate import analyze_geometry
from media import Video
from recognize import get_bank
from strokes import complete, path_for, propose, trimmed_strokes

__all__ = [
    "VERSION",
    "Video",
    "analyze",
    "auto_turn",
    "automatic",
    "complete",
    "edit_payload",
    "encode",
    "get_bank",
    "locate",
    "locate_color",
    "path_for",
    "project",
    "propose",
    "summary",
    "trimmed_strokes",
]
VERSION = "1.1"


def native(obj):
    if isinstance(obj, np.ndarray):
        return np.round(obj, 6 if obj.ndim == 1 else 4).tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError("无法编码的数据类型 " + str(type(obj)))


def encode(obj):
    return json.dumps(
        obj, default=native, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def summary(video):
    info = video.describe()
    info["turn"] = auto_turn(video)
    return info


def analyze(video, conf, progress=None, cancel=None):
    if conf.get("mode") == "barrel" and conf.get("profile") == "closeup":
        if getattr(video, "near", None) is None:
            raise ValueError("当前视频未检测到近景圆孔笔杆，请重新定位。")
        from closeup import extract

        out = extract(video, conf, progress, cancel)
    else:
        out = analyze_geometry(video, conf, progress, cancel)
    return complete(out)


def automatic(
    video, turn=None, ranges=None, progress=None, cancel=None, events=None, mode="barrel", gain=2.0
):
    turn = auto_turn(video) if turn is None else int(turn) % 4
    ranges = video.clips if ranges is None else ranges
    if not isinstance(ranges, list) or not 1 <= len(ranges) <= 50:
        raise ValueError("请先选好待分析片段。")
    total = len(ranges)
    done = []
    errors = []
    for j, bounds in enumerate(ranges):
        a, b = map(int, bounds)
        if a < 0 or b >= video.n or b - a < 2 or b - a >= 2400:
            errors.append(f"第 {j + 1} 段过长或太短，请手动选择范围。")
            continue
        if cancel and cancel.is_set():
            raise InterruptedError("已取消。")

        def report(x, txt):
            if progress:
                progress((j + 0.97 * x) / total, "第 %d/%d 段 · %s" % (j + 1, total, txt))

        report(0.0, "寻找红蓝标记" if mode == "color" else "定位笔尾小孔")
        try:
            if mode == "color":
                config = locate_color(video, a, b, turn, gain, True)
                if not config:
                    raise ValueError("未找到共同运动的红蓝标记，请在一个单字片段内手动点选。")
            elif getattr(video, "near", None) is not None:
                config = dict(mode="barrel", profile="closeup", start=a, end=b, turn=turn)
            else:
                config = locate(video, a, b, turn)
                if not config or config["score"] < 84.0:
                    raise ValueError("未可靠定位浅色圆孔笔尾，请手动标点。")
            item = analyze(video, config, report, cancel)
            if np.mean(item["quality"] > 0.45) < 0.39:
                raise ValueError("有效跟踪帧太少，请重新选择范围和定位点。")
            item["sourceIndex"] = j
            done.append(item)
            if events:
                events(item)
        except (ValueError, np.linalg.LinAlgError) as exc:
            errors.append("第 %d 段 · %s" % (j + 1, exc))
    return {"items": done, "errors": errors}


def project(video, items, association=True):
    out = dict(format="inktrace-1", video=summary(video), items=items)
    if not association:
        out["enableAssociation"] = False
    if association and len(items) in (5, 7):
        from poetry import suggest

        line = suggest(
            [trimmed_strokes(path_for(it), it["bounds"]) for it in items],
            [it.get("confirmed", "") for it in items],
        )
        if line is not None:
            out["association"] = line
    return out


def edit_payload(req):
    n = len(req.get("time", []))
    if not 3 <= n <= 2400:
        raise ValueError("轨迹长度需在 3–2,400 帧之间。")
    obs = dict(
        config={"mode": req.get("mode", "direct"), "profile": req.get("profile")},
        hasSound=bool(req.get("hasSound")),
    )
    for k in ("time", "quality", "depth", "audio", "motion"):
        v = np.asarray(req[k], float)
        if v.shape != (n,) or not np.isfinite(v).all():
            raise ValueError("轨迹时间或观测序列异常。")
        obs[k] = v
    if np.any(np.diff(obs["time"]) <= 0):
        raise ValueError("帧时间必须递增。")
    xy = np.asarray(req["xy"], float)
    if xy.shape != (n, 2) or not np.isfinite(xy).all() or np.max(abs(xy)) > 1.0e7:
        raise ValueError("坐标无效。")
    from strokes import detect_runs

    return detect_runs(xy, obs, float(np.clip(req.get("sensitivity", 0.5), 0, 1)))
