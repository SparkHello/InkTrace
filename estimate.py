"""Tracking to a set of editable time-indexed observables. No dictionary here."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from barrel import coarse, measure, median3, model, units
from media import gaussian, robust_scale
from pose import solve_sequence
from tracking import fix_short, stabilize, track_anchors


def anchored_barrel(video, conf, arr, scores, base, progress, cancel):
    n = len(arr)
    a = conf["start"]
    turns = conf.get("turn", 0)
    h = arr[:, 0].copy()
    ref = conf["ref"] - a
    m = min(base.shape[:2]) / 1080.0
    sc = m * np.clip(float(conf.get("size", 1.0)), 0.32, 2.8)
    center = np.asarray(base.shape[1::-1]) * 0.5
    f = float(np.clip(conf.get("focal", 1.35), 0.75, 3.5)) * min(base.shape[:2])
    length = float(np.clip(conf.get("diameters", 14.85), 8.0, 27.0)) * 2
    ref_dir = np.subtract(*np.asarray(conf["points"][1::-1]))
    theta0 = math.atan2(ref_dir[1], ref_dir[0])

    def check():
        if cancel and cancel.is_set():
            raise InterruptedError("已取消。")

    probe = np.unique(np.r_[ref, np.linspace(0, n - 1, min(9, n)).round().astype(int)])

    def calib(i):
        check()
        return coarse(video.decode(a + i, turns), h[i], theta0, sc)

    with ThreadPoolExecutor(4) as ex:
        coarse_vals = np.asarray(list(ex.map(calib, probe)))
    typical = float(np.median(coarse_vals[:, 1]))
    if typical < 80 or typical > 138:
        sc *= typical / 106.0
        typical = 106.0
    coarse_angle = float(np.median(coarse_vals[:, 0]))
    cen = 0.25 * theta0 + 0.75 * coarse_angle

    def observe(i):
        check()
        return measure(video.decode(a + i, turns), h[i], cen, sc, typical, typical * 6.0, True)

    with ThreadPoolExecutor(4) as ex:
        measurements = []
        for i, v in enumerate(ex.map(observe, range(n))):
            if not i % 5:
                progress(0.24 * (i + 1) / n, "测量笔杆角度及直径 · %d / %d" % (i + 1, n))
            measurements.append(v)
    raw = np.array(measurements)
    th, r4, sl, L, qual, zq, rd, cert = raw.T
    radius = float(np.median(r4))
    valid = (qual > 0.045) & (abs(r4 - radius) < max(14.0, radius * 0.19)) & (scores[:, 0] > 0.35)
    th, r4, sl, L = fix_short(np.c_[th, r4, sl, L], valid).T
    d = units(th)
    # Measure whether the seam was physically in frame, not just whether the
    # last column of the crop happened to be bright.
    seam = h + d * L[:, None] * sc
    space = np.minimum(seam, center * 2 - seam).min(1)
    match = (zq > 0.66) & valid & (space > 6 * sc) & (abs(L - typical * 6.0) < typical * 1.16)
    match &= abs(L - median3(L, 2)) < max(19.0, typical * 0.32)
    limited = bool(np.mean(match) < 0.53)
    refined, p = solve_sequence(
        video,
        conf,
        h,
        th,
        sc,
        center,
        f,
        r4,
        sl,
        length,
        float(limited),
        lambda x, t: progress(0.24 + 0.76 * x, t),
        cancel,
    )
    photo = refined[:, :2]
    z = refined[:, 2]
    tip = photo.copy()
    warnings = []
    if not limited:
        _, t, zc, zp, r0, _ = model(
            h, th, r4 * sc, sc, L * sc, center, f, s=8.96, pen_length=length
        )
        # Depth stabilization. Downweight the label when its projection
        # departs sharply from the many-point photometric estimate.
        match &= np.isfinite(zp) & (zp > 10) & (zp < 160)
        if np.count_nonzero(match) > 2:
            prior = gaussian(
                np.interp(np.arange(n), np.flatnonzero(match), zp[match]), max(4, video.fps * 0.35)
            )
            beta = length / 8.96 - 1
            l2 = (
                t
                * (1 + beta * zc / ((0.42 * prior + 0.58 * zp).clip(1)))
                / (1 + beta * zc / zp.clip(1.0))
            )
            predicted = h + d * l2[:, None]
            delta = predicted - photo
            smooth = np.column_stack([median3(v, 4) for v in delta.T])
            match &= np.linalg.norm(delta - smooth, axis=1) < max(14, 35.0 * m)
            ds = gaussian(match.astype(float), 4.0)
            low = gaussian(delta * match[:, None], 4.0) / ds[:, None].clip(0.05)
            reliable = np.clip(ds / 0.55, 0.0, 1.0)[:, None]
            tip = photo + 0.86 * low * reliable + 0.35 * match[:, None] * (delta - low)
    else:
        warnings.append("笔杆接缝大多在画面外，位置主要依靠笔尾纹理推算。")
    if np.mean(valid) < 0.73 or np.median(cert) < 0.80:
        warnings.append("笔杆边界不够清楚。请核对 A 点小孔和 B 点方向，或尝试双点模式。")
    confidence = (
        np.clip(scores[:, 0], 0, 1) * np.clip(qual / 0.23, 0, 1) * np.clip(cert / 2.0, 0, 1)
    )
    confidence[~valid] *= 0.18
    # Project the axis inside the visible frame for an overlay. The tip itself
    # may lie far outside and should never be represented as a visible mark.
    dist = np.linalg.norm(ref_dir)
    arr[:, 1] = h + units(th + p[:, 2] / 500.0) * dist
    return (
        tip,
        z,
        confidence,
        warnings,
        dict(visible=float(np.round(match.mean(), 3)), profile="cylinder"),
    )


def strengths(v, track, xyz, mode, config):
    """Return motion and friction evidence on the native video time base."""
    a, b = config["start"], config["end"]
    fps = v.fps
    N = len(track)
    t = v.t[a : b + 1]
    xy = gaussian(track, max(0.40, 0.017 * fps))
    vel = np.gradient(xy, t, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    motion = robust_scale(speed, 8, 95)
    snd = np.zeros(N)
    delay = 0.0
    if v.audio is not None:
        energy = v.audio.copy()
        unit = robust_scale(energy[a : b + 1], 22, 94, 5.0)
        # Typical delays are small fractions of a second, including codec delay.
        # The correlation adjusts the audio evidence, never the displayed video PTS.
        shifts = np.linspace(-0.04, 0.10, 15)
        perf = []
        for d in shifts:
            q = np.interp(t + d, t, unit)
            perf.append(
                float(np.mean((motion - motion.mean()) * (q - q.mean()))) - 0.050 * abs(d - 0.04)
            )
        delay = float(shifts[int(np.argmax(perf))])
        snd = gaussian(np.interp(t + delay, t, unit), 0.42)
    height = np.zeros(N)
    if xyz is not None:
        x, y = track.T
        # Estimate departure from the local sheet, after removing slow camera drift.
        d = (
            xyz
            - 0.011 * (x - np.mean(x)) * 1080.0 / min(v.w, v.h)
            + 0.0045 * (y - np.mean(y)) * 1080.0 / min(v.w, v.h)
        )
        flat = d - gaussian(d, max(4.0, fps * 0.19))
        height = robust_scale(gaussian(flat, 0.54), 9, 81, 0.095)
    return dict(motion=motion, audio=snd, depth=height, lag=round(delay, 3))


def analyze_geometry(video, config, progress=None, cancel=None):
    conf = dict(config)
    for key in ["start", "end", "ref", "turn"]:
        conf[key] = int(conf.get(key, 0))
    mode = conf["mode"]
    if mode not in ("color", "color1", "dual", "direct", "barrel"):
        raise ValueError("无效的跟踪方式。")
    progress = progress or (lambda *a: None)
    isbarrel = mode == "barrel"
    arr, scores, base = track_anchors(
        video, conf, lambda x, t: progress(x * (0.19 if isbarrel else 0.86), t), cancel
    )
    k = 1 if mode in ("direct", "color1") else 2
    xyz = None
    details = {"demo": True} if getattr(video, "synthetic", False) else {}
    warnings = []
    r = conf["ref"] - conf["start"]
    if isbarrel:
        tip, xyz, good, warnings, details = anchored_barrel(
            video, conf, arr, scores, base, lambda x, t: progress(0.19 + 0.77 * x, t), cancel
        )
        gain = 1.0
    else:
        gain = float(np.clip(conf.get("gain", 1.8), 1.0, 7.0)) if k == 2 else 0.0
        tip = arr[:, 0].copy() if k == 1 else arr[:, 0] + (arr[:, 1] - arr[:, 0]) * gain
        good = np.clip(scores[:, :k].min(axis=1), 0, 1)
    # Paper correction is a similarity transform. Save its translation and
    # direction so changing the extrapolation is instant and reproducible.
    refpts = [arr[:, j] if j < arr.shape[1] else None for j in [k, k + 1]]
    if len(conf["points"]) > k:
        jumps = np.linalg.norm(np.diff(arr[:, k:], axis=0), axis=-1)
        wobble = np.percentile(jumps, 82) / min(base.shape[:2])
        if wobble > 0.0095 or np.percentile(jumps, 95) > 0.026 * min(base.shape[:2]):
            warnings.append("参照点跳动明显，已关闭画面校正。可重新选择清晰的纸面记号。")
            ww = 0.0
        elif np.mean(scores[:, k:] < 0.48) > 0.14:
            warnings.append("纸面参照有遮挡，已降低校正权重。")
            ww = 0.5
        else:
            ww = 1.0
    else:
        ww = 0.0
    anchor = arr[:, 0]

    def stabilize_now(x):
        return stabilize(x, *refpts, r, ww)

    stable = stabilize_now(tip)
    origin = stabilize_now(anchor)
    if k == 1:
        basepoint = tip.copy()
        axis = np.zeros_like(tip)
    elif isbarrel:
        basepoint = anchor
        axis = tip - anchor
    else:
        basepoint = anchor
        axis = arr[:, 1] - anchor
    vec = stabilize_now(basepoint + axis) - origin
    k1 = conf["start"]
    k2 = conf["end"]
    if not np.isfinite(stable).all():
        raise ValueError("几何参数无法求解，请调整定位点。")
    if np.mean(good < 0.43) > 0.08:
        warnings.append("部分帧跟踪不稳。橙色位置需要检查，可缩短片段或换一个定位帧。")
    if np.mean(good > 0.48) < 0.39:
        warnings.append("有效帧太少，不建议据此判断汉字。")
    if video.audio is None:
        warnings.append("未获得音轨，分笔只使用画面。")
    cues = strengths(video, stable, xyz, mode, conf)
    progress(0.99, "估计笔画与提笔区间")
    return {
        "config": conf,
        "time": video.t[k1 : k2 + 1],
        "anchors": arr,
        "base": origin,
        "vector": vec,
        "rawBase": basepoint,
        "rawVector": axis,
        "quality": good,
        "gain": gain,
        "warnings": warnings,
        "meta": {**details, "stabilization": ww},
        "hasSound": video.audio is not None,
        **cues,
    }
