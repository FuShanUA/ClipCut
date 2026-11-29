from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from .models import BlurRegion, BlurTrackKeyframe

SWIFT_TRACK_SRC = Path(__file__).resolve().parent / "assets" / "object_track.swift"
TRACK_BIN_PATH = Path.home() / ".cache" / "clipcut" / "object_track"


def _ensure_tracker_binary() -> Path | None:
    """Compile and cache macOS Apple Vision + AVFoundation object tracker binary on first use."""
    if not SWIFT_TRACK_SRC.exists():
        return None
    if TRACK_BIN_PATH.exists():
        try:
            if TRACK_BIN_PATH.stat().st_mtime >= SWIFT_TRACK_SRC.stat().st_mtime:
                return TRACK_BIN_PATH
        except OSError:
            pass
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    TRACK_BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [swiftc, "-O", str(SWIFT_TRACK_SRC), "-o", str(TRACK_BIN_PATH)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode == 0 and TRACK_BIN_PATH.exists():
        return TRACK_BIN_PATH
    return None


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def transform_polygon_points(
    points: list[list[float]] | None,
    src_box: tuple[float, float, float, float],
    dst_box: tuple[float, float, float, float],
) -> list[list[float]]:
    """Map normalized polygon vertices proportionally from src_box to dst_box."""
    if not points:
        return []
    sx, sy, sw, sh = src_box
    dx, dy, dw, dh = dst_box
    sw = max(1e-4, float(sw))
    sh = max(1e-4, float(sh))
    mapped: list[list[float]] = []
    for pt in points:
        if len(pt) < 2:
            continue
        nx = _clamp(dx + ((float(pt[0]) - sx) / sw) * dw, 0.0, 1.0)
        ny = _clamp(dy + ((float(pt[1]) - sy) / sh) * dh, 0.0, 1.0)
        mapped.append([round(nx, 4), round(ny, 4)])
    return mapped


def interpolate_blur_region_at_time(
    region: BlurRegion,
    t: float,
) -> tuple[float, float, float, float, bool]:
    """Return (x, y, w, h, visible) at timestamp t for static or keyframed BlurRegion."""
    kfs = region.track_keyframes or []
    if region.track_mode == "static" or not kfs:
        return float(region.x), float(region.y), float(region.w), float(region.h), bool(region.enabled)
    if not region.enabled:
        return float(region.x), float(region.y), float(region.w), float(region.h), False

    if len(kfs) == 1 or t <= kfs[0].t:
        k = kfs[0]
        return float(k.x), float(k.y), float(k.w), float(k.h), bool(k.visible)
    if t >= kfs[-1].t:
        k = kfs[-1]
        return float(k.x), float(k.y), float(k.w), float(k.h), bool(k.visible)

    # Binary search bracketing keyframes
    lo = 0
    hi = len(kfs) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if kfs[mid].t <= t:
            lo = mid
        else:
            hi = mid

    a = kfs[lo]
    b = kfs[hi]
    if not a.visible and not b.visible:
        return float(a.x), float(a.y), float(a.w), float(a.h), False
    if a.visible and not b.visible:
        return float(a.x), float(a.y), float(a.w), float(a.h), (t - a.t) < (b.t - a.t) * 0.5
    if not a.visible and b.visible:
        return float(b.x), float(b.y), float(b.w), float(b.h), (b.t - t) <= (b.t - a.t) * 0.5

    dt = max(1e-5, float(b.t - a.t))
    alpha = max(0.0, min(1.0, (float(t) - float(a.t)) / dt))
    return (
        float(a.x + (b.x - a.x) * alpha),
        float(a.y + (b.y - a.y) * alpha),
        float(a.w + (b.w - a.w) * alpha),
        float(a.h + (b.h - a.h) * alpha),
        True,
    )


def _smooth_and_prune_keyframes(raw: list[dict[str, Any]]) -> list[BlurTrackKeyframe]:
    """Apply zero-phase 3-point centered smoothing per visible run and drop redundant duplicates."""
    if not raw:
        return []
    items = sorted(
        (
            BlurTrackKeyframe(
                t=round(float(k.get("t", 0.0)), 3),
                x=round(_clamp(float(k.get("x", 0.0)), 0.0, 0.98), 4),
                y=round(_clamp(float(k.get("y", 0.0)), 0.0, 0.98), 4),
                w=round(_clamp(float(k.get("w", 0.1)), 0.02, 1.0), 4),
                h=round(_clamp(float(k.get("h", 0.1)), 0.02, 1.0), 4),
                visible=bool(k.get("visible", True)),
            )
            for k in raw
        ),
        key=lambda k: k.t,
    )

    # Zero-phase centered smoothing [0.18, 0.64, 0.18] avoids phase lag on moving subjects
    smoothed = [k.model_copy() for k in items]
    for idx in range(1, len(items) - 1):
        prev = items[idx - 1]
        cur = items[idx]
        nxt = items[idx + 1]
        if not (prev.visible and cur.visible and nxt.visible):
            continue
        if (cur.t - prev.t) > 0.35 or (nxt.t - cur.t) > 0.35:
            continue
        if (
            abs(cur.x - prev.x) < 0.08
            and abs(nxt.x - cur.x) < 0.08
            and abs(cur.y - prev.y) < 0.08
            and abs(nxt.y - cur.y) < 0.08
        ):
            nx = 0.18 * prev.x + 0.64 * cur.x + 0.18 * nxt.x
            ny = 0.18 * prev.y + 0.64 * cur.y + 0.18 * nxt.y
            nw = 0.18 * prev.w + 0.64 * cur.w + 0.18 * nxt.w
            nh = 0.18 * prev.h + 0.64 * cur.h + 0.18 * nxt.h
            cx = round(_clamp(nx, 0.0, 0.98), 4)
            cy = round(_clamp(ny, 0.0, 0.98), 4)
            smoothed[idx] = BlurTrackKeyframe(
                t=cur.t,
                x=cx,
                y=cy,
                w=round(_clamp(nw, 0.02, 1.0 - cx), 4),
                h=round(_clamp(nh, 0.02, 1.0 - cy), 4),
                visible=True,
            )

    pruned: list[BlurTrackKeyframe] = [smoothed[0]]
    for idx in range(1, len(smoothed)):
        cur = smoothed[idx]
        prev = pruned[-1]
        is_last = idx == len(smoothed) - 1
        vis_changed = cur.visible != prev.visible
        nxt_vis_changed = (idx + 1 < len(smoothed)) and (smoothed[idx + 1].visible != cur.visible)
        if is_last or vis_changed or nxt_vis_changed or (cur.t - prev.t) >= 0.45:
            pruned.append(cur)
            continue
        delta = max(
            abs(cur.x - prev.x),
            abs(cur.y - prev.y),
            abs(cur.w - prev.w),
            abs(cur.h - prev.h),
        )
        if delta >= 0.0018:
            pruned.append(cur)
    return pruned


def detect_blur_targets_at_time(
    video_path: str | Path,
    *,
    mode: str = "face",
    t: float = 0.0,
) -> dict[str, Any]:
    """Detect clickable candidate face or person bounding boxes on a single frame near timestamp t."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"视频文件不存在: {vp}")
    eff_mode = mode if mode in ("face", "person") else "face"
    bin_path = _ensure_tracker_binary()
    if bin_path is None:
        raise RuntimeError("无法编译或找到 macOS Vision 目标检测器 (swiftc)")
    cmd = [
        str(bin_path),
        "--detect-frame",
        str(vp),
        eff_mode,
        f"{max(0.0, float(t)):.3f}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "detect failed").strip()
        raise RuntimeError(f"识别画面目标失败: {err[-240:]}")
    try:
        payload = json.loads((res.stdout or "{}").strip().splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(f"目标识别结果解析失败: {exc}")
    if not payload.get("ok"):
        raise RuntimeError(f"识别画面目标失败: {payload.get('error') or 'unknown error'}")
    raw_boxes = payload.get("boxes") or []
    prefix = "人脸" if eff_mode == "face" else "人物"
    boxes = [
        {
            "x": round(_clamp(float(b.get("x", 0.0)), 0.0, 0.98), 4),
            "y": round(_clamp(float(b.get("y", 0.0)), 0.0, 0.98), 4),
            "w": round(_clamp(float(b.get("w", 0.05)), 0.02, 1.0), 4),
            "h": round(_clamp(float(b.get("h", 0.05)), 0.02, 1.0), 4),
            "label": f"{prefix} {idx + 1}",
        }
        for idx, b in enumerate(raw_boxes)
    ]
    return {"t": float(payload.get("t", t)), "mode": eff_mode, "boxes": boxes}


def track_blur_region(
    video_path: str | Path,
    region: BlurRegion,
    *,
    anchor_t: float,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float | None = None,
) -> tuple[BlurRegion, dict[str, Any]]:
    """Run native macOS Vision tracker to populate BlurRegion.track_keyframes across [start_s, end_s]."""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"视频文件不存在: {vp}")
    raw_mode = region.track_mode
    if raw_mode in ("auto", "animal", "object"):
        mode = "object"
    elif raw_mode in ("face", "person"):
        mode = raw_mode
    else:
        mode = "object"
    bin_path = _ensure_tracker_binary()
    if bin_path is None:
        raise RuntimeError("无法编译或找到 macOS Vision 目标追踪器 (swiftc)")

    s_start = max(0.0, float(start_s))
    s_end = float(end_s) if (end_s is not None and end_s > s_start) else 0.0
    if sample_fps is None:
        span_len = max(1.0, (s_end - s_start) if s_end > s_start else 30.0)
        eff_fps = 12.0 if span_len <= 90.0 else (10.0 if span_len <= 300.0 else 6.0)
    else:
        eff_fps = max(2.0, min(24.0, float(sample_fps)))

    cmd = [
        str(bin_path),
        str(vp),
        mode,
        f"{max(0.0, float(anchor_t)):.3f}",
        f"{float(region.x):.4f}",
        f"{float(region.y):.4f}",
        f"{float(region.w):.4f}",
        f"{float(region.h):.4f}",
        f"{s_start:.3f}",
        f"{s_end:.3f}",
        f"{eff_fps:.2f}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "tracker failed").strip()
        raise RuntimeError(f"目标追踪失败: {err[-300:]}")

    try:
        payload = json.loads((res.stdout or "{}").strip().splitlines()[-1])
    except Exception as exc:
        raise RuntimeError(f"目标追踪输出解析失败: {exc}")

    if not payload.get("ok"):
        raise RuntimeError(f"目标追踪失败: {payload.get('error') or 'unknown error'}")

    keyframes = _smooth_and_prune_keyframes(payload.get("keyframes") or [])
    if not keyframes:
        keyframes = [
            BlurTrackKeyframe(
                t=round(float(anchor_t), 3),
                x=round(float(region.x), 4),
                y=round(float(region.y), 4),
                w=round(float(region.w), 4),
                h=round(float(region.h), 4),
                visible=True,
            )
        ]

    updated = region.model_copy(
        update={
            "track_mode": mode,
            "track_anchor_t": round(float(anchor_t), 3),
            "track_keyframes": keyframes,
        }
    )
    meta = {
        "mode": mode,
        "detected_initial": bool(payload.get("detected_initial", False)),
        "frames_processed": int(payload.get("frames_processed", len(keyframes))),
        "keyframe_count": len(keyframes),
        "sample_fps": eff_fps,
    }
    return updated, meta
