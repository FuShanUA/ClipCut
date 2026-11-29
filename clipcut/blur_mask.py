from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .blur_tracker import interpolate_blur_region_at_time, transform_polygon_points
from .models import BlurEffectStyle, BlurRegion, BlurShape, BlurTrackKeyframe, BlurTrackMode

if TYPE_CHECKING:
    from .models import ClipItem, ProjectManifest

VALID_BLUR_EFFECTS: tuple[BlurEffectStyle, ...] = (
    "frosted_light",
    "frosted_dark",
    "gaussian",
    "soft_mosaic",
    "mosaic",
    "solid_dark",
)
VALID_BLUR_SHAPES: tuple[BlurShape, ...] = (
    "rect",
    "circle",
    "ellipse",
    "polygon",
)
VALID_BLUR_TRACK_MODES: tuple[BlurTrackMode, ...] = (
    "static",
    "object",
    "face",
    "person",
    "auto",
    "animal",
)
MIN_BLUR_RATIO = 0.02


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def sanitize_blur_region(region: BlurRegion, idx: int = 0) -> BlurRegion:
    """Clamp normalized blur region coordinates, shape, polygon vertices, tracking, effect, and strength."""
    mr = MIN_BLUR_RATIO
    shape: BlurShape = region.shape if region.shape in VALID_BLUR_SHAPES else "rect"
    track_mode: BlurTrackMode = (
        region.track_mode if region.track_mode in VALID_BLUR_TRACK_MODES else "static"
    )

    clean_points: list[list[float]] = []
    if shape == "polygon" and region.points:
        for pt in list(region.points)[:64]:
            if len(pt) >= 2:
                clean_points.append(
                    [round(_clamp(pt[0], 0.0, 1.0), 4), round(_clamp(pt[1], 0.0, 1.0), 4)]
                )

    if shape == "polygon" and len(clean_points) >= 3:
        xs = [p[0] for p in clean_points]
        ys = [p[1] for p in clean_points]
        sx = _clamp(min(xs), 0.0, 1.0 - mr)
        sy = _clamp(min(ys), 0.0, 1.0 - mr)
        sw = _clamp(max(xs) - sx, mr, 1.0 - sx)
        sh = _clamp(max(ys) - sy, mr, 1.0 - sy)
    else:
        sx = _clamp(region.x, 0.0, 1.0 - mr)
        sy = _clamp(region.y, 0.0, 1.0 - mr)
        sw = _clamp(region.w, mr, 1.0 - sx)
        sh = _clamp(region.h, mr, 1.0 - sy)

    effect: BlurEffectStyle = (
        region.effect if region.effect in VALID_BLUR_EFFECTS else "frosted_light"
    )
    strength = max(10, min(100, int(round(float(region.strength)))))
    rid = (region.region_id or "").strip() or f"blur_{idx + 1:02d}"

    anchor_t = (
        round(max(0.0, float(region.track_anchor_t)), 3)
        if region.track_anchor_t is not None
        else None
    )
    avoid_sub_y = (
        round(_clamp(float(region.avoid_subtitle_y), 0.30, 0.99), 4)
        if region.avoid_subtitle_y is not None
        else None
    )

    clean_kfs: list[BlurTrackKeyframe] = []
    if region.track_keyframes:
        for kf in sorted(region.track_keyframes, key=lambda item: float(item.t)):
            kx = _clamp(kf.x, 0.0, 1.0 - mr)
            ky = _clamp(kf.y, 0.0, 1.0 - mr)
            kw = _clamp(kf.w, mr, 1.0 - kx)
            kh = _clamp(kf.h, mr, 1.0 - ky)
            clean_kfs.append(
                BlurTrackKeyframe(
                    t=round(max(0.0, float(kf.t)), 3),
                    x=round(kx, 4),
                    y=round(ky, 4),
                    w=round(kw, 4),
                    h=round(kh, 4),
                    visible=bool(kf.visible),
                )
            )

    return BlurRegion(
        region_id=rid,
        enabled=bool(region.enabled),
        x=round(sx, 4),
        y=round(sy, 4),
        w=round(sw, 4),
        h=round(sh, 4),
        effect=effect,
        strength=strength,
        shape=shape,
        points=clean_points,
        track_mode=track_mode,
        track_anchor_t=anchor_t,
        track_keyframes=clean_kfs,
        avoid_subtitle_y=avoid_sub_y,
    )


def resolve_effective_blur_regions(
    manifest: ProjectManifest,
    clip: ClipItem | None = None,
) -> list[BlurRegion]:
    """Resolve active fixed or tracked blur regions for a clip or project ([] = none)."""
    if clip is not None and clip.blur_override is not None:
        ov = clip.blur_override
        if ov.mode == "none":
            return []
        if ov.mode == "custom":
            return [
                sanitize_blur_region(r, idx)
                for idx, r in enumerate(ov.regions)
                if r.enabled
            ]
    if manifest.blur_mask.enabled:
        return [
            sanitize_blur_region(r, idx)
            for idx, r in enumerate(manifest.blur_mask.regions)
            if r.enabled
        ]
    return []


def blur_hash_payload(regions: list[BlurRegion] | None) -> list[dict[str, Any]] | None:
    """Return canonical list for render-hash calculation or None when empty (preserves legacy rect payload)."""
    if not regions:
        return None
    items: list[dict[str, Any]] = []
    for r in regions:
        if not r.enabled:
            continue
        item: dict[str, Any] = {
            "x": round(float(r.x), 4),
            "y": round(float(r.y), 4),
            "w": round(float(r.w), 4),
            "h": round(float(r.h), 4),
            "effect": str(r.effect),
            "strength": int(r.strength),
        }
        if r.shape != "rect":
            item["shape"] = str(r.shape)
        if r.shape == "polygon" and r.points:
            item["points"] = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in r.points if len(p) >= 2]
        if r.track_mode != "static":
            item["track_mode"] = str(r.track_mode)
        if r.avoid_subtitle_y is not None:
            item["avoid_subtitle_y"] = round(float(r.avoid_subtitle_y), 4)
        if r.track_keyframes:
            kf_raw = [
                [
                    round(float(k.t), 3),
                    round(float(k.x), 4),
                    round(float(k.y), 4),
                    round(float(k.w), 4),
                    round(float(k.h), 4),
                    1 if k.visible else 0,
                ]
                for k in r.track_keyframes
            ]
            item["track_kf_sha"] = hashlib.sha256(
                json.dumps(kf_raw, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:12]
        items.append(item)
    return items or None


def _box_to_pixels(
    bx: float,
    by: float,
    bw: float,
    bh: float,
    video_w: int,
    video_h: int,
) -> tuple[int, int, int, int]:
    vw = max(16, int(video_w) & ~1)
    vh = max(16, int(video_h) & ~1)
    sx = _clamp(bx, 0.0, 1.0 - MIN_BLUR_RATIO)
    sy = _clamp(by, 0.0, 1.0 - MIN_BLUR_RATIO)
    sw = _clamp(bw, MIN_BLUR_RATIO, 1.0 - sx)
    sh = _clamp(bh, MIN_BLUR_RATIO, 1.0 - sy)
    px = max(0, min(vw - 16, int(round(sx * vw)) & ~1))
    py = max(0, min(vh - 16, int(round(sy * vh)) & ~1))
    pw = max(16, min(vw - px, (int(round(sw * vw)) + 1) & ~1))
    ph = max(16, min(vh - py, (int(round(sh * vh)) + 1) & ~1))
    return px, py, pw, ph


def blur_region_to_pixels(
    region: BlurRegion,
    video_w: int,
    video_h: int,
) -> tuple[int, int, int, int]:
    """Convert normalized BlurRegion to even-aligned pixel bounds (px, py, pw, ph)."""
    sr = sanitize_blur_region(region)
    return _box_to_pixels(sr.x, sr.y, sr.w, sr.h, video_w, video_h)


def render_shape_mask_pil(
    shape: BlurShape,
    pw: int,
    ph: int,
    *,
    points: list[list[float]] | None = None,
    anchor_box: tuple[float, float, float, float] | None = None,
    cur_box: tuple[float, float, float, float] | None = None,
    feather: float = 0.8,
) -> Image.Image:
    """Render an antialiased grayscale ('L') mask for rect/circle/ellipse/polygon inside (pw, ph)."""
    pw = max(2, int(pw))
    ph = max(2, int(ph))
    if shape == "rect":
        return Image.new("L", (pw, ph), 255)

    # 2x supersampling for clean edges
    ss = 2
    sw, sh = pw * ss, ph * ss
    hi = Image.new("L", (sw, sh), 0)
    draw = ImageDraw.Draw(hi)

    if shape == "circle":
        diam = max(4, min(sw, sh) - 2)
        cx0 = (sw - diam) // 2
        cy0 = (sh - diam) // 2
        draw.ellipse([cx0, cy0, cx0 + diam, cy0 + diam], fill=255)
    elif shape == "ellipse":
        draw.ellipse([1, 1, max(2, sw - 2), max(2, sh - 2)], fill=255)
    elif shape == "polygon" and points and len(points) >= 3:
        mapped_pts = points
        if cur_box is not None:
            src_b = anchor_box if anchor_box is not None else cur_box
            if src_b != cur_box:
                mapped_pts = transform_polygon_points(points, src_b, cur_box)
            bx, by, bw, bh = cur_box
        else:
            bx, by, bw, bh = (0.0, 0.0, 1.0, 1.0)
        bw = max(1e-4, float(bw))
        bh = max(1e-4, float(bh))
        px_pts = [
            (
                _clamp(((float(pt[0]) - bx) / bw) * sw, 0.0, float(sw - 1)),
                _clamp(((float(pt[1]) - by) / bh) * sh, 0.0, float(sh - 1)),
            )
            for pt in mapped_pts
            if len(pt) >= 2
        ]
        if len(px_pts) >= 3:
            draw.polygon(px_pts, fill=255)
        else:
            draw.ellipse([1, 1, max(2, sw - 2), max(2, sh - 2)], fill=255)
    else:
        draw.ellipse([1, 1, max(2, sw - 2), max(2, sh - 2)], fill=255)

    mask = hi.resize((pw, ph), Image.Resampling.LANCZOS)
    if feather > 0 and min(pw, ph) >= 12:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=min(1.5, float(feather))))
    return mask


def _apply_subtitle_cutoff_to_mask(
    mask: Image.Image,
    py: int,
    video_h: int,
    avoid_subtitle_y: float | None,
    *,
    fade_px: int = 6,
) -> Image.Image:
    """Zero out grayscale mask alpha rows at or below avoid_subtitle_y * video_h with a soft edge."""
    if avoid_subtitle_y is None or video_h <= 0:
        return mask
    mw, mh = mask.size
    cut_y_global = int(round(float(avoid_subtitle_y) * float(video_h)))
    local_cut = cut_y_global - int(py)
    if local_cut >= mh:
        return mask
    if local_cut <= 0:
        return Image.new("L", (mw, mh), 0)

    ramp_strip = Image.new("L", (1, mh), 0)
    fpx = max(0, min(int(fade_px), local_cut))
    ramp_start = local_cut - fpx
    for y in range(mh):
        if y < ramp_start:
            ramp_strip.putpixel((0, y), 255)
        elif y < local_cut and fpx > 0:
            alpha = int(round(255.0 * float(local_cut - y) / float(fpx + 1)))
            ramp_strip.putpixel((0, y), max(0, min(255, alpha)))
        else:
            ramp_strip.putpixel((0, y), 0)
    ramp_2d = ramp_strip.resize((mw, mh), Image.Resampling.NEAREST)
    return ImageChops.darker(mask, ramp_2d)


def _escape_movie_filter_path(path: Path) -> str:
    raw = str(path.resolve())
    return (
        raw.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _create_static_shape_mask_png(
    mask_dir: Path,
    region: BlurRegion,
    pw: int,
    ph: int,
    *,
    py: int = 0,
    video_h: int = 0,
) -> Path:
    mask_dir.mkdir(parents=True, exist_ok=True)
    key_obj = {
        "shape": region.shape,
        "pw": pw,
        "ph": ph,
        "py": py if region.avoid_subtitle_y is not None else 0,
        "vh": video_h if region.avoid_subtitle_y is not None else 0,
        "avoid_subtitle_y": region.avoid_subtitle_y,
        "box": [round(region.x, 4), round(region.y, 4), round(region.w, 4), round(region.h, 4)],
        "points": region.points if region.shape == "polygon" else [],
    }
    sha = hashlib.sha256(json.dumps(key_obj, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    out_png = mask_dir / f"mask_static_{sha}.png"
    if not out_png.is_file():
        cur_box = (region.x, region.y, region.w, region.h)
        mask_img = render_shape_mask_pil(
            region.shape,
            pw,
            ph,
            points=region.points,
            anchor_box=cur_box,
            cur_box=cur_box,
        )
        if region.avoid_subtitle_y is not None and video_h > 0:
            mask_img = _apply_subtitle_cutoff_to_mask(
                mask_img,
                py,
                video_h,
                region.avoid_subtitle_y,
                fade_px=6,
            )
        mask_img.save(out_png, format="PNG")
    return out_png


def _compute_dynamic_union_and_video(
    mask_dir: Path,
    region: BlurRegion,
    video_w: int,
    video_h: int,
    span_start: float,
    span_end: float,
    mask_fps: float = 15.0,
) -> tuple[int, int, int, int, Path] | None:
    """Build compact grayscale mask video covering the tracked path in [span_start, span_end]."""
    s0 = max(0.0, float(span_start))
    s1 = max(s0 + 0.1, float(span_end))
    fps = max(4.0, min(30.0, float(mask_fps)))
    n_frames = max(2, int(round((s1 - s0) * fps)) + 1)
    samples: list[tuple[float, float, float, float, bool]] = []
    vis_boxes: list[tuple[int, int, int, int]] = []

    for i in range(n_frames):
        tk = s0 + (i / fps)
        bx, by, bw, bh, vis = interpolate_blur_region_at_time(region, tk)
        samples.append((bx, by, bw, bh, vis))
        if vis:
            vis_boxes.append(_box_to_pixels(bx, by, bw, bh, video_w, video_h))

    if not vis_boxes:
        return None

    vw = max(16, int(video_w) & ~1)
    vh = max(16, int(video_h) & ~1)
    ux = max(0, min(b[0] for b in vis_boxes) & ~1)
    uy = max(0, min(b[1] for b in vis_boxes) & ~1)
    ux1 = min(vw, max(b[0] + b[2] for b in vis_boxes))
    uy1 = min(vh, max(b[1] + b[3] for b in vis_boxes))
    uw = max(16, min(vw - ux, (ux1 - ux + 1) & ~1))
    uh = max(16, min(vh - uy, (uy1 - uy + 1) & ~1))

    # Downscale mask video canvas (<= 320px max side) for blazing fast encode & filter scaling
    scale = min(1.0, 320.0 / float(max(uw, uh)))
    mw = max(16, min(uw, (int(round(uw * scale)) + 1) & ~1))
    mh = max(16, min(uh, (int(round(uh * scale)) + 1) & ~1))
    sx_ratio = mw / float(uw)
    sy_ratio = mh / float(uh)

    anchor_box = (float(region.x), float(region.y), float(region.w), float(region.h))
    key_obj = {
        "v": 2,
        "shape": region.shape,
        "points": region.points if region.shape == "polygon" else [],
        "anchor_box": anchor_box,
        "avoid_subtitle_y": region.avoid_subtitle_y,
        "ux": ux,
        "uy": uy,
        "uw": uw,
        "uh": uh,
        "s0": round(s0, 3),
        "s1": round(s1, 3),
        "fps": fps,
        "kf": [
            [round(k.t, 3), round(k.x, 4), round(k.y, 4), round(k.w, 4), round(k.h, 4), 1 if k.visible else 0]
            for k in (region.track_keyframes or [])
        ],
    }
    sha = hashlib.sha256(json.dumps(key_obj, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    mask_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = mask_dir / f"mask_dyn_{sha}.mp4"

    if not out_mp4.is_file():
        buf = bytearray()
        empty_frame = bytes(mw * mh)
        local_cut_m: int | None = None
        if region.avoid_subtitle_y is not None:
            local_cut_m = int(round((float(region.avoid_subtitle_y) * float(vh) - float(uy)) * sy_ratio))
        for bx, by, bw, bh, vis in samples:
            if not vis:
                buf.extend(empty_frame)
                continue
            px, py, pw, ph = _box_to_pixels(bx, by, bw, bh, vw, vh)
            lx = max(0, min(mw - 2, int(round((px - ux) * sx_ratio))))
            ly = max(0, min(mh - 2, int(round((py - uy) * sy_ratio))))
            lw = max(2, min(mw - lx, int(round(pw * sx_ratio))))
            lh = max(2, min(mh - ly, int(round(ph * sy_ratio))))
            patch_mask = render_shape_mask_pil(
                region.shape,
                lw,
                lh,
                points=region.points,
                anchor_box=anchor_box,
                cur_box=(bx, by, bw, bh),
                feather=0.8,
            )
            frame_img = Image.new("L", (mw, mh), 0)
            frame_img.paste(patch_mask, (lx, ly))
            if local_cut_m is not None:
                frame_img = _apply_subtitle_cutoff_to_mask(
                    frame_img,
                    0,
                    mh,
                    float(local_cut_m) / float(mh),
                    fade_px=max(2, int(round(6.0 * sy_ratio))),
                )
            buf.extend(frame_img.tobytes())

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{mw}x{mh}",
            "-r",
            f"{fps:.2f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-color_range",
            "pc",
            "-pix_fmt",
            "yuvj420p",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, input=bytes(buf), capture_output=True, timeout=60)
        if res.returncode != 0 or not out_mp4.is_file():
            err_txt = (res.stderr or b"").decode("utf-8", errors="ignore")
            raise RuntimeError(f"动态遮蔽蒙版生成失败: {err_txt[-240:]}")

    return ux, uy, uw, uh, out_mp4


def _build_effect_filter_body(
    crop_part: str,
    effect: BlurEffectStyle,
    pw: int,
    ph: int,
    strength: int,
) -> str:
    norm = strength / 100.0
    min_dim = min(pw, ph)
    sigma = round(max(2.0, min(48.0, min_dim * 0.6, 4.0 + norm * 36.0)), 1)
    grain = max(2, min(12, int(round(3 + norm * 6))))
    block = max(6, int(round(6 + norm * 24)))
    mw = max(4, min(pw, (max(4, pw // block) + 1) & ~1))
    mh = max(4, min(ph, (max(4, ph // block) + 1) & ~1))
    lr = max(1, min(8, (min_dim // 4) - 1))
    cr = max(1, min(4, (min_dim // 8) - 1))

    if effect == "solid_dark":
        return f"{crop_part},drawbox=x=0:y=0:w=iw:h=ih:color=0x0B0F18@1.0:t=fill"
    if effect == "gaussian":
        return f"{crop_part},gblur=sigma={sigma}"
    if effect == "frosted_light":
        return (
            f"{crop_part},gblur=sigma={sigma},"
            f"drawbox=x=0:y=0:w=iw:h=ih:color=white@0.22:t=fill,"
            f"noise=alls={grain}:allf=u"
        )
    if effect == "frosted_dark":
        return (
            f"{crop_part},gblur=sigma={sigma},"
            f"drawbox=x=0:y=0:w=iw:h=ih:color=0x0B0F18@0.38:t=fill,"
            f"noise=alls={grain}:allf=u"
        )
    if effect == "mosaic":
        return (
            f"{crop_part},scale=w={mw}:h={mh}:flags=area,"
            f"scale=w={pw}:h={ph}:flags=neighbor"
        )
    return (
        f"{crop_part},scale=w={mw}:h={mh}:flags=area,"
        f"scale=w={pw}:h={ph}:flags=neighbor,"
        f"boxblur=luma_radius={lr}:luma_power=2:chroma_radius={cr}:chroma_power=1"
    )


def build_static_blur_filter_chain(
    in_label: str,
    out_label: str,
    regions: list[BlurRegion],
    video_w: int,
    video_h: int,
    *,
    work_dir: Path | None = None,
    span_start: float = 0.0,
    span_end: float | None = None,
    pts_offset: float = 0.0,
    mask_fps: float = 15.0,
) -> str:
    """Build chained FFmpeg filters for static/shaped/tracked frosted/blur/mosaic/solid masks."""
    active = [sanitize_blur_region(r, i) for i, r in enumerate(regions) if r.enabled]
    if not active:
        return ""

    mask_dir = work_dir or (Path(tempfile.gettempdir()) / "clipcut_blur_masks")

    # Plan each region so invisible dynamic tracks for this span can be omitted cleanly
    planned: list[tuple[BlurRegion, str, Any]] = []
    for region in active:
        is_dynamic = region.track_mode != "static" and len(region.track_keyframes) > 0
        if is_dynamic:
            eff_end = (
                float(span_end)
                if (span_end is not None and span_end > span_start)
                else max(float(span_start) + 0.5, float(region.track_keyframes[-1].t) + 0.5)
            )
            dyn = _compute_dynamic_union_and_video(
                mask_dir,
                region,
                video_w,
                video_h,
                span_start,
                eff_end,
                mask_fps=mask_fps,
            )
            if dyn is None:
                continue
            planned.append((region, "dynamic", dyn))
        elif region.shape == "rect":
            px, py, pw, ph = blur_region_to_pixels(region, video_w, video_h)
            if region.avoid_subtitle_y is not None:
                safe_y = int(round(float(region.avoid_subtitle_y) * float(video_h))) & ~1
                if py >= safe_y or safe_y <= 4:
                    continue
                if py + ph > safe_y:
                    rem_h = safe_y - py
                    if rem_h >= 16:
                        ph = rem_h & ~1
                        planned.append((region, "static_rect", (px, py, pw, ph)))
                    else:
                        png_path = _create_static_shape_mask_png(
                            mask_dir, region, pw, ph, py=py, video_h=video_h
                        )
                        planned.append((region, "static_shape", (px, py, pw, ph, png_path)))
                else:
                    planned.append((region, "static_rect", (px, py, pw, ph)))
            else:
                planned.append((region, "static_rect", (px, py, pw, ph)))
        else:
            px, py, pw, ph = blur_region_to_pixels(region, video_w, video_h)
            if region.avoid_subtitle_y is not None:
                safe_y = int(round(float(region.avoid_subtitle_y) * float(video_h)))
                if py >= safe_y:
                    continue
            png_path = _create_static_shape_mask_png(
                mask_dir, region, pw, ph, py=py, video_h=video_h
            )
            planned.append((region, "static_shape", (px, py, pw, ph, png_path)))

    if not planned:
        return ""

    stages: list[str] = [f"{in_label}format=yuv420p[sb_in]"]
    cur = "[sb_in]"
    for idx, (region, kind, info) in enumerate(planned):
        nxt = out_label if idx == len(planned) - 1 else f"[sb_o{idx}]"

        if kind == "static_rect":
            px, py, pw, ph = info
            if region.effect == "solid_dark":
                stages.append(
                    f"{cur}drawbox=x={px}:y={py}:w={pw}:h={ph}:color=0x0B0F18@1.0:t=fill{nxt}"
                )
                cur = nxt
                continue
            stages.append(f"{cur}split=2[sb_s{idx}][sb_p{idx}]")
            crop_part = f"[sb_p{idx}]crop=w={pw}:h={ph}:x={px}:y={py}"
            fx = _build_effect_filter_body(crop_part, region.effect, pw, ph, region.strength)
            stages.append(f"{fx}[sb_b{idx}]")
            stages.append(f"[sb_s{idx}][sb_b{idx}]overlay=x={px}:y={py}{nxt}")
            cur = nxt
            continue

        if kind == "static_shape":
            px, py, pw, ph, png_path = info
            stages.append(f"{cur}split=2[sb_s{idx}][sb_p{idx}]")
            crop_part = f"[sb_p{idx}]crop=w={pw}:h={ph}:x={px}:y={py}"
            fx = _build_effect_filter_body(crop_part, region.effect, pw, ph, region.strength)
            stages.append(f"{fx},format=yuva420p[sb_fx{idx}]")
            esc = _escape_movie_filter_path(png_path)
            stages.append(f"movie='{esc}',format=gray[sb_m{idx}]")
            stages.append(f"[sb_fx{idx}][sb_m{idx}]alphamerge=eof_action=repeat[sb_b{idx}]")
            stages.append(f"[sb_s{idx}][sb_b{idx}]overlay=x={px}:y={py}:eof_action=repeat{nxt}")
            cur = nxt
            continue

        # dynamic tracked region
        ux, uy, uw, uh, mp4_path = info
        stages.append(f"{cur}split=2[sb_s{idx}][sb_p{idx}]")
        crop_part = f"[sb_p{idx}]crop=w={uw}:h={uh}:x={ux}:y={uy}"
        fx = _build_effect_filter_body(crop_part, region.effect, uw, uh, region.strength)
        stages.append(f"{fx},format=yuva420p[sb_fx{idx}]")
        esc = _escape_movie_filter_path(mp4_path)
        pts_shift = f",setpts=PTS+{pts_offset:.6f}/TB" if abs(pts_offset) > 1e-4 else ""
        stages.append(
            f"movie='{esc}'{pts_shift},scale=w={uw}:h={uh}:flags=bilinear,format=gray,"
            f"lut=y='if(lt(val,12),0,if(gt(val,244),255,val))'[sb_m{idx}]"
        )
        stages.append(f"[sb_fx{idx}][sb_m{idx}]alphamerge=eof_action=repeat[sb_b{idx}]")
        stages.append(f"[sb_s{idx}][sb_b{idx}]overlay=x={ux}:y={uy}:eof_action=repeat{nxt}")
        cur = nxt

    return ";".join(stages)


def apply_static_blur_to_pil_image(
    frame_img: Image.Image,
    regions: list[BlurRegion] | None,
    *,
    timestamp_s: float | None = None,
) -> Image.Image:
    """Apply fixed or tracked shaped blur/frosted/mosaic/solid effects to a PIL image in source coords."""
    active = [sanitize_blur_region(r, i) for i, r in enumerate(regions or []) if r.enabled]
    if not active:
        return frame_img
    orig_mode = frame_img.mode
    orig_w, orig_h = frame_img.size
    if orig_w < 16 or orig_h < 16:
        return frame_img

    out = frame_img.convert("RGBA").copy()
    for region in active:
        if region.track_mode != "static" and region.track_keyframes and timestamp_s is not None:
            bx, by, bw, bh, visible = interpolate_blur_region_at_time(region, timestamp_s)
            if not visible:
                continue
        else:
            bx, by, bw, bh = region.x, region.y, region.w, region.h

        px, py, pw, ph = _box_to_pixels(bx, by, bw, bh, orig_w, orig_h)
        rx1 = min(orig_w, px + pw)
        ry1 = min(orig_h, py + ph)
        if region.avoid_subtitle_y is not None and region.shape == "rect":
            safe_cut = int(round(float(region.avoid_subtitle_y) * float(orig_h)))
            ry1 = min(ry1, safe_cut)
        if rx1 <= px or ry1 <= py:
            continue
        rw, rh = rx1 - px, ry1 - py
        norm = region.strength / 100.0
        radius = max(2.0, min(48.0, min(rw, rh) * 0.6, 4.0 + norm * 32.0))

        if region.effect == "solid_dark":
            patch = Image.new("RGBA", (rw, rh), (11, 15, 24, 255))
        else:
            patch = out.crop((px, py, rx1, ry1))
            if region.effect == "gaussian":
                patch = patch.filter(ImageFilter.GaussianBlur(radius=radius))
            elif region.effect == "frosted_light":
                patch = patch.filter(ImageFilter.GaussianBlur(radius=radius))
                veil = Image.new("RGBA", (rw, rh), (255, 255, 255, 56))
                patch = Image.alpha_composite(patch, veil)
            elif region.effect == "frosted_dark":
                patch = patch.filter(ImageFilter.GaussianBlur(radius=radius))
                veil = Image.new("RGBA", (rw, rh), (11, 15, 24, 98))
                patch = Image.alpha_composite(patch, veil)
            elif region.effect == "mosaic":
                block = max(6, int(round(6 + norm * 24)))
                mw = max(2, rw // block)
                mh = max(2, rh // block)
                patch = patch.resize((mw, mh), Image.Resampling.BILINEAR).resize(
                    (rw, rh), Image.Resampling.NEAREST
                )
            else:  # soft_mosaic
                block = max(6, int(round(6 + norm * 24)))
                mw = max(2, rw // block)
                mh = max(2, rh // block)
                patch = patch.resize((mw, mh), Image.Resampling.BILINEAR).resize(
                    (rw, rh), Image.Resampling.NEAREST
                )
                box_r = max(1, min(8, min(rw, rh) // 6))
                patch = patch.filter(ImageFilter.BoxBlur(radius=box_r))

        if region.shape == "rect":
            out.paste(patch, (px, py))
        else:
            mask = render_shape_mask_pil(
                region.shape,
                rw,
                rh,
                points=region.points,
                anchor_box=(region.x, region.y, region.w, region.h),
                cur_box=(bx, by, bw, bh),
            )
            if region.avoid_subtitle_y is not None:
                mask = _apply_subtitle_cutoff_to_mask(
                    mask,
                    py,
                    orig_h,
                    region.avoid_subtitle_y,
                    fade_px=6,
                )
            out.paste(patch, (px, py), mask)

    return out if orig_mode == "RGBA" else out.convert(orig_mode)
