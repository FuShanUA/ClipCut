from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageChops
import pytest

from clipcut.api.server import app
import clipcut.api.server as srv
from clipcut.blur_mask import (
    VALID_BLUR_EFFECTS,
    VALID_BLUR_SHAPES,
    apply_static_blur_to_pil_image,
    blur_hash_payload,
    build_static_blur_filter_chain,
    resolve_effective_blur_regions,
    sanitize_blur_region,
)
from clipcut.blur_tracker import interpolate_blur_region_at_time, track_blur_region
from clipcut.crop import crop_vf_expr, resolve_effective_crop
from clipcut.models import (
    BlurMaskConfig,
    BlurRegion,
    BlurTrackKeyframe,
    ClipBlurOverride,
    ClipItem,
    CropConfig,
    MediaSource,
    ProjectManifest,
    RemixConfig,
    RemixItem,
    Utterance,
    VideoMetadata,
)
from clipcut.pipeline.content_filter import compute_clean_cut_render_hash, sync_all_render_hashes
from clipcut.pipeline.verify_and_plan import (
    compute_clip_render_hash,
    compute_compilation_render_hash,
    compute_remix_render_hash,
)
from clipcut.receipts import ProjectStore
from clipcut.render.renderer import (
    _probe_video_wh,
    _render_clean_cut,
    _render_compilation,
    _render_remix,
    _render_single_clip,
)

client = TestClient(app)


def _make_manifest(tmp_path: Path, video_path: Path | None = None) -> ProjectManifest:
    vpath = str(video_path) if video_path is not None else "fake.mp4"
    return ProjectManifest(
        project_id="test-blur-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video=vpath,
            analysis_video=vpath,
            output_dir=str(tmp_path / "out"),
            duration_s=2.5,
            width=640,
            height=360,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="Blur Mask Test Video",
            channel="TestCh",
            channel_zh="测试频道",
            guest_zh="嘉宾",
            original_theme_zh="画面遮蔽测试",
            published_date="2026-11-28",
            metadata_source="manual",
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=0.8, zh="第一句", en="First"),
            Utterance(id=1, start_s=0.8, end_s=1.6, zh="第二句", en="Second"),
            Utterance(id=2, start_s=1.6, end_s=2.4, zh="第三句", en="Third"),
        ],
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="切片一",
                slug="clip1",
                start_utt=0,
                end_utt=0,
                start_s=0.0,
                end_s=0.8,
            ),
            ClipItem(
                clip_id="c2",
                index=2,
                enabled=True,
                title="切片二",
                slug="clip2",
                start_utt=1,
                end_utt=1,
                start_s=0.8,
                end_s=1.6,
            ),
            ClipItem(
                clip_id="c3",
                index=3,
                enabled=True,
                title="切片三",
                slug="clip3",
                start_utt=2,
                end_utt=2,
                start_s=1.6,
                end_s=2.4,
            ),
        ],
        remix=RemixConfig(
            enabled=True,
            title="遮蔽混剪",
            card_mode="none",
            enable_bgm=False,
            enable_sfx=False,
            items=[
                RemixItem(
                    remix_id="r1",
                    order=1,
                    enabled=True,
                    source_clip_id="c1",
                    start_utt=0,
                    end_utt=0,
                    start_s=0.0,
                    end_s=0.8,
                )
            ],
        ),
    )


def _synth_mp4(path: Path, width: int = 640, height: int = 360, duration: float = 2.5) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate=30:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_blur_region_sanitize_precedence_and_filter_chain(tmp_path: Path):
    r = sanitize_blur_region(
        BlurRegion(region_id="", x=-0.5, y=0.99, w=2.0, h=0.001, strength=500),
        idx=2,
    )
    assert r.region_id == "blur_03"
    assert 0.0 <= r.x <= 0.98
    assert 0.0 <= r.y <= 0.98
    assert r.w >= 0.02 and r.x + r.w <= 1.0001
    assert r.h >= 0.02 and r.y + r.h <= 1.0001
    assert r.strength == 100

    m = _make_manifest(tmp_path)
    assert resolve_effective_blur_regions(m) == []
    assert resolve_effective_blur_regions(m, m.clips[0]) == []

    m.blur_mask = BlurMaskConfig(
        enabled=True,
        regions=[
            BlurRegion(region_id="b1", x=0.05, y=0.78, w=0.9, h=0.18, effect="frosted_light", strength=60),
            BlurRegion(region_id="b2", enabled=False, x=0.1, y=0.1, w=0.2, h=0.2, effect="mosaic"),
        ],
    )
    assert len(resolve_effective_blur_regions(m)) == 1
    assert len(resolve_effective_blur_regions(m, m.clips[0])) == 1

    m.clips[1].blur_override = ClipBlurOverride(mode="none")
    assert resolve_effective_blur_regions(m, m.clips[1]) == []

    m.clips[2].blur_override = ClipBlurOverride(
        mode="custom",
        regions=[BlurRegion(region_id="c3_b", x=0.75, y=0.05, w=0.2, h=0.1, effect="gaussian", strength=80)],
    )
    eff2 = resolve_effective_blur_regions(m, m.clips[2])
    assert len(eff2) == 1 and eff2[0].effect == "gaussian"

    # Multi-region + small 16x16 box filter chain syntax
    chain = build_static_blur_filter_chain(
        "[0:v]",
        "[vsb]",
        [
            BlurRegion(region_id="s1", x=0.0, y=0.0, w=0.02, h=0.04, effect="soft_mosaic", strength=70),
            BlurRegion(region_id="s2", x=0.1, y=0.7, w=0.8, h=0.2, effect="solid_dark", strength=60),
        ],
        640,
        360,
    )
    assert "[sb_in]" in chain and "[vsb]" in chain
    assert "drawbox=" in chain


def test_blur_render_hashes_backward_compatible_and_reactive(tmp_path: Path):
    m = _make_manifest(tmp_path)
    bare_c1 = compute_clip_render_hash(m.clips[0], m.source.render_video, [], "")
    assert compute_clip_render_hash(m.clips[0], m.source.render_video, [], "", blur_regions=[]) == bare_c1

    legacy_c1 = compute_clip_render_hash(m.clips[0], m.source.render_video, [], "", manifest=m)
    legacy_comp = compute_compilation_render_hash(m)
    legacy_rmx = compute_remix_render_hash(m)
    legacy_cc = compute_clean_cut_render_hash(m)

    assert compute_clip_render_hash(m.clips[0], m.source.render_video, [], "", blur_regions=[], manifest=m) == legacy_c1

    m.clips[1].blur_override = ClipBlurOverride(
        mode="custom",
        regions=[BlurRegion(region_id="b_c2", x=0.1, y=0.8, w=0.8, h=0.15, effect="mosaic", strength=50)],
    )
    m.clips[2].blur_override = ClipBlurOverride(mode="none")
    sync_all_render_hashes(m)
    c2_custom_hash = m.clips[1].render_hash
    c3_none_hash = m.clips[2].render_hash
    assert c3_none_hash == compute_clip_render_hash(m.clips[2], m.source.render_video, [], "", manifest=m)

    m.blur_mask = BlurMaskConfig(
        enabled=True,
        regions=[BlurRegion(region_id="g1", x=0.05, y=0.75, w=0.9, h=0.2, effect="frosted_dark", strength=70)],
    )
    sync_all_render_hashes(m)
    assert m.clips[0].render_hash != legacy_c1
    assert m.clips[1].render_hash == c2_custom_hash
    assert m.clips[2].render_hash == c3_none_hash
    assert m.compilation.render_hash != legacy_comp
    assert m.remix.render_hash != legacy_rmx
    assert m.clean_cut.render_hash != legacy_cc

    prev_c1 = m.clips[0].render_hash
    prev_cc = m.clean_cut.render_hash
    m.blur_mask.regions[0].effect = "frosted_light"
    sync_all_render_hashes(m)
    assert m.clips[0].render_hash != prev_c1
    assert m.clean_cut.render_hash != prev_cc
    assert m.clips[1].render_hash == c2_custom_hash


@pytest.mark.parametrize("effect", VALID_BLUR_EFFECTS)
def test_ffmpeg_all_blur_effects_render_single_clip(tmp_path: Path, effect):
    video = tmp_path / "src.mp4"
    _synth_mp4(video, 640, 360, 1.5)
    m = _make_manifest(tmp_path, video)
    reg = BlurRegion(region_id="b1", x=0.1, y=0.65, w=0.8, h=0.25, effect=effect, strength=70)
    out_mp4 = tmp_path / f"out_{effect}.mp4"
    ok, _, err = _render_single_clip(
        video,
        m.clips[0],
        out_mp4,
        fade_ms=25,
        use_vt=False,
        video_size=(640, 360),
        static_blur_regions=[reg],
    )
    assert ok, f"{effect} failed: {err}"
    assert out_mp4.exists() and out_mp4.stat().st_size > 1024
    assert _probe_video_wh(str(out_mp4), 0, 0) == (640, 360)


def test_ffmpeg_blur_with_crop_clean_cut_compilation_and_remix(tmp_path: Path, monkeypatch):
    video = tmp_path / "src.mp4"
    _synth_mp4(video, 640, 360, 2.5)
    m = _make_manifest(tmp_path, video)
    m.crop = CropConfig(enabled=True, x=0.0, y=0.0, w=1.0, h=0.8)
    m.blur_mask = BlurMaskConfig(
        enabled=True,
        regions=[BlurRegion(region_id="b1", x=0.1, y=0.55, w=0.8, h=0.2, effect="frosted_light", strength=65)],
    )
    m.clips[1].blur_override = ClipBlurOverride(mode="none")
    m.clips[2].blur_override = ClipBlurOverride(
        mode="custom",
        regions=[BlurRegion(region_id="b3", x=0.7, y=0.05, w=0.2, h=0.15, effect="solid_dark", strength=80)],
    )
    store = ProjectStore(tmp_path)
    store.save(m)

    # Combined blur + crop on single clip
    out_c1 = tmp_path / "out" / "c1_blur_crop.mp4"
    ok, _, err = _render_single_clip(
        video,
        m.clips[0],
        out_c1,
        fade_ms=25,
        use_vt=False,
        video_size=(640, 360),
        crop_vf=crop_vf_expr(resolve_effective_crop(m, m.clips[0]), 640, 360),
        static_blur_regions=resolve_effective_blur_regions(m, m.clips[0]),
    )
    assert ok, err
    assert _probe_video_wh(str(out_c1), 0, 0) == (640, 288)

    # Clean Cut with 0 cut segments + blur + crop
    m.clean_cut.enabled = True
    out_cc = _render_clean_cut(m, store, {"boundary": {"audio_fade_ms": 25}}, use_vt=False, run_id="t_cc", hero_pool=[])
    assert out_cc is not None and out_cc.exists()
    assert _probe_video_wh(str(out_cc), 0, 0) == (640, 288)

    # Compilation & Remix
    monkeypatch.setattr(
        "clipcut.render.renderer.resolve_navigation_settings",
        lambda _cfg=None: {
            "style": "none",
            "remix_style": "none",
            "compilation_style": "none",
            "screen_layout": "landscape",
            "color_scheme": "tiffany",
            "custom_accent": "#0ABAB5",
        },
    )
    out_comp = _render_compilation(m, store, {"boundary": {"audio_fade_ms": 25}}, use_vt=False, run_id="t_comp", hero_pool=[])
    assert out_comp is not None and out_comp.exists()
    assert _probe_video_wh(str(out_comp), 0, 0) == (640, 288)

    out_rmx = _render_remix(m, store, {"boundary": {"audio_fade_ms": 25}}, use_vt=False, run_id="t_rmx", hero_pool=[])
    assert out_rmx is not None and out_rmx.exists()
    assert _probe_video_wh(str(out_rmx), 0, 0) == (640, 288)


def test_pil_static_blur_all_effects():
    im = Image.new("RGB", (200, 100), (220, 40, 40))
    # Paint a bright vertical bar inside the target region so blur/mosaic measurably alters pixels
    for x in range(80, 120):
        for y in range(40, 90):
            im.putpixel((x, y), (255, 255, 255) if x % 4 < 2 else (10, 20, 220))

    for effect in VALID_BLUR_EFFECTS:
        reg = BlurRegion(region_id="p1", x=0.35, y=0.4, w=0.3, h=0.5, effect=effect, strength=70)
        out = apply_static_blur_to_pil_image(im, [reg])
        assert out.size == (200, 100)
        # Pixel outside masked region stays untouched
        assert out.getpixel((5, 5)) == (220, 40, 40)
        # Pixels inside masked region changed
        diffs = sum(
            1
            for x in range(75, 125)
            for y in range(45, 85)
            if out.getpixel((x, y)) != im.getpixel((x, y))
        )
        assert diffs > 50, f"{effect} did not alter region pixels"


def test_blur_mask_api_and_undo(tmp_path: Path, monkeypatch):
    store = ProjectStore(tmp_path)
    m = _make_manifest(tmp_path)
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)

    r1 = client.patch(
        f"/api/projects/{m.project_id}/blur-mask",
        json={
            "enabled": True,
            "regions": [
                {"region_id": "g1", "enabled": True, "x": 0.05, "y": 0.8, "w": 0.9, "h": 0.16, "effect": "frosted_dark", "strength": 75}
            ],
        },
    )
    assert r1.status_code == 200, r1.text
    m1 = r1.json()["manifest"]
    assert m1["blur_mask"]["enabled"] is True
    assert m1["blur_mask"]["regions"][0]["effect"] == "frosted_dark"

    r2 = client.patch(
        f"/api/projects/{m.project_id}/clips/c1",
        json={
            "blur_override": {
                "mode": "custom",
                "regions": [
                    {"region_id": "c1_b", "enabled": True, "x": 0.7, "y": 0.05, "w": 0.25, "h": 0.12, "effect": "soft_mosaic", "strength": 55}
                ],
            }
        },
    )
    assert r2.status_code == 200, r2.text
    c1 = next(c for c in r2.json()["manifest"]["clips"] if c["clip_id"] == "c1")
    assert c1["blur_override"]["mode"] == "custom"
    assert c1["blur_override"]["regions"][0]["effect"] == "soft_mosaic"

    r3 = client.post(f"/api/projects/{m.project_id}/undo")
    assert r3.status_code == 200, r3.text
    c1_undo = next(c for c in r3.json()["manifest"]["clips"] if c["clip_id"] == "c1")
    assert c1_undo["blur_override"] is None

    r4 = client.patch(
        f"/api/projects/{m.project_id}/clips/c2",
        json={"blur_override": {"mode": "none", "regions": []}},
    )
    assert r4.status_code == 200
    c2 = next(c for c in r4.json()["manifest"]["clips"] if c["clip_id"] == "c2")
    assert c2["blur_override"]["mode"] == "none"

    r5 = client.patch(
        f"/api/projects/{m.project_id}/clips/c2",
        json={"blur_override": {"mode": "inherit", "regions": []}},
    )
    assert r5.status_code == 200
    c2_inh = next(c for c in r5.json()["manifest"]["clips"] if c["clip_id"] == "c2")
    assert c2_inh["blur_override"] is None


def test_blur_shapes_and_tracking_hash_pil_and_interpolate():
    legacy_reg = BlurRegion(region_id="r0", x=0.1, y=0.7, w=0.8, h=0.2, effect="frosted_light", strength=60)
    legacy_payload = blur_hash_payload([legacy_reg])
    assert legacy_payload == [
        {"x": 0.1, "y": 0.7, "w": 0.8, "h": 0.2, "effect": "frosted_light", "strength": 60}
    ]

    poly_reg = sanitize_blur_region(
        BlurRegion(
            region_id="p1",
            shape="polygon",
            points=[[0.2, 0.2], [0.6, 0.2], [0.5, 0.6], [0.2, 0.5]],
            effect="solid_dark",
            strength=80,
        )
    )
    assert abs(poly_reg.x - 0.2) < 1e-4 and abs(poly_reg.y - 0.2) < 1e-4
    assert abs(poly_reg.w - 0.4) < 1e-4 and abs(poly_reg.h - 0.4) < 1e-4
    assert blur_hash_payload([poly_reg]) != legacy_payload

    # Non-rect PIL masks leave bbox corners untouched while modifying interior
    im = Image.new("RGB", (200, 200), (200, 40, 40))
    for shape in ("circle", "ellipse", "polygon"):
        reg = BlurRegion(
            region_id=f"sh_{shape}",
            x=0.2,
            y=0.2,
            w=0.6,
            h=0.6,
            effect="solid_dark",
            strength=80,
            shape=shape,
            points=[[0.5, 0.2], [0.8, 0.5], [0.5, 0.8], [0.2, 0.5]] if shape == "polygon" else [],
        )
        out = apply_static_blur_to_pil_image(im, [reg])
        assert out.getpixel((100, 100)) == (11, 15, 24), f"{shape} center not masked"
        assert out.getpixel((42, 42)) == (200, 40, 40), f"{shape} corner should remain unmasked"

    # Interpolation across visible and invisible spans
    tracked = BlurRegion(
        region_id="t1",
        x=0.1,
        y=0.1,
        w=0.2,
        h=0.2,
        effect="solid_dark",
        shape="circle",
        track_mode="face",
        track_keyframes=[
            BlurTrackKeyframe(t=0.0, x=0.1, y=0.1, w=0.2, h=0.2, visible=True),
            BlurTrackKeyframe(t=1.0, x=0.5, y=0.3, w=0.2, h=0.2, visible=True),
            BlurTrackKeyframe(t=2.0, x=0.5, y=0.3, w=0.2, h=0.2, visible=False),
        ],
    )
    ix, iy, _, _, vis = interpolate_blur_region_at_time(tracked, 0.5)
    assert vis is True and abs(ix - 0.3) < 0.01 and abs(iy - 0.2) < 0.01
    _, _, _, _, vis_off = interpolate_blur_region_at_time(tracked, 1.8)
    assert vis_off is False
    out_vis = apply_static_blur_to_pil_image(im, [tracked], timestamp_s=0.5)
    out_hide = apply_static_blur_to_pil_image(im, [tracked], timestamp_s=1.8)
    assert out_vis.getpixel((80, 60)) == (11, 15, 24)
    assert out_hide.getpixel((80, 60)) == (200, 40, 40)


@pytest.mark.parametrize("shape", ("circle", "ellipse", "polygon"))
def test_ffmpeg_blur_shapes_render_single_clip(tmp_path: Path, shape):
    video = tmp_path / "src.mp4"
    _synth_mp4(video, 640, 360, 1.2)
    m = _make_manifest(tmp_path, video)
    reg = BlurRegion(
        region_id=f"b_{shape}",
        x=0.3,
        y=0.2,
        w=0.3,
        h=0.5,
        effect="gaussian",
        strength=70,
        shape=shape,
        points=[[0.45, 0.2], [0.6, 0.45], [0.45, 0.7], [0.3, 0.45]] if shape == "polygon" else [],
    )
    out_mp4 = tmp_path / f"out_{shape}.mp4"
    ok, _, err = _render_single_clip(
        video,
        m.clips[0],
        out_mp4,
        fade_ms=25,
        use_vt=False,
        video_size=(640, 360),
        static_blur_regions=[reg],
    )
    assert ok, f"{shape} failed: {err}"
    assert out_mp4.exists() and out_mp4.stat().st_size > 1024
    assert _probe_video_wh(str(out_mp4), 0, 0) == (640, 360)


def test_ffmpeg_dynamic_tracked_blur_with_crop_and_native_tracker_api(tmp_path: Path, monkeypatch):
    # Synthesize video with a crisp moving textured square on dark blue background
    moving_mp4 = tmp_path / "moving.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x102040:size=640x360:rate=15:duration=1.6",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x96:rate=15:duration=1.6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1.6",
        "-filter_complex",
        "[0:v][1:v]overlay=x='80+180*t':y=100[vout]",
        "-map",
        "[vout]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(moving_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # 1. Live native Swift Vision object tracker + API endpoint
    m = _make_manifest(tmp_path, moving_mp4)
    m.source.duration_s = 1.6
    m.clips[0].start_s = 0.0
    m.clips[0].end_s = 1.6
    store = ProjectStore(tmp_path)
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)

    r_track = client.post(
        f"/api/projects/{m.project_id}/blur-mask/track",
        json={
            "region": {
                "region_id": "trk1",
                "enabled": True,
                "x": 0.125,
                "y": 0.278,
                "w": 0.15,
                "h": 0.267,
                "effect": "solid_dark",
                "strength": 80,
                "shape": "circle",
                "track_mode": "object",
            },
            "anchor_t": 0.0,
            "scope": "clip",
            "clip_id": "c1",
            "sample_fps": 8.0,
        },
    )
    assert r_track.status_code == 200, r_track.text
    tdata = r_track.json()
    assert tdata["mode"] == "object"
    assert tdata["keyframe_count"] >= 2
    tracked_reg = BlurRegion(**tdata["region"])
    # Verify tracked center actually moved right across the 1.6s span
    first_kf = tracked_reg.track_keyframes[0]
    last_kf = tracked_reg.track_keyframes[-1]
    assert last_kf.x > first_kf.x + 0.15

    # Single-frame detection API responds cleanly
    r_det = client.post(
        f"/api/projects/{m.project_id}/blur-mask/detect-frame",
        json={"t": 0.0, "mode": "face"},
    )
    assert r_det.status_code == 200, r_det.text
    det_data = r_det.json()
    assert det_data["mode"] == "face"
    assert isinstance(det_data["boxes"], list)

    # 2. FFmpeg render with tracked dynamic circle mask + bottom crop
    out_dyn = tmp_path / "out_dyn_crop.mp4"
    ok, _, err = _render_single_clip(
        moving_mp4,
        m.clips[0],
        out_dyn,
        fade_ms=25,
        use_vt=False,
        video_size=(640, 360),
        crop_vf=crop_vf_expr(CropConfig(enabled=True, x=0.0, y=0.0, w=1.0, h=0.8), 640, 360),
        static_blur_regions=[tracked_reg],
    )
    assert ok, err
    assert out_dyn.exists() and out_dyn.stat().st_size > 1024
    assert _probe_video_wh(str(out_dyn), 0, 0) == (640, 288)


def test_blur_avoid_subtitle_y_sanitize_hash_and_pil():
    # Sanitization & clamping
    assert sanitize_blur_region(BlurRegion(region_id="a", avoid_subtitle_y=None)).avoid_subtitle_y is None
    assert sanitize_blur_region(BlurRegion(region_id="a", avoid_subtitle_y=0.05)).avoid_subtitle_y == 0.3
    assert sanitize_blur_region(BlurRegion(region_id="a", avoid_subtitle_y=1.2)).avoid_subtitle_y == 0.99
    assert sanitize_blur_region(BlurRegion(region_id="a", avoid_subtitle_y=0.805)).avoid_subtitle_y == 0.805

    # Hash backward compatibility: None omits field; setting it changes hash
    r_legacy = BlurRegion(region_id="b1", x=0.2, y=0.2, w=0.4, h=0.7, effect="solid_dark", shape="rect")
    p_legacy = blur_hash_payload([r_legacy])
    assert p_legacy is not None and "avoid_subtitle_y" not in p_legacy[0]

    r_sub = r_legacy.model_copy(update={"avoid_subtitle_y": 0.75})
    p_sub = blur_hash_payload([r_sub])
    assert p_sub is not None and p_sub[0]["avoid_subtitle_y"] == 0.75
    assert p_sub != p_legacy

    # PIL pixel preservation below avoid_subtitle_y for rect & polygon
    im = Image.new("RGB", (200, 200), (200, 40, 40))
    for shape in ("rect", "polygon"):
        reg = BlurRegion(
            region_id=f"s_{shape}",
            x=0.2,
            y=0.2,
            w=0.6,
            h=0.75,
            effect="solid_dark",
            shape=shape,
            points=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.95], [0.2, 0.95]] if shape == "polygon" else [],
            avoid_subtitle_y=0.75,
        )
        out = apply_static_blur_to_pil_image(im, [reg])
        assert out.getpixel((100, 100)) == (11, 15, 24), f"{shape} above cutoff should be masked"
        assert out.getpixel((100, 160)) == (200, 40, 40), f"{shape} below cutoff must stay intact"


def test_ffmpeg_dynamic_polygon_no_ghost_box_and_avoid_subtitle(tmp_path: Path):
    src_mp4 = tmp_path / "src_poly.mp4"
    _synth_mp4(src_mp4, 320, 240, 1.2)
    poly_pts = [
        [0.50, 0.15],
        [0.68, 0.30],
        [0.72, 0.55],
        [0.65, 0.88],
        [0.35, 0.88],
        [0.28, 0.55],
        [0.32, 0.30],
    ]
    reg = BlurRegion(
        region_id="dyn_poly",
        enabled=True,
        x=0.28,
        y=0.15,
        w=0.44,
        h=0.73,
        effect="solid_dark",
        strength=90,
        shape="polygon",
        points=poly_pts,
        track_mode="person",
        avoid_subtitle_y=0.75,
        track_keyframes=[
            BlurTrackKeyframe(t=0.0, x=0.26, y=0.15, w=0.44, h=0.73, visible=True),
            BlurTrackKeyframe(t=1.2, x=0.30, y=0.15, w=0.44, h=0.73, visible=True),
        ],
    )
    fc = build_static_blur_filter_chain(
        "[0:v]",
        "[vout]",
        [reg],
        320,
        240,
        work_dir=tmp_path / "masks",
        span_start=0.0,
        span_end=1.2,
        pts_offset=0.0,
        mask_fps=10.0,
    )
    out_mp4 = tmp_path / "out_poly.mp4"
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(src_mp4),
            "-filter_complex", fc, "-map", "[vout]",
            "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(out_mp4),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    raw_png = tmp_path / "raw_05.png"
    out_png = tmp_path / "out_05.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(src_mp4), "-frames:v", "1", str(raw_png)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(out_mp4), "-frames:v", "1", str(out_png)], check=True)

    im_raw = Image.open(raw_png).convert("RGB")
    im_out = Image.open(out_png).convert("RGB")
    diff = ImageChops.difference(im_raw, im_out)

    def mean_abs(box: tuple[int, int, int, int]) -> float:
        px = list(diff.crop(box).get_flattened_data())
        return sum(r + g + b for r, g, b in px) / max(1, len(px) * 3)

    # Center inside polygon & above avoid_subtitle_y (0.75 * 240 = 180) is masked
    assert mean_abs((145, 95, 175, 130)) > 25.0
    # Top-left corner inside union bbox outside polygon has zero ghost rectangle
    assert mean_abs((84, 38, 98, 52)) < 4.0
    # Bottom region below avoid_subtitle_y remains unmasked
    assert mean_abs((110, 188, 210, 225)) < 4.0
