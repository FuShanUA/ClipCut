from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

import clipcut.api.server as srv
from clipcut.api.server import app
from clipcut.models import (
    BlurRegion,
    ClipBlurOverride,
    ClipCropOverride,
    ClipItem,
    CutSegment,
    KeepRange,
    MediaSource,
    ProjectManifest,
    SpliceConfig,
    SpliceSegment,
    Utterance,
    VideoMetadata,
)
from clipcut.pipeline.content_filter import (
    compute_clean_cut_render_hash,
    should_use_precise_copy,
)
from clipcut.pipeline.verify_and_plan import (
    compute_clip_render_hash,
    compute_compilation_render_hash,
)
from clipcut.receipts import ProjectStore
from clipcut.render.renderer import _render_clean_cut, _render_single_clip
from clipcut.splice import (
    apply_cuts_to_ordered_spans,
    build_auto_splice_config,
    has_active_project_splice,
    is_identity_splice,
    resolve_clip_splice_spans,
    resolve_effective_splice_spans,
    resolve_project_splice_spans,
    sanitize_splice_segments,
)

client = TestClient(app)


def _make_manifest(tmp_path: Path, video_path: Path | None = None, duration_s: float = 6.0) -> ProjectManifest:
    vpath = str(video_path) if video_path is not None else "fake.mp4"
    return ProjectManifest(
        project_id="test-splice-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video=vpath,
            analysis_video=vpath,
            output_dir=str(tmp_path / "out"),
            duration_s=duration_s,
            width=320,
            height=180,
            fps=25.0,
        ),
        metadata=VideoMetadata(
            original_title="Splice Test Video",
            channel="TestCh",
            channel_zh="测试频道",
            guest_zh="嘉宾",
            original_theme_zh="直接剪接测试",
            published_date="2026-12-02",
            metadata_source="manual",
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=1.5, zh="第一句", en="First"),
            Utterance(id=1, start_s=1.5, end_s=3.0, zh="第二句", en="Second"),
            Utterance(id=2, start_s=3.0, end_s=4.5, zh="第三句", en="Third"),
            Utterance(id=3, start_s=4.5, end_s=6.0, zh="第四句", en="Fourth"),
        ],
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="切片一",
                slug="clip1",
                start_utt=0,
                end_utt=3,
                start_s=0.0,
                end_s=6.0,
            ),
            ClipItem(
                clip_id="c2",
                index=2,
                enabled=True,
                title="切片二",
                slug="clip2",
                start_utt=1,
                end_utt=2,
                start_s=1.5,
                end_s=4.5,
            ),
        ],
    )


def _synth_mp4(path: Path, duration: float = 6.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=320x180:rate=25:duration={duration}",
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
        "-b:a",
        "96k",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def _probe_duration_s(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    return float(data["format"]["duration"])


def test_splice_unit_helpers():
    # Sanitize preserves order, clamps bounds, drops < min_dur, dedupes/assigns seg_id
    segs = [
        SpliceSegment(seg_id="a", start_s=4.0, end_s=7.5, enabled=True, label="后段"),
        SpliceSegment(seg_id="a", start_s=-1.0, end_s=2.0, enabled=True, label="前段"),
        SpliceSegment(seg_id="tiny", start_s=2.0, end_s=2.1, enabled=True),
        SpliceSegment(seg_id="", start_s=2.2, end_s=3.5, enabled=False),
    ]
    sanitized = sanitize_splice_segments(segs, 0.0, 6.0)
    assert len(sanitized) == 3
    assert [(s.start_s, s.end_s, s.enabled) for s in sanitized] == [
        (4.0, 6.0, True),
        (0.0, 2.0, True),
        (2.2, 3.5, False),
    ]
    assert len({s.seg_id for s in sanitized}) == 3

    # Identity checks
    assert is_identity_splice(
        [
            SpliceSegment(seg_id="s1", start_s=0.0, end_s=3.0, enabled=True),
            SpliceSegment(seg_id="s2", start_s=3.0, end_s=6.0, enabled=True),
        ],
        0.0,
        6.0,
    )
    # Reordered is NOT identity
    assert not is_identity_splice(
        [
            SpliceSegment(seg_id="s2", start_s=3.0, end_s=6.0, enabled=True),
            SpliceSegment(seg_id="s1", start_s=0.0, end_s=3.0, enabled=True),
        ],
        0.0,
        6.0,
    )
    # Middle gap is NOT identity
    assert not is_identity_splice(
        [
            SpliceSegment(seg_id="s1", start_s=0.0, end_s=2.0, enabled=True),
            SpliceSegment(seg_id="s2", start_s=4.0, end_s=6.0, enabled=True),
        ],
        0.0,
        6.0,
    )

    # Resolve returns None for identity splice, returns ordered tuples for non-identity
    id_cfg = SpliceConfig(
        enabled=True,
        segments=[SpliceSegment(seg_id="s1", start_s=0.0, end_s=6.0, enabled=True)],
    )
    assert resolve_effective_splice_spans(id_cfg, 0.0, 6.0) is None

    reordered_cfg = SpliceConfig(
        enabled=True,
        segments=[
            SpliceSegment(seg_id="s2", start_s=4.0, end_s=5.5, enabled=True),
            SpliceSegment(seg_id="s_del", start_s=2.0, end_s=4.0, enabled=False),
            SpliceSegment(seg_id="s1", start_s=0.5, end_s=2.0, enabled=True),
        ],
    )
    spans = resolve_effective_splice_spans(reordered_cfg, 0.0, 6.0)
    assert spans == [(4.0, 5.5), (0.5, 2.0)]

    # Compliance cut subtraction preserves reordered order
    after_cuts = apply_cuts_to_ordered_spans(spans, [(1.0, 1.5), (4.5, 5.0)], min_keep_s=0.25)
    assert after_cuts == [(4.0, 4.5), (5.0, 5.5), (0.5, 1.0), (1.5, 2.0)]


def test_splice_render_hash_invalidation(tmp_path: Path):
    m = _make_manifest(tmp_path)
    base_clip_hash = compute_clip_render_hash(m.clips[0], m.source.render_video)
    base_cc_hash = compute_clean_cut_render_hash(m, {})
    base_comp_hash = compute_compilation_render_hash(m)

    # Identity splice preserves exact legacy hashes
    m.clips[0].splice_edit = SpliceConfig(
        enabled=True,
        segments=[SpliceSegment(seg_id="s1", start_s=0.0, end_s=6.0, enabled=True)],
    )
    m.splice_edit = SpliceConfig(
        enabled=True,
        segments=[SpliceSegment(seg_id="s1", start_s=0.0, end_s=6.0, enabled=True)],
    )
    assert compute_clip_render_hash(m.clips[0], m.source.render_video) == base_clip_hash
    assert compute_clean_cut_render_hash(m, {}) == base_cc_hash
    assert compute_compilation_render_hash(m) == base_comp_hash
    assert should_use_precise_copy(m, {}) is True

    # Trimming + reordering changes hashes and disables auto stream-copy
    m.clips[0].splice_edit = SpliceConfig(
        enabled=True,
        segments=[
            SpliceSegment(seg_id="s2", start_s=4.0, end_s=5.5, enabled=True),
            SpliceSegment(seg_id="s1", start_s=0.5, end_s=2.0, enabled=True),
        ],
    )
    m.splice_edit = SpliceConfig(
        enabled=True,
        segments=[
            SpliceSegment(seg_id="s2", start_s=4.0, end_s=5.5, enabled=True),
            SpliceSegment(seg_id="s1", start_s=0.5, end_s=2.0, enabled=True),
        ],
    )
    clip_hash_a = compute_clip_render_hash(m.clips[0], m.source.render_video)
    cc_hash_a = compute_clean_cut_render_hash(m, {})
    comp_hash_a = compute_compilation_render_hash(m)
    assert clip_hash_a != base_clip_hash
    assert cc_hash_a != base_cc_hash
    assert comp_hash_a != base_comp_hash
    assert has_active_project_splice(m) is True
    assert should_use_precise_copy(m, {}) is False

    # Swapping segment order again invalidates hashes
    m.clips[0].splice_edit.segments.reverse()
    m.splice_edit.segments.reverse()
    assert compute_clip_render_hash(m.clips[0], m.source.render_video) != clip_hash_a
    assert compute_clean_cut_render_hash(m, {}) != cc_hash_a
    assert compute_compilation_render_hash(m) != comp_hash_a


def test_splice_ffmpeg_render_clip_and_clean_cut(tmp_path: Path):
    video = tmp_path / "source.mp4"
    _synth_mp4(video, duration=6.0)
    m = _make_manifest(tmp_path, video, duration_s=6.0)
    m.clips[0].splice_edit = SpliceConfig(
        enabled=True,
        segments=[
            SpliceSegment(seg_id="s2", start_s=4.0, end_s=5.5, enabled=True),
            SpliceSegment(seg_id="s_mid", start_s=2.0, end_s=4.0, enabled=False),
            SpliceSegment(seg_id="s1", start_s=0.5, end_s=2.0, enabled=True),
        ],
    )
    m.splice_edit = SpliceConfig(
        enabled=True,
        segments=[
            SpliceSegment(seg_id="s1", start_s=0.0, end_s=1.5, enabled=True),
            SpliceSegment(seg_id="s2", start_s=3.5, end_s=5.5, enabled=True),
        ],
    )
    m.clean_cut.enabled = True
    store = ProjectStore(tmp_path)
    store.save(m)

    # 1. Clip render with deleted middle + reordered spans -> 3.0s
    out_clip = tmp_path / "out" / "spliced_clip.mp4"
    ok, _, err = _render_single_clip(
        video,
        m.clips[0],
        out_clip,
        fade_ms=25,
        use_vt=False,
        tmp_dir=tmp_path / "tmp_clip",
    )
    assert ok, err
    assert out_clip.exists()
    dur_clip = _probe_duration_s(out_clip)
    assert abs(dur_clip - 3.0) <= 0.4, f"unexpected spliced clip duration {dur_clip}"

    # 2. Clean Cut render with project-level splice (no ads/crop/blur) -> 3.5s
    out_cc = _render_clean_cut(
        m,
        store,
        {"boundary": {"audio_fade_ms": 25}},
        use_vt=False,
        run_id="t_splice_cc",
        hero_pool=[],
    )
    assert out_cc is not None and out_cc.exists()
    dur_cc = _probe_duration_s(out_cc)
    assert abs(dur_cc - 3.5) <= 0.4, f"unexpected spliced clean_cut duration {dur_cc}"
    assert "直接剪接" in m.clean_cut.rendered_filter_tag


def test_auto_splice_from_keep_ranges_renders_stitched_clip(tmp_path: Path):
    """主题切片自动生成的剪接配置可直接被渲染器拼接，成片时长等于保留段之和。"""
    video = tmp_path / "source.mp4"
    _synth_mp4(video, duration=6.0)
    m = _make_manifest(tmp_path, video, duration_s=6.0)
    utts = [
        Utterance(id=0, start_s=0.5, end_s=1.5, zh="你面试时到底在看什么？"),
        Utterance(id=1, start_s=1.5, end_s=4.0, zh="2004 年我们在地下室起步……"),
        Utterance(id=2, start_s=4.0, end_s=5.5, zh="我们考的是找问题的能力。"),
    ]
    splice_cfg = build_auto_splice_config(
        utts,
        [
            KeepRange(start_utt=0, end_utt=0, role="question"),
            KeepRange(start_utt=2, end_utt=2, role="answer"),
        ],
        envelope_start_s=0.5,
        envelope_end_s=5.5,
        min_keep_s=1.0,
        dropped_ranges=[KeepRange(start_utt=1, end_utt=1, role="other", note="跑题去讲了公司早期历史")],
    )
    assert splice_cfg is not None and splice_cfg.enabled
    enabled = [s for s in splice_cfg.segments if s.enabled]
    assert [(s.start_s, s.end_s) for s in enabled] == [(0.5, 1.5), (4.0, 5.5)]
    assert [s.label for s in enabled] == ["提问", "正面回答"]
    disabled = [s for s in splice_cfg.segments if not s.enabled]
    assert len(disabled) == 1 and "公司早期历史" in disabled[0].label

    # 挖除量不足阈值时不生成剪接记录，整段连续的切片不会被误标为已剪接
    tiny = build_auto_splice_config(
        utts,
        [KeepRange(start_utt=0, end_utt=1, role="support")],
        envelope_start_s=0.5,
        envelope_end_s=4.1,
        min_keep_s=1.0,
    )
    assert tiny is None

    clip = m.clips[0]
    clip.start_utt, clip.end_utt, clip.start_s, clip.end_s = 0, 2, 0.5, 5.5
    clip.splice_edit = splice_cfg
    out = tmp_path / "out" / "auto_spliced.mp4"
    ok, _, err = _render_single_clip(
        video,
        clip,
        out,
        fade_ms=25,
        use_vt=False,
        tmp_dir=tmp_path / "tmp_auto",
    )
    assert ok, err
    assert out.exists()
    dur = _probe_duration_s(out)
    assert abs(dur - 2.5) <= 0.4, f"unexpected auto-spliced duration {dur}"


def test_seam_modes_hard_dip_fade(tmp_path: Path, monkeypatch):
    """接缝开关三种模式：硬切/压黑时长不变，交叉淡化每个接缝重叠掉一个淡化时长。"""
    import clipcut.render.renderer as rnd

    video = tmp_path / "source.mp4"
    _synth_mp4(video, duration=6.0)
    spans = [(0.5, 1.5), (4.0, 5.5)]
    expected = {"hard": 2.5, "dip": 2.5, "fade": 2.3}
    encoders: dict[str, str] = {}
    outs: dict[str, Path] = {}
    for mode in ("hard", "dip", "fade"):
        monkeypatch.setattr(rnd, "resolve_seam_settings", lambda cfg=None, _m=mode: (_m, 0.2))
        out = tmp_path / f"seam_{mode}.mp4"
        ok, enc, err = rnd._render_multi_span_video(
            video,
            spans,
            out,
            fade_ms=25,
            use_vt=False,
            precise_copy=True,
            tmp_dir=tmp_path / f"tmp_{mode}",
        )
        assert ok, f"{mode}: {err}"
        encoders[mode] = enc
        outs[mode] = out
        dur = _probe_duration_s(out)
        assert abs(dur - expected[mode]) <= 0.35, f"{mode} duration {dur} != {expected[mode]}"
    assert "xfade" in encoders["fade"]
    assert "xfade" not in encoders["hard"] and "xfade" not in encoders["dip"]

    # 输出时间轴上第一段占 0.0-1.0s，压黑在 0.8-1.0s 渐出；取 0.9s 处对比亮度
    def _mean_luma_at(path: Path, t: float) -> float:
        png = path.with_suffix(f".{int(t * 1000)}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", str(png)],
            check=True,
        )
        from PIL import Image

        img = Image.open(png).convert("L")
        px = list(img.getdata())
        return sum(px) / len(px)

    hard_luma = _mean_luma_at(outs["hard"], 0.90)
    dip_luma = _mean_luma_at(outs["dip"], 0.90)
    assert dip_luma < hard_luma * 0.75, f"dip {dip_luma} not darker than hard {hard_luma}"


def test_contiguous_spans_skip_seam_transition(tmp_path: Path, monkeypatch):
    """源时间连续的相邻段只是编辑单元，接缝保持硬切，不叠加交叉淡化或压黑。"""
    import clipcut.render.renderer as rnd

    video = tmp_path / "source.mp4"
    _synth_mp4(video, duration=6.0)
    spans = [(0.5, 1.5), (1.8, 3.0)]
    for mode in ("fade", "dip"):
        monkeypatch.setattr(rnd, "resolve_seam_settings", lambda cfg=None, _m=mode: (_m, 0.2))
        out = tmp_path / f"contig_{mode}.mp4"
        ok, enc, err = rnd._render_multi_span_video(
            video,
            spans,
            out,
            fade_ms=25,
            use_vt=False,
            precise_copy=True,
            tmp_dir=tmp_path / f"tc_{mode}",
        )
        assert ok, f"{mode}: {err}"
        assert "xfade" not in enc, (mode, enc)
        dur = _probe_duration_s(out)
        assert abs(dur - 2.2) <= 0.35, (mode, dur)


def test_seam_config_endpoint_defaults_and_clamps(tmp_path: Path, monkeypatch):
    import clipcut.config as cfgmod

    tmp_cfg = tmp_path / "editorial.yaml"
    tmp_cfg.write_text("boundary:\n  audio_fade_ms: 25\n", encoding="utf-8")
    monkeypatch.setattr(cfgmod, "DEFAULT_CONFIG_PATH", tmp_cfg)

    r = client.get("/api/config/seam")
    assert r.status_code == 200
    assert r.json() == {"seam_mode": "fade", "seam_fade_ms": 200}

    r2 = client.patch("/api/config/seam", json={"seam_mode": "dip", "seam_fade_ms": 350})
    assert r2.status_code == 200
    assert r2.json() == {"saved": True, "seam_mode": "dip", "seam_fade_ms": 350}

    r3 = client.patch("/api/config/seam", json={"seam_fade_ms": 99999})
    assert r3.json()["seam_fade_ms"] == 1500

    r4 = client.patch("/api/config/seam", json={"seam_mode": "bogus"})
    assert r4.status_code == 422


def test_splice_api_endpoints(tmp_path: Path, monkeypatch):
    store = ProjectStore(tmp_path)
    m = _make_manifest(tmp_path)
    m.clips[0].crop_override = ClipCropOverride(mode="custom", x=0.1, y=0.1, w=0.8, h=0.8)
    m.clips[0].blur_override = ClipBlurOverride(
        mode="custom",
        regions=[BlurRegion(region_id="b1", enabled=True, x=0.1, y=0.75, w=0.8, h=0.2)],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)

    # 1. Project splice save & reorder enables clean_cut
    r1 = client.patch(
        f"/api/projects/{m.project_id}/splice",
        json={
            "enabled": True,
            "segments": [
                {"seg_id": "s2", "start_s": 4.0, "end_s": 5.5, "enabled": True},
                {"seg_id": "s1", "start_s": 0.5, "end_s": 2.0, "enabled": True},
            ],
        },
    )
    assert r1.status_code == 200, r1.text
    m1 = r1.json()["manifest"]
    assert m1["splice_edit"]["enabled"] is True
    assert m1["clean_cut"]["enabled"] is True
    assert len(m1["splice_edit"]["segments"]) == 2

    # All-disabled splice rejected with 400
    r_bad = client.patch(
        f"/api/projects/{m.project_id}/splice",
        json={
            "enabled": True,
            "segments": [{"seg_id": "s1", "start_s": 0.5, "end_s": 2.0, "enabled": False}],
        },
    )
    assert r_bad.status_code == 400

    # Identity splice auto-clears enabled & clean_cut (since no ads/crop/blur)
    r_id = client.patch(
        f"/api/projects/{m.project_id}/splice",
        json={
            "enabled": True,
            "segments": [{"seg_id": "s1", "start_s": 0.0, "end_s": 6.0, "enabled": True}],
        },
    )
    assert r_id.status_code == 200, r_id.text
    assert r_id.json()["manifest"]["splice_edit"]["enabled"] is False
    assert r_id.json()["manifest"]["clean_cut"]["enabled"] is False

    # 2. Clip splice save + clear_splice + bounds change reset
    r2 = client.patch(
        f"/api/projects/{m.project_id}/clips/c1",
        json={
            "splice_edit": {
                "enabled": True,
                "segments": [
                    {"seg_id": "a", "start_s": 3.2, "end_s": 5.4, "enabled": True},
                    {"seg_id": "b", "start_s": 0.4, "end_s": 1.8, "enabled": True},
                ],
            }
        },
    )
    assert r2.status_code == 200, r2.text
    c1_after = next(c for c in r2.json()["manifest"]["clips"] if c["clip_id"] == "c1")
    assert c1_after["splice_edit"]["enabled"] is True
    assert len(c1_after["splice_edit"]["segments"]) == 2

    # Bounds change clears stale splice_edit
    r_bounds = client.patch(
        f"/api/projects/{m.project_id}/clips/c1",
        json={"start_utt": 1, "end_utt": 2},
    )
    assert r_bounds.status_code == 200, r_bounds.text
    c1_bounds = next(c for c in r_bounds.json()["manifest"]["clips"] if c["clip_id"] == "c1")
    assert c1_bounds["splice_edit"] is None

    # clear_splice flag clears saved splice
    client.patch(
        f"/api/projects/{m.project_id}/clips/c2",
        json={
            "splice_edit": {
                "enabled": True,
                "segments": [{"seg_id": "x", "start_s": 1.5, "end_s": 3.0, "enabled": True}],
            }
        },
    )
    r_clr = client.patch(
        f"/api/projects/{m.project_id}/clips/c2",
        json={"clear_splice": True},
    )
    assert r_clr.status_code == 200
    c2_clr = next(c for c in r_clr.json()["manifest"]["clips"] if c["clip_id"] == "c2")
    assert c2_clr["splice_edit"] is None

    # 3. Create new clip from splice (multi-segment reordered, inherits crop/blur)
    r3 = client.post(
        f"/api/projects/{m.project_id}/clips/from-splice",
        json={
            "title": "精剪新切片",
            "source_clip_id": "c1",
            "segments": [
                {"seg_id": "s2", "start_s": 4.2, "end_s": 5.8, "enabled": True},
                {"seg_id": "s1", "start_s": 0.2, "end_s": 1.4, "enabled": True},
            ],
        },
    )
    assert r3.status_code == 200, r3.text
    new_clip = r3.json()["clip"]
    assert new_clip["title"] == "精剪新切片"
    assert new_clip["curation_tag"] == "手工剪接"
    assert new_clip["crop_override"]["mode"] == "custom"
    assert new_clip["blur_override"]["mode"] == "custom"
    assert new_clip["splice_edit"]["enabled"] is True
    assert len(new_clip["splice_edit"]["segments"]) == 2

    # Single-segment contiguous new clip omits splice_edit
    r4 = client.post(
        f"/api/projects/{m.project_id}/clips/from-splice",
        json={
            "title": "单段直剪",
            "segments": [{"seg_id": "s1", "start_s": 1.0, "end_s": 2.5, "enabled": True}],
        },
    )
    assert r4.status_code == 200, r4.text
    assert r4.json()["clip"]["splice_edit"] is None
    assert r4.json()["clip"]["start_s"] == 1.0
    assert r4.json()["clip"]["end_s"] == 2.5

    # Empty enabled segments rejected with 400
    r5 = client.post(
        f"/api/projects/{m.project_id}/clips/from-splice",
        json={
            "title": "空剪接",
            "segments": [{"seg_id": "s1", "start_s": 1.0, "end_s": 2.5, "enabled": False}],
        },
    )
    assert r5.status_code == 400
