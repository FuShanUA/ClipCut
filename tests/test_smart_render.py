from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from clipcut.models import CutSegment, MediaSource, ProjectManifest, Utterance, VideoMetadata
from clipcut.receipts import ProjectStore
from clipcut.render import renderer
from clipcut.render.renderer import (
    _expand_dirty_intervals_with_ass,
    _has_videotoolbox,
    _plan_smart_video_pieces,
    _render_clean_cut,
    _render_multi_span_video,
)


def _write_ass(path: Path, dialogues: list[tuple[str, str, str]]) -> None:
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 640\n"
        "PlayResY: 360\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,24,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,20,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [f"Dialogue: 0,{s},{e},Default,,0,0,0,,{txt}" for s, e, txt in dialogues]
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def _make_synthetic_video(
    out_mp4: Path,
    duration_s: float = 16.0,
    *,
    fps: int = 30,
    gop: int = 30,
    use_vt: bool = False,
    tb_den: int = 15360,
    color_box: str = "blue",
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate={fps}:duration={duration_s}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration_s}",
        "-vf",
        f"drawbox=x=10:y=10:w=40:h=40:color={color_box}@0.5:t=fill,format=yuv420p",
    ]
    if use_vt:
        cmd.extend(
            [
                "-c:v",
                "h264_videotoolbox",
                "-q:v",
                "60",
                "-profile:v",
                "high",
                "-level",
                "4.0",
                "-g",
                str(gop),
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-profile:v",
                "high",
                "-level:v",
                "4.0",
                "-bf",
                "0",
                "-g",
                str(gop),
                "-keyint_min",
                str(gop),
                "-sc_threshold",
                "0",
            ]
        )
    cmd.extend(
        [
            "-video_track_timescale",
            str(tb_den),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, check=True)


def _assert_clean_decode(mp4_path: Path) -> dict[str, float]:
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert not res.stderr.strip(), f"unexpected ffmpeg decode stderr: {res.stderr}"

    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
    )
    streams = json.loads(raw).get("streams") or []
    v_dur = next(float(s["duration"]) for s in streams if s.get("codec_type") == "video")
    a_dur = next(float(s["duration"]) for s in streams if s.get("codec_type") == "audio")
    return {"video": v_dur, "audio": a_dur}


def test_expand_dirty_intervals_with_ass_and_plan_pieces(tmp_path: Path) -> None:
    ass_path = tmp_path / "masked.ass"
    _write_ass(
        ass_path,
        [
            ("0:00:01.00", "0:00:02.50", "Normal cue"),
            ("0:00:09.20", "0:00:12.40", "Redacted **** cue"),
            ("0:00:13.00", "0:00:14.00", "Nearby cue"),
        ],
    )
    dirty = _expand_dirty_intervals_with_ass([(10.0, 10.6)], ass_path, pad_s=0.5)
    # ASS cue starts at 9.20 (-0.1 = 9.10) and ends at 12.40 (+0.1 = 12.50), merged with nearby cue?
    # 12.50 to 13.00 is not overlapping (13.00 > 10.6 + 0.1), so dirty stops around 12.50.
    assert len(dirty) == 1
    assert dirty[0][0] <= 9.11
    assert dirty[0][1] >= 12.49

    # Synthetic 30s keyframes every 2.0s at 30fps (900 total packets)
    keyframes = [{"pkt_idx": i * 60, "pts": float(i * 2), "dts": float(i * 2)} for i in range(15)]
    # Test with mask at [9.1, 12.5] AND mid-GOP cut keeping [0.0, 19.0] and [21.0, 30.0]
    pieces, eff_keeps, seams = _plan_smart_video_pieces(
        keep_spans=[(0.0, 19.0), (21.0, 30.0)],
        dirty_spans=dirty,
        keyframes=keyframes,
        total_v_pkts=900,
        video_end_s=30.0,
        mask_spans=[(10.0, 10.6)],
        visual_mask_regions=[],
        min_copy_piece_s=3.0,
    )
    assert eff_keeps == [(0.0, 19.0), (21.0, 30.0)]
    kinds = [p["kind"] for p in pieces]
    assert "copy" in kinds and "reencode" in kinds
    # First piece copies [0, 8.0] (keyframe before 9.1), followed by reencode [8.0, 14.0]
    assert pieces[0]["kind"] == "copy" and pieces[0]["end_s"] == pytest.approx(8.0)
    assert pieces[1]["kind"] == "reencode" and pieces[1]["need_text"] is True
    assert pieces[1]["start_s"] == pytest.approx(8.0) and pieces[1]["end_s"] == pytest.approx(14.0)
    # Mid-GOP cut at 19.0 snaps copy end to keyframe 18.0 and reencodes [18.0, 19.0]
    cut_left = [p for p in pieces if p["keep_idx"] == 0][-1]
    assert cut_left["kind"] == "reencode"
    assert cut_left["start_s"] == pytest.approx(18.0)
    assert cut_left["end_s"] == pytest.approx(19.0)
    # Mid-GOP resume at 21.0 reencodes [21.0, 22.0] and copies [22.0, 30.0] to EOF
    cut_right = [p for p in pieces if p["keep_idx"] == 1]
    assert cut_right[0]["kind"] == "reencode" and cut_right[0]["start_s"] == pytest.approx(21.0)
    assert cut_right[0]["end_s"] == pytest.approx(22.0)
    assert cut_right[1]["kind"] == "copy" and cut_right[1]["end_s"] == pytest.approx(30.0)
    assert len(seams) >= 4


def test_smart_hybrid_mask_only_end_to_end(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "hardsub.mp4"
    clean_mp4 = tmp_path / "clean.mp4"
    out_mp4 = tmp_path / "out_smart.mp4"
    ass_path = tmp_path / "masked.ass"
    _make_synthetic_video(src_mp4, 16.0, color_box="blue")
    _make_synthetic_video(clean_mp4, 16.0, color_box="green")
    _write_ass(ass_path, [("0:00:06.00", "0:00:07.50", "Masked **** Line")])

    logs: list[str] = []
    ok, enc, err = _render_multi_span_video(
        src_mp4,
        [(0.0, 16.0)],
        out_mp4,
        fade_ms=25,
        use_vt=False,
        precise_copy=False,
        tmp_dir=tmp_path / "tmp",
        log_fn=logs.append,
        clean_video=clean_mp4,
        masked_ass_path=ass_path,
        audio_mask_spans=[(6.3, 7.0)],
        mask_spans=[(6.0, 7.5)],
        visual_mask_regions=[],
        smart_render=True,
        smart_min_total_s=10.0,
        smart_min_copy_s=4.0,
        smart_min_copy_piece_s=2.0,
        smart_max_reencode_ratio=0.50,
    )
    assert ok is True, err
    assert enc == "smart_copy+libx264"
    assert any("智能局部重编计划" in ln for ln in logs)
    durs = _assert_clean_decode(out_mp4)
    assert abs(durs["video"] - 16.0) < 0.3
    assert abs(durs["audio"] - durs["video"]) < 0.35


def test_smart_hybrid_with_cut_and_mask_end_to_end(tmp_path: Path, monkeypatch) -> None:
    src_mp4 = tmp_path / "hardsub.mp4"
    clean_mp4 = tmp_path / "clean.mp4"
    out_mp4 = tmp_path / "out_cut_mask.mp4"
    ass_path = tmp_path / "masked.ass"
    # 智能混合拼接按设计只做硬切连接（无损复制段无法参与交叉淡化），
    # 这里把接缝模式固定为 hard，避免默认淡化把它绕过去。
    import clipcut.render.renderer as rnd

    monkeypatch.setattr(rnd, "resolve_seam_settings", lambda cfg=None: ("hard", 0.2))
    _make_synthetic_video(src_mp4, 16.0, color_box="blue")
    _make_synthetic_video(clean_mp4, 16.0, color_box="green")
    _write_ass(ass_path, [("0:00:11.00", "0:00:12.20", "Masked **** Second")])

    ok, enc, err = _render_multi_span_video(
        src_mp4,
        [(0.0, 5.2), (7.3, 16.0)],
        out_mp4,
        fade_ms=25,
        use_vt=False,
        precise_copy=False,
        tmp_dir=tmp_path / "tmp",
        clean_video=clean_mp4,
        masked_ass_path=ass_path,
        audio_mask_spans=[(11.2, 11.9)],
        mask_spans=[(11.0, 12.2)],
        visual_mask_regions=[],
        smart_render=True,
        smart_min_total_s=10.0,
        smart_min_copy_s=4.0,
        smart_min_copy_piece_s=2.0,
        smart_max_reencode_ratio=0.50,
    )
    assert ok is True, err
    assert enc == "smart_copy+libx264"
    durs = _assert_clean_decode(out_mp4)
    assert abs(durs["video"] - 13.9) < 0.35
    assert abs(durs["audio"] - durs["video"]) < 0.35


@pytest.mark.skipif(not _has_videotoolbox(), reason="VideoToolbox unavailable")
def test_smart_hybrid_videotoolbox_end_to_end(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "hardsub_vt.mp4"
    clean_mp4 = tmp_path / "clean_vt.mp4"
    out_mp4 = tmp_path / "out_vt.mp4"
    ass_path = tmp_path / "masked_vt.ass"
    _make_synthetic_video(src_mp4, 16.0, use_vt=True, color_box="blue")
    _make_synthetic_video(clean_mp4, 16.0, use_vt=True, color_box="green")
    _write_ass(ass_path, [("0:00:06.00", "0:00:07.50", "Masked **** VT")])

    ok, enc, err = _render_multi_span_video(
        src_mp4,
        [(0.0, 16.0)],
        out_mp4,
        fade_ms=25,
        use_vt=True,
        precise_copy=False,
        tmp_dir=tmp_path / "tmp",
        clean_video=clean_mp4,
        masked_ass_path=ass_path,
        audio_mask_spans=[(6.2, 7.0)],
        mask_spans=[(6.0, 7.5)],
        visual_mask_regions=[],
        smart_render=True,
        smart_min_total_s=10.0,
        smart_min_copy_s=4.0,
        smart_min_copy_piece_s=2.0,
        smart_max_reencode_ratio=0.50,
    )
    assert ok is True, err
    assert enc == "smart_copy+h264_videotoolbox"
    durs = _assert_clean_decode(out_mp4)
    assert abs(durs["video"] - 16.0) < 0.35
    assert abs(durs["audio"] - durs["video"]) < 0.35


def test_smart_hybrid_falls_back_on_verification_failure_and_respects_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_mp4 = tmp_path / "hardsub.mp4"
    clean_mp4 = tmp_path / "clean.mp4"
    out_mp4 = tmp_path / "out_fallback.mp4"
    ass_path = tmp_path / "masked.ass"
    _make_synthetic_video(src_mp4, 16.0, color_box="blue")
    _make_synthetic_video(clean_mp4, 16.0, color_box="green")
    _write_ass(ass_path, [("0:00:06.00", "0:00:07.50", "Masked **** Line")])

    monkeypatch.setattr(
        renderer,
        "_verify_smart_hybrid_output",
        lambda *a, **k: (False, "simulated seam error"),
    )
    logs: list[str] = []
    ok, enc, err = _render_multi_span_video(
        src_mp4,
        [(0.0, 16.0)],
        out_mp4,
        fade_ms=25,
        use_vt=False,
        precise_copy=False,
        tmp_dir=tmp_path / "tmp",
        log_fn=logs.append,
        clean_video=clean_mp4,
        masked_ass_path=ass_path,
        audio_mask_spans=[(6.2, 7.0)],
        mask_spans=[(6.0, 7.5)],
        visual_mask_regions=[],
        smart_render=True,
        smart_min_total_s=10.0,
        smart_min_copy_s=4.0,
        smart_min_copy_piece_s=2.0,
    )
    assert ok is True, err
    assert enc == "libx264"
    assert any("回退全量重编码" in ln for ln in logs)
    assert out_mp4.is_file()

    # Bypass when crop_vf is provided or cut_mode == "reencode"
    out_crop = tmp_path / "out_crop.mp4"
    called_smart: list[bool] = []
    monkeypatch.setattr(
        renderer,
        "_render_smart_hybrid_video",
        lambda *a, **k: called_smart.append(True) or (False, "skipped", ""),
    )
    ok_crop, enc_crop, err_crop = _render_multi_span_video(
        src_mp4,
        [(0.0, 16.0)],
        out_crop,
        fade_ms=25,
        use_vt=False,
        precise_copy=False,
        tmp_dir=tmp_path / "tmp2",
        clean_video=clean_mp4,
        masked_ass_path=ass_path,
        audio_mask_spans=[(6.2, 7.0)],
        mask_spans=[(6.0, 7.5)],
        visual_mask_regions=[],
        crop_vf="crop=320:180:0:0",
        smart_render=True,
    )
    assert ok_crop is True, err_crop
    assert enc_crop == "libx264"
    assert called_smart == []

    store = ProjectStore(tmp_path / "proj")
    m = ProjectManifest(
        project_id="smart_reencode_mode",
        source=MediaSource(
            render_video=str(src_mp4),
            analysis_video=str(clean_mp4),
            subtitle_path=str(ass_path),
            subtitle_format="ass",
            work_dir=str(store.work_dir),
            output_dir=str(tmp_path / "out_dir"),
            duration_s=16.0,
            width=640,
            height=360,
            fps=30.0,
        ),
        metadata=VideoMetadata(original_title="Test", original_theme_zh="测试"),
        utterances=[Utterance(id=0, start_s=6.0, end_s=7.5, en="CCP test", zh="中共测试")],
        cut_segments=[
            CutSegment(
                cut_id="cut_01",
                kind="political_sensitive",
                enabled=True,
                action="precise_mask",
                sensitive_terms_zh=["中共"],
                sensitive_terms_en=["CCP"],
                precise_terms_zh=["中共"],
                precise_terms_en=["CCP"],
                precise_terms_extracted=True,
                start_utt=0,
                end_utt=0,
                start_s=6.0,
                end_s=7.5,
            )
        ],
    )
    m.clean_cut.enabled = True
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.cut_mode = "reencode"
    out_cc = _render_clean_cut(
        m,
        store,
        {"boundary": {"audio_fade_ms": 25}},
        use_vt=False,
        run_id="r_reenc",
        hero_pool=[],
        published_date="2026-12-15",
    )
    assert out_cc is not None and out_cc.is_file()
    assert called_smart == []
