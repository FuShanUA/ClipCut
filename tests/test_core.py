from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

from clipcut.adapters.ingest import (
    extract_published_date,
    extract_youtube_id,
    resolve_work_dir,
    parse_chapters_from_description,
    parse_subtitle_file,
    sha256_file,
    scan_input_path,
)
from clipcut.assets_gen import ensure_default_assets
from clipcut.config import load_editorial_config
from clipcut.models import (
    Candidate,
    Chapter,
    ClipItem,
    MediaSource,
    ProjectManifest,
    RemixConfig,
    RemixItem,
    StageStatus,
    TopicMapItem,
    Utterance,
    VideoMetadata,
    utc_now_iso,
)
from clipcut.pipeline.analyze import _is_primary_topic_match
from clipcut.pipeline.verify_and_plan import (
    _compute_clip_bridge_window,
    _match_quote_to_utterances,
    _parse_utt_int,
    compute_clip_render_hash,
    ensure_sentence_completeness,
    snap_bounds_with_acoustic_guard,
)
from clipcut.receipts import ProjectStore
from clipcut.render.frame_selector import (
    HERO_POOL_SCHEMA_VERSION,
    FaceBox,
    GuestProfile,
    SelectedFrame,
    compose_cinema_fit_width_frame,
    crop_frame_face_safe,
    score_candidate_frame,
)
from clipcut.render.renderer import (
    _load_autosub_cover_utils,
    build_clip_filename,
    build_remix_filename,
    compose_pip_card_image,
    compute_cover_hash,
    remix_item_group_key,
    render_natural_cover_image,
    should_insert_title_card,
    sync_platform_covers_for_target,
)


def test_remix_quote_matching_and_utt_parsing():
    assert _parse_utt_int("句号=48") == 48
    assert _parse_utt_int(12) == 12
    utts = [
        Utterance(id=0, start_s=0.0, end_s=4.0, zh="第一句闲聊。"),
        Utterance(id=1, start_s=231.0, end_s=236.0, zh="我们有前车之鉴，叫欧洲。"),
        Utterance(id=2, start_s=236.2, end_s=241.0, zh="欧洲把所有人挡在外面。"),
    ]
    su, eu = _match_quote_to_utterances("我们有前车之鉴，叫欧洲", utts, 0, 2)
    assert su == 1 and eu == 1


def test_editorial_config_loads():
    cfg = load_editorial_config()
    assert cfg["clip_duration"]["min_seconds"] == 90
    assert cfg["clip_duration"]["max_seconds"] == 360
    assert cfg["clip_duration"]["adjacent_merge_max_gap_s"] == 12
    assert cfg["clip_duration"]["max_clips_per_hour"] == 12
    assert cfg["hot_topics"]["primary_topic_dedup"] is True
    assert len(cfg["hot_topics"]["categories"]) >= 5


def test_find_existing_plan_reuses_only_completed_matching_media(tmp_path: Path):
    from clipcut.pipeline.orchestrator import find_existing_plan

    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    subtitle = tmp_path / "video.bi.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n测试字幕\n",
        encoding="utf-8",
    )
    work_dir = resolve_work_dir(video)
    manifest = ProjectManifest(
        project_id="reuse-test",
        source=MediaSource(
            render_video=str(video),
            analysis_video=str(video),
            subtitle_path=str(subtitle),
            subtitle_sha256="",
            work_dir=str(work_dir),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(original_title="Test Video", metadata_source="manual"),
        topic_map=[
            TopicMapItem(
                topic_id="T01",
                start_utt=0,
                end_utt=0,
                title="核心话题",
                summary="完整论证",
            )
        ],
        clips=[
            ClipItem(
                clip_id="clip_01",
                index=1,
                title="核心切片",
                start_utt=0,
                end_utt=0,
                start_s=0.0,
                end_s=2.0,
            )
        ],
    )
    for stage_name in ("signals", "verify_and_plan"):
        manifest.stages[stage_name] = StageStatus(status="completed")
    manifest.stages["analyze"] = StageStatus(
        status="completed",
        finished_at=utc_now_iso(),
    )

    store = ProjectStore(work_dir)
    store.save(manifest)
    assert find_existing_plan(video, subtitle_path=subtitle, expected_title="Test Video") is not None
    assert ProjectStore(work_dir).load().source.subtitle_sha256 == sha256_file(subtitle)

    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n变更后的字幕\n",
        encoding="utf-8",
    )
    assert find_existing_plan(video, subtitle_path=subtitle, expected_title="Test Video") is None


def test_default_assets_generated():
    assets = ensure_default_assets()
    assert assets["sfx"].exists() and assets["sfx"].stat().st_size > 1024
    assert assets["bgm"].exists() and assets["bgm"].stat().st_size > 4096


def test_youtube_id_and_description_chapters():
    assert extract_youtube_id("Palmer Luckey [Wj00YlDuWXc] [1080p].mp4") == "Wj00YlDuWXc"
    assert extract_youtube_id("https://www.youtube.com/watch?v=zVp3gGEyqQE") == "zVp3gGEyqQE"
    desc = """
    00:00 Intro
    02:15 Autonomous Weapons
    15:40 US-China AI Race
    """
    chs = parse_chapters_from_description(desc, 1800.0)
    assert len(chs) == 3
    assert chs[0].title == "Intro" and chs[0].end_s == 135.0
    assert chs[2].start_s == 940.0 and chs[2].end_s == 1800.0


def test_primary_topic_dedup_matcher():
    assert _is_primary_topic_match("Palantir", ["Palantir", "AI Risks"]) == "Palantir"
    assert _is_primary_topic_match("英伟达", ["NVIDIA / 英伟达"]) == "NVIDIA / 英伟达"
    assert _is_primary_topic_match("Anduril", ["Palantir"]) is None


def test_sentence_completeness_and_short_pause_guard():
    utts = [
        Utterance(id=0, start_s=0.0, end_s=3.0, zh="主持人问为什么美国不能照搬欧洲模式？"),
        Utterance(id=1, start_s=3.02, end_s=6.0, zh="所以这就是核心分歧所在"),
        Utterance(id=2, start_s=6.5, end_s=10.0, zh="欧洲监管太重会拖慢创新。"),
        Utterance(id=3, start_s=10.01, end_s=13.0, zh="下一句开始。"),
    ]
    su, eu, notes = ensure_sentence_completeness(1, 1, utts)
    # Leading "所以..." pulls in utterance 0; trailing lacks terminal punctuation so pulls in utterance 2
    assert su == 0
    assert eu == 2
    assert len(notes) >= 2

    cfg = load_editorial_config()
    rms = np.ones(1000, dtype=np.float32) * 0.1
    # Gap between utt 2 (10.0) and utt 3 (10.01) is 10ms (<40ms short-pause guard)
    s_t, e_t, ds, de, guard_notes = snap_bounds_with_acoustic_guard(
        start_utt=1,
        end_utt=2,
        utterances=utts,
        rms=rms,
        hop_s=0.02,
        video_duration=20.0,
        cfg=cfg,
    )
    assert s_t >= 3.0 and s_t <= 3.02
    assert e_t >= 10.0 and e_t <= 10.01
    assert any("<40ms" in n for n in guard_notes)


def test_parse_bilingual_srt(tmp_path: Path):
    p = tmp_path / "sample.bi.srt"
    p.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\nHello world.\n你好世界。\n\n"
        "2\n00:00:04,500 --> 00:00:07,200\nSecond line.\n第二句。\n",
        encoding="utf-8",
    )
    utts = parse_subtitle_file(p)
    assert len(utts) == 2
    assert utts[0].en == "Hello world."
    assert utts[0].zh == "你好世界。"
    assert utts[0].silence_after_ms == 500
    assert utts[1].silence_before_ms == 500


def test_scan_folder_multiple_videos(tmp_path: Path):
    (tmp_path / "a.mp4").write_bytes(b"0" * 100)
    (tmp_path / "a_hardsub.mp4").write_bytes(b"0" * 200)
    (tmp_path / "a.bi.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    res = scan_input_path(tmp_path)
    assert res.is_directory is True
    assert len(res.videos) == 2
    assert res.videos[0].is_hardsub is True
    assert res.videos[0].suggested_subtitle is not None


def test_long_quote_and_ellipsis_anchor_matching():
    utts = [
        Utterance(id=i, start_s=i * 5.0, end_s=i * 5.0 + 4.5, zh=text)
        for i, text in enumerate(
            [
                "先聊聊今天的开场背景。",
                "市面上有很多聊天机器人。",
                "但我们内部的产品叫Genie。",
                "它底层连接了整个公司的本体图谱。",
                "CFO原本猜测是加班导致行动力下降。",
                "结果数据拆开后彻底推翻了直觉。",
            ]
        )
    ]
    su, eu = _match_quote_to_utterances("市面上有很多聊天机器人...结果数据拆开后彻底推翻了直觉", utts, 0, 5, max_span_s=45.0)
    assert su == 1 and eu == 5

    su2, eu2 = _match_quote_to_utterances(
        "但我们内部的产品叫Genie。它底层连接了整个公司的本体图谱。CFO原本猜测是加班导致行动力下降。",
        utts,
        0,
        5,
        max_span_s=45.0,
    )
    assert su2 == 2 and eu2 == 4


def test_clip_bridge_window_respects_chapters_disabled_clips_and_fillers():
    utts = [Utterance(id=i, start_s=i * 6.0, end_s=i * 6.0 + 5.0, zh=f"第{i}句") for i in range(20)]
    chapters = [
        Chapter(index=0, title="Intro", start_s=0.0, end_s=30.0),
        Chapter(index=1, title="Live Demo", start_s=30.0, end_s=120.0),
    ]
    # u0..u4 in Intro (0-30s); u5..u19 in Live Demo (30-120s)
    # Disabled clip ends at u6; filler ends at u7 -> bridge must start no earlier than u8
    all_clips = [
        ClipItem(clip_id="clip_01", index=1, enabled=False, title="Disabled", start_utt=5, end_utt=6, start_s=30.0, end_s=41.0),
        ClipItem(clip_id="clip_02", index=2, enabled=True, chapter_title="Live Demo", title="Main Demo", start_utt=12, end_utt=18, start_s=72.0, end_s=113.0),
    ]
    topics = [
        TopicMapItem(topic_id="T01", start_utt=7, end_utt=7, start_s=42.0, end_s=47.0, title="Sponsor", summary="Ad", is_filler=True),
        TopicMapItem(topic_id="T02", start_utt=8, end_utt=11, start_s=48.0, end_s=71.0, chapter_title="Live Demo", title="Tool Setup", summary="Genie intro", is_filler=False),
    ]
    bridge_lo = _compute_clip_bridge_window(all_clips[1], all_clips, topics, chapters, utts)
    assert bridge_lo == 8

    # Without disabled clip or filler, chapter boundary stops bridge_lo at u5 (>= 30.0s)
    bridge_lo_ch = _compute_clip_bridge_window(all_clips[1], [all_clips[1]], [], chapters, utts)
    assert bridge_lo_ch == 5


def test_group_card_mode_inserts_once_per_group_even_with_card_titles():
    items = [
        RemixItem(remix_id="rmx_01", order=1, theme_id="TH01", group_label="企业AI工程", card_title="超越问数的决策分析", start_utt=1, end_utt=5, start_s=10.0, end_s=40.0),
        RemixItem(remix_id="rmx_02", order=2, theme_id="TH01", group_label="企业AI工程", card_title="超越问数的决策分析", start_utt=6, end_utt=10, start_s=42.0, end_s=75.0),
        RemixItem(remix_id="rmx_03", order=3, theme_id="TH02", group_label="RSI证伪", card_title="当前无递归自改进飞轮", start_utt=20, end_utt=28, start_s=120.0, end_s=165.0),
    ]
    cards = []
    last_gk = None
    for idx, it in enumerate(items):
        gk = remix_item_group_key(it)
        cards.append(should_insert_title_card("group", idx, gk, last_gk))
        last_gk = gk
    assert cards == [True, False, True]


def test_extract_published_date_formats():
    assert extract_published_date({"upload_date": "20261117"}) == "2026-11-17"
    assert extract_published_date({"release_date": "2025-12-01", "upload_date": "20251202"}) == "2025-12-01"
    assert extract_published_date({"timestamp": 1700000000}) == "2023-11-14"
    assert extract_published_date(None) == ""


def test_frame_scoring_filters_tiny_pip_and_prefers_two_shot(tmp_path: Path):
    from PIL import Image, ImageDraw

    img_p = tmp_path / "bright.jpg"
    im = Image.new("RGB", (320, 180), (90, 100, 115))
    dr = ImageDraw.Draw(im)
    dr.rectangle([40, 20, 280, 150], fill=(170, 145, 130))
    im.save(img_p)

    # Tiny screen-share corner face (h=0.10, w=0.06) should be rejected (< 0.5 score)
    sc_pip, faces_pip, two_pip = score_candidate_frame(
        img_p,
        [FaceBox(x=0.85, y=0.25, w=0.06, h=0.10, quality=0.8)],
        prefer_two_shot=True,
    )
    assert faces_pip == []
    assert two_pip is False
    assert sc_pip < 0.5

    # Single crisp face vs two-shot face: both >= 1.2, two-shot wins when prefer_two_shot=True
    sc_single, f_single, t_single = score_candidate_frame(
        img_p,
        [FaceBox(x=0.35, y=0.18, w=0.24, h=0.45, quality=0.55)],
        prefer_two_shot=True,
    )
    sc_two, f_two, t_two = score_candidate_frame(
        img_p,
        [
            FaceBox(x=0.14, y=0.20, w=0.20, h=0.40, quality=0.55),
            FaceBox(x=0.62, y=0.20, w=0.20, h=0.40, quality=0.55),
        ],
        prefer_two_shot=True,
    )
    assert len(f_single) == 1 and not t_single and sc_single >= 1.2
    assert len(f_two) == 2 and t_two and sc_two > sc_single


def test_crop_frame_face_safe_lifts_low_chin():
    from PIL import Image

    im = Image.new("RGB", (1920, 1080), (60, 70, 80))
    # Face starts at y=0.22 and extends to bottom=0.80 (> safe_bottom=0.71)
    faces = [FaceBox(x=0.36, y=0.22, w=0.28, h=0.58, quality=0.6)]
    out_im, new_faces = crop_frame_face_safe(im, 1920, 1080, faces, safe_bottom_ratio=0.71)
    assert out_im.size == (1920, 1080)
    assert len(new_faces) == 1
    assert new_faces[0].bottom < faces[0].bottom
    assert new_faces[0].y >= 0.035


def test_cover_and_pip_card_image_composition(tmp_path: Path):
    from PIL import Image

    portrait_p = tmp_path / "portrait.jpg"
    Image.new("RGB", (1280, 720), (75, 95, 120)).save(portrait_p)
    sf = SelectedFrame(
        image_path=portrait_p,
        timestamp_s=15.0,
        faces=[FaceBox(x=0.38, y=0.18, w=0.24, h=0.46, quality=0.6)],
        is_two_shot=False,
        score=4.5,
    )

    with Image.open(portrait_p) as raw_im:
        nat = render_natural_cover_image(
            frame_img=raw_im,
            faces=sf.faces,
            width=1280,
            height=720,
            badge_text="#01  重点对话",
            dur_text="03:20",
            title="超越问数的企业级决策AI与组织洞察",
            meta_parts=["阿里·戈德西", "All-In Podcast", "2026-11-17"],
        )
    assert nat.size == (1280, 720)

    card = compose_pip_card_image(
        width=1280,
        height=720,
        index_text="01",
        group_label="决策智能重构",
        card_title="超越问数的企业级决策AI与组织洞察",
        meta_parts=["阿里·戈德西", "All-In Podcast", "2026-11-17"],
        left_meta_lines=["片段 01 · 案例演示", "2026-11-17"],
        portrait_frame=sf,
        enable_pip=True,
    )
    assert card.size == (1280, 720)


def test_natural_cover_index_badge_is_prominent():
    import numpy as np
    from PIL import Image

    blank = Image.new("RGB", (1280, 720), (40, 40, 40))
    cover = render_natural_cover_image(
        frame_img=blank,
        faces=[],
        width=1280,
        height=720,
        badge_text="#01",
        dur_text="02:30",
        title="切片序号可读性测试",
        meta_parts=["2026-12-08"],
    )
    arr = np.asarray(cover)[:144, :448]
    accent = (arr[:, :, 1] > 120) & (arr[:, :, 2] > 120) & (arr[:, :, 0] < 80)
    ys, xs = np.where(accent)
    assert len(ys) > 0
    assert int(ys.max() - ys.min() + 1) >= 50
    assert int(xs.max() - xs.min() + 1) >= 70


def test_standardized_filenames_and_cover_title_hash(tmp_path: Path):
    cfg = load_editorial_config()
    manifest = ProjectManifest(
        project_id="proj_test",
        source=MediaSource(
            render_video=str(tmp_path / "src.mp4"),
            analysis_video=str(tmp_path / "src.mp4"),
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            duration_s=3600.0,
        ),
        metadata=VideoMetadata(
            channel="All-In Podcast",
            channel_zh="All-In播客",
            published_date="2026-11-17",
            original_title="Databricks CEO Interview",
        ),
        remix=RemixConfig(
            enabled=True,
            title="AGI落地：企业AI的真实拐点",
            items=[
                RemixItem(
                    remix_id="rmx_01",
                    order=1,
                    enabled=True,
                    start_utt=1,
                    end_utt=5,
                    start_s=12.0,
                    end_s=92.0,
                )
            ],
        ),
    )
    clip = ClipItem(
        clip_id="clip_01",
        index=1,
        enabled=True,
        categories=["企业AI"],
        title="超越问数：Genie如何连接企业本体/图谱?",
        start_utt=10,
        end_utt=30,
        start_s=185.0,
        end_s=365.0,
    )

    clip_name = build_clip_filename(clip, manifest, published_date="2026-11-17")
    assert clip_name.startswith("01_") and clip_name.endswith(".mp4")
    assert "All-In" in clip_name
    assert "2026-11-17" in clip_name
    assert "03m05s-06m05s" in clip_name
    assert "超越问数" in clip_name
    assert ":" not in clip_name and "/" not in clip_name

    remix_name = build_remix_filename(manifest, published_date="2026-11-17")
    assert remix_name.startswith("00_Remix_") and remix_name.endswith(".mp4")
    assert "All-In" in remix_name
    assert "2026-11-17" in remix_name
    assert "01m" in remix_name
    assert ":" not in remix_name and "/" not in remix_name

    base_render_hash = compute_clip_render_hash(clip, manifest.source.render_video)
    base_cover_hash = compute_cover_hash(
        key="clip_01",
        title=(clip.cover_title or clip.title),
        categories=clip.categories,
        start_s=clip.start_s,
        end_s=clip.end_s,
        manifest=manifest,
        cfg=cfg,
        published_date="2026-11-17",
    )

    clip_edited = clip.model_copy(update={"cover_title": "Genie如何重塑企业数据决策"})
    edited_render_hash = compute_clip_render_hash(clip_edited, manifest.source.render_video)
    edited_cover_hash = compute_cover_hash(
        key="clip_01",
        title=(clip_edited.cover_title or clip_edited.title),
        categories=clip_edited.categories,
        start_s=clip_edited.start_s,
        end_s=clip_edited.end_s,
        manifest=manifest,
        cfg=cfg,
        published_date="2026-11-17",
    )

    assert edited_render_hash == base_render_hash
    assert edited_cover_hash != base_cover_hash


def test_crop_frame_face_safe_two_shot_portrait_picks_strongest_face():
    from PIL import Image

    im = Image.new("RGB", (1920, 1080), (60, 75, 95))
    faces = [
        FaceBox(x=0.14, y=0.20, w=0.20, h=0.40, quality=0.55),
        FaceBox(x=0.66, y=0.18, w=0.24, h=0.44, quality=0.80),
    ]
    cropped, new_faces = crop_frame_face_safe(im, 1080, 1440, faces, safe_bottom_ratio=0.68)
    assert cropped.size == (1080, 1440)
    assert len(new_faces) == 1
    assert 0.25 <= new_faces[0].cx <= 0.75


def test_cover_multi_aspect_long_chinese_title(tmp_path: Path):
    from PIL import Image

    raw_im = Image.new("RGB", (1920, 1080), (95, 115, 135))
    faces = [FaceBox(x=0.38, y=0.18, w=0.24, h=0.42, quality=0.75)]
    title = "超越传统问数：企业级决策智能如何重构全员数据分析"
    for w, h in ((1920, 1080), (1080, 810), (1080, 1440)):
        out = render_natural_cover_image(
            frame_img=raw_im,
            faces=faces,
            width=w,
            height=h,
            badge_text="REMIX  ·  高光集锦",
            dur_text="06:10",
            title=title,
            meta_parts=["阿里·戈德西", "All-In Podcast", "2026-11-17"],
        )
        assert out.size == (w, h)


def test_autosub_cover_cache_reuses_clipcut_platform_covers(tmp_path: Path):
    from PIL import Image

    cfg = load_editorial_config()
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "clips"
    work_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    hero_dir = work_dir / "hero_frames"
    hero_dir.mkdir(parents=True)
    hero_jpg = hero_dir / "cand_00.jpg"
    Image.new("RGB", (1920, 1080), (85, 105, 130)).save(hero_jpg)
    (hero_dir / "index.json").write_text(
        json.dumps(
            {
                "schema": HERO_POOL_SCHEMA_VERSION,
                "source": str(tmp_path / "clean.mp4"),
                "frames": [
                    {
                        "image_path": str(hero_jpg),
                        "timestamp_s": 25.0,
                        "is_two_shot": False,
                        "score": 4.2,
                        "from_fallback": False,
                        "faces": [{"x": 0.38, "y": 0.18, "w": 0.22, "h": 0.42, "quality": 0.78, "yaw": 0.0}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    dummy_mp4 = out_dir / "00_Remix_All-In-Podcast_AGI已至_2026-11-17_06m10s.mp4"
    import subprocess

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=640x360:d=1.2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(dummy_mp4),
        ],
        check=True,
    )
    clean_mp4 = tmp_path / "clean.mp4"
    clean_mp4.write_bytes(dummy_mp4.read_bytes())

    title = "AGI已至：企业AI落地困境与奇点证伪"
    manifest = ProjectManifest(
        project_id="proj_cover_sync",
        source=MediaSource(
            render_video=str(tmp_path / "clean.mp4"),
            analysis_video=str(tmp_path / "clean.mp4"),
            work_dir=str(work_dir),
            output_dir=str(out_dir),
            duration_s=1800.0,
        ),
        metadata=VideoMetadata(
            channel="All-In Podcast",
            channel_zh="All-In播客",
            guest_zh="阿里·戈德西",
            published_date="2026-11-17",
        ),
        remix=RemixConfig(
            enabled=True,
            title=title,
            cover_title=title,
            output_file=str(dummy_mp4),
            items=[RemixItem(remix_id="rmx_01", order=1, enabled=True, start_utt=1, end_utt=4, start_s=10.0, end_s=80.0)],
        ),
    )
    store = ProjectStore(work_dir)
    store.save(manifest)

    written = sync_platform_covers_for_target(
        manifest=manifest,
        store=store,
        cfg=cfg,
        target="remix",
        platforms=["bilibili", "wechat", "xiaohongshu"],
    )
    assert len(written) == 5

    bili_wide = out_dir / f"{dummy_mp4.stem}.cover.bili.jpg"
    bili_share = out_dir / f"{dummy_mp4.stem}.cover.bili.4x3.jpg"
    wx_port = out_dir / f"{dummy_mp4.stem}.cover.wechat.jpg"
    wx_share = out_dir / f"{dummy_mp4.stem}.cover.wechat.share.jpg"
    orig_bytes = {p: p.read_bytes() for p in (bili_wide, bili_share, wx_port, wx_share)}

    cu = _load_autosub_cover_utils()
    assert cu is not None
    assert cu.cover_style_matches(str(bili_wide), title, "wide")
    assert cu.cover_style_matches(str(bili_share), title, "share")
    assert cu.cover_style_matches(str(wx_port), title, "portrait")
    assert cu.cover_style_matches(str(wx_share), title, "share")

    ret_bili = cu.generate_platform_covers(str(dummy_mp4), "bilibili", title)
    ret_wx = cu.generate_platform_covers(str(dummy_mp4), "wechat", title)
    assert Path(ret_bili[0]).read_bytes() == orig_bytes[bili_wide]
    assert Path(ret_bili[1]).read_bytes() == orig_bytes[bili_share]
    assert Path(ret_wx[0]).read_bytes() == orig_bytes[wx_port]
    assert Path(ret_wx[1]).read_bytes() == orig_bytes[wx_share]


def test_crop_frame_face_safe_prioritizes_guest_over_larger_host():
    from PIL import Image

    im = Image.new("RGB", (1920, 1080), (60, 75, 95))
    # Left face is smaller Guest (is_guest=True); right face is larger Host (is_guest=False)
    faces = [
        FaceBox(x=0.14, y=0.22, w=0.18, h=0.36, quality=0.55, is_guest=True),
        FaceBox(x=0.66, y=0.18, w=0.26, h=0.48, quality=0.85, is_guest=False),
    ]
    cropped, new_faces = crop_frame_face_safe(im, 1080, 1440, faces, safe_bottom_ratio=0.68)
    assert cropped.size == (1080, 1440)
    assert len(new_faces) == 1
    assert new_faces[0].is_guest is True
    assert 0.25 <= new_faces[0].cx <= 0.75


def test_score_candidate_frame_rejects_host_and_boosts_guest(tmp_path: Path):
    from PIL import Image, ImageDraw

    img_p = tmp_path / "bright.jpg"
    im = Image.new("RGB", (320, 180), (90, 100, 115))
    ImageDraw.Draw(im).rectangle([40, 20, 280, 150], fill=(170, 145, 130))
    im.save(img_p)

    guest_emb = [1.0, 0.0, 0.0, 0.0]
    host_emb = [0.0, 1.0, 0.0, 0.0]
    prof = GuestProfile(
        source=str(tmp_path / "src.mp4"),
        guest_name="Ali Ghodsi",
        guest_embedding=guest_emb,
        host_embeddings=[host_emb],
    )

    host_face = [FaceBox(x=0.36, y=0.18, w=0.24, h=0.45, quality=0.75, embedding=host_emb)]
    sc_host, vf_host, _ = score_candidate_frame(img_p, host_face, prefer_two_shot=True, guest_profile=prof)
    assert sc_host < 1.0
    assert vf_host[0].is_guest is False

    guest_face = [FaceBox(x=0.36, y=0.18, w=0.24, h=0.45, quality=0.75, embedding=guest_emb)]
    sc_guest, vf_guest, _ = score_candidate_frame(img_p, guest_face, prefer_two_shot=True, guest_profile=prof)
    assert sc_guest > 3.5
    assert vf_guest[0].is_guest is True


def test_cinema_fit_width_preserves_two_shot_in_4x3():
    from PIL import Image

    im = Image.new("RGB", (1920, 1080), (90, 105, 125))
    faces = [
        FaceBox(x=0.12, y=0.32, w=0.22, h=0.40, quality=0.60, is_guest=True),
        FaceBox(x=0.66, y=0.34, w=0.22, h=0.40, quality=0.65, is_guest=False),
    ]
    out, mapped_faces = compose_cinema_fit_width_frame(im, 1080, 810, faces)
    assert out.size == (1080, 810)
    assert len(mapped_faces) == 2

    rendered = render_natural_cover_image(
        frame_img=im,
        faces=faces,
        width=1080,
        height=810,
        badge_text="REMIX  ·  高光集锦",
        dur_text="06:10",
        title="AGI已至：企业AI落地困境与奇点证伪",
        meta_parts=["阿里·戈德西", "All-In Podcast", "2026-11-17"],
    )
    assert rendered.size == (1080, 810)


def test_updated_model_catalog_and_fallback_chain():
    from clipcut.llm import MODEL_CATALOG

    cfg = load_editorial_config()
    m_cfg = cfg["models"]
    fb = m_cfg["text_fallback_models"]
    for required in ("qwen4-max", "glm-5.3", "kimi-k3.1-pro", "deepseek-v4-pro", "glm-5.2"):
        assert required in fb
    assert not any("gemini" in str(item).lower() for item in fb)
    assert not any("gemini" in str(item).lower() for item in m_cfg["multimodal_fallback_models"])
    assert "qwen-max" not in fb
    assert "qwen3.7-max" not in fb

    text_models = {item["model"] for item in MODEL_CATALOG["text"]}
    for required in ("qwen4-max", "qwen3.8-max", "glm-5.3", "glm-5.2", "kimi-k3.1-pro", "deepseek-v4-pro", "MiniMax/MiniMax-M3"):
        assert required in text_models


def test_autosub_cover_utils_reloads_on_mtime_change(tmp_path: Path, monkeypatch):
    import os
    from clipcut.render import renderer as r_mod

    fake_cu = tmp_path / "cover_utils.py"
    fake_cu.write_text('_COVER_STYLE_VERSION = "test-v1"\n', encoding="utf-8")
    os.utime(fake_cu, (1700000100.0, 1700000100.0))

    monkeypatch.setattr(r_mod, "_AUTOSUB_COVER_UTILS_PATH", fake_cu)
    monkeypatch.setattr(r_mod, "_AUTOSUB_COVER_UTILS_CACHE", None)

    mod1 = r_mod._load_autosub_cover_utils()
    assert mod1 is not None
    assert mod1._COVER_STYLE_VERSION == "test-v1"

    fake_cu.write_text('_COVER_STYLE_VERSION = "test-v2"\n', encoding="utf-8")
    os.utime(fake_cu, (1700000200.0, 1700000200.0))

    mod2 = r_mod._load_autosub_cover_utils()
    assert mod2 is not None
    assert mod2._COVER_STYLE_VERSION == "test-v2"


def test_publish_default_metadata_separates_title_and_cover_title(tmp_path: Path):
    from clipcut.publish.publishers import _default_target_metadata

    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(b"0")
    out_dir = tmp_path / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest = ProjectManifest(
        project_id="p_pub_titles",
        source=MediaSource(
            input_path=str(src_mp4),
            render_video=str(src_mp4),
            analysis_video=str(src_mp4),
            work_dir=str(work_dir),
            output_dir=str(out_dir),
            duration_s=300.0,
        ),
        metadata=VideoMetadata(
            channel="Sourcery",
            channel_zh="Sourcery",
            guest_zh="加文·贝克 (Gavin Baker)",
            published_date="2026-11-19",
        ),
        clips=[
            ClipItem(
                clip_id="clip_01",
                index=1,
                title="切片主标题A",
                cover_title="封面短标题A",
                start_utt=0,
                end_utt=1,
                start_s=10.0,
                end_s=70.0,
            ),
            ClipItem(
                clip_id="clip_02",
                index=2,
                title="切片主标题B",
                cover_title="",
                start_utt=2,
                end_utt=3,
                start_s=80.0,
                end_s=140.0,
            ),
        ],
        remix=RemixConfig(
            enabled=True,
            title="AI基建长周期与黄仁勋的供应链护城河",
            cover_title="黄仁勋在台湾是活神仙",
            items=[RemixItem(remix_id="rmx_01", order=1, enabled=True, start_utt=0, end_utt=1, start_s=10.0, end_s=70.0)],
        ),
    )

    _, rmx_title, rmx_cover, _, _, _ = _default_target_metadata(manifest, "remix")
    assert rmx_title == "AI基建长周期与黄仁勋的供应链护城河"
    assert rmx_cover == "黄仁勋在台湾是活神仙"

    _, c1_title, c1_cover, _, _, _ = _default_target_metadata(manifest, "clip_01")
    assert c1_title == "切片主标题A"
    assert c1_cover == "封面短标题A"

    _, c2_title, c2_cover, _, _, _ = _default_target_metadata(manifest, "clip_02")
    assert c2_title == "切片主标题B"
    assert c2_cover == "切片主标题B"

    manifest.remix.cover_title = ""
    _, rmx2_title, rmx2_cover, _, _, _ = _default_target_metadata(manifest, "remix")
    assert rmx2_title == "AI基建长周期与黄仁勋的供应链护城河"
    assert rmx2_cover == "AI基建长周期与黄仁勋的供应链护城河"


def test_publish_stale_ui_title_guard(tmp_path: Path, monkeypatch):
    import subprocess
    import sys
    from clipcut.publish import publishers as pub_mod

    clip_mp4 = tmp_path / "clip_01.mp4"
    clip_mp4.write_bytes(b"0")
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    fake_script = tmp_path / "fake_bili.py"
    fake_script.write_text("# stub\n", encoding="utf-8")

    manifest = ProjectManifest(
        project_id="p_stale_guard",
        source=MediaSource(
            input_path=str(clip_mp4),
            render_video=str(clip_mp4),
            analysis_video=str(clip_mp4),
            work_dir=str(work_dir),
            output_dir=str(tmp_path),
            duration_s=120.0,
        ),
        clips=[
            ClipItem(
                clip_id="clip_01",
                index=1,
                title="切片主标题A",
                cover_title="封面短标题A",
                output_file=str(clip_mp4),
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=60.0,
            ),
        ],
    )
    store = ProjectStore(work_dir)
    store.save(manifest)

    captured_cmds: list[list[str]] = []

    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {"bilibili": {"python": sys.executable, "script": fake_script}},
    )

    def _fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="BV1test123456", stderr="")

    monkeypatch.setattr(pub_mod.subprocess, "run", _fake_run)

    # Stale UI (ui_schema is None) accidentally submits cover_title as title
    pub_mod.publish_to_platforms(
        store=store,
        target="clip_01",
        platforms=["bilibili"],
        title="封面短标题A",
        cover_title="封面短标题A",
        ui_schema=None,
    )
    assert len(captured_cmds) == 1
    cmd1 = captured_cmds[0]
    script_idx1 = cmd1.index(str(fake_script))
    assert cmd1[script_idx1 + 2] == "切片主标题A"
    assert cmd1[cmd1.index("--cover-title") + 1] == "封面短标题A"

    # Updated UI (ui_schema=2) deliberately submits matching title and cover_title
    pub_mod.publish_to_platforms(
        store=store,
        target="clip_01",
        platforms=["bilibili"],
        title="封面短标题A",
        cover_title="封面短标题A",
        ui_schema=2,
    )
    assert len(captured_cmds) == 2
    cmd2 = captured_cmds[1]
    script_idx2 = cmd2.index(str(fake_script))
    assert cmd2[script_idx2 + 2] == "封面短标题A"
    assert cmd2[cmd2.index("--cover-title") + 1] == "封面短标题A"


def test_publishers_missing_local_config_is_safe(tmp_path: Path, monkeypatch):
    from clipcut.publish.publishers import get_platforms_status

    monkeypatch.setenv("CLIPCUT_LOCAL_CONFIG", str(tmp_path / "nonexistent.yaml"))
    for var in (
        "CLIPCUT_WECHAT_SCRIPT",
        "CLIPCUT_WECHAT_PYTHON",
        "WECHAT_BROWSER_DATA_DIR",
        "CLIPCUT_BILI_SCRIPT",
        "CLIPCUT_BILI_PYTHON",
        "CLIPCUT_BILI_LOGIN_SCRIPT",
        "CLIPCUT_BILI_COOKIES",
        "CLIPCUT_XHS_SCRIPT",
        "CLIPCUT_XHS_PYTHON",
        "CLIPCUT_XHS_LOGIN_SCRIPT",
        "CLIPCUT_XHS_COOKIES",
    ):
        monkeypatch.delenv(var, raising=False)

    status = get_platforms_status()
    assert set(status.keys()) == {"wechat", "bilibili", "xiaohongshu"}
    for plat in ("wechat", "bilibili", "xiaohongshu"):
        assert status[plat]["logged_in"] is False
        assert status[plat]["python_ready"] is False


def test_format_concat_file_entry_escapes_single_quotes_and_uses_relative_path(tmp_path: Path):
    from clipcut.render.renderer import _format_concat_file_entry

    base_dir = tmp_path / "Building Legal Agents When You Can't See the Data" / "remix_tmp"
    base_dir.mkdir(parents=True)
    seg_file = base_dir / "seg_'01'.mp4"
    entry = _format_concat_file_entry(seg_file, base_dir)
    assert entry == r"file 'seg_'\''01'\''.mp4'"

    outside_file = tmp_path / "other" / "it's_cool.mp4"
    outside_file.parent.mkdir(parents=True)
    outside_entry = _format_concat_file_entry(outside_file, base_dir)
    assert r"'\''" in outside_entry


def test_select_curated_top_clips_covers_editorial_pillars(tmp_path: Path):
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, VideoMetadata
    from clipcut.pipeline.verify_and_plan import select_curated_top_clips

    clips = [
        ClipItem(clip_id="c01", index=1, enabled=True, title="开场介绍客套", summary="团队背景介绍", score=7.8, start_utt=0, end_utt=5, start_s=0, end_s=50),
        ClipItem(clip_id="c02", index=2, enabled=True, title="律师要可靠结果而非模型名", categories=["exciting_dialogue"], summary="激烈反驳模型选择器", score=8.9, start_utt=6, end_utt=10, start_s=50, end_s=150),
        ClipItem(clip_id="c03", index=3, enabled=True, title="初级律师不会简单消失", summary="按小时计费与合伙制危机辩论", score=8.9, start_utt=11, end_utt=15, start_s=150, end_s=250),
        ClipItem(clip_id="c04", index=4, enabled=True, title="看不到客户机密数据如何做AI", summary="无数据下的产品优化指标", score=9.2, start_utt=16, end_utt=20, start_s=250, end_s=350),
        ClipItem(clip_id="c05", index=5, enabled=True, title="前线部署工程师FDE落地", categories=["hot_topic"], summary="FDE入驻客户实操落地", score=9.0, start_utt=21, end_utt=25, start_s=350, end_s=450),
        ClipItem(clip_id="c06", index=6, enabled=True, title="常规文字校对流程", summary="转写校对小细节", score=7.6, start_utt=26, end_utt=30, start_s=450, end_s=500),
    ]

    manifest = ProjectManifest(
        project_id="curation-test",
        source=MediaSource(work_dir=str(tmp_path), render_video="v.mp4", analysis_video="v.mp4", output_dir=str(tmp_path / "out"), duration_s=500, width=1920, height=1080, fps=30),
        metadata=VideoMetadata(original_title="Building Legal Agents When You Can't See the Data", description="", channel="", guest_zh="", channel_zh="", original_theme_zh="", metadata_source="manual"),
        clips=clips,
    )

    curated = select_curated_top_clips(manifest, n=5)
    assert len(curated) == 5
    curated_ids = [c.clip_id for c, _ in curated]

    # Verify key editorial pillars are captured:
    # 1. c04 (Theme): 看不到客户机密数据
    assert "c04" in curated_ids
    # 2. c03 (Controversy): 初级律师不会消失/计费合伙制
    assert "c03" in curated_ids
    # 3. c02 (Exciting): 激烈交锋
    assert "c02" in curated_ids
    # 4. c05 (Practice/FDE): 前线部署
    assert "c05" in curated_ids
    # Not chronological c01-c05; low value c01 should NOT crowd out high value ones
    tags = {c.clip_id: tag for c, tag in curated}
    assert "核心主题" in tags["c04"]
    assert "行业争议" in tags["c03"]
    assert "精彩交锋" in tags["c02"]
    assert "硬核实操" in tags["c05"]


def test_compilation_render_hash_tracks_enabled_clips_and_cards(tmp_path: Path):
    from clipcut.models import ClipItem, CompilationConfig, MediaSource, ProjectManifest, VideoMetadata
    from clipcut.pipeline.verify_and_plan import compute_compilation_render_hash

    manifest = ProjectManifest(
        project_id="comp-hash-test",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="v.mp4",
            analysis_video="v.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=100.0,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="Test",
            description="",
            channel="",
            guest_zh="",
            channel_zh="",
            original_theme_zh="",
            metadata_source="manual",
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="Part A", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="Part B", start_utt=1, end_utt=2, start_s=10.0, end_s=20.0),
        ],
        compilation=CompilationConfig(enabled=True, title="精选集", card_duration_s=1.8),
    )

    h1 = compute_compilation_render_hash(manifest)
    manifest.clips[1].enabled = False
    h2 = compute_compilation_render_hash(manifest)
    assert h1 != h2

    manifest.clips[1].enabled = True
    manifest.compilation.card_duration_s = 2.5
    h3 = compute_compilation_render_hash(manifest)
    assert h3 != h1

    manifest.compilation.card_duration_s = 1.8
    manifest.clips[0].title = "Part A Edited"
    h4 = compute_compilation_render_hash(manifest)
    assert h4 != h1


def test_parse_publish_progress_all_platforms():
    from clipcut.publish.publishers import _parse_publish_progress

    # Bilibili
    assert _parse_publish_progress("bilibili", "Progress: 42.5%", 0.0, "准备中")[:2] == (42.5, "上传中")
    assert _parse_publish_progress("bilibili", ">>> 正在上传B站封面...", 96.0, "处理封面")[:2] == (97.0, "传封面")
    # Ignore 99.0% downgrade once cover upload stage started
    assert _parse_publish_progress("bilibili", "Progress: 99.0%", 97.0, "传封面") is None

    # WeChat (lock wait, upload %, transcode %, cover editor)
    assert _parse_publish_progress("wechat", ">>> 仍在等待微信浏览器 profile 锁（30 秒）...", 2.0, "排队锁")[:2] == (
        2.0,
        "排队锁30s",
    )
    assert _parse_publish_progress("wechat", ">>> 上传中: 50% (dom)", 15.0, "开始上传")[:2] == (45.0, "上传中")
    assert _parse_publish_progress("wechat", ">>> 转码中: 50% (dom)", 75.0, "上传中")[:2] == (81.0, "转码中")
    assert _parse_publish_progress("wechat", ">>> 横竖双封面均已回读确认", 88.0, "设封面")[:2] == (94.0, "封面完成")

    # WeChat share-first sequential cover intermediate save must not advance to 96%/98%
    assert _parse_publish_progress("wechat", ">>> 正在设置分享封面 (1/2)...", 88.0, "设封面")[:2] == (
        88.0,
        "设分享封面",
    )
    assert _parse_publish_progress("wechat", ">>> 保存中转草稿以继续设置第二张封面...", 88.0, "设分享封面")[:2] == (
        90.0,
        "中转存草稿",
    )
    assert _parse_publish_progress("wechat", ">>> 点击存草稿按钮...", 90.0, "中转存草稿")[:2] == (
        90.0,
        "中转存草稿",
    )
    assert _parse_publish_progress("wechat", ">>> 正在到草稿箱核验保存结果...", 90.0, "中转存草稿")[:2] == (
        91.0,
        "中转核验",
    )
    assert _parse_publish_progress("wechat", ">>> 正在设置个人主页封面 (2/2)...", 91.0, "中转核验")[:2] == (
        92.0,
        "设主页封面",
    )
    assert _parse_publish_progress("wechat", ">>> 点击存草稿按钮...", 92.0, "设封面")[:2] == (
        96.0,
        "提交中",
    )
    assert _parse_publish_progress("wechat", ">>> 正在到草稿箱核验保存结果...", 96.0, "提交中")[:2] == (
        98.0,
        "核验中",
    )

    # Xiaohongshu
    assert _parse_publish_progress("xiaohongshu", "   ... 已等待 20 秒，持续检测中 ...", 50.0, "上传分析")[:2] == (
        58.0,
        "分析20s",
    )
    assert _parse_publish_progress("xiaohongshu", ">>> 正在上传配套封面...", 85.0, "上传完成")[:2] == (88.0, "传封面")


def test_bilibili_tags_are_normalized_and_metadata_error_is_diagnosed():
    from clipcut.publish.publishers import _diagnose_publish_failure, normalize_bilibili_tags

    tags = normalize_bilibili_tags(
        [
            "Serval",
            "Forward Deployed Engineer (FDE)",
            "Palantir",
            "AI-native SaaS",
            "AI",
            "深度访谈",
            "AI",
            "",
        ]
    )
    assert tags == ["Serval", "FDE", "Palantir", "AI-native SaaS", "AI", "深度访谈"]
    assert all(len(tag) <= 20 for tag in tags)
    assert normalize_bilibili_tags(["", " "]) == ["人工智能", "AI"]

    code, summary, detail, solution = _diagnose_publish_failure(
        "bilibili",
        lines=["接口返回错误代码：21005，信息：Tag不能为空，总数量不能超过12个。"],
        last_stage="提交发布",
        last_pct=99.0,
    )
    assert code == "metadata_invalid"
    assert summary == "B站发布元数据不合规"
    assert "标签" in detail
    assert "重试" in solution


def test_bilibili_deleted_archive_is_diagnosed_and_loop_noise_filtered():
    from clipcut.publish.publishers import _clean_diagnostic_tail, _diagnose_publish_failure

    lines = [
        ">>> ⚠️ 带原 cid 提交编辑失败: 接口返回错误代码：10010，信息：当前稿件已锁定，可能处于以下状态之一(审核锁定,用户删除)。",
        "RuntimeError: Event loop is closed",
        "<sys>:0: RuntimeWarning: coroutine '__clean.<locals>.__clean_task' was never awaited",
        "RuntimeWarning: Enable tracemalloc to get the object allocation traceback",
    ]
    tail = _clean_diagnostic_tail(lines)
    assert "10010" in tail
    assert "Event loop is closed" not in tail
    assert "tracemalloc" not in tail

    code, summary, detail, solution = _diagnose_publish_failure(
        "bilibili",
        lines=lines,
        last_stage="提交发布",
        last_pct=99.0,
    )
    assert code == "archive_gone"
    assert summary == "B站原稿件已删除或锁定"
    assert "复位状态" in solution


def test_publish_to_platforms_runs_in_parallel_and_streams_cr_progress(tmp_path: Path, monkeypatch):
    import sys
    import time
    import clipcut.publish.publishers as pub_mod

    vfile = tmp_path / "demo.mp4"
    vfile.write_bytes(b"0" * 2048)

    timings_file = tmp_path / "timings.jsonl"
    wx_script = tmp_path / "wx_dummy.py"
    wx_script.write_text(
        f"""
import json, sys, time
t0 = time.monotonic()
sys.stdout.write(">>> 已获得微信浏览器 profile 锁: /tmp/lock\\n")
sys.stdout.write("\\r>>> 上传中: 40% (dom)\\r")
sys.stdout.flush()
time.sleep(0.5)
sys.stdout.write("\\r>>> 转码中: 50% (dom)\\r")
sys.stdout.write("\\n>>> 存草稿完成！\\n")
sys.stdout.flush()
with open({str(timings_file)!r}, "a") as f:
    f.write(json.dumps({{"plat": "wechat", "t0": t0, "t1": time.monotonic()}}) + "\\n")
""",
        encoding="utf-8",
    )
    bili_script = tmp_path / "bili_dummy.py"
    bili_script.write_text(
        f"""
import json, sys, time
t0 = time.monotonic()
sys.stdout.write("Progress: 60.0%\\n")
sys.stdout.flush()
time.sleep(0.5)
sys.stdout.write(">>> B站API返回: {{'bvid': 'BV1234567890'}}\\n")
sys.stdout.flush()
with open({str(timings_file)!r}, "a") as f:
    f.write(json.dumps({{"plat": "bilibili", "t0": t0, "t1": time.monotonic()}}) + "\\n")
""",
        encoding="utf-8",
    )

    store = ProjectStore(tmp_path)
    manifest = ProjectManifest(
        project_id="parallel-pub-test",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video=str(vfile),
            analysis_video=str(vfile),
            output_dir=str(tmp_path),
            duration_s=15.0,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="Parallel Test",
            description="",
            channel="",
            guest_zh="",
            channel_zh="",
            original_theme_zh="",
            metadata_source="manual",
        ),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="Clip One",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=10.0,
                output_file=str(vfile),
            )
        ],
    )
    store.save(manifest)

    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script, "profile_dir": None},
            "bilibili": {"label": "B站", "python": sys.executable, "script": bili_script},
        },
    )

    t_start = time.monotonic()
    out_manifest = pub_mod.publish_to_platforms(
        store=store,
        target="c1",
        platforms=["wechat", "bilibili"],
        title="Parallel Test",
        cover_title="Parallel Cover",
        desc="desc",
        tags=["AI"],
        is_public=False,
        ui_schema=2,
    )
    elapsed = time.monotonic() - t_start

    # Both scripts sleep 0.5s: serial would take >= 1.0s; parallel finishes in < 0.90s
    assert elapsed < 0.90

    rows = [json.loads(line) for line in timings_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    by_plat = {r["plat"]: r for r in rows}
    assert max(by_plat["wechat"]["t0"], by_plat["bilibili"]["t0"]) < min(
        by_plat["wechat"]["t1"], by_plat["bilibili"]["t1"]
    )

    recs = {r.platform: r for r in out_manifest.clips[0].publish_records}
    assert recs["wechat"].status == "draft"
    assert recs["wechat"].progress_pct == 100.0
    assert recs["bilibili"].status == "draft"
    assert recs["bilibili"].progress_pct == 100.0
    assert recs["bilibili"].url_or_id == "https://www.bilibili.com/video/BV1234567890"

    logs_text = "\n".join(store.read_logs(tail=100))
    assert "[上传中]" in logs_text or "[转码中]" in logs_text
    assert "[并行发布" in logs_text or "并行发布" in logs_text


def test_plan_remix_fallback_when_no_clips_enabled(tmp_path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import plan_remix_from_clips
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-remix-fallback",
        source=MediaSource(
            analysis_video=str(tmp_path / "vid.mp4"),
            render_video=str(tmp_path / "vid.mp4"),
            duration_s=600.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        metadata=VideoMetadata(original_title="法律智能体落地", original_theme_zh="不可见数据下的法律智能体"),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=5.0, zh="第一句测试话语"),
            Utterance(id=1, start_s=5.0, end_s=10.0, zh="第二句测试话语"),
            Utterance(id=2, start_s=10.0, end_s=15.0, zh="第三句关键结论"),
        ],
        clips=[
            # Notice enabled=False: user unchecked all clips!
            ClipItem(clip_id="c1", index=1, enabled=False, title="切片1", start_utt=0, end_utt=2, start_s=0.0, end_s=15.0),
        ],
    )
    store.save(m)

    mock_resp = {
        "remix_title": "AI自主遴选高光",
        "editorial_thesis": "自主挑选最佳切片",
        "themes": [
            {
                "theme_id": "TH01",
                "group_label": "核心洞察",
                "card_title": "AI自主遴选观点",
                "segments": [
                    {
                        "source_clip_id": "c1",
                        "start_utt": 0,
                        "end_utt": 2,
                        "quote": "第一句...关键结论",
                        "editorial_reason": "核心结论",
                        "beat_type": "punchline",
                    }
                ],
            }
        ],
    }

    class MockLLMResult:
        parsed = mock_resp
        provider = "dashscope"
        model = "qwen3.8-max"
        prompt_tokens = 100
        output_tokens = 100
        elapsed_ms = 50

    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json",
        lambda *args, **kwargs: MockLLMResult(),
    )

    planned = plan_remix_from_clips(m, store, {}, run_id="test")
    # Must NOT be emptied! AI autonomously curated it!
    assert len(planned.remix.items) == 1
    assert planned.remix.items[0].card_title == "AI自主遴选观点"
    assert planned.remix.title == "AI自主遴选高光（速览混剪）"


def test_wechat_publish_passes_collection_argument(tmp_path, monkeypatch):
    import subprocess
    from clipcut.publish.publishers import publish_to_platforms
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    vid = tmp_path / "clips" / "c1.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"dummy")
    wx_script = tmp_path / "wechat_upload.py"
    wx_script.write_text("#!/usr/bin/env python3")

    m = ProjectManifest(
        project_id="test-wechat-collection",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            metadata_source="manual",
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(original_title="法律智能体实践长标题", original_theme_zh="不可见数据法律AI"),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="切片1", start_utt=0, end_utt=1, output_file=str(vid), start_s=0.0, end_s=10.0),
        ],
    )
    store.save(m)

    captured_cmds: list[list[str]] = []

    def mock_run_proc(cmd, env, timeout_s, on_line):
        captured_cmds.append(list(cmd))
        on_line("上传完成！")
        return 0, ["上传完成！"]

    monkeypatch.setattr("clipcut.publish.publishers._run_publish_process", mock_run_proc)
    monkeypatch.setattr("clipcut.publish.publishers.sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        "clipcut.publish.publishers._get_paths",
        lambda: {"wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script}},
    )

    publish_to_platforms(
        store=store,
        target="c1",
        platforms=["wechat"],
        is_public=False,
    )

    assert len(captured_cmds) == 1
    wx_cmd = captured_cmds[0]
    assert "--collection" in wx_cmd
    col_idx = wx_cmd.index("--collection")
    assert wx_cmd[col_idx + 1] == "不可见数据法律AI"[:10]


def test_run_verify_and_plan_stage_calls_plan_remix(tmp_path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import run_verify_and_plan_stage
    from clipcut.receipts import ProjectStore

    vid = tmp_path / "vid.mp4"
    vid.write_bytes(b"dummy")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-verify-plan-returns-manifest",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=120.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=20.0, zh="这是第一句完整观点。"),
            Utterance(id=1, start_s=20.5, end_s=45.0, zh="这是第二句论据展开。"),
            Utterance(id=2, start_s=45.5, end_s=70.0, zh="这是第三句总结陈词。"),
        ],
        candidates=[
            Candidate(
                candidate_id="cand_01",
                categories=["key_dialogue"],
                title="完整论证测试",
                start_utt=0,
                end_utt=2,
                score=8.5,
                needs_multimodal_verify=False,
            )
        ],
    )
    store.save(m)

    class MockLLMResult:
        parsed = {
            "remix_title": "全片高光集锦",
            "editorial_thesis": "直奔核心结论",
            "themes": [
                {
                    "theme_id": "TH01",
                    "group_label": "核心观点",
                    "card_title": "AI自动规划混剪",
                    "segments": [
                        {
                            "source_clip_id": "clip_01",
                            "start_utt": 0,
                            "end_utt": 2,
                            "quote": "这是第一句...总结陈词。",
                            "beat_type": "punchline",
                        }
                    ],
                }
            ],
        }
        provider = "dashscope"
        model = "qwen3.8-max"
        prompt_tokens = 50
        output_tokens = 60
        elapsed_ms = 20

    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json",
        lambda *args, **kwargs: MockLLMResult(),
    )

    out = run_verify_and_plan_stage(m, store, {}, run_id="test_vp")
    assert isinstance(out, ProjectManifest)
    assert len(out.clips) == 1
    assert len(out.remix.items) == 1
    assert out.remix.items[0].card_title == "AI自动规划混剪"
    assert out.remix.planned_source_signature != ""


def test_run_render_stage_auto_plans_and_renders_remix_when_zero_clips_enabled(tmp_path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import compute_remix_source_signature
    from clipcut.receipts import ProjectStore
    from clipcut.render.renderer import run_render_stage

    vid = tmp_path / "vid.mp4"
    vid.write_bytes(b"dummy")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-zero-clips-render-remix",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=300.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=8.0, zh="开场第一句。"),
            Utterance(id=1, start_s=9.0, end_s=18.0, zh="核心反直觉金句。"),
            Utterance(id=2, start_s=40.0, end_s=55.0, zh="第二部分结论。"),
        ],
        clips=[
            ClipItem(clip_id="clip_01", index=1, enabled=False, title="切片1", start_utt=0, end_utt=1, start_s=0.0, end_s=18.0),
            ClipItem(clip_id="clip_02", index=2, enabled=False, title="切片2", start_utt=2, end_utt=2, start_s=40.0, end_s=55.0),
        ],
        remix=RemixConfig(enabled=True, items=[], planned_source_signature=""),
    )
    store.save(m)

    class MockLLMResult:
        parsed = {
            "remix_title": "零勾选全片精选混剪",
            "themes": [
                {
                    "theme_id": "TH01",
                    "group_label": "全片洞察",
                    "card_title": "反直觉核心判断",
                    "segments": [
                        {
                            "source_clip_id": "clip_01",
                            "start_utt": 0,
                            "end_utt": 1,
                            "quote": "开场第一句...核心反直觉金句。",
                            "beat_type": "punchline",
                        }
                    ],
                }
            ],
        }
        provider = "dashscope"
        model = "qwen3.8-max"
        prompt_tokens = 40
        output_tokens = 50
        elapsed_ms = 10

    monkeypatch.setattr("clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json", lambda *args, **kwargs: MockLLMResult())
    monkeypatch.setattr("clipcut.render.renderer._has_videotoolbox", lambda: False)
    monkeypatch.setattr("clipcut.render.renderer._build_hero_pool_for_manifest", lambda *args, **kwargs: [])

    render_remix_called: list[int] = []

    def fake_render_remix(manifest, store, cfg, use_vt, run_id, **kwargs):
        render_remix_called.append(len(manifest.remix.items))
        out_p = Path(manifest.source.output_dir) / "00_Remix_test.mp4"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"remix-video")
        manifest.remix.output_file = str(out_p)
        manifest.remix.last_rendered_hash = manifest.remix.render_hash
        return out_p

    monkeypatch.setattr("clipcut.render.renderer._render_remix", fake_render_remix)

    res = run_render_stage(m, store, {}, run_id="render_zero")
    assert render_remix_called == [1]
    assert len(res.remix.items) == 1
    assert res.remix.output_file and Path(res.remix.output_file).exists()
    assert res.remix.planned_source_signature == compute_remix_source_signature(res)


def test_run_render_stage_replans_stale_remix_after_selection_change(tmp_path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import compute_remix_source_signature
    from clipcut.receipts import ProjectStore
    from clipcut.render.renderer import run_render_stage

    vid = tmp_path / "vid.mp4"
    vid.write_bytes(b"dummy")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-stale-replan",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=300.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=10.0, zh="第一句。"),
            Utterance(id=1, start_s=10.0, end_s=20.0, zh="第二句。"),
            Utterance(id=2, start_s=30.0, end_s=45.0, zh="第三句。"),
        ],
        clips=[
            ClipItem(clip_id="clip_01", index=1, enabled=True, title="切片1", start_utt=0, end_utt=1, start_s=0.0, end_s=20.0),
            ClipItem(clip_id="clip_02", index=2, enabled=True, title="切片2", start_utt=2, end_utt=2, start_s=30.0, end_s=45.0),
        ],
        remix=RemixConfig(
            enabled=True,
            items=[
                RemixItem(remix_id="rmx_01", order=1, source_clip_id="clip_01", card_title="旧段", start_utt=0, end_utt=0, start_s=0.0, end_s=10.0),
            ],
        ),
    )
    m.remix.planned_source_signature = compute_remix_source_signature(m)
    # Now uncheck all clips so signature becomes stale
    for c in m.clips:
        c.enabled = False
    store.save(m)

    class MockLLMResult:
        parsed = {
            "remix_title": "重新规划的全片混剪",
            "themes": [
                {
                    "theme_id": "TH01",
                    "group_label": "新板块",
                    "card_title": "重新策展卡片",
                    "segments": [
                        {
                            "source_clip_id": "clip_02",
                            "start_utt": 2,
                            "end_utt": 2,
                            "quote": "第三句。",
                            "beat_type": "punchline",
                        }
                    ],
                }
            ],
        }
        provider = "dashscope"
        model = "qwen3.8-max"
        prompt_tokens = 30
        output_tokens = 30
        elapsed_ms = 10

    monkeypatch.setattr("clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json", lambda *args, **kwargs: MockLLMResult())
    monkeypatch.setattr("clipcut.render.renderer._has_videotoolbox", lambda: False)
    monkeypatch.setattr("clipcut.render.renderer._build_hero_pool_for_manifest", lambda *args, **kwargs: [])

    rendered_titles: list[str] = []

    def fake_render_remix(manifest, store, cfg, use_vt, run_id, **kwargs):
        rendered_titles.extend(it.card_title for it in manifest.remix.items)
        out_p = Path(manifest.source.output_dir) / "00_Remix_replan.mp4"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"remix-video-2")
        manifest.remix.output_file = str(out_p)
        manifest.remix.last_rendered_hash = manifest.remix.render_hash
        return out_p

    monkeypatch.setattr("clipcut.render.renderer._render_remix", fake_render_remix)

    res = run_render_stage(m, store, {}, run_id="render_replan")
    assert rendered_titles == ["重新策展卡片"]
    assert res.remix.planned_source_signature == compute_remix_source_signature(res)


def test_plan_remix_user_filtered_excludes_pool_and_preserves_custom_order(tmp_path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import plan_remix_from_clips
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    # User put c2 before c1, left c3 disabled, and there is a remix_only_pool candidate
    m = ProjectManifest(
        project_id="test-custom-order",
        source=MediaSource(
            analysis_video=str(tmp_path / "vid.mp4"),
            render_video=str(tmp_path / "vid.mp4"),
            duration_s=600.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=8.0, zh="C1内容。"),
            Utterance(id=1, start_s=10.0, end_s=18.0, zh="C3未选内容。"),
            Utterance(id=2, start_s=20.0, end_s=28.0, zh="Pool短高光。"),
            Utterance(id=3, start_s=30.0, end_s=38.0, zh="C2重点内容。"),
        ],
        clips=[
            ClipItem(clip_id="c2", index=1, enabled=True, title="切片C2", start_utt=3, end_utt=3, start_s=30.0, end_s=38.0),
            ClipItem(clip_id="c1", index=2, enabled=True, title="切片C1", start_utt=0, end_utt=0, start_s=0.0, end_s=8.0),
            ClipItem(clip_id="c3", index=3, enabled=False, title="切片C3", start_utt=1, end_utt=1, start_s=10.0, end_s=18.0),
        ],
        remix_only_pool=[
            Candidate(candidate_id="p_pool", title="短高光Pool", start_utt=2, end_utt=2, summary="不应进入已选Remix")
        ],
    )
    store.save(m)

    seen_prompts: list[str] = []

    class MockLLMResult:
        # Intentionally return c1 before c2 plus unauthorized c3 and p_pool
        parsed = {
            "remix_title": "自定义顺序混剪",
            "themes": [
                {
                    "theme_id": "TH01",
                    "group_label": "组1",
                    "card_title": "先放了C1",
                    "segments": [
                        {"source_clip_id": "c1", "start_utt": 0, "end_utt": 0, "quote": "C1内容。", "beat_type": "punchline"},
                    ],
                },
                {
                    "theme_id": "TH02",
                    "group_label": "组2",
                    "card_title": "未选与Pool混入",
                    "segments": [
                        {"source_clip_id": "c3", "start_utt": 1, "end_utt": 1, "quote": "C3未选内容。", "beat_type": "punchline"},
                        {"source_clip_id": "p_pool", "start_utt": 2, "end_utt": 2, "quote": "Pool短高光。", "beat_type": "punchline"},
                    ],
                },
                {
                    "theme_id": "TH03",
                    "group_label": "组3",
                    "card_title": "后放了C2",
                    "segments": [
                        {"source_clip_id": "c2", "start_utt": 3, "end_utt": 3, "quote": "C2重点内容。", "beat_type": "punchline"},
                    ],
                },
            ],
        }
        provider = "dashscope"
        model = "qwen3.8-max"
        prompt_tokens = 20
        output_tokens = 20
        elapsed_ms = 10

    def fake_gen(*args, **kwargs):
        seen_prompts.append(kwargs.get("prompt", ""))
        return MockLLMResult()

    monkeypatch.setattr("clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json", fake_gen)

    planned = plan_remix_from_clips(m, store, {}, run_id="test_order")
    assert len(seen_prompts) == 1
    p = seen_prompts[0]
    assert "ShortHighlight p_pool" not in p
    assert "Clip c3" not in p
    assert p.index("Clip c2") < p.index("Clip c1")

    assert [it.source_clip_id for it in planned.remix.items] == ["c2", "c1"]
    assert [it.order for it in planned.remix.items] == [1, 2]
    assert [it.remix_id for it in planned.remix.items] == ["rmx_01", "rmx_02"]


def test_wechat_publish_records_share_cover_unverified_warning(tmp_path, monkeypatch):
    from clipcut.publish.publishers import publish_to_platforms
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    vid = tmp_path / "clips" / "c1.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"dummy")
    wx_script = tmp_path / "wechat_upload.py"
    wx_script.write_text("#!/usr/bin/env python3")

    m = ProjectManifest(
        project_id="test-wechat-share-warning",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="切片1", start_utt=0, end_utt=1, output_file=str(vid), start_s=0.0, end_s=10.0),
        ],
    )
    store.save(m)

    def mock_run_proc(cmd, env, timeout_s, on_line):
        on_line(">>> ⚠️ 警告：分享卡片封面未确认生效，请用 --repair-covers 补修或目视确认")
        on_line(">>> 存草稿完成！")
        return 0, [
            ">>> ⚠️ 警告：分享卡片封面未确认生效，请用 --repair-covers 补修或目视确认",
            ">>> 存草稿完成！",
        ]

    monkeypatch.setattr("clipcut.publish.publishers._run_publish_process", mock_run_proc)
    monkeypatch.setattr("clipcut.publish.publishers.sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        "clipcut.publish.publishers._get_paths",
        lambda: {"wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script}},
    )

    updated = publish_to_platforms(
        store=store,
        target="c1",
        platforms=["wechat"],
        is_public=False,
    )
    rec = updated.clips[0].publish_records[0]
    assert rec.status == "draft"
    assert "分享卡片封面未确认" in rec.message


def test_analyze_anti_fragmentation_budgets_and_prompts():
    from clipcut.pipeline.analyze import (
        _build_pass1_prompt,
        _build_pass2_prompt,
        _compute_clip_budget,
        _compute_topic_budget,
    )

    cfg = load_editorial_config()
    t_min, t_max = _compute_topic_budget(3135.4)
    assert (t_min, t_max) == (9, 17)
    b_min, b_max = _compute_clip_budget(3135.4, cfg)
    assert 6 <= b_min <= b_max <= 12

    utts = [Utterance(id=i, start_s=i * 100.0, end_s=(i + 1) * 100.0, zh=f"第{i}段内容。") for i in range(32)]
    dense_chapters = [
        Chapter(index=i, title=f"ShortCh{i}", start_s=i * 120.0, end_s=(i + 1) * 120.0)
        for i in range(26)
    ]
    m = ProjectManifest(
        project_id="test-anti-frag-prompts",
        source=MediaSource(
            analysis_video="v.mp4",
            render_video="v.mp4",
            duration_s=3135.4,
            work_dir="/tmp/w",
            output_dir="/tmp/o",
        ),
        metadata=VideoMetadata(original_title="Long Interview", chapters=dense_chapters),
        utterances=utts,
        topic_map=[
            TopicMapItem(topic_id="T01", start_utt=0, end_utt=4, start_s=0.0, end_s=499.0, title="话题1", summary="总结1")
        ],
    )
    p1 = _build_pass1_prompt(m, "txt")
    assert f"{t_min}~{t_max} 个话题" in p1
    assert "密集短章节强制归并" in p1

    p2 = _build_pass2_prompt(m, cfg, "txt")
    assert f"{b_min}~{b_max} 支" in p2
    assert "同章/同论证链聚合" in p2


def test_consolidate_adjacent_candidates_respects_chapters_and_limits():
    from clipcut.models import MultimodalVerdict
    from clipcut.pipeline.verify_and_plan import _consolidate_adjacent_candidates

    cfg = load_editorial_config()
    utts = [
        Utterance(id=0, start_s=68.0, end_s=183.0, zh="CH1第一段。"),
        Utterance(id=1, start_s=184.0, end_s=244.0, zh="CH1第二段。"),
        Utterance(id=2, start_s=241.0, end_s=316.0, zh="CH2第一段。"),
        Utterance(id=3, start_s=316.5, end_s=383.0, zh="CH2第二段。"),
        Utterance(id=4, start_s=383.5, end_s=490.0, zh="CH2第三段。"),
        Utterance(id=5, start_s=500.0, end_s=700.0, zh="CH3第一大段。"),
        Utterance(id=6, start_s=702.0, end_s=910.0, zh="CH3第二大段。"),
    ]
    normal_chapters = [
        Chapter(index=0, title="CH1", start_s=60.0, end_s=245.0),
        Chapter(index=1, title="CH2", start_s=245.0, end_s=495.0),
        Chapter(index=2, title="CH3", start_s=495.0, end_s=920.0),
    ]
    m = ProjectManifest(
        project_id="test-consolidate",
        source=MediaSource(
            analysis_video="v.mp4",
            render_video="v.mp4",
            duration_s=1000.0,
            work_dir="/tmp/w",
            output_dir="/tmp/o",
        ),
        metadata=VideoMetadata(chapters=normal_chapters),
        utterances=utts,
    )
    cands = [
        Candidate(candidate_id="C1", chapter_title="CH1", title="背景", start_utt=0, end_utt=0, score=7.8),
        Candidate(candidate_id="C2", chapter_title="CH1", title="转折", start_utt=1, end_utt=1, score=8.1),
        Candidate(candidate_id="C3", chapter_title="CH2", title="OS可改", start_utt=2, end_utt=2, score=9.0),
        Candidate(candidate_id="C4", chapter_title="CH2", title="可塑OS", start_utt=3, end_utt=3, score=8.8),
        Candidate(
            candidate_id="C5",
            chapter_title="CH2",
            title="Linux优势",
            start_utt=4,
            end_utt=4,
            score=9.5,
            multimodal=MultimodalVerdict(status="pass", intensity_score=9.0),
        ),
        # Total ~410s > 360s max_seconds -> must stay separate
        Candidate(candidate_id="C6", chapter_title="CH3", title="大段1", start_utt=5, end_utt=5, score=8.9),
        Candidate(candidate_id="C7", chapter_title="CH3", title="大段2", start_utt=6, end_utt=6, score=8.7),
    ]

    kept, logs = _consolidate_adjacent_candidates(cands, utts, m, cfg)
    assert len(kept) == 4
    # CH1 merged into 1
    assert (kept[0].start_utt, kept[0].end_utt) == (0, 1)
    assert kept[0].candidate_id == "C2"
    # CH2 chained 3-into-1 and kept separate from CH1
    assert (kept[1].start_utt, kept[1].end_utt) == (2, 4)
    assert kept[1].candidate_id == "C5"
    assert kept[1].multimodal.status == "pass"
    # CH3 exceeds max_seconds so stays 2 separate clips
    assert [(k.start_utt, k.end_utt) for k in kept[2:]] == [(5, 5), (6, 6)]
    assert cands[0].disposition == "merged"
    assert cands[2].disposition == "merged"
    assert cands[3].disposition == "merged"
    assert len(logs) == 3

    # Dense short chapters allow merging tiny adjacent fragments across chapter titles
    dense_m = m.model_copy(
        update={
            "source": m.source.model_copy(update={"duration_s": 3000.0}),
            "metadata": VideoMetadata(
                chapters=[
                    Chapter(index=i, title=f"D{i}", start_s=i * 100.0, end_s=(i + 1) * 100.0)
                    for i in range(25)
                ]
            ),
        }
    )
    dense_utts = [
        Utterance(id=0, start_s=100.0, end_s=165.0, zh="短章节A。"),
        Utterance(id=1, start_s=165.5, end_s=235.0, zh="短章节B。"),
    ]
    dense_cands = [
        Candidate(candidate_id="DA", chapter_title="D1", title="短A", start_utt=0, end_utt=0, score=8.0),
        Candidate(candidate_id="DB", chapter_title="D2", title="短B", start_utt=1, end_utt=1, score=8.5),
    ]
    d_kept, d_logs = _consolidate_adjacent_candidates(dense_cands, dense_utts, dense_m, cfg)
    assert len(d_kept) == 1
    assert (d_kept[0].start_utt, d_kept[0].end_utt) == (0, 1)
    assert len(d_logs) == 1


def test_long_video_short_clip_routed_to_remix_pool(tmp_path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import run_verify_and_plan_stage

    cfg = load_editorial_config()
    vid = tmp_path / "long.mp4"
    vid.write_bytes(b"v")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-long-short-routing",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=3100.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[
            Utterance(id=0, start_s=10.0, end_s=70.0, zh="一个60秒的短评论。"),
            Utterance(id=1, start_s=500.0, end_s=620.0, zh="一个120秒的完整深度论证。"),
        ],
        candidates=[
            Candidate(candidate_id="C_short", title="60秒短段", start_utt=0, end_utt=0, score=8.4),
            Candidate(candidate_id="C_full", title="120秒完整段", start_utt=1, end_utt=1, score=9.0),
        ],
    )
    store.save(m)
    monkeypatch.setattr("clipcut.pipeline.verify_and_plan.plan_remix_from_clips", lambda manifest, *a, **kw: manifest)

    out = run_verify_and_plan_stage(m, store, cfg, run_id="test_route")
    assert [c.title for c in out.clips] == ["120秒完整段"]
    assert [p.candidate_id for p in out.remix_only_pool] == ["C_short"]
    assert out.candidates[0].disposition == "remix_only"


def test_cancel_token_kills_subprocess_and_skips_llm_fallbacks():
    import threading
    import time
    from clipcut.cancel import (
        JobCancelToken,
        JobCancelledError,
        run_cancellable_subprocess,
        use_cancel_token,
    )
    from clipcut.llm import ClipCutLLM

    token = JobCancelToken()
    errors: list[BaseException] = []

    def _run_proc():
        try:
            with use_cancel_token(token):
                run_cancellable_subprocess([sys.executable, "-c", "import time; time.sleep(10)"])
        except BaseException as exc:
            errors.append(exc)

    t0 = time.monotonic()
    th = threading.Thread(target=_run_proc, daemon=True)
    th.start()
    time.sleep(0.15)
    token.cancel()
    th.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    assert not th.is_alive()
    assert elapsed < 1.5
    assert len(errors) == 1 and isinstance(errors[0], JobCancelledError)

    # ClipCutLLM.generate_json must propagate JobCancelledError without trying fallback models
    called_models: list[str] = []
    llm = ClipCutLLM({})
    llm.dashscope_key = "test-key"

    def _fake_dashscope(**kwargs):
        called_models.append(kwargs["model"])
        raise JobCancelledError("任务已手动中止")

    llm._call_dashscope = _fake_dashscope  # type: ignore[method-assign]
    with use_cancel_token(JobCancelToken()):
        try:
            llm.generate_json(
                prompt="hi",
                model="qwen3.8-max",
                provider="dashscope",
                fallback_models=["qwen4-max", "glm-5.3"],
            )
            raise AssertionError("expected JobCancelledError")
        except JobCancelledError:
            pass
    assert called_models == ["qwen3.8-max"]


def test_orchestrator_cancel_resets_stage_to_idle_and_writes_receipt(tmp_path, monkeypatch):
    from clipcut.cancel import JobCancelToken, JobCancelledError, check_cancelled
    import clipcut.pipeline.orchestrator as orch

    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"v")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-orch-cancel",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=120.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[Utterance(id=0, start_s=0.0, end_s=10.0, zh="你好。")],
    )
    store.save(m)

    token = JobCancelToken()
    visited: list[str] = []

    def fake_analyze(manifest, st, cfg, rid):
        visited.append("analyze")
        token.cancel()
        check_cancelled()
        return manifest

    def fake_verify(manifest, st, cfg, rid):
        visited.append("verify_and_plan")
        return manifest

    monkeypatch.setattr(orch, "run_analyze_stage", fake_analyze)
    monkeypatch.setattr(orch, "run_verify_and_plan_stage", fake_verify)

    try:
        orch.run_existing_project_stages(
            store.work_dir,
            ["analyze", "verify_and_plan"],
            cancel_token=token,
        )
        raise AssertionError("expected JobCancelledError")
    except JobCancelledError:
        pass

    assert visited == ["analyze"]
    loaded = store.load()
    assert loaded.stages["analyze"].status == "idle"
    assert loaded.stages["analyze"].message == "已手动中止"
    assert loaded.stages["analyze"].error is None
    assert loaded.stages["verify_and_plan"].status == "idle"
    receipts = store.list_receipts(limit=20)
    assert any(r.action == "stage_cancelled" and r.stage == "analyze" for r in receipts)


def test_publish_timeout_formats_actionable_diagnostics_without_raw_command(tmp_path, monkeypatch):
    from clipcut.publish import publishers as pub_mod
    from clipcut.publish.publishers import _PublishTimeoutError, publish_to_platforms
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    vid = tmp_path / "clips" / "c1.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"dummy")
    bili_script = tmp_path / "bili_upload.py"
    bili_script.write_text("#!/usr/bin/env python3")
    wx_script = tmp_path / "wechat_upload.py"
    wx_script.write_text("#!/usr/bin/env python3")

    m = ProjectManifest(
        project_id="test-pub-timeout",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            metadata_source="manual",
            output_dir=str(tmp_path / "clips"),
        ),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="切片1",
                start_utt=0,
                end_utt=1,
                output_file=str(vid),
                start_s=0.0,
                end_s=10.0,
            ),
        ],
    )
    store.save(m)

    def mock_run_timeout(cmd, env, timeout_s, on_line):
        if "bili_upload.py" in " ".join(cmd):
            on_line("Progress: 0.0%")
            raise _PublishTimeoutError(1800.0, [">>> ⚠️ B站分块上传失败 (chunk 0/9): timeout"])
        on_line(">>> 打开发布页面 (尝试 1/3)...")
        raise _PublishTimeoutError(1800.0, [">>> 等待页面加载..."])

    monkeypatch.setattr(pub_mod, "_run_publish_process", mock_run_timeout)
    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "bilibili": {"label": "B站", "python": sys.executable, "script": bili_script},
            "wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script},
        },
    )

    out_m = publish_to_platforms(
        store=store,
        target="c1",
        platforms=["bilibili", "wechat"],
        is_public=False,
        ui_schema=2,
    )
    recs = {r.platform: r for r in out_m.clips[0].publish_records}

    assert recs["bilibili"].status == "error"
    assert recs["bilibili"].error_code == "timeout"
    assert recs["bilibili"].error is not None
    assert "Command '[" not in recs["bilibili"].error
    assert "B站分块上传失败" in recs["bilibili"].error
    assert "代理" in recs["bilibili"].solution
    assert "复位状态" in recs["bilibili"].solution

    assert recs["wechat"].status == "error"
    assert recs["wechat"].error_code == "timeout"
    assert recs["wechat"].error is not None
    assert "Command '[" not in recs["wechat"].error
    assert "草稿箱" in recs["wechat"].solution
    assert "复位状态" in recs["wechat"].solution


def test_publish_wechat_auth_and_page_load_diagnostics_and_reset(tmp_path, monkeypatch):
    from clipcut.publish import publishers as pub_mod
    from clipcut.publish.publishers import publish_to_platforms, reset_publish_records
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    vid = tmp_path / "clips" / "c1.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"dummy")
    wx_script = tmp_path / "wechat_upload.py"
    wx_script.write_text("#!/usr/bin/env python3")

    m = ProjectManifest(
        project_id="test-wx-diag-reset",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            metadata_source="manual",
            output_dir=str(tmp_path / "clips"),
        ),
        clips=[
            ClipItem(
                clip_id="clip_01",
                index=1,
                enabled=True,
                title="切片1",
                start_utt=0,
                end_utt=1,
                output_file=str(vid),
                start_s=0.0,
                end_s=10.0,
            ),
        ],
    )
    store.save(m)

    wx_logs = [
        ">>> 微信发布页加载失败或上传入口未出现；登录态可能仍有效。",
        ">>> 请检查网络后重试；若连续失败，再执行可见登录命令：",
        f">>> {sys.executable} -u {wx_script} --login",
    ]
    monkeypatch.setattr(pub_mod, "_run_publish_process", lambda cmd, env, ts, on_line: (1, wx_logs))
    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {"wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script}},
    )

    out_m = publish_to_platforms(
        store=store,
        target="clip_01",
        platforms=["wechat"],
        is_public=False,
        ui_schema=2,
    )
    rec = out_m.clips[0].publish_records[0]
    assert rec.status == "error"
    assert rec.error_code == "page_load_failed"
    assert "--login" not in (rec.error or "")
    assert "重扫码" in rec.solution
    assert "复位状态" in rec.solution

    reset_m, removed = reset_publish_records(store, "clip_01", platform="wechat")
    assert removed == ["wechat"]
    assert reset_m.clips[0].publish_records == []
    receipts = store.list_receipts(stage="publish", limit=20)
    assert any(r.action == "reset_publish_records" for r in receipts)


def test_publish_cancelled_marks_cancelled_with_solution(tmp_path, monkeypatch):
    from clipcut.cancel import JobCancelToken, JobCancelledError
    from clipcut.publish import publishers as pub_mod
    from clipcut.publish.publishers import publish_to_platforms
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    vid = tmp_path / "clips" / "c1.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"dummy")
    bili_script = tmp_path / "bili_upload.py"
    bili_script.write_text("#!/usr/bin/env python3")

    m = ProjectManifest(
        project_id="test-pub-cancel",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            metadata_source="manual",
            output_dir=str(tmp_path / "clips"),
        ),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="切片1",
                start_utt=0,
                end_utt=1,
                output_file=str(vid),
                start_s=0.0,
                end_s=10.0,
            ),
        ],
    )
    store.save(m)

    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {"bilibili": {"label": "B站", "python": sys.executable, "script": bili_script}},
    )

    token = JobCancelToken()
    token.cancel()

    try:
        publish_to_platforms(
            store=store,
            target="c1",
            platforms=["bilibili"],
            is_public=False,
            ui_schema=2,
            cancel_token=token,
        )
        raise AssertionError("expected JobCancelledError")
    except JobCancelledError:
        pass

    loaded = store.load()
    rec = loaded.clips[0].publish_records[0]
    assert rec.status == "error"
    assert rec.error_code == "cancelled"
    assert "复位状态" in rec.solution


def test_default_target_descriptions_are_editorial_and_parameter_free(tmp_path: Path):
    from clipcut.models import CleanCutConfig, CompilationConfig, CutSegment
    from clipcut.publish.publishers import _default_target_metadata

    m = ProjectManifest(
        project_id="test-editorial-desc",
        source=MediaSource(
            analysis_video=str(tmp_path / "src.mp4"),
            render_video=str(tmp_path / "src.mp4"),
            duration_s=1800.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(
            original_title="Full Interview",
            guest_zh="张三",
            channel_zh="科技财经台",
            original_theme_zh="AI基础设施与芯片供应链演进",
        ),
        topic_map=[
            TopicMapItem(topic_id="T01", start_utt=0, end_utt=2, is_filler=True, title="开场寒暄", summary="寒暄"),
            TopicMapItem(topic_id="T02", start_utt=3, end_utt=5, is_filler=False, title="话题一：算力瓶颈", summary="讨论数据中心电力限制"),
            TopicMapItem(topic_id="T03", start_utt=6, end_utt=8, is_filler=False, title="话题二：芯片架构", summary="拆解新一代封装工艺"),
            TopicMapItem(topic_id="T04", start_utt=9, end_utt=11, is_filler=False, title="话题三：开源生态", summary="比较软硬件协同壁垒"),
            TopicMapItem(topic_id="T05", start_utt=12, end_utt=14, is_filler=False, title="话题四：企业落地", summary="分析企业部署投资回报"),
            TopicMapItem(topic_id="T06", start_utt=15, end_utt=17, is_filler=False, title="话题五：供应链回流", summary="评估区域制造协同变化"),
            TopicMapItem(topic_id="T07", start_utt=18, end_utt=20, is_filler=False, title="话题六：安全治理", summary="探讨合规与访问控制边界"),
            TopicMapItem(topic_id="T08", start_utt=21, end_utt=23, is_filler=False, title="话题七：长期预测", summary="展望未来五年行业格局"),
        ],
        clips=[
            ClipItem(clip_id=f"clip_0{i}", index=i, enabled=False, title=f"精选主题{i}", summary=f"第{i}段摘要", start_utt=i * 2, end_utt=i * 2 + 1, start_s=float(i * 10), end_s=float(i * 10 + 8))
            for i in range(1, 6)
        ],
        remix=RemixConfig(
            enabled=True,
            title="AI基建高光混剪",
            editorial_thesis="聚焦硬核主题，舍弃旁支寒暄，避免流水账。",
            items=[
                RemixItem(remix_id="rmx_01", order=1, enabled=True, group_label="算力", card_title="主题A：算力真实瓶颈", start_utt=0, end_utt=1, start_s=0.0, end_s=5.0),
                RemixItem(remix_id="rmx_02", order=2, enabled=True, group_label="算力", card_title="主题A：算力真实瓶颈", start_utt=1, end_utt=2, start_s=5.0, end_s=10.0),
                RemixItem(remix_id="rmx_03", order=3, enabled=True, group_label="生态", card_title="主题B：软硬协同壁垒", start_utt=2, end_utt=3, start_s=10.0, end_s=15.0),
                RemixItem(remix_id="rmx_04", order=4, enabled=True, group_label="生态", card_title="主题B：软硬协同壁垒", start_utt=3, end_utt=4, start_s=15.0, end_s=20.0),
                RemixItem(remix_id="rmx_05", order=5, enabled=True, group_label="落地", card_title="主题C：企业部署回报", start_utt=4, end_utt=5, start_s=20.0, end_s=25.0),
                RemixItem(remix_id="rmx_06", order=6, enabled=True, group_label="落地", card_title="主题C：企业部署回报", start_utt=5, end_utt=6, start_s=25.0, end_s=30.0),
            ],
        ),
        compilation=CompilationConfig(
            enabled=True,
            title="精选五讲合辑",
            clip_ids=[f"clip_0{i}" for i in range(1, 6)],
        ),
        cut_segments=[
            CutSegment(cut_id="cut_1", kind="ad", enabled=True, start_s=1.0, end_s=2.0),
            CutSegment(cut_id="cut_2", kind="political_sensitive", enabled=True, start_s=3.0, end_s=4.0),
        ],
        clean_cut=CleanCutConfig(
            enabled=True,
            title="AI基建访谈（净版）",
            cut_ads=True,
            cut_political_sensitive=True,
        ),
    )

    _, _, _, cc_desc, _, _ = _default_target_metadata(m, "clean_cut")
    assert "张三" in cc_desc
    assert "科技财经台" in cc_desc
    assert "AI基础设施与芯片供应链演进" in cc_desc
    assert "话题一：算力瓶颈" in cc_desc
    for banned in ("广告", "删敏", "遮蔽", "已智能剪除", "完整合规净版"):
        assert banned not in cc_desc

    _, _, _, rmx_desc, _, _ = _default_target_metadata(m, "remix")
    assert "混剪" in rmx_desc
    assert "舍弃旁支" not in rmx_desc
    for label in ("主题A：算力真实瓶颈", "主题B：软硬协同壁垒", "主题C：企业部署回报"):
        assert rmx_desc.count(label) == 1

    _, _, _, cmp_desc, _, _ = _default_target_metadata(m, "compilation")
    assert "精选片段" in cmp_desc
    assert "独立切片" not in cmp_desc
    for i in range(1, 6):
        assert f"精选主题{i}" in cmp_desc

    # Precedence: metadata.full_summary_zh overrides deterministic full-video composition; clean_cut.publish_desc overrides metadata.full_summary_zh
    m.metadata.full_summary_zh = "这是一段 Pass 1 生成的全片精炼介绍。"
    assert _default_target_metadata(m, "clean_cut")[3] == "这是一段 Pass 1 生成的全片精炼介绍。"
    m.clean_cut.publish_desc = "这是一段用户定制的净版发布简介。"
    assert _default_target_metadata(m, "clean_cut")[3] == "这是一段用户定制的净版发布简介。"


def test_suggest_publish_desc_endpoint_and_stale_invalidation(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import clipcut.api.server as srv
    from clipcut.api.server import app
    from clipcut.llm import ClipCutLLM
    from clipcut.models import CleanCutConfig, CompilationConfig

    store = ProjectStore(tmp_path / "work")
    src = tmp_path / "src.mp4"
    src.write_bytes(b"mp4")
    m = ProjectManifest(
        project_id="test-suggest-desc",
        source=MediaSource(
            analysis_video=str(src),
            render_video=str(src),
            duration_s=120.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(
            original_title="Demo",
            guest_zh="李四",
            channel_zh="前沿频道",
            original_theme_zh="企业智能体落地",
        ),
        topic_map=[
            TopicMapItem(topic_id="T01", start_utt=0, end_utt=1, is_filler=False, title="核心议题", summary="拆解落地方法"),
        ],
        clips=[
            ClipItem(clip_id="clip_01", index=1, enabled=True, title="第一支亮点", summary="亮点摘要1", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="clip_02", index=2, enabled=True, title="第二支亮点", summary="亮点摘要2", start_utt=1, end_utt=2, start_s=10.0, end_s=20.0),
        ],
        remix=RemixConfig(
            enabled=True,
            title="智能体高光混剪",
            render_hash="rmx_hash_keep",
            items=[
                RemixItem(remix_id="rmx_01", order=1, enabled=True, source_clip_id="clip_01", card_title="亮点一", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0),
            ],
        ),
        compilation=CompilationConfig(
            enabled=True,
            title="智能体合辑",
            clip_ids=["clip_01", "clip_02"],
            render_hash="cmp_hash_keep",
        ),
        clean_cut=CleanCutConfig(
            enabled=True,
            title="企业智能体落地（净版）",
            render_hash="cc_hash_keep",
        ),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    calls: list[str] = []

    def fake_generate_json(self, *, prompt: str, **_kwargs):
        calls.append(prompt)
        if "全片完整版" in prompt:
            txt = "本期李四做客前沿频道，围绕企业智能体落地的方法论与组织适配展开完整探讨。"
        elif "高光混剪" in prompt:
            txt = "本视频为李四访谈的高光混剪，串联核心亮点一等高能判断。"
        else:
            txt = "本视频为李四访谈的精选片段合辑，收录第一支亮点与第二支亮点等精彩内容。"
        return type("Resp", (), {"parsed": {"description": txt}, "provider": "mock", "model": "mock-1", "elapsed_ms": 12})()

    monkeypatch.setattr(ClipCutLLM, "generate_json", fake_generate_json)
    client = TestClient(app)

    r_cc = client.post("/api/projects/test-suggest-desc/publish/suggest-desc", json={"target": "clean_cut"})
    assert r_cc.status_code == 200
    assert "企业智能体落地" in r_cc.json()["desc"]
    m_after = store.load()
    assert m_after.clean_cut.publish_desc == r_cc.json()["desc"]
    assert m_after.metadata.full_summary_zh == r_cc.json()["desc"]
    assert m_after.clean_cut.render_hash == "cc_hash_keep"

    r_rmx = client.post("/api/projects/test-suggest-desc/publish/suggest-desc", json={"target": "remix"})
    assert r_rmx.status_code == 200
    assert "高光混剪" in r_rmx.json()["desc"]
    assert store.load().remix.publish_desc == r_rmx.json()["desc"]
    assert store.load().remix.render_hash == "rmx_hash_keep"

    r_cmp = client.post("/api/projects/test-suggest-desc/publish/suggest-desc", json={"target": "compilation"})
    assert r_cmp.status_code == 200
    assert "精选片段合辑" in r_cmp.json()["desc"]
    assert store.load().compilation.publish_desc == r_cmp.json()["desc"]
    assert store.load().compilation.render_hash == "cmp_hash_keep"

    # Editing compilation clips or remix items clears stale publish_desc
    r_patch_cmp = client.patch("/api/projects/test-suggest-desc/compilation", json={"clip_ids": ["clip_01"]})
    assert r_patch_cmp.status_code == 200
    assert r_patch_cmp.json()["manifest"]["compilation"]["publish_desc"] == ""

    r_patch_rmx = client.patch(
        "/api/projects/test-suggest-desc/remix",
        json={"items": [{"remix_id": "rmx_01", "enabled": False}]},
    )
    assert r_patch_rmx.status_code == 200
    assert r_patch_rmx.json()["manifest"]["remix"]["publish_desc"] == ""
    assert len(calls) == 3
















def test_compose_nav_bar_overlay_image_highlights_active_segment():
    from clipcut.render.renderer import compose_nav_bar_overlay_image

    labels = ["黄仁勋为何不可替代", "创始人没有继任", "AI是乐器而非加速器", "软件近乎零bug", "创业改善生活"]
    img0 = compose_nav_bar_overlay_image(width=1920, height=1080, labels=labels, active_index=0)
    img2 = compose_nav_bar_overlay_image(width=1920, height=1080, labels=labels, active_index=2)
    assert img0.mode == "RGBA"
    assert img0.size[0] == 1920
    assert 68 <= img0.size[1] <= 100
    assert img0.tobytes() != img2.tobytes()

    # Check active slot has bright Tiffany-cyan highlight vs dark inactive slot
    import numpy as np

    arr = np.asarray(img0)
    slot_w = 1920 // len(labels)
    active_mean_g = float(arr[:, 30 : slot_w - 30, 1].mean())
    inactive_mean_g = float(arr[:, slot_w * 3 + 30 : slot_w * 4 - 30, 1].mean())
    assert active_mean_g > inactive_mean_g + 60
    assert arr[img0.size[1] // 2, slot_w * 3 + 20, 3] >= 200  # dark frosted bar stays opaque, not overwritten by low alpha

    # Verify custom color schemes work for both top_nav and title_card
    from clipcut.render.renderer import compose_pip_card_image, resolve_nav_palette

    pal_custom = resolve_nav_palette("custom", "#ef4444")
    assert pal_custom["accent_rgb"] == (239, 68, 68)
    img_red = compose_nav_bar_overlay_image(
        width=1280,
        height=720,
        labels=["分段一", "分段二"],
        active_index=0,
        color_scheme="custom",
        custom_accent="#EF4444",
    )
    arr_red = np.asarray(img_red)
    assert float(arr_red[:, 30:600, 0].mean()) > float(arr_red[:, 30:600, 2].mean()) + 60

    card_cobalt = compose_pip_card_image(
        width=1280,
        height=720,
        index_text="",
        group_label="重点对话",
        card_title="测试卡片自定义色系",
        meta_parts=["2026-11-25"],
        left_meta_lines=["论断"],
        portrait_frame=None,
        enable_pip=False,
        color_scheme="cobalt",
    )
    assert card_cobalt.size == (1280, 720)

    # Verify natural cover image also follows customized color_scheme
    from PIL import Image
    from clipcut.render.renderer import render_natural_cover_image

    blank = Image.new("RGB", (1280, 720), (40, 40, 40))
    cov_tiffany = render_natural_cover_image(
        frame_img=blank,
        faces=[],
        width=1280,
        height=720,
        badge_text="#01 重点对话",
        dur_text="02:30",
        title="封面色系联动测试",
        meta_parts=["2026-11-25"],
        color_scheme="tiffany",
    )
    cov_violet = render_natural_cover_image(
        frame_img=blank,
        faces=[],
        width=1280,
        height=720,
        badge_text="#01 重点对话",
        dur_text="02:30",
        title="封面色系联动测试",
        meta_parts=["2026-11-25"],
        color_scheme="violet",
    )
    assert cov_tiffany.tobytes() != cov_violet.tobytes()

    # Verify 9:16 portrait layout overlay puts title in top black bar, transparent window in center, nav in bottom bar
    from clipcut.render.renderer import compose_portrait_frame_overlay_image

    ov, vy, vh = compose_portrait_frame_overlay_image(
        width=1080,
        height=1920,
        title="黄仁勋不可替代与AI重写软件工程",
        subtitle="Tobi Lütke · David Senra",
        badge_text="精选合辑",
        labels=labels,
        active_index=1,
        show_nav=True,
        color_scheme="tiffany",
    )
    assert ov.size == (1080, 1920)
    ov_arr = np.asarray(ov)
    assert int(ov_arr[vy + vh // 2, 540, 3]) == 0  # center video window must be transparent
    assert int(ov_arr[100, 540, 3]) == 255  # top black bar opaque
    assert int(ov_arr[1800, 540, 3]) == 255  # bottom black bar opaque

    # Verify portrait PiP title card renders cleanly at 1080x1920
    p_card = compose_pip_card_image(
        width=1080,
        height=1920,
        index_text="",
        group_label="重点对话",
        card_title="竖版段前卡片测试",
        meta_parts=["2026-11-25"],
        left_meta_lines=["论断"],
        portrait_frame=None,
        enable_pip=False,
        color_scheme="amber",
    )
    assert p_card.size == (1080, 1920)

    # Verify many segments (12) still render cleanly without error
    many = compose_nav_bar_overlay_image(
        width=1280,
        height=720,
        labels=[f"测试分段标题很长{i}" for i in range(12)],
        active_index=11,
    )
    assert many.size[0] == 1280


def test_portrait_progress_bar_track_and_drawbox_filter():
    import numpy as np
    from clipcut.render.renderer import (
        _portrait_progress_geometry,
        build_progress_overlay,
        compose_portrait_frame_overlay_image,
        resolve_navigation_settings,
    )

    labels = ["开场", "核心观点", "案例"]
    common = dict(
        width=1080,
        height=1920,
        title="进度条测试",
        labels=labels,
        active_index=1,
        show_nav=True,
        color_scheme="tiffany",
    )
    ov_off, vy_off, vh_off = compose_portrait_frame_overlay_image(progress_bar="off", **common)
    ov_on, vy_on, vh_on = compose_portrait_frame_overlay_image(progress_bar="global", **common)

    # Video window must not move; only the nav block shifts up to make room for the track.
    assert (vy_on, vh_on) == (vy_off, vh_off)
    geom = _portrait_progress_geometry(width=1080, video_y=vy_on, enabled=True)
    assert geom is not None and geom["h"] >= 5
    assert geom["y"] + geom["h"] < vy_on  # track sits fully inside the black band above the video

    arr_off = np.asarray(ov_off)
    arr_on = np.asarray(ov_on)
    track_y = int(round(geom["y"] + geom["h"] / 2))
    track_x = int(round(geom["x"] + geom["w"] / 2))
    # Track is a transparent slot in the overlay (the fill is composited underneath by ffmpeg),
    # framed by an opaque 1px outline; without the progress bar the same row is solid band.
    assert int(arr_on[track_y, track_x, 3]) == 0
    assert 0 < int(arr_on[int(round(geom["y"])), track_x, 3]) < 255  # faint outline over the slot
    assert int(arr_on[int(round(geom["y"])) - 2, track_x, 3]) == 255  # band just above stays opaque
    assert int(arr_off[track_y, track_x, 3]) == 255

    # Nav block top edge moves up by exactly the reserved progress block height.
    hairline = (58, 72, 96)
    off_top = next(y for y in range(vy_off - 250, vy_off) if tuple(int(v) for v in arr_off[y, 5, :3]) == hairline)
    on_top = next(y for y in range(vy_on - 250, vy_on) if tuple(int(v) for v in arr_on[y, 5, :3]) == hairline)
    assert off_top - on_top == int(round(geom["block_h"]))

    # Sliding-slab overlay: segment resets per span, global uses output offset/total.
    seg_inputs, seg_tail = build_progress_overlay(
        geom, mode="segment", color_scheme="tiffany", custom_accent="#0ABAB5", span_dur=10.0
    )
    slab_w = int(round(geom["w"]))
    assert seg_inputs[:3] == ["-f", "lavfi", "-i"]
    assert f"s={slab_w}x{int(round(geom['h']))}:d=10.000" in seg_inputs[3]
    assert seg_tail.startswith(";[vbase]setpts=PTS-STARTPTS[vpb];[vpb][2:v]overlay=x='")
    assert "clip(t/10.000,0,1)" in seg_tail
    assert f":y={geom['y']:.0f}:eval=frame[vnav];[vnav][1:v]overlay=0:0:eof_action=repeat" in seg_tail
    assert seg_tail.endswith("format=yuv420p[vout]")
    # At 0% the slab is fully left of the canvas; at 100% it lands exactly on the track.
    assert f"x='{geom['x'] - slab_w:.0f}+{slab_w}*clip(" in seg_tail
    # The slab is layered under the nav PNG so the opaque band clips it to the track's left edge.
    assert seg_tail.index("[2:v]overlay") < seg_tail.index("[1:v]overlay")
    _, glob_tail = build_progress_overlay(
        geom, mode="global", color_scheme="tiffany", custom_accent="#0ABAB5",
        span_dur=10.0, span_offset=30.0, total_dur=100.0,
    )
    assert "clip((30.000+t)/100.000,0,1)" in glob_tail
    # Global without a known total falls back to per-span progress.
    _, fallback_tail = build_progress_overlay(
        geom, mode="global", color_scheme="tiffany", custom_accent="#0ABAB5", span_dur=10.0
    )
    assert "clip(t/10.000,0,1)" in fallback_tail
    assert build_progress_overlay(
        geom, mode="off", color_scheme="tiffany", custom_accent="#0ABAB5", span_dur=10.0
    ) == ([], ";[vbase][1:v]overlay=0:0:eof_action=repeat,format=yuv420p[vout]")
    assert build_progress_overlay(
        None, mode="global", color_scheme="tiffany", custom_accent="#0ABAB5", span_dur=10.0
    ) == ([], ";[vbase][1:v]overlay=0:0:eof_action=repeat,format=yuv420p[vout]")

    # Config resolution: default on, invalid values fall back, off is respected.
    assert resolve_navigation_settings({})["progress_bar"] == "global"
    assert resolve_navigation_settings({"navigation": {"progress_bar": "segment"}})["progress_bar"] == "segment"
    assert resolve_navigation_settings({"navigation": {"progress_bar": "off"}})["progress_bar"] == "off"
    assert resolve_navigation_settings({"navigation": {"progress_bar": "bogus"}})["progress_bar"] == "global"


def test_remix_four_source_modes_and_cancellable_ffmpeg(tmp_path):
    import threading
    import time
    from clipcut.cancel import JobCancelToken, JobCancelledError, use_cancel_token
    from clipcut.models import CompilationConfig, RemixConfig
    from clipcut.pipeline.verify_and_plan import get_remix_source_clips, resolve_remix_source_mode
    from clipcut.render.renderer import _run_ffmpeg_encode

    # 1. Verify all 4 Remix source modes
    m = ProjectManifest(
        project_id="test-remix-4modes",
        source=MediaSource(
            analysis_video=str(tmp_path / "v.mp4"),
            render_video=str(tmp_path / "v.mp4"),
            duration_s=600.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="C1", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="C2", start_utt=2, end_utt=3, start_s=10.0, end_s=20.0),
            ClipItem(clip_id="c3", index=3, enabled=False, title="C3", start_utt=4, end_utt=5, start_s=20.0, end_s=30.0),
        ],
        compilation=CompilationConfig(enabled=True, clip_ids=["c2", "c3"]),
        remix=RemixConfig(enabled=True, source_mode="compilation"),
    )

    assert resolve_remix_source_mode(m) == "compilation"
    c_clips, c_filt = get_remix_source_clips(m)
    assert [c.clip_id for c in c_clips] == ["c2", "c3"] and c_filt is True

    m.remix.source_mode = "manual_clips"
    m.remix.source_clip_ids = ["c1"]
    m_clips, m_filt = get_remix_source_clips(m)
    assert [c.clip_id for c in m_clips] == ["c1"] and m_filt is True

    m.remix.source_mode = "prompt"
    m.remix.custom_prompt = "只提取关于AI替代程序员的观点"
    p_clips, p_filt = get_remix_source_clips(m)
    assert [c.clip_id for c in p_clips] == ["c1", "c2", "c3"] and p_filt is False

    m.remix.source_mode = "ai_auto"
    a_clips, a_filt = get_remix_source_clips(m)
    assert [c.clip_id for c in a_clips] == ["c1", "c2", "c3"] and a_filt is False

    # 2. Verify _run_ffmpeg_encode aborts immediately (<1.5s) when cancel token fires
    token = JobCancelToken()
    t0 = time.monotonic()

    def _trigger_cancel():
        time.sleep(0.15)
        token.cancel()

    threading.Thread(target=_trigger_cancel, daemon=True).start()
    raised = False
    try:
        with use_cancel_token(token):
            _run_ffmpeg_encode(["sleep", "30"], ["sleep", "30"], use_vt=True)
    except JobCancelledError:
        raised = True
    elapsed = time.monotonic() - t0
    assert raised is True
    assert elapsed < 1.5


def test_wrap_title_smart_avoids_dangling_and_breaks_before_brackets():
    from PIL import Image, ImageDraw
    from clipcut.render.renderer import _load_cjk_font, _wrap_title_smart

    img = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_cjk_font(72, weight="heavy")

    # 1. Bracketed suffix must break right before '（', never leaving '（中' at end of line 1
    t1 = "黄仁勋不可替代与AI重塑软件（中长集锦）"
    # Width wide enough for ~16 chars (would greedily put "（中" on line 1)
    max_w = int(draw.textbbox((0, 0), "黄仁勋不可替代与AI重塑软件（中", font=font)[2]) + 4
    lines1 = _wrap_title_smart(draw, t1, font, max_w, max_lines=2)
    assert len(lines1) == 2
    assert lines1[0] == "黄仁勋不可替代与AI重塑软件"
    assert lines1[1] == "（中长集锦）"

    # 2. Avoid 1-2 char dangling orphan on line 2
    t2 = "AI将彻底重塑软件工程与生产力鸿沟"
    max_w2 = int(draw.textbbox((0, 0), "AI将彻底重塑软件工程与生产力鸿", font=font)[2]) + 4
    lines2 = _wrap_title_smart(draw, t2, font, max_w2, max_lines=2)
    assert len(lines2) == 2
    assert len(lines2[1]) >= 4
    assert len(lines2[0]) >= 4


def test_plan_remix_single_segment_collapse_review_and_title_reconcile(tmp_path: Path, monkeypatch):
    from clipcut.pipeline.verify_and_plan import plan_remix_from_clips
    from clipcut.receipts import ProjectStore

    # Scenario A: 1260s video (hard_cap_s=126s), 2 clips, 1st draft collapses to 1 segment -> review recovers 2 themes
    store_a = ProjectStore(tmp_path / "work_a")
    utts_a = [
        Utterance(id=0, start_s=0.0, end_s=88.0, zh="欧洲蓝筹企业AI采用率严重滞后。"),
        Utterance(id=1, start_s=90.0, end_s=135.0, zh="开放权重微调将优于闭源模型。"),
        Utterance(id=2, start_s=137.0, end_s=185.0, zh="科技高管不应越权干预主权国家军事决策。"),
    ]
    m_a = ProjectManifest(
        project_id="test-collapse-review",
        source=MediaSource(
            analysis_video=str(tmp_path / "va.mp4"),
            render_video=str(tmp_path / "va.mp4"),
            duration_s=1260.0,
            work_dir=str(tmp_path / "work_a"),
            output_dir=str(tmp_path / "clips_a"),
        ),
        metadata=VideoMetadata(original_title="Palantir Europe", original_theme_zh="Palantir高管访谈"),
        utterances=utts_a,
        clips=[
            ClipItem(clip_id="clip_01", index=1, enabled=True, title="AI采用率与开放权重", start_utt=0, end_utt=1, start_s=0.0, end_s=135.0),
            ClipItem(clip_id="clip_02", index=2, enabled=True, title="科技干预边界", start_utt=2, end_utt=2, start_s=137.0, end_s=185.0),
        ],
    )
    store_a.save(m_a)

    calls_a: list[str] = []

    class MockLLMRes:
        def __init__(self, parsed):
            self.parsed = parsed
            self.provider = "dashscope"
            self.model = "qwen3.8-max"
            self.prompt_tokens = 100
            self.output_tokens = 80
            self.elapsed_ms = 20

    def fake_llm_a(*args, **kwargs):
        calls_a.append(kwargs.get("prompt", ""))
        if len(calls_a) == 1:
            # First draft: 1st segment 88s + 2nd segment 48s > 126s -> 2nd dropped, collapses to 1 segment
            return MockLLMRes({
                "remix_title": "AI与防务",
                "editorial_thesis": "两段观点",
                "themes": [
                    {
                        "theme_id": "TH01",
                        "group_label": "AI采用",
                        "card_title": "欧洲AI采用率滞后",
                        "segments": [
                            {"source_clip_id": "clip_01", "start_utt": 0, "end_utt": 0, "quote": "欧洲蓝筹企业AI采用率严重滞后。", "beat_type": "qa_argument"},
                        ],
                    },
                    {
                        "theme_id": "TH02",
                        "group_label": "防务边界",
                        "card_title": "技术决策应交主权国家",
                        "segments": [
                            {"source_clip_id": "clip_02", "start_utt": 2, "end_utt": 2, "quote": "科技高管不应越权干预主权国家军事决策。", "beat_type": "qa_argument"},
                        ],
                    },
                ],
            })
        # Review pass: recovers 2 compact segments totaling 93s <= 126s
        return MockLLMRes({
            "single_theme_confirmed": False,
            "remix_title": "开放权重与防务决策边界",
            "editorial_thesis": "聚焦开放权重微调与技术决策边界两大命题。",
            "themes": [
                {
                    "theme_id": "TH01",
                    "group_label": "AI路线",
                    "card_title": "开放权重微调优于闭源",
                    "segments": [
                        {"source_clip_id": "clip_01", "start_utt": 1, "end_utt": 1, "segment_title": "开放权重微调优于闭源", "quote": "开放权重微调将优于闭源模型。", "beat_type": "punchline"},
                    ],
                },
                {
                    "theme_id": "TH02",
                    "group_label": "防务边界",
                    "card_title": "技术决策应交主权国家",
                    "segments": [
                        {"source_clip_id": "clip_02", "start_utt": 2, "end_utt": 2, "segment_title": "技术决策应交主权国家", "quote": "科技高管不应越权干预主权国家军事决策。", "beat_type": "qa_argument"},
                    ],
                },
            ],
        })

    monkeypatch.setattr("clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json", fake_llm_a)
    planned_a = plan_remix_from_clips(m_a, store_a, {}, run_id="run_a")
    assert len(calls_a) == 2
    assert len(planned_a.remix.items) == 2
    assert [it.group_label for it in planned_a.remix.items] == ["AI路线", "防务边界"]
    receipts_a = [json.loads(line) for line in store_a.receipts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    plan_rcpt_a = [r for r in receipts_a if r.get("action") == "plan_remix"][-1]
    assert plan_rcpt_a["details"]["single_segment_reviewed"] is True
    assert plan_rcpt_a["details"]["theme_count"] == 2

    # Scenario B: TH01 planned 2 segments, 2nd dropped by budget, review confirms single theme -> title reconciled to match transcript
    store_b = ProjectStore(tmp_path / "work_b")
    utts_b = [
        Utterance(id=0, start_s=0.0, end_s=88.0, zh="欧洲蓝筹企业AI采用率远远落后于美国。"),
        Utterance(id=1, start_s=90.0, end_s=140.0, zh="开放权重微调将终结双寡头垄断。"),
        Utterance(id=2, start_s=200.0, end_s=260.0, zh="普通背景过场讨论。"),
    ]
    m_b = ProjectManifest(
        project_id="test-title-reconcile",
        source=MediaSource(
            analysis_video=str(tmp_path / "vb.mp4"),
            render_video=str(tmp_path / "vb.mp4"),
            duration_s=1260.0,
            work_dir=str(tmp_path / "work_b"),
            output_dir=str(tmp_path / "clips_b"),
        ),
        metadata=VideoMetadata(original_title="Palantir Europe", original_theme_zh="Palantir高管访谈"),
        utterances=utts_b,
        clips=[
            ClipItem(clip_id="clip_01", index=1, enabled=True, title="AI采用与路线", start_utt=0, end_utt=1, start_s=0.0, end_s=140.0),
            ClipItem(clip_id="clip_02", index=2, enabled=True, title="背景讨论", start_utt=2, end_utt=2, start_s=200.0, end_s=260.0),
        ],
    )
    store_b.save(m_b)

    calls_b: list[str] = []

    def fake_llm_b(*args, **kwargs):
        calls_b.append(kwargs.get("prompt", ""))
        if len(calls_b) == 1:
            return MockLLMRes({
                "remix_title": "欧洲AI与双寡头",
                "editorial_thesis": "包含采用率与双寡头两段。",
                "themes": [
                    {
                        "theme_id": "TH01",
                        "group_label": "AI路线",
                        "card_title": "开放权重微调将终结闭源双寡头",
                        "segments": [
                            {"source_clip_id": "clip_01", "start_utt": 0, "end_utt": 0, "quote": "欧洲蓝筹企业AI采用率远远落后于美国。", "beat_type": "qa_argument"},
                            {"source_clip_id": "clip_01", "start_utt": 1, "end_utt": 1, "quote": "开放权重微调将终结双寡头垄断。", "beat_type": "punchline"},
                        ],
                    }
                ],
            })
        if len(calls_b) == 2:
            # Review confirms single theme, still carrying stale 2-segment group card_title before reconcile
            return MockLLMRes({
                "single_theme_confirmed": True,
                "remix_title": "欧美AI鸿沟与双寡头",
                "editorial_thesis": "聚焦欧美AI采纳差距与双寡头垄断。",
                "themes": [
                    {
                        "theme_id": "TH01",
                        "group_label": "AI路线",
                        "card_title": "开放权重微调将终结闭源双寡头",
                        "segments": [
                            {"source_clip_id": "clip_01", "start_utt": 0, "end_utt": 0, "quote": "欧洲蓝筹企业AI采用率远远落后于美国。", "beat_type": "qa_argument"},
                            {"source_clip_id": "clip_01", "start_utt": 1, "end_utt": 1, "quote": "开放权重微调将终结双寡头垄断。", "beat_type": "punchline"},
                        ],
                    }
                ],
            })
        # Reconcile pass: fixes titles to reflect ONLY surviving utt 0
        return MockLLMRes({
            "remix_title": "欧美企业AI采用率断层警示",
            "editorial_thesis": "仅聚焦欧洲蓝筹企业AI采用率大幅落后美国的警示。",
            "items": [
                {
                    "remix_id": "rmx_01",
                    "group_label": "AI采用断层",
                    "card_title": "欧洲企业AI采用率大幅落后美国",
                    "reason": "嘉宾警告欧洲蓝筹企业若不追赶将失去竞争力。",
                }
            ],
        })

    monkeypatch.setattr("clipcut.pipeline.verify_and_plan.ClipCutLLM.generate_json", fake_llm_b)
    planned_b = plan_remix_from_clips(m_b, store_b, {}, run_id="run_b")
    assert len(calls_b) == 3
    assert len(planned_b.remix.items) == 1
    assert planned_b.remix.items[0].card_title == "欧洲企业AI采用率大幅落后美国"
    assert planned_b.remix.items[0].group_label == "AI采用断层"
    assert planned_b.remix.title == "欧美企业AI采用率断层警示（速览混剪）"
    assert "双寡头" not in planned_b.remix.editorial_thesis
    receipts_b = [json.loads(line) for line in store_b.receipts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    plan_rcpt_b = [r for r in receipts_b if r.get("action") == "plan_remix"][-1]
    assert plan_rcpt_b["details"]["title_reconciled"] is True
    assert plan_rcpt_b["details"]["theme_count"] == 1


def test_render_remix_and_compilation_hide_top_nav_for_single_segment(tmp_path: Path, monkeypatch):
    import subprocess
    from PIL import Image
    from clipcut.pipeline.verify_and_plan import compute_compilation_render_hash, compute_remix_render_hash
    from clipcut.receipts import ProjectStore
    from clipcut.render import renderer
    from clipcut.render.renderer import _render_compilation, _render_remix, _write_markdown_deliverables

    vid = tmp_path / "src.mp4"
    vid.write_bytes(b"video")
    out_dir = tmp_path / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    store = ProjectStore(tmp_path / "work")

    m = ProjectManifest(
        project_id="test-single-nav",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=1200.0,
            width=1920,
            height=1080,
            fps=30.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(out_dir),
        ),
        metadata=VideoMetadata(original_title="Test", original_theme_zh="欧洲AI采纳", channel_zh="彭博"),
        utterances=[Utterance(id=0, start_s=0.0, end_s=20.0, zh="欧洲AI采用率滞后。")],
        clips=[ClipItem(clip_id="clip_01", index=1, enabled=True, title="欧美AI差距", start_utt=0, end_utt=0, start_s=0.0, end_s=20.0)],
        remix=RemixConfig(
            enabled=True,
            title="欧美AI采纳差距（速览混剪）",
            card_mode="group",
            items=[
                RemixItem(
                    remix_id="rmx_01",
                    order=1,
                    enabled=True,
                    source_clip_id="clip_01",
                    theme_id="TH01",
                    group_label="AI采用",
                    card_title="欧洲AI采用率滞后",
                    start_utt=0,
                    end_utt=0,
                    start_s=0.0,
                    end_s=20.0,
                    quote="欧洲AI采用率滞后。",
                    reason="核心观点",
                )
            ],
        ),
    )

    # 1. Render hash tracks effective_top_nav for 1-segment vs 2-segment
    h_one = compute_remix_render_hash(m)
    m_two = m.model_copy(deep=True)
    m_two.remix.items.append(
        RemixItem(
            remix_id="rmx_02",
            order=2,
            enabled=True,
            source_clip_id="clip_01",
            theme_id="TH02",
            group_label="防务主权",
            card_title="主权AI部署",
            start_utt=0,
            end_utt=0,
            start_s=25.0,
            end_s=45.0,
        )
    )
    h_two = compute_remix_render_hash(m_two)
    assert h_one != h_two

    # Verify compilation render hash also differs (and single-clip compilation hides top nav)
    m.compilation.clip_ids = ["clip_01"]
    assert compute_compilation_render_hash(m)

    portrait_calls: list[dict] = []
    nav_bar_calls: list[dict] = []

    def fake_portrait_overlay(**kwargs):
        portrait_calls.append(kwargs)
        return Image.new("RGBA", (1080, 1920), (0, 0, 0, 0)), 420, 608

    def fake_nav_bar(**kwargs):
        nav_bar_calls.append(kwargs)
        return Image.new("RGBA", (1920, 82), (0, 0, 0, 0))

    def fake_ok_video(*args, **kwargs):
        for arg in args:
            if isinstance(arg, Path) and arg.suffix == ".mp4":
                arg.parent.mkdir(parents=True, exist_ok=True)
                arg.write_bytes(b"mp4data" * 300)
        for v in kwargs.values():
            if isinstance(v, Path) and v.suffix == ".mp4":
                v.parent.mkdir(parents=True, exist_ok=True)
                v.write_bytes(b"mp4data" * 300)
        return True, "", ""

    def fake_run_ffmpeg_encode(cmd_vt, cmd_x264, use_vt):
        out_p = Path(cmd_vt[-1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"mp4data" * 300)
        return True, "", ""

    def fake_run_subproc(cmd, **kwargs):
        if cmd and str(cmd[-1]).endswith(".mp4"):
            out_p = Path(cmd[-1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"mp4data" * 300)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(renderer, "compose_portrait_frame_overlay_image", fake_portrait_overlay)
    monkeypatch.setattr(renderer, "compose_nav_bar_overlay_image", fake_nav_bar)
    monkeypatch.setattr(renderer, "_create_title_card_video", lambda **kw: fake_ok_video(kw["out_mp4"])[0])
    monkeypatch.setattr(renderer, "select_best_frame_for_interval", lambda **kw: None)
    monkeypatch.setattr(renderer, "_probe_video_wh", lambda *a, **k: (1920, 1080))
    monkeypatch.setattr(renderer, "_run_ffmpeg_encode", fake_run_ffmpeg_encode)
    monkeypatch.setattr(renderer, "run_cancellable_subprocess", fake_run_subproc)
    monkeypatch.setattr(renderer, "_render_single_clip", lambda *a, **k: fake_ok_video(a[2]))
    monkeypatch.setattr(renderer, "_overlay_nav_bar_on_video", lambda *a, **k: fake_ok_video(a[2]))
    monkeypatch.setattr(renderer, "_generate_remix_cover", lambda **kw: False)
    monkeypatch.setattr(renderer, "_generate_compilation_cover", lambda **kw: False)
    monkeypatch.setattr(renderer, "ensure_default_assets", lambda: {"sfx": tmp_path / "sfx.wav", "bgm": tmp_path / "bgm.mp3"})

    # Portrait 1-segment remix & compilation -> show_nav=False, labels=[]
    cfg_portrait = load_editorial_config()
    cfg_portrait["navigation"] = {"style": "top_nav", "remix_style": "both", "compilation_style": "both", "screen_layout": "portrait"}
    _render_remix(m, store, cfg_portrait, False, "r1", hero_pool=[], published_date="2026-12-02")
    assert len(portrait_calls) == 1
    assert portrait_calls[0]["show_nav"] is False
    assert portrait_calls[0]["labels"] == []
    assert portrait_calls[0]["active_meta_title"] == "欧洲AI采用率滞后"

    portrait_calls.clear()
    _render_compilation(m, store, cfg_portrait, False, "c1", hero_pool=[], published_date="2026-12-02")
    assert len(portrait_calls) == 1
    assert portrait_calls[0]["show_nav"] is False
    assert portrait_calls[0]["labels"] == []

    # Landscape 1-segment remix & compilation -> compose_nav_bar_overlay_image NOT called
    cfg_land = load_editorial_config()
    cfg_land["navigation"] = {"style": "top_nav", "remix_style": "both", "compilation_style": "both", "screen_layout": "landscape"}
    m.remix.last_rendered_hash = ""
    m.compilation.last_rendered_hash = ""
    _render_remix(m, store, cfg_land, False, "r2", hero_pool=[], published_date="2026-12-02")
    _render_compilation(m, store, cfg_land, False, "c2", hero_pool=[], published_date="2026-12-02")
    assert nav_bar_calls == []

    # remix_script.md reflects hidden top nav
    _write_markdown_deliverables(m, out_dir)
    rmx_md = (out_dir / "remix_script.md").read_text(encoding="utf-8")
    assert "仅 1 段，自动隐藏顶部导航" in rmx_md


def test_analyze_prompts_stance_fidelity_and_no_forced_merge():
    from clipcut.pipeline.analyze import _build_pass1_prompt, _build_pass2_prompt

    cfg = load_editorial_config()
    utts = [Utterance(id=i, start_s=i * 60.0, end_s=(i + 1) * 60.0, zh=f"第{i}句。") for i in range(21)]
    # 9 chapters over 21 mins (avg 140s) -> must NOT trigger dense chapter forced merge
    chapters = [
        Chapter(index=i, title=f"Ch{i}", start_s=i * 140.0, end_s=(i + 1) * 140.0)
        for i in range(9)
    ]
    m = ProjectManifest(
        project_id="test-21m-9ch",
        source=MediaSource(
            analysis_video="v.mp4",
            render_video="v.mp4",
            duration_s=1260.0,
            work_dir="/tmp/w",
            output_dir="/tmp/o",
        ),
        metadata=VideoMetadata(original_title="Palantir on AI in Europe", chapters=chapters),
        utterances=utts,
        topic_map=[
            TopicMapItem(topic_id="T01", start_utt=0, end_utt=5, start_s=0.0, end_s=359.0, title="话题1", summary="总结1"),
        ],
    )
    p1 = _build_pass1_prompt(m, "txt")
    assert "密集短章节强制归并" not in p1
    assert "立场归属与措辞忠实" in p1

    p2 = _build_pass2_prompt(m, cfg, "txt")
    assert "严禁跨独立议题硬拼" in p2
    assert "立场归属与措辞忠实铁律" in p2


def test_split_cross_chapter_topic_merges_splits_independent_chapters():
    from clipcut.pipeline.analyze import _split_cross_chapter_topic_merges

    cfg = load_editorial_config()
    utts = [
        Utterance(id=0, start_s=995.0, end_s=1050.0, zh="乌克兰立场开头。", en="Ukraine start."),
        Utterance(id=1, start_s=1050.5, end_s=1144.0, zh="科技高管不应做微观军事决策。", en="Unelected execs."),
        Utterance(id=2, start_s=1144.5, end_s=1200.0, zh="北约采用Maven系统。", en="NATO adoption."),
        Utterance(id=3, start_s=1200.5, end_s=1249.0, zh="瑞典荷兰成为主权版本客户。", en="Sweden and Netherlands."),
    ]
    chapters_9 = [Chapter(index=i, title=f"Ch{i}", start_s=i * 140.0, end_s=(i + 1) * 140.0) for i in range(9)]
    chapters_9[7].title = "Geopolitics and alliances"
    chapters_9[8].title = "NATO and future expansion"

    t06 = TopicMapItem(
        topic_id="T06",
        start_utt=0,
        end_utt=1,
        start_s=995.0,
        end_s=1144.0,
        chapter_title="Geopolitics and alliances",
        title="乌克兰战事立场与科技公司决策边界",
        summary="嘉宾阐述技术使用权应交由主权国家。",
        punchline_utt=1,
    )
    t07 = TopicMapItem(
        topic_id="T07",
        start_utt=2,
        end_utt=3,
        start_s=1144.5,
        end_s=1249.0,
        chapter_title="NATO and future expansion",
        title="成为北约操作系统与欧洲主权版本扩张",
        summary="披露瑞典、荷兰与波兰主权版本进展。",
        punchline_utt=3,
    )
    m = ProjectManifest(
        project_id="test-split-cross-ch",
        source=MediaSource(
            analysis_video="v.mp4",
            render_video="v.mp4",
            duration_s=1260.0,
            work_dir="/tmp/w",
            output_dir="/tmp/o",
        ),
        metadata=VideoMetadata(chapters=chapters_9),
        utterances=utts,
        topic_map=[t06, t07],
    )
    merged_cand = Candidate(
        candidate_id="C03",
        topic_ids=["T06", "T07"],
        categories=["key_dialogue"],
        chapter_title="Geopolitics and alliances / NATO and future expansion",
        title="科技公司决策边界与北约扩张",
        start_utt=0,
        end_utt=3,
        key_quote="Unelected execs.",
        score=8.8,
        needs_multimodal_verify=True,
    )

    # 1. Non-dense 9 chapters -> split into 2 independent candidates
    split_cands, logs = _split_cross_chapter_topic_merges([merged_cand], m, cfg)
    assert len(split_cands) == 2
    assert len(logs) == 1
    assert split_cands[0].topic_ids == ["T06"]
    assert split_cands[0].title == "乌克兰战事立场与科技公司决策边界"
    assert (split_cands[0].start_utt, split_cands[0].end_utt) == (0, 1)
    assert split_cands[0].key_quote == "Unelected execs."
    assert split_cands[1].topic_ids == ["T07"]
    assert split_cands[1].title == "成为北约操作系统与欧洲主权版本扩张"
    assert (split_cands[1].start_utt, split_cands[1].end_utt) == (2, 3)

    # 2. Dense 25 chapters -> do NOT split
    m_dense = m.model_copy(
        update={
            "source": m.source.model_copy(update={"duration_s": 2500.0}),
            "metadata": VideoMetadata(
                chapters=[Chapter(index=i, title=f"D{i}", start_s=i * 100.0, end_s=(i + 1) * 100.0) for i in range(25)]
            ),
        }
    )
    dense_out, dense_logs = _split_cross_chapter_topic_merges([merged_cand], m_dense, cfg)
    assert len(dense_out) == 1
    assert dense_logs == []

    # 3. Same chapter -> do NOT split
    t07_same = t07.model_copy(update={"chapter_title": "Geopolitics and alliances"})
    m_same = m.model_copy(update={"topic_map": [t06, t07_same]})
    same_out, same_logs = _split_cross_chapter_topic_merges([merged_cand], m_same, cfg)
    assert len(same_out) == 1
    assert same_logs == []


def test_safeguard_b_trims_to_complete_sentence_without_comma_cutoff(tmp_path: Path):
    import numpy as np
    from clipcut.pipeline.verify_and_plan import TERMINAL_PUNCT_RE, _materialize_remix_items
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    utts = [
        Utterance(id=0, start_s=0.0, end_s=50.0, zh="欧洲企业AI采用率严重滞后。"),
        Utterance(id=1, start_s=50.5, end_s=83.0, zh="如果大西洋对岸的竞争对手不追赶，"),
        Utterance(id=2, start_s=83.5, end_s=89.0, zh="四五年后他们将彻底失去竞争力。"),
    ]
    m = ProjectManifest(
        project_id="test-trim-punct",
        source=MediaSource(
            analysis_video="v.mp4",
            render_video="v.mp4",
            duration_s=1260.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=utts,
        clips=[ClipItem(clip_id="clip_01", index=1, enabled=True, title="AI", start_utt=0, end_utt=2, start_s=0.0, end_s=89.0)],
    )
    data = {
        "themes": [
            {
                "theme_id": "TH01",
                "group_label": "AI",
                "card_title": "欧洲AI",
                "segments": [
                    {"source_clip_id": "clip_01", "start_utt": 0, "end_utt": 2, "quote": "欧洲企业...竞争力。"}
                ],
            }
        ]
    }
    items, _, stats = _materialize_remix_items(
        data,
        manifest=m,
        store=store,
        cfg={},
        clip_bounds={"clip_01": (0, 2)},
        user_filtered=True,
        blocked_utts=set(),
        hard_cap_s=126.0,
        multi_theme_budget=True,
        rms=np.zeros(0, dtype=np.float32),
        hop_s=0.02,
        active_cuts=[],
        override_max_excerpt_s=75.0,
    )
    assert len(items) == 1
    assert items[0].end_utt == 0
    assert TERMINAL_PUNCT_RE.search(items[0].quote.strip())
    assert not items[0].quote.strip().endswith("，")
    assert stats["trimmed_seg_ids"] == ["rmx_01"]


def test_smart_shorten_wechat_title_and_platform_validation():
    from clipcut.publish.publishers import (
        BILI_TITLE_MAX_CHARS,
        WECHAT_TITLE_MAX_CHARS,
        XHS_TITLE_MAX_CHARS,
        smart_shorten_wechat_title_rule,
        validate_publish_titles,
    )

    samples = [
        "Palantir欧洲总裁：欧美AI采用率鸿沟与开放权重模型的未来",
        "Palantir欧洲总裁：欧美AI采用率鸿沟（速览混剪）",
        "乌克兰战事立场与科技高管不应干预军事决策",
        "OpenAI与Anthropic争夺企业AgenticAI生态主导权",
    ]
    for s in samples:
        short = smart_shorten_wechat_title_rule(s)
        assert 1 <= len(short) <= WECHAT_TITLE_MAX_CHARS
        assert "，" not in short and "（" not in short
    # Ensure ASCII word Palantir is never truncated mid-word like "Pala"
    mixed = smart_shorten_wechat_title_rule("深入剖析企业级数据平台Palantir架构")
    assert len(mixed) <= WECHAT_TITLE_MAX_CHARS
    assert not mixed.endswith("Pala")

    # Boundary validation
    assert validate_publish_titles(["bilibili"], title="字" * BILI_TITLE_MAX_CHARS, wechat_title="") == []
    bili_err = validate_publish_titles(["bilibili"], title="字" * (BILI_TITLE_MAX_CHARS + 1), wechat_title="")
    assert len(bili_err) == 1 and "80" in bili_err[0]

    assert validate_publish_titles(["wechat"], title="长标题" * 10, wechat_title="短" * WECHAT_TITLE_MAX_CHARS) == []
    wx_err = validate_publish_titles(["wechat"], title="长标题", wechat_title="短" * (WECHAT_TITLE_MAX_CHARS + 1))
    assert len(wx_err) == 1 and "16" in wx_err[0]

    assert validate_publish_titles(["xiaohongshu"], title="红" * XHS_TITLE_MAX_CHARS, wechat_title="") == []
    xhs_err = validate_publish_titles(["xiaohongshu"], title="红" * (XHS_TITLE_MAX_CHARS + 1), wechat_title="")
    assert len(xhs_err) == 1 and "20" in xhs_err[0]

    assert len(validate_publish_titles(["bilibili", "wechat"], title="", wechat_title="")) == 2


def test_publish_to_platforms_enforces_limits_and_dual_titles(tmp_path: Path, monkeypatch):
    import sys
    import pytest
    import clipcut.publish.publishers as pub_mod
    from clipcut.receipts import ProjectStore

    vfile = tmp_path / "clip.mp4"
    vfile.write_bytes(b"0" * 1024)
    wx_script = tmp_path / "wx.py"
    bili_script = tmp_path / "bili.py"
    wx_script.write_text("#!/usr/bin/env python3")
    bili_script.write_text("#!/usr/bin/env python3")

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-dual-titles",
        source=MediaSource(
            analysis_video=str(vfile),
            render_video=str(vfile),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path),
        ),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="默认标题",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=10.0,
                output_file=str(vfile),
            )
        ],
    )
    store.save(m)

    captured: list[list[str]] = []

    def mock_run(cmd, env, timeout_s, on_line):
        captured.append(list(cmd))
        return 0, ["上传完成 BV1xx411c7mD"]

    monkeypatch.setattr(pub_mod, "_run_publish_process", mock_run)
    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script},
            "bilibili": {"label": "B站", "python": sys.executable, "script": bili_script},
        },
    )

    with pytest.raises(ValueError, match="80"):
        pub_mod.publish_to_platforms(
            store=store,
            target="c1",
            platforms=["bilibili"],
            title="超" * 81,
            ui_schema=2,
        )

    with pytest.raises(ValueError, match="16"):
        pub_mod.publish_to_platforms(
            store=store,
            target="c1",
            platforms=["wechat"],
            title="正常长标题",
            wechat_title="过长视频号短标题确实超过了十六字限制",
            ui_schema=2,
        )

    long_bili = "Palantir欧洲总裁深度对话：" + ("欧美AI采用率鸿沟与主权模型未来" * 2)
    assert len(long_bili) <= 80 and len(long_bili) > 35
    short_wx = "欧美AI采用率鸿沟"
    out = pub_mod.publish_to_platforms(
        store=store,
        target="c1",
        platforms=["bilibili", "wechat"],
        title=long_bili,
        wechat_title=short_wx,
        cover_title="欧美AI鸿沟",
        ui_schema=2,
    )
    assert len(captured) == 2
    bili_cmd = next(c for c in captured if str(bili_script) in c)
    wx_cmd = next(c for c in captured if str(wx_script) in c)
    assert bili_cmd[bili_cmd.index(str(vfile)) + 1] == long_bili
    assert wx_cmd[wx_cmd.index(str(vfile)) + 1] == short_wx
    assert out.clips[0].publish_draft is not None
    assert out.clips[0].publish_draft.title == long_bili
    assert out.clips[0].publish_draft.wechat_title == short_wx


def test_identify_guest_profile_locks_by_ocr_lower_third_and_solo_guest_priority(tmp_path: Path, monkeypatch):
    from PIL import Image, ImageDraw
    import clipcut.pipeline.visual_ocr as vocr
    from clipcut.render.frame_selector import identify_guest_profile, score_candidate_frame

    vid = tmp_path / "interview.mp4"
    vid.write_bytes(b"v")
    f_guest1 = tmp_path / "g1.jpg"
    f_host1 = tmp_path / "h1.jpg"
    for fp in (f_guest1, f_host1):
        im = Image.new("RGB", (320, 180), (70, 90, 110))
        ImageDraw.Draw(im).rectangle([40, 20, 280, 160], fill=(160, 135, 120))
        im.save(fp)

    guest_emb = [1.0, 0.0, 0.0, 0.0]
    host_emb = [0.0, 1.0, 0.0, 0.0]
    faces_map = {
        str(f_guest1): [FaceBox(x=0.35, y=0.22, w=0.20, h=0.36, quality=0.72, embedding=guest_emb)],
        str(f_host1): [FaceBox(x=0.35, y=0.22, w=0.20, h=0.36, quality=0.80, embedding=host_emb)],
    }

    monkeypatch.setattr(vocr, "_ensure_vision_ocr_binary", lambda: tmp_path / "fake_ocr")
    monkeypatch.setattr(
        vocr,
        "_ocr_frames_vision",
        lambda _bin, paths, **kwargs: {
            str(f_guest1): [
                {"text": "Louis Mosely", "x": 0.1, "y": 0.80, "w": 0.3, "h": 0.04},
                {"text": "Executive Vice President", "x": 0.1, "y": 0.85, "w": 0.4, "h": 0.03},
                {"text": "United Kingdom & Europe, Palantir", "x": 0.1, "y": 0.89, "w": 0.5, "h": 0.03},
            ],
            str(f_host1): [
                {"text": "Tom Giles", "x": 0.1, "y": 0.80, "w": 0.3, "h": 0.04},
                {"text": "Senior Executive Editor, Global Technology", "x": 0.1, "y": 0.85, "w": 0.5, "h": 0.03},
                {"text": "Bloomberg", "x": 0.1, "y": 0.89, "w": 0.25, "h": 0.03},
            ],
        },
    )

    # Host appears more frequently (2x vs 1x), yet OCR nameplate must lock Guest!
    sampled = [(35.0, f_guest1), (55.0, f_host1), (120.0, f_host1)]
    prof = identify_guest_profile(
        sampled_frames=sampled,
        faces_map=faces_map,
        source_video=vid,
        work_dir=tmp_path / "work",
        guest_name="路易斯·莫斯利 (Louis Mosley)",
        channel="Bloomberg Live",
        original_title="Palantir on AI and Technology in Europe",
        description="Louis Mosley, Executive Vice President, United Kingdom & Europe, Palantir, discusses AI with Bloomberg's Tom Giles.",
        cfg=None,
    )
    assert prof is not None
    assert prof.verified_by == "ocr_lower_third"
    assert prof.guest_embedding[0] > 0.9

    # Default scoring: solo guest outranks two-shot with guest; host-only solo/two-shot rejected (< 1.0)
    solo_g_sc, _, solo_g_two = score_candidate_frame(
        f_guest1,
        [FaceBox(x=0.35, y=0.22, w=0.20, h=0.36, quality=0.72, embedding=guest_emb)],
        prefer_two_shot=False,
        guest_profile=prof,
        prefer_guest_solo=True,
    )
    two_g_sc, _, two_g_two = score_candidate_frame(
        f_guest1,
        [
            FaceBox(x=0.15, y=0.22, w=0.18, h=0.34, quality=0.72, embedding=guest_emb),
            FaceBox(x=0.65, y=0.22, w=0.18, h=0.34, quality=0.72, embedding=host_emb),
        ],
        prefer_two_shot=False,
        guest_profile=prof,
        prefer_guest_solo=True,
    )
    solo_h_sc, _, _ = score_candidate_frame(
        f_host1,
        [FaceBox(x=0.35, y=0.22, w=0.20, h=0.36, quality=0.80, embedding=host_emb)],
        prefer_two_shot=False,
        guest_profile=prof,
        prefer_guest_solo=True,
    )
    two_h_sc, _, _ = score_candidate_frame(
        f_host1,
        [
            FaceBox(x=0.15, y=0.22, w=0.18, h=0.34, quality=0.80, embedding=host_emb),
            FaceBox(x=0.65, y=0.22, w=0.18, h=0.34, quality=0.80, embedding=host_emb),
        ],
        prefer_two_shot=False,
        guest_profile=prof,
        prefer_guest_solo=True,
    )
    assert solo_g_two is False
    assert two_g_two is True
    assert solo_g_sc > two_g_sc > 3.5
    assert solo_h_sc < 1.0
    assert two_h_sc < 1.0


def test_task_selection_stage_resolution_and_cli_flags(tmp_path: Path):
    import pytest
    import typer
    from clipcut.cli import _resolve_cli_tasks
    from clipcut.models import (
        CleanCutConfig,
        ClipItem,
        MediaSource,
        ProjectManifest,
        StageStatus,
        TaskSelection,
        TopicMapItem,
    )
    from clipcut.pipeline.orchestrator import (
        find_existing_plan,
        resolve_pending_task_stages,
        resolve_task_stages,
    )
    from clipcut.receipts import ProjectStore

    # 1. TaskSelection & resolve_task_stages matrix
    assert resolve_task_stages(TaskSelection(desensitize=True, remove_ads=False, clip=False), include_render=True) == (
        ["signals", "scan_cuts", "render"],
        ["clean_cut"],
    )
    assert resolve_task_stages(TaskSelection(desensitize=False, remove_ads=True, clip=False), include_render=False) == (
        ["signals", "scan_cuts"],
        ["clean_cut"],
    )
    assert resolve_task_stages(TaskSelection(desensitize=False, remove_ads=False, clip=True), include_render=True) == (
        ["signals", "analyze", "verify_and_plan", "render"],
        ["clips", "remix", "compilation"],
    )
    assert resolve_task_stages(TaskSelection(desensitize=True, remove_ads=True, clip=True), include_render=True) == (
        ["signals", "scan_cuts", "analyze", "verify_and_plan", "render"],
        ["clips", "remix", "compilation", "clean_cut"],
    )

    # 2. resolve_pending_task_stages & find_existing_plan incremental check
    src_vid = tmp_path / "demo.mp4"
    src_srt = tmp_path / "demo.srt"
    src_vid.write_bytes(b"v")
    src_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
    work_dir = tmp_path / ".clipcut" / "demo"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Build manifest with default work_dir resolution for find_existing_plan
    from clipcut.adapters.ingest import resolve_work_dir, sha256_file

    real_wd = resolve_work_dir(src_vid)
    store = ProjectStore(real_wd)
    m = ProjectManifest(
        project_id="demo-tasks",
        source=MediaSource(
            render_video=str(src_vid),
            analysis_video=str(src_vid),
            subtitle_path=str(src_srt),
            subtitle_sha256=sha256_file(src_srt),
            work_dir=str(real_wd),
            output_dir=str(tmp_path / "clips"),
            duration_s=100.0,
        ),
        tasks=TaskSelection(desensitize=True, remove_ads=False, clip=False),
        clean_cut=CleanCutConfig(
            scanned_at="2026-12-08T00:00:00Z",
            political_scanned_at="2026-12-08T00:00:00Z",
            ads_scanned_at=None,
        ),
        stages={
            "ingest": StageStatus(status="completed"),
            "signals": StageStatus(status="completed"),
            "scan_cuts": StageStatus(status="completed"),
            "analyze": StageStatus(status="idle"),
            "verify_and_plan": StageStatus(status="idle"),
            "render": StageStatus(status="idle"),
        },
    )
    store.save(m)

    # 脱敏 already done -> pending stages empty; reusing plan succeeds for 脱敏 only
    assert resolve_pending_task_stages(m, has_subtitles=True) == ([], ["clean_cut"], None, None)
    assert find_existing_plan(src_vid, tasks=TaskSelection(desensitize=True, remove_ads=False, clip=False)) is not None
    assert find_existing_plan(src_vid, tasks=TaskSelection(desensitize=True, remove_ads=True, clip=False)) is None
    assert find_existing_plan(src_vid, tasks=TaskSelection(desensitize=False, remove_ads=False, clip=True)) is None

    # Adding 去广告 -> only needs scan_cuts with scan_ads=True, scan_political=False
    m.tasks = TaskSelection(desensitize=True, remove_ads=True, clip=False)
    assert resolve_pending_task_stages(m, has_subtitles=True) == (["scan_cuts"], ["clean_cut"], True, False)

    # Adding 切片 -> needs scan_cuts + analyze + verify_and_plan
    m.tasks = TaskSelection(desensitize=True, remove_ads=True, clip=True)
    assert resolve_pending_task_stages(m, include_render=True, has_subtitles=True) == (
        ["scan_cuts", "analyze", "verify_and_plan", "render"],
        ["clips", "remix", "compilation", "clean_cut"],
        True,
        False,
    )

    # Complete clip stages & ads scan -> full reuse
    m.clean_cut.ads_scanned_at = "2026-12-08T00:01:00Z"
    m.topic_map = [TopicMapItem(topic_id="T1", start_utt=0, end_utt=0, title="t", summary="s")]
    m.clips = [ClipItem(clip_id="c1", index=1, title="c", start_utt=0, end_utt=0, start_s=0.0, end_s=5.0)]
    m.stages["analyze"] = StageStatus(status="completed")
    m.stages["verify_and_plan"] = StageStatus(status="completed")
    store.save(m)
    assert find_existing_plan(src_vid, tasks=TaskSelection(desensitize=True, remove_ads=True, clip=True)) is not None

    # 3. CLI _resolve_cli_tasks combinations
    assert _resolve_cli_tasks(None, None, None, None) == TaskSelection(desensitize=True, remove_ads=True, clip=True)
    assert _resolve_cli_tasks(None, True, None, None) == TaskSelection(desensitize=True, remove_ads=False, clip=False)
    assert _resolve_cli_tasks(None, None, True, None) == TaskSelection(desensitize=False, remove_ads=True, clip=False)
    assert _resolve_cli_tasks(None, True, True, None) == TaskSelection(desensitize=True, remove_ads=True, clip=False)
    assert _resolve_cli_tasks(None, None, None, False) == TaskSelection(desensitize=True, remove_ads=True, clip=False)
    assert _resolve_cli_tasks("脱敏,去广告", None, None, None) == TaskSelection(desensitize=True, remove_ads=True, clip=False)
    assert _resolve_cli_tasks("clip+desensitize", None, None, None) == TaskSelection(desensitize=True, remove_ads=False, clip=True)
    with pytest.raises(typer.Exit):
        _resolve_cli_tasks(None, False, False, False)


def test_deduplicate_clip_titles():
    from clipcut.models import ClipItem
    from clipcut.pipeline.verify_and_plan import deduplicate_clip_titles

    two = [
        ClipItem(clip_id="c1", index=1, title="本体的反恐起源与AI祛魅", start_utt=0, end_utt=1, start_s=0.0, end_s=5.0),
        ClipItem(clip_id="c2", index=2, title="本体的反恐起源与AI祛魅", start_utt=2, end_utt=3, start_s=6.0, end_s=10.0),
        ClipItem(clip_id="c3", index=3, title="Palantir金融产品线", start_utt=4, end_utt=5, start_s=12.0, end_s=18.0),
    ]
    deduplicate_clip_titles(two)
    assert [c.title for c in two] == [
        "本体的反恐起源与AI祛魅（上）",
        "本体的反恐起源与AI祛魅（下）",
        "Palantir金融产品线",
    ]

    three = [
        ClipItem(clip_id="c1", index=1, title="看空Palantir。", start_utt=0, end_utt=1, start_s=0.0, end_s=5.0),
        ClipItem(clip_id="c2", index=2, title="看空Palantir", start_utt=2, end_utt=3, start_s=6.0, end_s=10.0),
        ClipItem(clip_id="c3", index=3, title="看空 Palantir", start_utt=4, end_utt=5, start_s=12.0, end_s=18.0),
    ]
    deduplicate_clip_titles(three)
    assert three[0].title == "看空Palantir。"
    assert three[1].title == "看空Palantir（上）"
    assert three[2].title == "看空 Palantir（下）"

    three_exact = [
        ClipItem(clip_id="c1", index=1, title="看空Palantir", start_utt=0, end_utt=1, start_s=0.0, end_s=5.0),
        ClipItem(clip_id="c2", index=2, title="看空Palantir", start_utt=2, end_utt=3, start_s=6.0, end_s=10.0),
        ClipItem(clip_id="c3", index=3, title="看空 Palantir", start_utt=4, end_utt=5, start_s=12.0, end_s=18.0),
    ]
    deduplicate_clip_titles(three_exact)
    assert [c.title for c in three_exact] == [
        "看空Palantir（一）",
        "看空Palantir（二）",
        "看空 Palantir（三）",
    ]


def test_format_clip_parent_title_uses_remix_base_and_fallback(tmp_path: Path):
    from clipcut.pipeline.verify_and_plan import format_clip_parent_title

    clip = ClipItem(clip_id="c3", index=3, title="分解面试怎么答", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0)
    m = ProjectManifest(
        project_id="test-parent-title",
        source=MediaSource(
            analysis_video=str(tmp_path / "v.mp4"),
            render_video=str(tmp_path / "v.mp4"),
            work_dir=str(tmp_path / "w"),
            output_dir=str(tmp_path / "o"),
        ),
        metadata=VideoMetadata(original_title="Raw Title", original_theme_zh="企业AI工程化落地"),
        remix=RemixConfig(title="Palantir FDE面试备考指南（速览混剪）"),
        clips=[clip],
    )
    assert format_clip_parent_title(m, clip) == "Palantir FDE面试备考指南（#03）"

    m.remix.cover_title = "FDE备考全景（混剪）"
    assert format_clip_parent_title(m, clip) == "FDE备考全景（#03）"

    m.remix.cover_title = ""
    m.remix.title = "高光混剪集锦"
    assert format_clip_parent_title(m, clip) == "企业AI工程化落地（#03）"


def test_clip_cover_top_title_replaces_badges_and_affects_hash(tmp_path: Path):
    import numpy as np
    from PIL import Image
    from clipcut.render.frame_selector import SelectedFrame
    from clipcut.render.renderer import _compose_clip_cover_image, compute_cover_hash, render_natural_cover_image

    blank = Image.new("RGB", (1280, 720), (40, 40, 40))
    cov = render_natural_cover_image(
        frame_img=blank,
        faces=[],
        width=1280,
        height=720,
        badge_text="",
        dur_text="",
        title="切片底部标题",
        meta_parts=["嘉宾", "频道", "2026-12-13"],
        top_title="AI主权辩论（#01）",
    )
    arr = np.asarray(cov)
    # Centered top title pill must have Tiffany accent in top-center, and NOT at top-left badge edge
    center_band = arr[:120, 460:820]
    assert np.any((center_band[:, :, 1] > 120) & (center_band[:, :, 2] > 120) & (center_band[:, :, 0] < 80))
    left_edge = arr[:120, :180]
    assert not np.any((left_edge[:, :, 1] > 120) & (left_edge[:, :, 2] > 120) & (left_edge[:, :, 0] < 80))

    raw_frame = tmp_path / "frame.jpg"
    blank.save(raw_frame)
    clip = ClipItem(clip_id="c1", index=1, title="禁用AI辅助后如何准备技术面", start_utt=0, end_utt=1, start_s=0.0, end_s=30.0)
    m = ProjectManifest(
        project_id="test-clip-cover",
        source=MediaSource(
            analysis_video=str(tmp_path / "v.mp4"),
            render_video=str(tmp_path / "v.mp4"),
            work_dir=str(tmp_path / "w"),
            output_dir=str(tmp_path / "o"),
            duration_s=600.0,
        ),
        metadata=VideoMetadata(channel_zh="The FDE Playbook", guest_zh="凯瑟琳", published_date="2026-10-20"),
        remix=RemixConfig(title="Palantir FDE面试备考指南（速览混剪）"),
        clips=[clip],
    )
    cfg = load_editorial_config()
    h1 = compute_cover_hash(
        key="c1", title=clip.title, categories=[], start_s=0.0, end_s=30.0,
        manifest=m, cfg=cfg, published_date="2026-10-20", top_title="标题A（#01）",
    )
    h2 = compute_cover_hash(
        key="c1", title=clip.title, categories=[], start_s=0.0, end_s=30.0,
        manifest=m, cfg=cfg, published_date="2026-10-20", top_title="标题B（#01）",
    )
    assert h1 != h2

    cover_out = tmp_path / "o" / "clip01.jpg"
    ok = _compose_clip_cover_image(
        selected=SelectedFrame(image_path=raw_frame, timestamp_s=5.0, faces=[], is_two_shot=False, score=5.0),
        clip=clip,
        manifest=m,
        cfg=cfg,
        published_date="2026-10-20",
        cover_path=cover_out,
    )
    assert ok and cover_out.exists()


def test_clip_portrait_frame_rendering_and_compilation_no_double_letterbox(tmp_path: Path, monkeypatch):
    import subprocess
    from PIL import Image
    import clipcut.render.renderer as renderer
    from clipcut.models import CompilationConfig
    from clipcut.pipeline.verify_and_plan import compute_clip_render_hash
    from clipcut.render.renderer import _render_compilation, render_single_clip_and_cover

    src_vid = tmp_path / "v.mp4"
    src_vid.write_bytes(b"mp4data" * 300)
    work_dir = tmp_path / "w"
    out_dir = tmp_path / "o"
    store = ProjectStore(work_dir)
    clip = ClipItem(
        clip_id="clip_02",
        index=2,
        enabled=True,
        title="禁用AI辅助后如何准备技术面",
        summary="强调面试严禁AI辅助，需要复习基础算法与陌生代码库迭代。",
        start_utt=0,
        end_utt=1,
        start_s=10.0,
        end_s=55.0,
    )
    m = ProjectManifest(
        project_id="test-clip-portrait",
        source=MediaSource(
            analysis_video=str(src_vid),
            render_video=str(src_vid),
            work_dir=str(work_dir),
            output_dir=str(out_dir),
            duration_s=1200.0,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            channel_zh="The FDE Playbook",
            guest_zh="凯瑟琳·休尔",
            published_date="2026-10-20",
        ),
        remix=RemixConfig(title="Palantir FDE面试备考指南（速览混剪）"),
        compilation=CompilationConfig(enabled=True, title="FDE备考合集（中长集锦）"),
        clips=[clip],
    )
    store.save(m)

    portrait_calls: list[dict[str, object]] = []
    render_clip_calls: list[dict[str, object]] = []

    def fake_portrait_overlay(**kw):
        portrait_calls.append(dict(kw))
        return Image.new("RGBA", (1080, 1920), (0, 0, 0, 0)), 500, 608

    def fake_render_single_clip(source_video, clip_arg, out_path, fade_ms, use_vt, **kw):
        render_clip_calls.append({"out_path": out_path, **kw})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"mp4data" * 300)
        return True, "libx264", ""

    def fake_ok_mp4(out_p: Path):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"mp4data" * 300)
        return True, "libx264", ""

    monkeypatch.setattr(renderer, "compose_portrait_frame_overlay_image", fake_portrait_overlay)
    monkeypatch.setattr(renderer, "_render_single_clip", fake_render_single_clip)
    monkeypatch.setattr(renderer, "_build_hero_pool_for_manifest", lambda *a, **k: [])
    monkeypatch.setattr(renderer, "_generate_clip_cover", lambda **kw: False)
    monkeypatch.setattr(renderer, "_generate_compilation_cover", lambda **kw: False)
    monkeypatch.setattr(renderer, "_probe_video_wh", lambda *a, **k: (1920, 1080))
    monkeypatch.setattr(renderer, "_overlay_nav_bar_on_video", lambda *a, **k: fake_ok_mp4(a[2]))
    monkeypatch.setattr(renderer, "_create_title_card_video", lambda **kw: fake_ok_mp4(kw["out_mp4"])[0])
    monkeypatch.setattr(renderer, "select_best_frame_for_interval", lambda **kw: None)
    monkeypatch.setattr(renderer, "run_cancellable_subprocess", lambda cmd, **kw: fake_ok_mp4(Path(cmd[-1])) and subprocess.CompletedProcess(cmd, 0, "", ""))

    cfg = load_editorial_config()
    cfg["navigation"] = {"style": "top_nav", "remix_style": "both", "compilation_style": "both", "screen_layout": "portrait"}
    ok, _ = render_single_clip_and_cover(m, store, "clip_02", cfg=cfg)
    assert ok is True
    assert len(portrait_calls) == 1
    assert portrait_calls[0]["title"] == "Palantir FDE面试备考指南（#02）"
    assert portrait_calls[0]["show_nav"] is False
    assert portrait_calls[0]["active_meta_title"] == "禁用AI辅助后如何准备技术面"
    assert portrait_calls[0]["active_meta_summary"] == clip.summary
    assert portrait_calls[0]["source_duration_text"] == "20:00"
    assert portrait_calls[0]["total_duration_text"] == "00:45"

    assert len(render_clip_calls) == 1
    assert render_clip_calls[0]["overlay_png"] is not None
    assert Path(str(render_clip_calls[0]["overlay_png"])).exists()
    assert "pad=1080:1920" in str(render_clip_calls[0]["layout_vf"])

    # Now run _render_compilation in portrait mode: it must NOT reuse the portrait-letterboxed clip.output_file
    m_loaded = store.load()
    m_loaded.clips[0].last_rendered_hash = compute_clip_render_hash(
        m_loaded.clips[0], m_loaded.source.render_video, [], m_loaded.source.subtitle_sha256,
        manifest=m_loaded, cfg=cfg, include_layout=False,
    )
    render_clip_calls.clear()
    _render_compilation(m_loaded, store, cfg, False, "comp_no_dbl", hero_pool=[], published_date="2026-10-20")
    assert len(render_clip_calls) == 1
    assert render_clip_calls[0].get("overlay_png") is None
    assert render_clip_calls[0].get("layout_vf", "") == ""
