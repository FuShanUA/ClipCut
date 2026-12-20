from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from clipcut.api.server import app

client = TestClient(app)


def test_health_and_editorial_yaml():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    cfg_r = client.get("/api/config/editorial")
    assert cfg_r.status_code == 200
    assert "Palantir" in cfg_r.json()["raw_yaml"]

    root_r = client.get("/")
    assert root_r.status_code == 200
    assert "ClipCut Studio" in root_r.text
    assert "no-store" in root_r.headers.get("cache-control", "").lower()


def test_models_catalog_and_selection(monkeypatch):
    monkeypatch.setattr(
        "clipcut.api.server.load_editorial_config",
        lambda: {"models": {"text_provider": "dashscope", "text_model": "qwen3.8-max", "multimodal_provider": "dashscope", "multimodal_model": "qwen3-vl-plus"}},
    )
    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    assert data["selected"]["text_provider"] == "dashscope"
    assert data["selected"]["multimodal_provider"] == "dashscope"
    assert len(data["catalog"]["text"]) >= 5
    assert len(data["catalog"]["multimodal"]) >= 4


def test_scan_endpoint_multi_video(tmp_path: Path):
    (tmp_path / "demo.mp4").write_bytes(b"0" * 512)
    (tmp_path / "demo_hardsub.mp4").write_bytes(b"0" * 1024)
    (tmp_path / "demo.bi.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n你好\n", encoding="utf-8")

    r = client.post("/api/scan", json={"path": str(tmp_path)})
    assert r.status_code == 200
    data = r.json()
    assert data["is_directory"] is True
    assert data["need_selection"] is True
    assert len(data["videos"]) == 2


def test_publish_status_endpoint():
    r = client.get("/api/publish/status")
    assert r.status_code == 200
    data = r.json()
    platforms = data["platforms"]
    for key in ("wechat", "bilibili", "xiaohongshu"):
        assert key in platforms


def test_batch_clips_endpoint(tmp_path: Path, monkeypatch):
    from clipcut.models import ProjectManifest, MediaSource, VideoMetadata, ClipItem
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    store = ProjectStore(tmp_path)
    m = ProjectManifest(
        project_id="test-batch-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=100.0,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="test",
            description="",
            channel="",
            guest_zh="",
            channel_zh="",
            original_theme_zh="",
            metadata_source="manual",
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="t1", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0, score=9.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="t2", start_utt=1, end_utt=2, start_s=10.0, end_s=20.0, score=6.0),
            ClipItem(clip_id="c3", index=3, enabled=True, title="t3", start_utt=2, end_utt=3, start_s=20.0, end_s=30.0, score=8.0),
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # Disable all
    r = client.post("/api/projects/test-batch-01/clips/batch", json={"action": "disable_all"})
    assert r.status_code == 200
    assert r.json()["enabled_count"] == 0

    # Enable all
    r = client.post("/api/projects/test-batch-01/clips/batch", json={"action": "enable_all"})
    assert r.status_code == 200
    assert r.json()["enabled_count"] == 3

    # Top 2 (scores are 9.0 and 8.0 -> c1 and c3)
    r = client.post("/api/projects/test-batch-01/clips/batch", json={"action": "top_n", "n": 2})
    assert r.status_code == 200
    assert r.json()["enabled_count"] == 2
    clips = r.json()["manifest"]["clips"]
    assert clips[0]["enabled"] is True   # c1 (score 9.0)
    assert clips[1]["enabled"] is False  # c2 (score 6.0)
    assert clips[2]["enabled"] is True   # c3 (score 8.0)


def test_media_clip_download_content_disposition(tmp_path: Path, monkeypatch):
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, VideoMetadata
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    clip_file = tmp_path / "01_中文切片.mp4"
    clip_file.write_bytes(b"CLIP_DATA")
    store = ProjectStore(tmp_path)
    manifest = ProjectManifest(
        project_id="test-download-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video=str(tmp_path / "source.mp4"),
            analysis_video=str(tmp_path / "source.mp4"),
            output_dir=str(tmp_path),
            duration_s=30.0,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="download test",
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
                title="中文切片",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=10.0,
                output_file=str(clip_file),
            )
        ],
    )
    store.save(manifest)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    r = client.get("/api/projects/test-download-01/media/clip?clip_id=c1&download=1")
    assert r.status_code == 200
    assert r.content == b"CLIP_DATA"
    disposition = r.headers.get("content-disposition", "")
    assert disposition.startswith("attachment; filename=")
    assert "filename*=UTF-8''01_" in disposition

    playback = client.get("/api/projects/test-download-01/media/clip?clip_id=c1")
    assert playback.status_code == 200
    assert "content-disposition" not in playback.headers


def test_dual_remix_and_compilation_endpoints(tmp_path: Path, monkeypatch):
    from clipcut.models import ProjectManifest, MediaSource, VideoMetadata, ClipItem
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    store = ProjectStore(tmp_path)
    m = ProjectManifest(
        project_id="test-dual-remix-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=120.0,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="test dual",
            description="",
            channel="",
            guest_zh="",
            channel_zh="",
            original_theme_zh="",
            metadata_source="manual",
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="t1", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="t2", start_utt=1, end_utt=2, start_s=10.0, end_s=20.0),
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # Toggle compilation config independently
    r = client.patch(
        "/api/projects/test-dual-remix-01/compilation",
        json={"enabled": True, "title": "我的Top2精选", "cover_title": "精选合辑", "card_duration_s": 2.5},
    )
    assert r.status_code == 200
    comp = r.json()["manifest"]["compilation"]
    assert comp["enabled"] is True
    assert comp["title"] == "我的Top2精选"
    assert comp["cover_title"] == "精选合辑"
    assert comp["card_duration_s"] == 2.5
    assert comp["render_hash"] != ""
    hash_before = comp["render_hash"]

    # Toggle remix enabled off while compilation remains enabled
    r2 = client.patch("/api/projects/test-dual-remix-01/remix", json={"enabled": False})
    assert r2.status_code == 200
    assert r2.json()["manifest"]["remix"]["enabled"] is False
    assert r2.json()["manifest"]["compilation"]["enabled"] is True

    # Toggle compilation enabled off and update card duration -> hash updates
    r3 = client.patch(
        "/api/projects/test-dual-remix-01/compilation",
        json={"enabled": False, "card_duration_s": 1.2},
    )
    assert r3.status_code == 200
    comp3 = r3.json()["manifest"]["compilation"]
    assert comp3["enabled"] is False
    assert comp3["card_duration_s"] == 1.2
    assert comp3["render_hash"] != hash_before


def test_stale_running_publish_record_recovered_on_get_project(tmp_path: Path, monkeypatch):
    from clipcut.models import ProjectManifest, MediaSource, VideoMetadata, ClipItem, PublishRecord
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    store = ProjectStore(tmp_path)
    m = ProjectManifest(
        project_id="test-stale-pub-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=60.0,
            width=1920,
            height=1080,
            fps=30.0,
        ),
        metadata=VideoMetadata(
            original_title="test stale",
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
                title="t1",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=10.0,
                publish_records=[
                    PublishRecord(
                        platform="wechat",
                        status="running",
                        mode="draft",
                        title="t1",
                        updated_at="2020-01-01T00:00:00+00:00",
                        progress_pct=42.0,
                        progress_stage="上传中",
                        message="微信视频上传中 42%",
                    )
                ],
            )
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    r = client.get("/api/projects/test-stale-pub-01")
    assert r.status_code == 200
    rec = r.json()["manifest"]["clips"][0]["publish_records"][0]
    assert rec["status"] == "error"
    assert rec["progress_pct"] is None
    assert "服务重启" in rec["message"]


def test_reorder_and_reset_clips(tmp_path, monkeypatch):
    from clipcut.api import server as srv
    from clipcut.models import ClipItem, MediaSource, ProjectManifest
    from clipcut.receipts import ProjectStore
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-reorder-01",
        source=MediaSource(
            analysis_video=str(tmp_path / "source.mp4"),
            render_video=str(tmp_path / "source.mp4"),
            duration_s=100.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="t1", start_utt=0, end_utt=5, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="t2", start_utt=6, end_utt=10, start_s=12.0, end_s=25.0),
            ClipItem(clip_id="c3", index=3, enabled=True, title="t3", start_utt=11, end_utt=15, start_s=30.0, end_s=50.0),
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # Reorder c3 -> c1 -> c2
    r_reorder = client.post("/api/projects/test-reorder-01/clips/reorder", json={"clip_ids": ["c3", "c1", "c2"]})
    assert r_reorder.status_code == 200
    clips = r_reorder.json()["manifest"]["clips"]
    assert [c["clip_id"] for c in clips] == ["c3", "c1", "c2"]
    assert [c["index"] for c in clips] == [1, 2, 3]

    # Reset back to timeline order
    r_reset = client.post("/api/projects/test-reorder-01/clips/reset-order")
    assert r_reset.status_code == 200
    reset_clips = r_reset.json()["manifest"]["clips"]
    assert [c["clip_id"] for c in reset_clips] == ["c1", "c2", "c3"]
    assert [c["index"] for c in reset_clips] == [1, 2, 3]


def test_reorder_reset_and_batch_sync_remix_hashes(tmp_path, monkeypatch):
    from clipcut.api import server as srv
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, RemixConfig, RemixItem
    from clipcut.pipeline.verify_and_plan import (
        compute_compilation_render_hash,
        compute_remix_render_hash,
        compute_remix_source_signature,
    )
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-sync-hashes-01",
        source=MediaSource(
            analysis_video=str(tmp_path / "source.mp4"),
            render_video=str(tmp_path / "source.mp4"),
            duration_s=100.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="t1", start_utt=0, end_utt=5, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="t2", start_utt=6, end_utt=10, start_s=12.0, end_s=25.0),
            ClipItem(clip_id="c3", index=3, enabled=True, title="t3", start_utt=11, end_utt=15, start_s=30.0, end_s=50.0),
        ],
        remix=RemixConfig(
            enabled=True,
            items=[
                RemixItem(remix_id="rmx_01", order=1, source_clip_id="c1", card_title="段1", start_utt=0, end_utt=2, start_s=0.0, end_s=5.0),
                RemixItem(remix_id="rmx_02", order=2, source_clip_id="c2", card_title="段2", start_utt=6, end_utt=8, start_s=12.0, end_s=18.0),
                RemixItem(remix_id="rmx_03", order=3, source_clip_id="c3", card_title="段3", start_utt=11, end_utt=13, start_s=30.0, end_s=36.0),
            ],
        ),
    )
    m.remix.planned_source_signature = compute_remix_source_signature(m)
    m.remix.render_hash = compute_remix_render_hash(m)
    m.remix.last_rendered_hash = m.remix.render_hash
    m.compilation.render_hash = compute_compilation_render_hash(m)
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    orig_rmx_hash = m.remix.render_hash
    orig_cmp_hash = m.compilation.render_hash

    # Reorder c3 -> c1 -> c2: remix.items should follow [c3, c1, c2]
    r_reorder = client.post("/api/projects/test-sync-hashes-01/clips/reorder", json={"clip_ids": ["c3", "c1", "c2"]})
    assert r_reorder.status_code == 200
    rm1 = r_reorder.json()["manifest"]
    assert [it["source_clip_id"] for it in rm1["remix"]["items"]] == ["c3", "c1", "c2"]
    assert [it["order"] for it in rm1["remix"]["items"]] == [1, 2, 3]
    assert rm1["remix"]["render_hash"] != orig_rmx_hash
    assert rm1["compilation"]["render_hash"] != orig_cmp_hash

    # Reset order: remix.items should restore to [c1, c2, c3]
    r_reset = client.post("/api/projects/test-sync-hashes-01/clips/reset-order")
    assert r_reset.status_code == 200
    rm2 = r_reset.json()["manifest"]
    assert [it["source_clip_id"] for it in rm2["remix"]["items"]] == ["c1", "c2", "c3"]
    assert [it["order"] for it in rm2["remix"]["items"]] == [1, 2, 3]

    # Simulate legacy project with empty planned_source_signature, then batch disable_all
    loaded = store.load()
    loaded.remix.planned_source_signature = ""
    loaded.remix.render_hash = compute_remix_render_hash(loaded)
    loaded.remix.last_rendered_hash = loaded.remix.render_hash
    old_comp_hash = loaded.compilation.render_hash
    store.save(loaded)

    r_batch = client.post("/api/projects/test-sync-hashes-01/clips/batch", json={"action": "disable_all"})
    assert r_batch.status_code == 200
    rm3 = r_batch.json()["manifest"]
    assert rm3["remix"]["planned_source_signature"] == "__stale__"
    assert rm3["remix"]["render_hash"] != rm3["remix"]["last_rendered_hash"]
    assert rm3["compilation"]["render_hash"] != old_comp_hash


def test_subtitle_repair_endpoint(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from clipcut.api import server as srv
    from clipcut.models import ClipItem, MediaSource, ProjectManifest
    from clipcut.receipts import ProjectStore

    store = ProjectStore(tmp_path / "work")
    manifest = ProjectManifest(
        project_id="test-subtitle-repair-01",
        source=MediaSource(
            analysis_video=str(tmp_path / "source.mp4"),
            render_video=str(tmp_path / "source.mp4"),
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="t1",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=10.0,
            )
        ],
    )
    store.save(manifest)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    outcome = SimpleNamespace(
        changed_utterance_ids=[1],
        bi_srt_path=tmp_path / "a.bi.srt",
        cn_srt_path=tmp_path / "a.cn.srt",
        en_srt_path=tmp_path / "a.srt",
        ass_path=tmp_path / "a.ass",
        clip_output_path=tmp_path / "clips" / "c1.mp4",
        full_hardsub_path=None,
    )

    def fake_apply(*args, **kwargs):
        return outcome

    monkeypatch.setattr(srv, "apply_subtitle_repairs", fake_apply)
    r = client.post(
        "/api/projects/test-subtitle-repair-01/clips/c1/subtitle-repair",
        json={
            "repairs": [{"utterance_id": 1, "zh": "修正", "en": "Fixed"}],
            "rebuild_full_subtitle": True,
            "render_clip": True,
            "render_full_video": False,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["changed_utterance_ids"] == [1]
    assert data["clip_output_path"].endswith("c1.mp4")
    assert data["full_hardsub_path"] is None


def test_rendered_assets_and_replan_strategy_endpoints(tmp_path, monkeypatch):
    from clipcut.api import server as srv
    from clipcut.models import (
        CleanCutConfig,
        ClipItem,
        MediaSource,
        ProjectManifest,
        RemixConfig,
        RemixItem,
        StageStatus,
        TopicMapItem,
    )
    from clipcut.pipeline.orchestrator import reset_project_strategy
    from clipcut.receipts import ProjectStore

    src_dir = tmp_path / "media"
    out_dir = src_dir / "clips"
    work_dir = tmp_path / "work"
    src_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    src_vid = src_dir / "source_hardsub.mp4"
    src_vid.write_bytes(b"SOURCE_VIDEO_DATA")
    src_srt = src_dir / "source.bi.srt"
    src_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nhi\n你好\n", encoding="utf-8")

    # Populate work_dir cache & rendered outputs in out_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "audio_envelope.npz").write_bytes(b"npz")
    (work_dir / "cover_candidates").mkdir()
    (work_dir / "cover_candidates" / "c1.jpg").write_bytes(b"cand")
    (work_dir / "remix_tmp").mkdir()
    (work_dir / "remix_tmp" / "card_01.mp4").write_bytes(b"card")

    clip_mp4 = out_dir / "01_demo.mp4"
    clip_jpg = out_dir / "01_demo.jpg"
    clip_wx = out_dir / "01_demo.cover.wechat.jpg"
    remix_mp4 = out_dir / "00_Remix_demo.mp4"
    remix_jpg = out_dir / "00_Remix_demo.jpg"
    doc_md = out_dir / "clips_index.md"
    for f, data in [
        (clip_mp4, b"1" * 100),
        (clip_jpg, b"2" * 40),
        (clip_wx, b"3" * 30),
        (remix_mp4, b"4" * 200),
        (remix_jpg, b"5" * 50),
        (doc_md, b"# index"),
    ]:
        f.write_bytes(data)

    store = ProjectStore(work_dir)
    m = ProjectManifest(
        project_id="test-replan-01",
        source=MediaSource(
            analysis_video=str(src_vid),
            render_video=str(src_vid),
            subtitle_path=str(src_srt),
            duration_s=120.0,
            work_dir=str(work_dir),
            output_dir=str(out_dir),
        ),
        primary_topics=["AI"],
        topic_map=[TopicMapItem(topic_id="T01", start_utt=0, end_utt=1, title="话题1", summary="概述")],
        clips=[
            ClipItem(
                clip_id="clip_01",
                index=1,
                title="切片1",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=50.0,
                output_file=str(clip_mp4),
                cover_file=str(clip_jpg),
                render_hash="h1",
                last_rendered_hash="h1",
            )
        ],
        remix=RemixConfig(
            enabled=True,
            items=[RemixItem(remix_id="rmx_01", order=1, start_utt=0, end_utt=1, start_s=0.0, end_s=10.0)],
            output_file=str(remix_mp4),
            cover_file=str(remix_jpg),
            render_hash="rh1",
            last_rendered_hash="rh1",
        ),
        clean_cut=CleanCutConfig(output_file=str(out_dir / "00_clean.mp4"), last_rendered_hash="ch1"),
    )
    for st in ("ingest", "signals", "scan_cuts", "analyze", "verify_and_plan", "render"):
        m.stages[st] = StageStatus(status="completed", message="完成")
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # 1. Inspect rendered assets
    r_assets = client.get("/api/projects/test-replan-01/rendered-assets")
    assert r_assets.status_code == 200
    assets = r_assets.json()
    assert assets["has_strategy"] is True
    assert assets["has_rendered"] is True
    assert assets["video_files"] == ["00_Remix_demo.mp4", "01_demo.mp4"]
    assert assets["cover_files"] == ["00_Remix_demo.jpg", "01_demo.cover.wechat.jpg", "01_demo.jpg"]
    assert assets["doc_files"] == ["clips_index.md"]
    assert assets["rendered_clips_count"] == 1
    assert assets["remix_rendered"] is True

    # 2. Stub background worker & run replan while keeping rendered files
    captured_calls: list[list[str]] = []

    class FakeThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)
    monkeypatch.setattr(
        srv,
        "run_existing_project_stages",
        lambda wd, stages, **kw: captured_calls.append(list(stages)),
    )

    r_keep = client.post(
        "/api/projects/test-replan-01/replan-strategy",
        json={"delete_rendered_files": False},
    )
    assert r_keep.status_code == 200
    d_keep = r_keep.json()
    assert d_keep["started"] is True
    assert d_keep["deleted_count"] == 0
    # Signals already completed + audio_envelope.npz exists -> skipped for speed
    assert d_keep["stages"] == ["scan_cuts", "analyze", "verify_and_plan"]
    assert captured_calls == [["scan_cuts", "analyze", "verify_and_plan"]]
    assert clip_mp4.exists() and remix_mp4.exists()
    assert d_keep["manifest"]["clips"] == []
    assert d_keep["manifest"]["stages"]["render"]["status"] == "completed"

    # Undo back to restore rendered files metadata, then test delete_rendered_files=True
    r_undo = client.post("/api/projects/test-replan-01/undo")
    assert r_undo.status_code == 200
    assert len(r_undo.json()["manifest"]["clips"]) == 1

    r_del = client.post(
        "/api/projects/test-replan-01/replan-strategy",
        json={"delete_rendered_files": True},
    )
    assert r_del.status_code == 200
    d_del = r_del.json()
    assert d_del["deleted_count"] == 6
    assert not clip_mp4.exists()
    assert not clip_wx.exists()
    assert not remix_mp4.exists()
    assert not doc_md.exists()
    assert not (work_dir / "cover_candidates").exists()
    assert not (work_dir / "remix_tmp").exists()
    # Original source video, subtitle & audio envelope MUST remain untouched
    assert src_vid.exists() and src_srt.exists() and (work_dir / "audio_envelope.npz").exists()
    assert d_del["manifest"]["stages"]["render"]["status"] == "idle"
    assert d_del["manifest"]["clean_cut"]["output_file"] is None

    # 3. Safety guard: if output_dir somehow equals render_video parent, NEVER delete files there
    m_bad = store.load()
    m_bad.source.output_dir = str(src_dir)
    stray = src_dir / "other.mp4"
    stray.write_bytes(b"OTHER")
    res_safe = reset_project_strategy(m_bad, store, delete_rendered_files=True, run_id="safe_test")
    assert res_safe["deleted_count"] == 0
    assert src_vid.exists() and stray.exists()


def test_cancel_project_job_endpoint_idempotent_and_interrupts_running_job(tmp_path, monkeypatch):
    import threading
    import time
    from clipcut.api import server as srv
    from clipcut.cancel import check_cancelled
    from clipcut.models import MediaSource, ProjectManifest, Utterance
    import clipcut.pipeline.orchestrator as orch
    from clipcut.receipts import ProjectStore

    work_dir = tmp_path / "work"
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"v")
    store = ProjectStore(work_dir)
    m = ProjectManifest(
        project_id="test-cancel-01",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=100.0,
            work_dir=str(work_dir),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[Utterance(id=0, start_s=0.0, end_s=10.0, zh="测试中止。")],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # 1. Idle cancel is idempotent
    r_idle = client.post("/api/projects/test-cancel-01/cancel")
    assert r_idle.status_code == 200
    assert r_idle.json()["cancelled"] is False

    # 2. Launch background analyze job that blocks until cancelled
    entered = threading.Event()

    def slow_analyze(manifest, st, cfg, rid):
        entered.set()
        for _ in range(100):
            check_cancelled()
            time.sleep(0.02)
        return manifest

    monkeypatch.setattr(orch, "run_analyze_stage", slow_analyze)
    r_run = client.post("/api/projects/test-cancel-01/run", json={"stages": ["analyze", "verify_and_plan"]})
    assert r_run.status_code == 200
    assert entered.wait(timeout=2.0)

    r_cancel = client.post("/api/projects/test-cancel-01/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled"] is True

    # Poll until worker finishes cleanup
    final_data = None
    for _ in range(50):
        g = client.get("/api/projects/test-cancel-01")
        assert g.status_code == 200
        d = g.json()
        if not d["job"]["running"]:
            final_data = d
            break
        time.sleep(0.02)

    assert final_data is not None
    assert final_data["job"]["running"] is False
    assert final_data["job"]["cancelled"] is True
    assert final_data["job"]["error"] is None
    assert final_data["manifest"]["stages"]["analyze"]["status"] == "idle"
    assert final_data["manifest"]["stages"]["analyze"]["message"] == "已手动中止"


def test_stale_stage_recovery_and_full_from_scratch_replan(tmp_path: Path, monkeypatch):
    from clipcut.api import server as srv
    from clipcut.models import CutSegment, MediaSource, ProjectManifest, StageStatus
    from clipcut.receipts import ProjectStore

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    env_file = work_dir / "audio_envelope.npz"
    env_file.write_bytes(b"npz")

    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"vid")
    store = ProjectStore(work_dir)
    m = ProjectManifest(
        project_id="test-dhh-like-01",
        source=MediaSource(
            analysis_video=str(src_vid),
            render_video=str(src_vid),
            duration_s=100.0,
            work_dir=str(work_dir),
            output_dir=str(tmp_path / "clips"),
        ),
        cut_segments=[
            CutSegment(cut_id="cut_01", kind="political_sensitive", detector="llm", start_s=10.0, end_s=20.0, reason="ai"),
            CutSegment(cut_id="cut_m", kind="ad", detector="manual", start_s=30.0, end_s=35.0, reason="manual"),
        ],
    )
    m.clean_cut.scanned_at = "2020-01-01T00:00:00+00:00"
    m.clean_cut.cut_ads = True
    m.clean_cut.cut_political_sensitive = True
    m.stages["signals"] = StageStatus(status="completed", message="完成", finished_at="2020-01-01T00:00:00+00:00")
    m.stages["scan_cuts"] = StageStatus(status="completed", message="完成", finished_at="2020-01-01T00:00:01+00:00")
    m.stages["analyze"] = StageStatus(status="running", started_at="2020-01-01T00:00:02+00:00", message="执行中...")
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # 1. GET /rendered-assets must treat cut_segments/prior stages (even with clips==[]) as has_strategy=True
    r_assets = client.get("/api/projects/test-dhh-like-01/rendered-assets")
    assert r_assets.status_code == 200
    assert r_assets.json()["has_strategy"] is True

    # 2. GET /api/projects/{pid} auto-recovers stale running analyze stage & includes assets
    r_get = client.get("/api/projects/test-dhh-like-01")
    assert r_get.status_code == 200
    d_get = r_get.json()
    assert d_get["assets"]["has_strategy"] is True
    assert d_get["manifest"]["stages"]["analyze"]["status"] == "idle"
    assert "服务重启中断" in d_get["manifest"]["stages"]["analyze"]["message"]

    # 3. POST /replan-strategy with force_signals=True removes AI cut_segments & audio_envelope.npz, preserves manual cut, runs from signals
    captured: list[list[str]] = []

    class FakeThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)
    monkeypatch.setattr(srv, "run_existing_project_stages", lambda wd, stages, **kw: captured.append(list(stages)))

    r_replan = client.post(
        "/api/projects/test-dhh-like-01/replan-strategy",
        json={"delete_rendered_files": True, "force_signals": True},
    )
    assert r_replan.status_code == 200
    d_rep = r_replan.json()
    assert d_rep["stages"] == ["signals", "scan_cuts", "analyze", "verify_and_plan"]
    assert captured == [["signals", "scan_cuts", "analyze", "verify_and_plan"]]
    assert not env_file.exists()
    assert d_rep["manifest"]["cut_segments"] == []
    cc = d_rep["manifest"]["clean_cut"]
    assert cc["enabled"] is False
    assert cc["title"] == ""
    assert cc["cover_title"] == ""
    assert cc["render_hash"] == ""
    assert cc["scanned_at"] is None
    assert cc["cut_political_sensitive"] is False
    assert cc["cut_ads"] is False
    assert d_rep["manifest"]["stages"]["signals"]["status"] == "idle"


def test_compilation_independent_clip_ids_and_render_without_standalone_clips(tmp_path: Path, monkeypatch):
    from clipcut.api import server as srv
    from clipcut.models import ClipItem, CompilationConfig, MediaSource, ProjectManifest, RemixConfig, Utterance
    from clipcut.receipts import ProjectStore
    from clipcut.render import renderer

    vid = tmp_path / "src.mp4"
    vid.write_bytes(b"dummy")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-comp-indep-01",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        utterances=[Utterance(id=0, start_s=0.0, end_s=10.0, zh="第一句"), Utterance(id=1, start_s=10.0, end_s=20.0, zh="第二句")],
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=False, title="片段一", start_utt=0, end_utt=0, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=False, title="片段二", start_utt=1, end_utt=1, start_s=10.0, end_s=20.0),
        ],
        remix=RemixConfig(enabled=False, items=[]),
        compilation=CompilationConfig(enabled=True, clip_ids=["c2"]),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    monkeypatch.setattr(renderer, "_has_videotoolbox", lambda: False)
    monkeypatch.setattr(renderer, "_build_hero_pool_for_manifest", lambda *a, **k: [])

    single_clip_calls: list[str] = []
    comp_rendered_ids: list[list[str]] = []

    monkeypatch.setattr(renderer, "_render_single_clip", lambda src, clip, *a, **k: single_clip_calls.append(clip.clip_id) or (True, "libx264", ""))

    def fake_render_comp(manifest, store, cfg, use_vt, run_id, **kw):
        from clipcut.pipeline.verify_and_plan import get_compilation_clips
        ids = [c.clip_id for c in get_compilation_clips(manifest)]
        comp_rendered_ids.append(ids)
        out_p = Path(manifest.source.output_dir) / "00_Compilation_test.mp4"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"comp")
        manifest.compilation.output_file = str(out_p)
        manifest.compilation.last_rendered_hash = manifest.compilation.render_hash
        store.save(manifest)
        return out_p

    monkeypatch.setattr(renderer, "_render_compilation", fake_render_comp)

    # All standalone clips are unchecked, yet Compilation renders only its independent clip_ids=["c2"]
    res = renderer.run_render_stage(store.load(), store, {}, "run_comp_only")
    assert single_clip_calls == []
    assert comp_rendered_ids == [["c2"]]
    assert res.compilation.output_file and Path(res.compilation.output_file).exists()

    # API: clearing compilation clip_ids rejects /compilation/render with 400
    r_clr = client.patch("/api/projects/test-comp-indep-01/compilation", json={"clear_clip_ids": True})
    assert r_clr.status_code == 200
    r_bad = client.post("/api/projects/test-comp-indep-01/compilation/render")
    assert r_bad.status_code == 400

    # API: restoring clip_ids=["c1", "c2"] allows background /compilation/render
    r_set = client.patch("/api/projects/test-comp-indep-01/compilation", json={"clip_ids": ["c1", "c2"]})
    assert r_set.status_code == 200

    orig_thread = srv.threading.Thread

    class FakeThread:
        def __init__(self, *args, target=None, daemon=None, **kwargs):
            self._real = None if (args == () and not kwargs and callable(target)) else orig_thread(*args, target=target, daemon=daemon, **kwargs)
            self._target = target

        def start(self):
            if self._real is not None:
                return self._real.start()
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)
    r_ok = client.post("/api/projects/test-comp-indep-01/compilation/render?force=true")
    assert r_ok.status_code == 200
    assert r_ok.json()["started"] is True
    assert store.load().stages["render"].status == "completed"
    assert store.load().stages["render"].error is None
    assert comp_rendered_ids[-1] == ["c1", "c2"]


def test_remix_manual_lock_source_clip_ids_and_standalone_render(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from clipcut.api import server as srv
    from clipcut.models import ClipItem, CompilationConfig, MediaSource, ProjectManifest, RemixConfig, RemixItem, Utterance
    from clipcut.pipeline import verify_and_plan as vp
    from clipcut.receipts import ProjectStore
    from clipcut.render import renderer

    vid = tmp_path / "src.mp4"
    vid.write_bytes(b"dummy")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-remix-ctrl-01",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=10.0, zh="第一句"),
            Utterance(id=1, start_s=12.0, end_s=22.0, zh="第二句"),
        ],
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="片段一", start_utt=0, end_utt=0, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="片段二", start_utt=1, end_utt=1, start_s=12.0, end_s=22.0),
        ],
        remix=RemixConfig(
            enabled=True,
            planned_source_signature="old_sig",
            items=[
                RemixItem(remix_id="rmx_01", order=1, enabled=True, source_clip_id="c1", card_title="段1", start_utt=0, end_utt=0, start_s=0.0, end_s=10.0),
            ],
        ),
        compilation=CompilationConfig(enabled=False, clip_ids=[]),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    monkeypatch.setattr(renderer, "_has_videotoolbox", lambda: False)
    monkeypatch.setattr(renderer, "_build_hero_pool_for_manifest", lambda *a, **k: [])

    # 1. Manually adding c2 sets manual_script_locked=True
    r_add = client.patch("/api/projects/test-remix-ctrl-01/remix", json={"add_clip_id": "c2"})
    assert r_add.status_code == 200
    rmx = r_add.json()["manifest"]["remix"]
    assert rmx["manual_script_locked"] is True
    assert [it["source_clip_id"] for it in rmx["items"]] == ["c1", "c2"]

    # Uncheck first item & uncheck all standalone clips -> manual_script_locked prevents AI auto-replan!
    first_id = rmx["items"][0]["remix_id"]
    r_tog = client.patch("/api/projects/test-remix-ctrl-01/remix", json={"items": [{"remix_id": first_id, "enabled": False}]})
    assert r_tog.status_code == 200
    assert r_tog.json()["manifest"]["remix"]["manual_script_locked"] is True
    client.post("/api/projects/test-remix-ctrl-01/clips/batch", json={"action": "disable_all"})

    plan_called: list[int] = []
    monkeypatch.setattr(renderer, "plan_remix_from_clips", lambda *a, **k: plan_called.append(1) or store.load())

    rendered_remix_ids: list[list[str]] = []

    def fake_render_remix(manifest, store, cfg, use_vt, run_id, **kw):
        enabled_ids = [it.source_clip_id for it in manifest.remix.items if it.enabled]
        rendered_remix_ids.append(enabled_ids)
        out_p = Path(manifest.source.output_dir) / "00_Remix_manual.mp4"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"rmx")
        manifest.remix.output_file = str(out_p)
        manifest.remix.last_rendered_hash = manifest.remix.render_hash
        store.save(manifest)
        return out_p

    monkeypatch.setattr(renderer, "_render_remix", fake_render_remix)

    orig_thread = srv.threading.Thread

    class FakeThread:
        def __init__(self, *args, target=None, daemon=None, **kwargs):
            self._real = None if (args == () and not kwargs and callable(target)) else orig_thread(*args, target=target, daemon=daemon, **kwargs)
            self._target = target

        def start(self):
            if self._real is not None:
                return self._real.start()
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)

    r_rmx_render = client.post("/api/projects/test-remix-ctrl-01/remix/render?force=true")
    assert r_rmx_render.status_code == 200
    assert store.load().stages["render"].status == "completed"
    assert store.load().stages["render"].error is None
    assert plan_called == []
    assert rendered_remix_ids == [["c2"]]

    # 2. If user disables all remix items, /remix/render returns 400
    second_id = store.load().remix.items[1].remix_id
    client.patch("/api/projects/test-remix-ctrl-01/remix", json={"items": [{"remix_id": second_id, "enabled": False}]})
    r_empty = client.post("/api/projects/test-remix-ctrl-01/remix/render")
    assert r_empty.status_code == 400

    # 3. Explicit source_clip_ids drives plan_remix_from_clips even when all standalone clip.enabled == False
    client.patch("/api/projects/test-remix-ctrl-01/remix", json={"source_clip_ids": ["c2"]})
    seen_clip_ids: list[str] = []

    def fake_llm(self, prompt, **kw):
        if "片段一" in prompt:
            seen_clip_ids.append("c1")
        if "片段二" in prompt:
            seen_clip_ids.append("c2")
        return SimpleNamespace(
            parsed={
                "remix_title": "指定范围混剪",
                "themes": [
                    {
                        "theme_id": "TH01",
                        "group_label": "测试组",
                        "card_title": "仅c2高光",
                        "segments": [
                            {"source_clip_id": "c2", "start_utt": 1, "end_utt": 1, "quote": "第二句", "beat_type": "punchline"}
                        ],
                    }
                ],
            },
            provider="dashscope",
            model="qwen3.8-max",
            prompt_tokens=1,
            output_tokens=1,
            elapsed_ms=1,
        )

    monkeypatch.setattr(vp.ClipCutLLM, "generate_json", fake_llm)
    planned = vp.plan_remix_from_clips(store.load(), store, {}, "run_src_filter")
    assert seen_clip_ids == ["c2"]
    assert [it.source_clip_id for it in planned.remix.items] == ["c2"]
    assert planned.remix.manual_script_locked is False


def test_compilation_title_distillation_and_cover_plus_clean_cut_crimson_theme(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from PIL import Image
    from clipcut.api import server as srv
    from clipcut.models import ClipItem, CompilationConfig, MediaSource, ProjectManifest, RemixConfig, Utterance, VideoMetadata
    from clipcut.pipeline import verify_and_plan as vp
    from clipcut.receipts import ProjectStore
    from clipcut.render import renderer
    SelectedFrame = renderer.SelectedFrame

    vid = tmp_path / "src.mp4"
    vid.write_bytes(b"dummy")
    hero_jpg = tmp_path / "hero.jpg"
    Image.new("RGB", (1920, 1080), (42, 48, 56)).save(hero_jpg, format="JPEG")
    hero_sf = SelectedFrame(image_path=hero_jpg, timestamp_s=5.0, faces=[], is_two_shot=False, score=5.0, from_fallback=False)

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-comp-cover-crimson",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=120.0,
            width=1920,
            height=1080,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(
            original_title="War 2.0",
            original_theme_zh="未来战争与自主武器系统深度对话",
            guest_zh="帕尔默·拉奇",
            channel_zh="纽约时报",
            published_date="2026-11-20",
        ),
        utterances=[Utterance(id=0, start_s=0.0, end_s=12.0, zh="自主武器改变威慑规则")],
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="自主武器与威慑逻辑", start_utt=0, end_utt=0, start_s=0.0, end_s=12.0),
        ],
        remix=RemixConfig(enabled=True, title="战争2.0：威慑与AI · 高光混剪"),
        compilation=CompilationConfig(enabled=True, title="切片精选集", clip_ids=["c1"]),
    )
    store.save(m)

    # 1. Deterministic fallback strips suffix cleanly
    derived = vp.build_default_compilation_title(m)
    assert derived == "战争2.0：威慑与AI（中长集锦）"

    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)
    monkeypatch.setattr(srv, "load_editorial_config", lambda: {"cover": {"style": "natural", "prefer_two_shot": True}})
    monkeypatch.setattr(renderer, "_build_hero_pool_for_manifest", lambda *a, **k: [hero_sf])
    monkeypatch.setattr(renderer, "_resolve_remix_selected_frame", lambda *a, **k: hero_sf)

    # 2. GET /api/projects/{pid} auto-backfills generic '切片精选集' title
    r_get = client.get("/api/projects/test-comp-cover-crimson")
    assert r_get.status_code == 200
    assert r_get.json()["manifest"]["compilation"]["title"] == "战争2.0：威慑与AI（中长集锦）"

    # 3. Compilation cover generation succeeds & produces Tiffany cyan card + valid 1920x1080 JPEG
    r_cov_comp = client.post("/api/projects/test-comp-cover-crimson/covers/refresh", json={"target": "compilation"})
    assert r_cov_comp.status_code == 200
    comp_manifest = r_cov_comp.json()["manifest"]
    comp_cover_path = Path(comp_manifest["compilation"]["cover_file"])
    assert comp_cover_path.exists()
    with Image.open(comp_cover_path) as comp_im:
        assert comp_im.size == (1920, 1080)
        comp_card = np.asarray(comp_im.crop((680, 820, 1240, 1020)), dtype=np.float32)
        c_r, c_g, c_b = comp_card[:, :, 0].mean(), comp_card[:, :, 1].mean(), comp_card[:, :, 2].mean()
        assert c_g > c_r + 40 and c_b > c_r + 40

    # 4. POST /compilation/suggest-title invokes LLM & updates cover when cover_title is blank
    monkeypatch.setattr(
        vp.ClipCutLLM,
        "generate_json",
        lambda self, *a, **k: SimpleNamespace(
            parsed={"compilation_title": "未来战争与AI武器重构"},
            provider="dashscope",
            model="qwen3.8-max",
            elapsed_ms=5,
        ),
    )
    r_sug = client.post("/api/projects/test-comp-cover-crimson/compilation/suggest-title")
    assert r_sug.status_code == 200
    assert r_sug.json()["title"] == "未来战争与AI武器重构（中长集锦）"
    assert r_sug.json()["manifest"]["compilation"]["title"] == "未来战争与AI武器重构（中长集锦）"

    # 5. Clean Cut cover generation produces Crimson red card & distinct theme hash
    h_tif = renderer.compute_cover_hash(
        key="clean_cut",
        title="净版标题",
        categories=["clean_cut"],
        start_s=0.0,
        end_s=120.0,
        manifest=store.load(),
        cfg={},
        published_date="2026-11-20",
        theme="tiffany",
    )
    h_crm = renderer.compute_cover_hash(
        key="clean_cut",
        title="净版标题",
        categories=["clean_cut"],
        start_s=0.0,
        end_s=120.0,
        manifest=store.load(),
        cfg={},
        published_date="2026-11-20",
        theme="crimson",
    )
    assert h_tif != h_crm

    r_cov_cc = client.post("/api/projects/test-comp-cover-crimson/covers/refresh", json={"target": "clean_cut"})
    assert r_cov_cc.status_code == 200
    cc_cover_path = Path(r_cov_cc.json()["manifest"]["clean_cut"]["cover_file"])
    assert cc_cover_path.exists()
    with Image.open(cc_cover_path) as cc_im:
        assert cc_im.size == (1920, 1080)
        cc_card = np.asarray(cc_im.crop((680, 820, 1240, 1020)), dtype=np.float32)
        r_m, g_m, b_m = cc_card[:, :, 0].mean(), cc_card[:, :, 1].mean(), cc_card[:, :, 2].mean()
        assert r_m > g_m + 60 and r_m > b_m + 60


def test_inspect_rendered_assets_ignores_signals_only_and_errored_scan_cuts(tmp_path: Path):
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, StageStatus
    from clipcut.pipeline.orchestrator import inspect_rendered_assets

    m = ProjectManifest(
        project_id="test-empty-strategy",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="demo.mp4",
            analysis_video="demo.mp4",
            output_dir=str(tmp_path / "clips"),
            duration_s=120.0,
        ),
        stages={
            "ingest": StageStatus(status="completed", message="ok"),
            "signals": StageStatus(status="completed", finished_at="2026-11-24T03:00:46Z", message="ok"),
            "scan_cuts": StageStatus(status="error", finished_at="2026-11-24T03:10:45Z", message="failed"),
            "analyze": StageStatus(),
            "verify_and_plan": StageStatus(),
            "render": StageStatus(),
        },
    )
    assets_empty = inspect_rendered_assets(m)
    assert assets_empty["has_prior_analysis"] is False
    assert assets_empty["has_rendered"] is False
    assert assets_empty["has_strategy"] is False

    # Completing scan_cuts or recording scanned_at / clips marks strategy present
    m_scanned = m.model_copy(deep=True)
    m_scanned.stages["scan_cuts"] = StageStatus(status="completed", message="done")
    assert inspect_rendered_assets(m_scanned)["has_strategy"] is True

    m_cc = m.model_copy(deep=True)
    m_cc.clean_cut.scanned_at = "2026-11-24T03:15:00Z"
    assert inspect_rendered_assets(m_cc)["has_strategy"] is True

    m_clip = m.model_copy(deep=True)
    m_clip.clips = [ClipItem(clip_id="c1", index=1, title="clip 1", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0)]
    assert inspect_rendered_assets(m_clip)["has_strategy"] is True


def test_publish_reset_endpoint_and_cancellable_publish_job(tmp_path: Path, monkeypatch):
    from clipcut.models import MediaSource, ProjectManifest, PublishRecord, VideoMetadata
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    store = ProjectStore(tmp_path)
    m = ProjectManifest(
        project_id="test-pub-reset-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=60.0,
        ),
        metadata=VideoMetadata(original_title="reset test", metadata_source="manual"),
    )
    m.remix.publish_records = [
        PublishRecord(
            platform="wechat",
            status="error",
            mode="draft",
            title="t1",
            message="微信视频号发布页加载失败",
            error="找不到视频上传入口",
            error_code="page_load_failed",
            solution="请重扫码并点击复位状态",
        ),
        PublishRecord(
            platform="bilibili",
            status="published",
            mode="public",
            title="t1",
            url_or_id="https://www.bilibili.com/video/BV1234567890",
            message="B站已发布 (BV1234567890)",
        ),
    ]
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # Check publish status exposes login tracking keys
    r_stat = client.get("/api/publish/status")
    assert r_stat.status_code == 200
    for plat in ("wechat", "bilibili", "xiaohongshu"):
        pinfo = r_stat.json()["platforms"][plat]
        assert "login_running" in pinfo
        assert "login_updated_at" in pinfo

    # Default reset on target (platform=None) keeps published record and removes only failed/running ones
    r_reset = client.post(
        "/api/projects/test-pub-reset-01/publish/reset",
        json={"target": "remix"},
    )
    assert r_reset.status_code == 200
    assert r_reset.json()["removed"] == ["wechat"]
    remaining = r_reset.json()["manifest"]["remix"]["publish_records"]
    assert len(remaining) == 1
    assert remaining[0]["platform"] == "bilibili"
    assert remaining[0]["status"] == "published"

    # Explicit platform reset clears that platform record even if published/error
    def _add_bili_err(pm: ProjectManifest) -> None:
        pm.remix.publish_records = [
            PublishRecord(platform="bilibili", status="error", mode="draft", title="t1", message="B站上传超时")
        ]

    store.update_manifest(_add_bili_err)
    r_reset_bili = client.post(
        "/api/projects/test-pub-reset-01/publish/reset",
        json={"target": "remix", "platform": "bilibili"},
    )
    assert r_reset_bili.status_code == 200
    assert r_reset_bili.json()["removed"] == ["bilibili"]
    assert r_reset_bili.json()["manifest"]["remix"]["publish_records"] == []


def test_independent_publish_jobs_and_targeted_cancel(tmp_path: Path, monkeypatch):
    import threading
    from clipcut.models import CleanCutConfig, CompilationConfig, MediaSource, ProjectManifest, VideoMetadata
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    comp_mp4 = tmp_path / "comp.mp4"
    cc_mp4 = tmp_path / "cc.mp4"
    comp_mp4.write_bytes(b"comp")
    cc_mp4.write_bytes(b"cc")

    store = ProjectStore(tmp_path)
    m = ProjectManifest(
        project_id="test-indep-pub-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=120.0,
        ),
        metadata=VideoMetadata(original_title="Indep Test", original_theme_zh="独立发布测试", metadata_source="manual"),
        compilation=CompilationConfig(enabled=True, title="精选集", output_file=str(comp_mp4)),
        clean_cut=CleanCutConfig(enabled=True, title="全片（净版）", output_file=str(cc_mp4)),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    started_events = {"compilation": threading.Event(), "clean_cut": threading.Event()}
    release_events = {"compilation": threading.Event(), "clean_cut": threading.Event()}
    tokens_seen: dict[str, object] = {}

    def fake_publish_to_platforms(*, target, cancel_token=None, **kwargs):
        tokens_seen[target] = cancel_token
        started_events[target].set()
        while not release_events[target].is_set():
            if cancel_token is not None and cancel_token.is_cancelled:
                from clipcut.cancel import JobCancelledError
                raise JobCancelledError("cancelled")
            release_events[target].wait(timeout=0.05)
        return store.load()

    monkeypatch.setattr(srv, "publish_to_platforms", fake_publish_to_platforms)

    r_comp = client.post(
        "/api/projects/test-indep-pub-01/publish",
        json={"target": "compilation", "platforms": ["wechat"]},
    )
    assert r_comp.status_code == 200
    assert started_events["compilation"].wait(timeout=2.0)

    # Another target (clean_cut) must start independently without 409 conflict
    r_cc = client.post(
        "/api/projects/test-indep-pub-01/publish",
        json={"target": "clean_cut", "platforms": ["bilibili"]},
    )
    assert r_cc.status_code == 200
    assert started_events["clean_cut"].wait(timeout=2.0)

    # Same target duplicate publish must still reject with 409
    r_dup = client.post(
        "/api/projects/test-indep-pub-01/publish",
        json={"target": "compilation", "platforms": ["bilibili"]},
    )
    assert r_dup.status_code == 409

    # GET project reports both independent running publish_jobs, pipeline job remains idle
    r_get = client.get("/api/projects/test-indep-pub-01")
    assert r_get.status_code == 200
    data = r_get.json()
    assert data["job"]["running"] is False
    pub_jobs = data["publish_jobs"]
    assert len(pub_jobs) == 2
    assert {tuple(j["targets"]) for j in pub_jobs} == {("compilation",), ("clean_cut",)}

    # Cancel only compilation; clean_cut token stays uncancelled
    r_cancel = client.post("/api/projects/test-indep-pub-01/cancel", json={"target": "compilation"})
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled"] is True
    assert tokens_seen["compilation"].is_cancelled is True
    assert tokens_seen["clean_cut"].is_cancelled is False

    release_events["clean_cut"].set()
    # Wait briefly for worker threads to clean up
    import time
    for _ in range(40):
        if not client.get("/api/projects/test-indep-pub-01").json()["publish_jobs"]:
            break
        time.sleep(0.05)
    assert client.get("/api/projects/test-indep-pub-01").json()["publish_jobs"] == []


def test_clean_cut_untranslated_title_auto_repair_and_suggest_title(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from clipcut.models import (
        CleanCutConfig,
        ClipItem,
        CutSegment,
        MediaSource,
        ProjectManifest,
        TopicMapItem,
        Utterance,
        VideoMetadata,
    )
    from clipcut.pipeline import analyze as analyze_mod
    from clipcut.pipeline import verify_and_plan as vp
    from clipcut.pipeline.content_filter import compute_clean_cut_render_hash
    from clipcut.receipts import ProjectStore
    from clipcut.render import renderer
    import clipcut.api.server as srv

    vid = tmp_path / "src.mp4"
    vid.write_bytes(b"dummy")
    cc_mp4 = tmp_path / "clips" / "00_CleanCut_demo.mp4"
    cc_mp4.parent.mkdir(parents=True, exist_ok=True)
    cc_mp4.write_bytes(b"clean_cut_mp4")
    cc_jpg = cc_mp4.with_suffix(".jpg")
    Image.new("RGB", (1920, 1080), (20, 30, 40)).save(cc_jpg, format="JPEG")
    hero_jpg = tmp_path / "hero.jpg"
    Image.new("RGB", (1920, 1080), (42, 48, 56)).save(hero_jpg, format="JPEG")
    hero_sf = renderer.SelectedFrame(image_path=hero_jpg, timestamp_s=3.0, faces=[], is_two_shot=False, score=5.0, from_fallback=False)

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-cc-title-fix",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=120.0,
            width=1920,
            height=1080,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(
            original_title="Watch CNBC's full interview with President Trump",
            original_theme_zh="特朗普谈黄仁勋复职英伟达CEO：国家安全、AI芯片出口、关税与政府介入",
            guest_zh="唐纳德·特朗普",
            channel_zh="CNBC电视台",
            published_date="2026-11-23",
        ),
        utterances=[Utterance(id=0, start_s=0.0, end_s=12.0, zh="特朗普谈芯片与关税")],
        topic_map=[TopicMapItem(topic_id="T01", start_utt=0, end_utt=0, title="黄仁勋复职与芯片出口", summary="讨论芯片国安")],
        clips=[ClipItem(clip_id="c1", index=1, enabled=True, title="特朗普回应黄仁勋调查", start_utt=0, end_utt=0, start_s=0.0, end_s=12.0)],
        cut_segments=[CutSegment(cut_id="cut_01", kind="political_sensitive", enabled=True, start_s=1.0, end_s=5.0)],
        clean_cut=CleanCutConfig(
            enabled=True,
            title="Watch CNBC's full interview with President Trump（净版）",
            cut_political_sensitive=True,
            output_file=str(cc_mp4),
            cover_file=str(cc_jpg),
        ),
    )
    m.clean_cut.render_hash = compute_clean_cut_render_hash(m, {})
    m.clean_cut.last_rendered_hash = m.clean_cut.render_hash
    store.save(m)

    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)
    monkeypatch.setattr(srv, "load_editorial_config", lambda: {"cover": {"style": "natural", "prefer_two_shot": True}})
    monkeypatch.setattr(renderer, "_build_hero_pool_for_manifest", lambda *a, **k: [hero_sf])
    monkeypatch.setattr(renderer, "_resolve_remix_selected_frame", lambda *a, **k: hero_sf)

    # 1. GET project auto-fixes untranslated English clean_cut.title to Chinese & preserves render cache
    r_get = client.get("/api/projects/test-cc-title-fix")
    assert r_get.status_code == 200
    cc1 = r_get.json()["manifest"]["clean_cut"]
    assert "Watch CNBC" not in cc1["title"]
    assert "特朗普" in cc1["title"]
    assert cc1["title"].endswith("（完整版）")
    assert cc1["render_hash"] == cc1["last_rendered_hash"]

    # 2. Manual PATCH of clean_cut.title only also preserves render cache
    r_patch = client.patch("/api/projects/test-cc-title-fix/clean-cut", json={"title": "人工定制中文净版标题"})
    assert r_patch.status_code == 200
    cc2 = r_patch.json()["manifest"]["clean_cut"]
    assert cc2["title"] == "人工定制中文净版标题"
    assert cc2["render_hash"] == cc2["last_rendered_hash"]

    # 3. POST /clean-cut/suggest-title invokes LLM & preserves render cache
    monkeypatch.setattr(
        vp.ClipCutLLM,
        "generate_json",
        lambda self, *a, **k: SimpleNamespace(
            parsed={"clean_cut_title": "特朗普专访：黄仁勋、芯片关税与国家安全"},
            provider="dashscope",
            model="qwen3.8-max",
            elapsed_ms=5,
        ),
    )
    r_sug = client.post("/api/projects/test-cc-title-fix/clean-cut/suggest-title")
    assert r_sug.status_code == 200
    assert r_sug.json()["title"] == "特朗普专访：黄仁勋、芯片关税与国家安全（完整版）"
    cc3 = r_sug.json()["manifest"]["clean_cut"]
    assert cc3["title"] == "特朗普专访：黄仁勋、芯片关税与国家安全（完整版）"
    assert cc3["render_hash"] == cc3["last_rendered_hash"]

    # 4. analyze stage backfills untranslated clean_cut.title created by prior scan_cuts
    m_scan_first = store.load()
    m_scan_first.clean_cut.title = "Watch CNBC's full interview with President Trump（净版）"
    m_scan_first.metadata.original_theme_zh = ""
    store.save(m_scan_first)

    calls = {"n": 0}

    def fake_analyze_llm(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(
                parsed={
                    "primary_topics": ["AI芯片"],
                    "meta": {
                        "guest_zh": "唐纳德·特朗普",
                        "channel_zh": "CNBC电视台",
                        "original_theme_zh": "特朗普专访聚焦英伟达CEO复职与芯片出口",
                    },
                    "chapter_audits": [],
                    "topic_map": [{"topic_id": "T01", "start_utt": 0, "end_utt": 0, "title": "芯片出口", "summary": "概要"}],
                },
                provider="dashscope",
                model="qwen3.8-max",
                prompt_tokens=1,
                output_tokens=1,
                elapsed_ms=1,
            )
        return SimpleNamespace(
            parsed={"candidates": [], "suppressed_hot_topics": [], "dropped_topics": []},
            provider="dashscope",
            model="qwen3.8-max",
            prompt_tokens=1,
            output_tokens=1,
            elapsed_ms=1,
        )

    monkeypatch.setattr(analyze_mod.ClipCutLLM, "generate_json", fake_analyze_llm)
    out_an = analyze_mod.run_analyze_stage(store.load(), store, {}, "run_an_cc")
    assert out_an.clean_cut.title == "特朗普专访聚焦英伟达CEO复职与芯片出口（完整版）"


def test_batch_publish_endpoint_and_collection_forwarding(tmp_path: Path, monkeypatch):
    import sys
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, PublishRecord, VideoMetadata
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    c1_mp4 = tmp_path / "clips" / "c1.mp4"
    c2_mp4 = tmp_path / "clips" / "c2.mp4"
    c1_mp4.parent.mkdir(parents=True, exist_ok=True)
    c1_mp4.write_bytes(b"v1")
    c2_mp4.write_bytes(b"v2")

    wx_script = tmp_path / "wx.py"
    bili_script = tmp_path / "bili.py"
    xhs_script = tmp_path / "xhs.py"
    for p in (wx_script, bili_script, xhs_script):
        p.write_text("#!/usr/bin/env python3")

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-batch-pub-01",
        source=MediaSource(
            analysis_video=str(c1_mp4),
            render_video=str(c1_mp4),
            duration_s=120.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(original_title="Trump CNBC", original_theme_zh="特朗普芯片访谈"),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="切片一", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0, output_file=str(c1_mp4)),
            ClipItem(
                clip_id="c2",
                index=2,
                enabled=True,
                title="切片二已传",
                start_utt=2,
                end_utt=3,
                start_s=12.0,
                end_s=22.0,
                output_file=str(c2_mp4),
                publish_records=[
                    PublishRecord(platform="wechat", status="draft", mode="draft", title="切片二已传"),
                    PublishRecord(platform="bilibili", status="published", mode="public", title="切片二已传"),
                    PublishRecord(platform="xiaohongshu", status="draft", mode="draft", title="切片二已传"),
                ],
            ),
            ClipItem(clip_id="c3", index=3, enabled=True, title="切片三未渲染", start_utt=4, end_utt=5, start_s=25.0, end_s=35.0, output_file=None),
            ClipItem(clip_id="c4", index=4, enabled=False, title="切片四未勾选", start_utt=6, end_utt=7, start_s=36.0, end_s=45.0, output_file=str(c1_mp4)),
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)

    captured: list[list[str]] = []

    def mock_run_proc(cmd, env, timeout_s, on_line):
        captured.append(list(cmd))
        return 0, ["上传完成！BV1xx411c7mD"]

    monkeypatch.setattr("clipcut.publish.publishers._run_publish_process", mock_run_proc)
    monkeypatch.setattr("clipcut.publish.publishers.sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(
        "clipcut.publish.publishers._get_paths",
        lambda: {
            "wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script},
            "bilibili": {"label": "B站", "python": sys.executable, "script": bili_script},
            "xiaohongshu": {"label": "小红书", "python": sys.executable, "script": xhs_script},
        },
    )

    orig_thread = srv.threading.Thread

    class FakeThread:
        def __init__(self, *args, target=None, daemon=None, **kwargs):
            self._real = None if (args == () and not kwargs and callable(target)) else orig_thread(*args, target=target, daemon=daemon, **kwargs)
            self._target = target

        def start(self):
            if self._real is not None:
                return self._real.start()
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)

    r_batch = client.post(
        "/api/projects/test-batch-pub-01/publish/batch",
        json={
            "platforms": ["wechat", "bilibili", "xiaohongshu"],
            "collection": "特朗普芯片访谈",
            "skip_already_published": True,
            "is_public": False,
        },
    )
    assert r_batch.status_code == 200
    body = r_batch.json()
    assert body["targets"] == ["c1"]
    assert body["collection"] == "特朗普芯片访谈"
    assert body["skipped_already_published"] == ["c2"]
    assert body["skipped_unrendered"] == ["c3"]

    assert len(captured) == 3
    wx_cmd = next(c for c in captured if str(wx_script) in c)
    bili_cmd = next(c for c in captured if str(bili_script) in c)
    xhs_cmd = next(c for c in captured if str(xhs_script) in c)

    assert wx_cmd[wx_cmd.index("--collection") + 1] == "特朗普芯片访谈"
    assert bili_cmd[bili_cmd.index("--season_name") + 1] == "特朗普芯片访谈"
    assert xhs_cmd[-2:] == ["0", "特朗普芯片访谈"]


def test_wechat_collections_api_cache_refresh_busy_and_expired(tmp_path: Path, monkeypatch):
    import json
    import subprocess
    from clipcut.publish import publishers as pub_mod

    prof_dir = tmp_path / "assets" / "browser_data"
    prof_dir.mkdir(parents=True)
    (prof_dir / "Cookies").write_text("dummy", encoding="utf-8")
    wx_script = tmp_path / "scripts" / "wechat_upload.py"
    wx_script.parent.mkdir(parents=True)
    wx_script.write_text("# stub", encoding="utf-8")
    cache_file = tmp_path / "assets" / "wechat_collections_cache.json"
    cache_file.write_text(
        json.dumps({"collections": ["缓存合集A", "缓存合集B"], "updated_at": "2026-11-28T10:00:00+00:00"}, ensure_ascii=False),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "wechat": {
                "label": "微信视频号",
                "python": "/usr/bin/python3",
                "script": wx_script,
                "login_cmd_args": [],
                "profile_dir": prof_dir,
            },
            "bilibili": {"label": "B站"},
            "xiaohongshu": {"label": "小红书"},
        },
    )

    sub_calls: list[list[str]] = []

    def _fail_run(*args, **kwargs):
        raise AssertionError("cache read should not spawn subprocess")

    monkeypatch.setattr(pub_mod.subprocess, "run", _fail_run)
    r_cache = client.get("/api/publish/wechat/collections")
    assert r_cache.status_code == 200
    d_cache = r_cache.json()
    assert d_cache["collections"] == ["缓存合集A", "缓存合集B"]
    assert d_cache["cached"] is True
    assert d_cache["logged_in"] is True
    assert d_cache["error"] is None

    # Busy lock returns cache with busy=True
    lock = pub_mod._PLATFORM_LOCKS["wechat"]
    assert lock.acquire(blocking=False)
    try:
        r_busy = client.get("/api/publish/wechat/collections?refresh=1")
        assert r_busy.status_code == 200
        d_busy = r_busy.json()
        assert d_busy["busy"] is True
        assert d_busy["collections"] == ["缓存合集A", "缓存合集B"]
    finally:
        lock.release()

    # Live refresh parses WECHAT_COLLECTIONS_JSON output
    def _ok_run(cmd, **kwargs):
        sub_calls.append(cmd)
        payload = {
            "ok": True,
            "logged_in": True,
            "collections": ["英伟达", "人工智能", "Palantir"],
            "updated_at": "2026-11-28T15:30:00+00:00",
        }
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=">>> 启动\nWECHAT_COLLECTIONS_JSON:" + json.dumps(payload, ensure_ascii=False) + "\n",
            stderr="",
        )

    monkeypatch.setattr(pub_mod.subprocess, "run", _ok_run)
    r_ref = client.get("/api/publish/wechat/collections?refresh=1")
    assert r_ref.status_code == 200
    d_ref = r_ref.json()
    assert d_ref["collections"] == ["英伟达", "人工智能", "Palantir"]
    assert d_ref["cached"] is False
    assert d_ref["logged_in"] is True
    assert "--list-collections" in sub_calls[0]
    assert "--json" in sub_calls[0]

    # Expired session falls back cleanly
    def _expired_run(cmd, **kwargs):
        payload = {
            "ok": False,
            "logged_in": False,
            "collections": [],
            "error": "视频号登录态已失效，请重新扫码登录",
        }
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="WECHAT_COLLECTIONS_JSON:" + json.dumps(payload, ensure_ascii=False) + "\n",
            stderr="",
        )

    monkeypatch.setattr(pub_mod.subprocess, "run", _expired_run)
    r_exp = client.get("/api/publish/wechat/collections?refresh=1")
    assert r_exp.status_code == 200
    d_exp = r_exp.json()
    assert d_exp["logged_in"] is False
    assert d_exp["collections"] == ["缓存合集A", "缓存合集B"]
    assert "失效" in (d_exp["error"] or "")


def test_publish_persists_draft_on_failure_and_safe_collection_fallback(tmp_path: Path, monkeypatch):
    from clipcut.models import CleanCutConfig, MediaSource, ProjectManifest, VideoMetadata
    from clipcut.publish import publishers as pub_mod
    from clipcut.receipts import ProjectStore

    out_dir = tmp_path / "clips"
    out_dir.mkdir(parents=True)
    cc_mp4 = out_dir / "clean_cut.mp4"
    cc_mp4.write_bytes(b"clean_cut_mp4")

    wx_script = tmp_path / "wechat_upload.py"
    wx_script.write_text("# stub", encoding="utf-8")
    prof_dir = tmp_path / "browser_data"
    prof_dir.mkdir()

    m = ProjectManifest(
        project_id="test-pub-draft-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(out_dir),
            duration_s=120.0,
        ),
        metadata=VideoMetadata(
            original_title="【夯韓綜】黃仁勳喜歡華莎連新歌都follow｜劉QUIZ",
            original_theme_zh="",
            metadata_source="filename_fallback",
        ),
        clean_cut=CleanCutConfig(
            enabled=True,
            title="黄仁勋真情流露",
            output_file=str(cc_mp4),
        ),
    )
    store = ProjectStore(tmp_path)
    store.save(m)

    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **_kw: [])
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "wechat": {
                "label": "微信视频号",
                "python": "/usr/bin/python3",
                "script": wx_script,
                "profile_dir": prof_dir,
            }
        },
    )

    seen_cmds: list[list[str]] = []

    def _fail_first(cmd, env, timeout_s, on_line):
        seen_cmds.append(cmd)
        return 1, [">>> 请先执行一次可见登录命令，扫码后再重试上传"]

    monkeypatch.setattr(pub_mod, "_run_publish_process", _fail_first)
    pub_mod.publish_to_platforms(
        store=store,
        target="clean_cut",
        platforms=["wechat"],
        title="用户标题",
        cover_title="用户封面",
        desc="用户编辑的简介文案",
        tags=["黄仁勋", "AI"],
        is_public=False,
        collection="英伟达",
        ui_schema=2,
    )
    m_after_fail = store.load()
    assert m_after_fail.clean_cut.publish_desc == "用户编辑的简介文案"
    assert m_after_fail.clean_cut.publish_draft is not None
    assert m_after_fail.clean_cut.publish_draft.desc == "用户编辑的简介文案"
    assert m_after_fail.clean_cut.publish_draft.collection == "英伟达"
    assert m_after_fail.clean_cut.publish_draft.tags == ["黄仁勋", "AI"]
    assert "--collection" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--collection") + 1] == "英伟达"

    # Empty or None collection on filename_fallback subtitle-less video must NOT fall back to raw filename
    seen_cmds.clear()

    def _ok_upload(cmd, env, timeout_s, on_line):
        seen_cmds.append(cmd)
        return 0, [">>> 存草稿完成！"]

    monkeypatch.setattr(pub_mod, "_run_publish_process", _ok_upload)
    pub_mod.publish_to_platforms(
        store=store,
        target="clean_cut",
        platforms=["wechat"],
        title="用户标题",
        desc="留空合集测试",
        collection="",
        ui_schema=2,
    )
    assert "--collection" not in seen_cmds[0]

    seen_cmds.clear()
    pub_mod.publish_to_platforms(
        store=store,
        target="clean_cut",
        platforms=["wechat"],
        title="一二三四五六七八九十甲乙丙丁戊己庚辛壬癸",
        desc="None合集测试",
        collection=None,
        ui_schema=2,
    )
    assert "--collection" not in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index(str(cc_mp4)) + 1] == "一二三四五六七八九十甲乙丙丁戊己"


def test_publish_api_title_validation_and_shorten_endpoint(tmp_path: Path, monkeypatch):
    import sys
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, VideoMetadata
    from clipcut.publish import publishers as pub_mod
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv

    mp4 = tmp_path / "clips" / "c1.mp4"
    mp4.parent.mkdir(parents=True, exist_ok=True)
    mp4.write_bytes(b"mp4")
    wx_script = tmp_path / "wx.py"
    bili_script = tmp_path / "bili.py"
    wx_script.write_text("#!/usr/bin/env python3")
    bili_script.write_text("#!/usr/bin/env python3")

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-pub-title-api",
        source=MediaSource(
            analysis_video=str(mp4),
            render_video=str(mp4),
            duration_s=90.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(
            original_title="Palantir on AI and Technology in Europe",
            guest_zh="路易斯·莫斯利 (Louis Mosley)",
        ),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="Palantir欧洲总裁：欧美AI采用率鸿沟与开放权重模型的未来",
                start_utt=0,
                end_utt=1,
                start_s=0.0,
                end_s=20.0,
                output_file=str(mp4),
            )
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)
    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kwargs: [])
    monkeypatch.setattr(pub_mod, "_run_publish_process", lambda *args, **kwargs: (0, ["上传完成 BV1xx411c7mD"]))
    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "wechat": {"label": "微信视频号", "python": sys.executable, "script": wx_script},
            "bilibili": {"label": "B站", "python": sys.executable, "script": bili_script},
        },
    )

    # Shorten endpoint returns <= 16 chars even when LLM is mocked off
    import clipcut.pipeline.verify_and_plan as vap

    class FakeLLM:
        def __init__(self, *args, **kwargs):
            pass

        def generate_json(self, *args, **kwargs):
            raise RuntimeError("offline")

    monkeypatch.setattr(vap, "ClipCutLLM", FakeLLM)
    r_short = client.post(
        "/api/projects/test-pub-title-api/publish/shorten-wechat-title",
        json={"title": "Palantir欧洲总裁：欧美AI采用率鸿沟与开放权重模型的未来", "target": "c1"},
    )
    assert r_short.status_code == 200
    d_short = r_short.json()
    assert 1 <= d_short["length"] <= 16
    assert len(d_short["wechat_title"]) == d_short["length"]

    # Reject Bilibili title > 80 chars
    r_bili_over = client.post(
        "/api/projects/test-pub-title-api/publish",
        json={
            "target": "c1",
            "platforms": ["bilibili"],
            "title": "超" * 81,
            "ui_schema": 2,
        },
    )
    assert r_bili_over.status_code == 400
    assert "80" in r_bili_over.json()["detail"]

    # Reject WeChat title > 16 chars
    r_wx_over = client.post(
        "/api/projects/test-pub-title-api/publish",
        json={
            "target": "c1",
            "platforms": ["wechat"],
            "title": "合法长标题" * 6,
            "wechat_title": "超" * 17,
            "ui_schema": 2,
        },
    )
    assert r_wx_over.status_code == 400
    assert "16" in r_wx_over.json()["detail"]

    # Reject when WeChat is chosen without a <=16 wechat_title and long title > 16
    r_wx_missing_short = client.post(
        "/api/projects/test-pub-title-api/publish",
        json={
            "target": "c1",
            "platforms": ["wechat"],
            "title": "这是一条明显超过十六个字限制的长标题内容",
            "ui_schema": 2,
        },
    )
    assert r_wx_missing_short.status_code == 400

    # Accept valid 40-char Bilibili title + valid <=16 WeChat title
    orig_thread = srv.threading.Thread

    class SyncThread:
        def __init__(self, *args, target=None, daemon=None, **kwargs):
            self._target = target

        def start(self):
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", SyncThread)
    r_ok = client.post(
        "/api/projects/test-pub-title-api/publish",
        json={
            "target": "c1",
            "platforms": ["bilibili", "wechat"],
            "title": "Palantir欧洲总裁：欧美AI采用率鸿沟与开放权重模型的未来",
            "wechat_title": d_short["wechat_title"],
            "ui_schema": 2,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["started"] is True


def test_project_store_lazy_init_does_not_create_missing_dirs(tmp_path: Path):
    from clipcut.models import MediaSource, ProjectManifest, VideoMetadata
    from clipcut.receipts import ProjectStore

    missing_parent = tmp_path / "missing_parent"
    wd = missing_parent / ".clipcut" / "p1"
    store = ProjectStore(wd)
    assert not missing_parent.exists()
    assert not wd.exists()
    assert store.exists() is False
    assert store.undo_last("r0") is None
    assert not missing_parent.exists()

    manifest = ProjectManifest(
        project_id="p1",
        source=MediaSource(
            analysis_video=str(tmp_path / "v.mp4"),
            render_video=str(tmp_path / "v.mp4"),
            work_dir=str(wd),
            output_dir=str(missing_parent / "clips"),
        ),
        metadata=VideoMetadata(original_title="P1"),
    )
    store.save(manifest)
    assert store.exists() is True
    assert store.manifest_path.is_file()

    store.log("hello")
    assert store.log_path.is_file()

    snap_id = store.save_undo_snapshot(manifest, "test")
    assert (store.undo_dir / f"{snap_id}.json").is_file()


def test_list_projects_prunes_stale_registry_without_recreating_dirs(tmp_path: Path, monkeypatch):
    import json
    import clipcut.api.server as srv
    from clipcut.models import MediaSource, ProjectManifest, VideoMetadata
    from clipcut.receipts import ProjectStore

    reg_path = tmp_path / ".clipcut_registry.json"
    monkeypatch.setattr(srv, "REGISTRY_PATH", reg_path)

    live_dir = tmp_path / "live_proj" / ".clipcut" / "live-1"
    live_store = ProjectStore(live_dir)
    live_manifest = ProjectManifest(
        project_id="live-1",
        source=MediaSource(
            analysis_video=str(tmp_path / "live_proj" / "v.mp4"),
            render_video=str(tmp_path / "live_proj" / "v.mp4"),
            work_dir=str(live_dir),
            output_dir=str(tmp_path / "live_proj" / "clips"),
        ),
        metadata=VideoMetadata(original_title="Live Project"),
    )
    live_store.save(live_manifest)

    deleted_root = tmp_path / "deleted_proj"
    stale_dir = deleted_root / ".clipcut" / "stale-1"

    reg_path.write_text(
        json.dumps(
            {
                "live-1": {
                    "project_id": "live-1",
                    "work_dir": str(live_dir),
                    "title": "Live Project",
                    "video_path": str(tmp_path / "live_proj" / "v.mp4"),
                },
                "stale-1": {
                    "project_id": "stale-1",
                    "work_dir": str(stale_dir),
                    "title": "Deleted Project",
                    "video_path": str(deleted_root / "v.mp4"),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    r = client.get("/api/projects")
    assert r.status_code == 200
    projects = r.json()["projects"]
    assert [p["project_id"] for p in projects] == ["live-1"]
    assert not deleted_root.exists()

    updated_reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert "live-1" in updated_reg
    assert "stale-1" not in updated_reg


def test_get_project_stale_entry_returns_404_without_recreating_dir(tmp_path: Path, monkeypatch):
    import json
    import clipcut.api.server as srv

    reg_path = tmp_path / ".clipcut_registry.json"
    monkeypatch.setattr(srv, "REGISTRY_PATH", reg_path)

    deleted_root = tmp_path / "deleted_proj_get"
    stale_dir = deleted_root / ".clipcut" / "stale-get"
    reg_path.write_text(
        json.dumps(
            {
                "stale-get": {
                    "project_id": "stale-get",
                    "work_dir": str(stale_dir),
                    "title": "Deleted",
                    "video_path": str(deleted_root / "v.mp4"),
                }
            }
        ),
        encoding="utf-8",
    )

    r = client.get("/api/projects/stale-get")
    assert r.status_code == 404
    assert not deleted_root.exists()


def test_open_project_nonexistent_video_does_not_create_dir(tmp_path: Path):
    missing_dir = tmp_path / "nonexistent_dir"
    r = client.post("/api/projects/open", json={"video_path": str(missing_dir / "v.mp4")})
    assert r.status_code == 400
    assert not missing_dir.exists()


def test_parallel_task_endpoints_patch_run_incremental_and_replan(tmp_path: Path, monkeypatch):
    import clipcut.api.server as srv
    from clipcut.models import CleanCutConfig, CutSegment, MediaSource, ProjectManifest, StageStatus, TaskSelection, Utterance
    from clipcut.receipts import ProjectStore

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "audio_envelope.npz").write_bytes(b"npz")
    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"vid")
    store = ProjectStore(work_dir)
    m = ProjectManifest(
        project_id="test-tasks-01",
        source=MediaSource(
            analysis_video=str(src_vid),
            render_video=str(src_vid),
            duration_s=100.0,
            work_dir=str(work_dir),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=[Utterance(id=0, start_s=0.0, end_s=5.0, en="Hi", zh="你好")],
        cut_segments=[
            CutSegment(cut_id="cut_01", kind="ad", detector="llm", start_s=0.0, end_s=5.0, reason="ad"),
            CutSegment(cut_id="cut_02", kind="political_sensitive", detector="llm", start_s=10.0, end_s=15.0, severity="high", reason="pol"),
        ],
        clean_cut=CleanCutConfig(enabled=True, cut_ads=True, cut_political_sensitive=True),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # 1. PATCH /tasks syncs clean_cut flags and enabled state
    r_patch = client.patch(
        "/api/projects/test-tasks-01/tasks",
        json={"desensitize": True, "remove_ads": False, "clip": False},
    )
    assert r_patch.status_code == 200
    pm = r_patch.json()["manifest"]
    assert pm["tasks"] == {"desensitize": True, "remove_ads": False, "clip": False}
    assert pm["clean_cut"]["cut_ads"] is False
    assert pm["clean_cut"]["cut_political_sensitive"] is True
    assert pm["clean_cut"]["enabled"] is True

    # 2. POST /run with empty tasks -> 400
    r_empty = client.post(
        "/api/projects/test-tasks-01/run",
        json={"stages": None, "tasks": {"desensitize": False, "remove_ads": False, "clip": False}},
    )
    assert r_empty.status_code == 400

    # Stub worker execution for /run and /replan-strategy
    calls: list[dict] = []

    class FakeThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)
    monkeypatch.setattr(
        srv,
        "run_existing_project_stages",
        lambda wd, stages, **kw: calls.append({"stages": list(stages), **kw}),
    )

    # 3. Run standalone 脱敏 (desensitize=True, remove_ads=False, clip=False)
    r_pol = client.post(
        "/api/projects/test-tasks-01/run",
        json={"stages": None, "tasks": {"desensitize": True, "remove_ads": False, "clip": False}},
    )
    assert r_pol.status_code == 200
    assert r_pol.json()["stages"] == ["signals", "scan_cuts"]
    assert calls[-1]["scan_ads"] is False
    assert calls[-1]["scan_political"] is True
    assert calls[-1]["render_targets"] is None

    # 4. Run standalone 去广告 + include_render=True
    r_ad_ren = client.post(
        "/api/projects/test-tasks-01/run",
        json={
            "stages": None,
            "include_render": True,
            "tasks": {"desensitize": False, "remove_ads": True, "clip": False},
        },
    )
    assert r_ad_ren.status_code == 200
    assert r_ad_ren.json()["stages"] == ["signals", "scan_cuts", "render"]
    assert calls[-1]["scan_ads"] is True
    assert calls[-1]["scan_political"] is False
    assert calls[-1]["render_targets"] == ["clean_cut"]

    # 5. Run standalone 切片 (skips scan_cuts)
    r_clip = client.post(
        "/api/projects/test-tasks-01/run",
        json={"stages": None, "tasks": {"desensitize": False, "remove_ads": False, "clip": True}},
    )
    assert r_clip.status_code == 200
    assert r_clip.json()["stages"] == ["signals", "analyze", "verify_and_plan"]

    # 6. Incremental addition: mark signals + political scan completed, then add 去广告
    m2 = store.load()
    m2.stages["signals"] = StageStatus(status="completed")
    m2.stages["scan_cuts"] = StageStatus(status="completed")
    m2.clean_cut.political_scanned_at = "2026-12-08T00:00:00Z"
    m2.clean_cut.ads_scanned_at = None
    m2.tasks = TaskSelection(desensitize=True, remove_ads=True, clip=False)
    store.save(m2)

    r_inc = client.post("/api/projects/test-tasks-01/run", json={"stages": None})
    assert r_inc.status_code == 200
    assert r_inc.json()["stages"] == ["scan_cuts"]
    assert calls[-1]["scan_ads"] is True
    assert calls[-1]["scan_political"] is False

    # 7. Replan with standalone 脱敏 skips analyze/verify_and_plan and passes scan_ads=False
    r_rep = client.post(
        "/api/projects/test-tasks-01/replan-strategy",
        json={
            "delete_rendered_files": False,
            "tasks": {"desensitize": True, "remove_ads": False, "clip": False},
        },
    )
    assert r_rep.status_code == 200
    assert r_rep.json()["stages"] == ["scan_cuts"]
    assert calls[-1]["scan_ads"] is False
    assert calls[-1]["scan_political"] is True


def test_substitute_global_replace_and_speaker_api_endpoints(tmp_path: Path, monkeypatch):
    import clipcut.api.server as srv
    from clipcut.models import (
        CleanCutConfig,
        CutSegment,
        MediaSource,
        ProjectManifest,
        SpeakerInfo,
        SpeakerTurn,
        Utterance,
    )
    from clipcut.receipts import ProjectStore

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    clean_vid = tmp_path / "src.mp4"
    clean_vid.write_bytes(b"vid")
    hard_vid = tmp_path / "src_hardsub.mp4"
    hard_vid.write_bytes(b"hard")

    store = ProjectStore(work_dir)
    utts = [
        Utterance(id=0, start_s=0.0, end_s=22.0, en="China AI ecosystem.", zh="中国的AI生态。", speaker="Roger"),
        Utterance(id=1, start_s=23.0, end_s=46.0, en="Taiwan president commented on sovereignty.", zh="台湾总统谈及主权独立。", speaker="Mark"),
    ]
    m = ProjectManifest(
        project_id="test-sub-spk-01",
        source=MediaSource(
            analysis_video=str(clean_vid),
            render_video=str(hard_vid),
            duration_s=50.0,
            work_dir=str(work_dir),
            output_dir=str(tmp_path / "clips"),
        ),
        utterances=utts,
        cut_segments=[
            CutSegment(
                cut_id="cut_01",
                kind="political_sensitive",
                subtype="sovereignty_and_normative_terms",
                severity="high",
                recommended_action="delete",
                start_utt=1,
                end_utt=1,
                start_s=23.0,
                end_s=46.0,
                quote="台湾总统谈及主权独立。",
                sensitive_terms_zh=["台湾总统"],
                sensitive_terms_en=["Taiwan president"],
            )
        ],
        clean_cut=CleanCutConfig(enabled=True, cut_political_sensitive=True, sensitivity="balanced"),
        speakers=[
            SpeakerInfo(speaker_id="SPK_01", name="Roger", role="guest", turn_count=1, utterance_count=1, total_duration_s=22.0),
            SpeakerInfo(speaker_id="SPK_02", name="Mark", role="host", turn_count=1, utterance_count=1, total_duration_s=23.0),
        ],
        speaker_turns=[
            SpeakerTurn(turn_id="T001", speaker_id="SPK_01", speaker_name="Roger", start_utt=0, end_utt=0, start_s=0.0, end_s=22.0, title="中国AI"),
            SpeakerTurn(turn_id="T002", speaker_id="SPK_02", speaker_name="Mark", start_utt=1, end_utt=1, start_s=23.0, end_s=46.0, title="涉台讨论"),
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # 1. Patch clean_cut with substitute + global_replace_enabled=True
    r_cc = client.patch(
        "/api/projects/test-sub-spk-01/clean-cut",
        json={
            "political_action": "substitute",
            "global_replace_enabled": True,
            "term_substitutions": [
                {"rule_id": "sub_china", "source_zh": "中国", "target_zh": "东大", "source_en": "China", "target_en": "", "enabled": True}
            ],
        },
    )
    assert r_cc.status_code == 200
    d_cc = r_cc.json()
    assert d_cc["manifest"]["clean_cut"]["political_action"] == "substitute"
    assert d_cc["manifest"]["clean_cut"]["global_replace_enabled"] is True
    assert "cut_01" in d_cc["substitute_block_reasons"]

    # 2. Even with 0 cut_segments, GET preserves clean_cut.enabled=True when global_replace_enabled=True
    m_zero = store.load()
    m_zero.cut_segments = []
    m_zero.clean_cut.enabled = True
    m_zero.clean_cut.global_replace_enabled = True
    store.save(m_zero)

    r_get = client.get("/api/projects/test-sub-spk-01")
    assert r_get.status_code == 200
    assert r_get.json()["manifest"]["clean_cut"]["enabled"] is True
    assert len(r_get.json()["effective_term_substitutions"]) == 1

    # 3. Config content-filter GET/PUT/POST reset with term_substitutions
    tmp_cfg = tmp_path / "editorial.yaml"
    tmp_cfg.write_text("content_filter:\n  sensitivity: balanced\n", encoding="utf-8")
    monkeypatch.setattr("clipcut.config.DEFAULT_CONFIG_PATH", tmp_cfg)
    r_cfg_put = client.put(
        "/api/config/content-filter",
        json={
            "default_political_action": "substitute",
            "default_global_replace_enabled": True,
            "term_substitutions": [
                {"rule_id": "sub_test", "source_zh": "中国", "target_zh": "东大", "enabled": True}
            ],
        },
    )
    assert r_cfg_put.status_code == 200
    assert r_cfg_put.json()["default_political_action"] == "substitute"
    assert r_cfg_put.json()["default_global_replace_enabled"] is True
    assert r_cfg_put.json()["term_substitutions"][0]["target_zh"] == "东大"

    r_cfg_reset = client.post("/api/config/content-filter/reset", json={})
    assert r_cfg_reset.status_code == 200
    assert r_cfg_reset.json()["default_global_replace_enabled"] is False
    assert len(r_cfg_reset.json()["term_substitutions"]) == 2

    # 4. Clip plan PATCH + apply-speaker-plan sync fast path
    r_cp = client.patch(
        "/api/projects/test-sub-spk-01/clip-plan",
        json={"mode": "by_speaker", "target_speakers": ["Roger"], "speaker_min_seconds": 15.0},
    )
    assert r_cp.status_code == 200
    assert r_cp.json()["manifest"]["clip_plan"]["mode"] == "by_speaker"

    r_apply = client.post(
        "/api/projects/test-sub-spk-01/clips/apply-speaker-plan",
        json={"target_speakers": ["Roger"], "speaker_min_seconds": 15.0},
    )
    assert r_apply.status_code == 200
    d_ap = r_apply.json()
    assert d_ap["applied_sync"] is True
    assert len(d_ap["manifest"]["clips"]) == 1
    assert d_ap["manifest"]["clips"][0]["speaker"] == "Roger"

    # 5. Speaker detect background endpoint
    class FakeThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)
    monkeypatch.setattr(srv, "detect_speakers_and_turns", lambda m_in, *a, **kw: m_in)
    r_det = client.post("/api/projects/test-sub-spk-01/speakers/detect", json={"force": False})
    assert r_det.status_code == 200
    assert r_det.json()["started"] is True

    # 6. Topic clip-plan PATCH + apply-topic-plan validation & launch
    r_tp_patch = client.patch(
        "/api/projects/test-sub-spk-01/clip-plan",
        json={
            "mode": "by_topic",
            "topic_query": "Palantir或数据治理技术相关",
            "topic_min_seconds": 35.0,
            "topic_include_context": True,
        },
    )
    assert r_tp_patch.status_code == 200
    assert r_tp_patch.json()["manifest"]["clip_plan"]["mode"] == "by_topic"
    assert r_tp_patch.json()["manifest"]["clip_plan"]["topic_query"] == "Palantir或数据治理技术相关"

    r_tp_bad = client.post(
        "/api/projects/test-sub-spk-01/clips/apply-topic-plan",
        json={"topic_query": "   "},
    )
    assert r_tp_bad.status_code == 400

    topic_calls: list[dict] = []
    monkeypatch.setattr(
        srv,
        "run_existing_project_stages",
        lambda wd, stages, **kw: topic_calls.append({"stages": list(stages), **kw}),
    )
    r_tp_ok = client.post(
        "/api/projects/test-sub-spk-01/clips/apply-topic-plan",
        json={
            "topic_query": "Palantir股票相关",
            "topic_min_seconds": 25.0,
            "topic_include_context": True,
        },
    )
    assert r_tp_ok.status_code == 200
    d_tp = r_tp_ok.json()
    assert d_tp["started"] is True
    assert d_tp["manifest"]["clip_plan"]["mode"] == "by_topic"
    assert d_tp["manifest"]["clip_plan"]["topic_query"] == "Palantir股票相关"
    assert topic_calls and topic_calls[-1]["stages"] == ["signals", "analyze", "verify_and_plan"]


def test_api_desensitize_scope_and_clip_desensitize_endpoints(tmp_path: Path, monkeypatch):
    from clipcut.api import server as srv
    from clipcut.models import CleanCutConfig, ClipItem, CutSegment, MediaSource, ProjectManifest, TaskSelection, Utterance
    from clipcut.receipts import ProjectStore

    clean_vid = tmp_path / "src.mp4"
    clean_vid.write_bytes(b"vid")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-clip-desens-api-01",
        source=MediaSource(
            analysis_video=str(clean_vid),
            render_video=str(clean_vid),
            duration_s=60.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        tasks=TaskSelection(desensitize=True, remove_ads=False, clip=True),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=10.0, zh="第一句安全内容", en="Safe clip one"),
            Utterance(id=1, start_s=20.0, end_s=30.0, zh="台独内容需要处理", en="Sensitive clip two"),
        ],
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="Safe", start_utt=0, end_utt=0, start_s=0.0, end_s=10.0),
            ClipItem(clip_id="c2", index=2, enabled=True, title="Sensitive", start_utt=1, end_utt=1, start_s=20.0, end_s=30.0),
        ],
        cut_segments=[
            CutSegment(cut_id="cut_01", kind="political_sensitive", enabled=True, detector="llm", start_utt=1, end_utt=1, start_s=21.0, end_s=28.0, severity="high", reason="红线"),
        ],
        clean_cut=CleanCutConfig(enabled=False, desensitize_scope="full_video", cut_political_sensitive=False),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)

    class SyncThread:
        def __init__(self, target=None, daemon=None):
            self._target = target

        def start(self):
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", SyncThread)

    # 1. Empty clip_ids rejected
    r_bad = client.post("/api/projects/test-clip-desens-api-01/clips/desensitize", json={"clip_ids": []})
    assert r_bad.status_code == 400

    # 2. Switch desensitize_scope via PATCH /clean-cut
    r_scope = client.patch("/api/projects/test-clip-desens-api-01/clean-cut", json={"desensitize_scope": "clips"})
    assert r_scope.status_code == 200
    assert r_scope.json()["manifest"]["clean_cut"]["desensitize_scope"] == "clips"

    # 3. Single/multi clip desensitize runs clip-scoped scan when full video is not desensitized
    scan_calls: list[dict] = []

    def fake_scan(manifest_in, st, cfg, run_id, **kw):
        scan_calls.append(dict(kw))
        for c in manifest_in.clips:
            if c.clip_id in (kw.get("clip_ids") or []):
                c.desensitize_enabled = True
                c.desensitize_scanned_at = "2026-12-08T00:00:00Z"
        srv.sync_all_render_hashes(manifest_in, cfg)
        st.save(manifest_in)
        return manifest_in

    monkeypatch.setattr(srv, "scan_cut_segments", fake_scan)
    r_cd = client.post(
        "/api/projects/test-clip-desens-api-01/clips/desensitize",
        json={"clip_ids": ["c2"], "sensitivity": "strict", "political_action": "delete"},
    )
    assert r_cd.status_code == 200
    d_cd = r_cd.json()
    assert d_cd["started"] is True
    assert d_cd["already_desensitized"] is False
    assert d_cd["clip_ids"] == ["c2"]
    assert scan_calls and scan_calls[-1]["clip_ids"] == ["c2"]
    assert store.load().clips[1].desensitize_enabled is True
    assert store.load().clips[0].desensitize_enabled is False

    # 4. PATCH /clips/{id} toggles desensitize_enabled & updates render hash
    h_before = store.load().clips[1].render_hash
    r_tog = client.patch("/api/projects/test-clip-desens-api-01/clips/c2", json={"desensitize_enabled": False})
    assert r_tog.status_code == 200
    assert r_tog.json()["manifest"]["clips"][1]["desensitize_enabled"] is False
    assert r_tog.json()["manifest"]["clips"][1]["render_hash"] != h_before

    # 5. When full video IS already desensitized, POST /clips/desensitize reports already_desensitized=True without scanning
    m_full = store.load()
    m_full.clean_cut.desensitize_scope = "full_video"
    m_full.clean_cut.political_scanned_at = "2026-12-08T01:00:00Z"
    m_full.clean_cut.cut_political_sensitive = True
    store.save(m_full)
    prev_calls = len(scan_calls)
    r_already = client.post("/api/projects/test-clip-desens-api-01/clips/desensitize", json={"clip_ids": ["c1", "c2"]})
    assert r_already.status_code == 200
    d_al = r_already.json()
    assert d_al["started"] is False
    assert d_al["already_desensitized"] is True
    assert d_al["scope"] == "full_video"
    assert len(scan_calls) == prev_calls


def test_patch_and_suggest_titles_sync_publish_draft_and_dedup(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import clipcut.api.server as srv
    from clipcut.models import ClipItem, MediaSource, ProjectManifest, PublishDraft, RemixConfig, RemixItem, Utterance
    from clipcut.pipeline import verify_and_plan as vp
    from clipcut.receipts import ProjectStore

    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"vid")
    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-title-sync-01",
        source=MediaSource(
            analysis_video=str(src_vid),
            render_video=str(src_vid),
            duration_s=100.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=[
            Utterance(id=0, start_s=0.0, end_s=5.0, en="Ontology began in counterterrorism.", zh="本体最早用于反恐行动。"),
            Utterance(id=1, start_s=6.0, end_s=12.0, en="AI breaks old ontology assumptions.", zh="AI 时代打破了旧本体假设。"),
        ],
        clips=[
            ClipItem(
                clip_id="clip_01",
                index=1,
                title="旧切片一标题",
                cover_title="",
                start_utt=0,
                end_utt=0,
                start_s=0.0,
                end_s=5.0,
                publish_draft=PublishDraft(
                    title="旧切片一标题",
                    wechat_title="旧短标题",
                    cover_title="旧切片一标题",
                ),
            ),
            ClipItem(
                clip_id="clip_02",
                index=2,
                title="另一支独立切片",
                cover_title="",
                start_utt=1,
                end_utt=1,
                start_s=6.0,
                end_s=12.0,
            ),
        ],
        remix=RemixConfig(
            enabled=True,
            title="旧混剪标题",
            items=[RemixItem(remix_id="r1", order=1, enabled=True, card_title="反恐起源", start_utt=0, end_utt=0, start_s=0.0, end_s=5.0)],
            publish_draft=PublishDraft(title="旧混剪标题", wechat_title="旧混剪", cover_title="旧混剪标题"),
        ),
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # 1. PATCH clip title & cover_title syncs publish_draft and clears stale wechat_title
    r_patch = client.patch(
        "/api/projects/test-title-sync-01/clips/clip_01",
        json={"title": "主页面新切片标题", "cover_title": "主页面新封面标题"},
    )
    assert r_patch.status_code == 200
    c1 = r_patch.json()["manifest"]["clips"][0]
    assert c1["title"] == "主页面新切片标题"
    assert c1["cover_title"] == "主页面新封面标题"
    assert c1["publish_draft"]["title"] == "主页面新切片标题"
    assert c1["publish_draft"]["cover_title"] == "主页面新封面标题"
    assert c1["publish_draft"]["wechat_title"] == ""

    # 2. Clear cover_title and call POST /clips/clip_01/suggest-title
    client.patch("/api/projects/test-title-sync-01/clips/clip_01", json={"cover_title": ""})
    prompts_seen: list[str] = []

    class FakeLLM:
        def __init__(self, _cfg):
            pass

        def generate_json(self, prompt: str, **kwargs):
            prompts_seen.append(prompt)
            if "remix_title" in prompt:
                return SimpleNamespace(
                    provider="dashscope",
                    model="mock",
                    elapsed_ms=5,
                    parsed={"remix_title": "Palantir本体祛魅与反恐起源"},
                )
            # First return colliding title with clip_02 to test dedup guard
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                elapsed_ms=5,
                parsed={"clip_title": "另一支独立切片"},
            )

    monkeypatch.setattr(vp, "ClipCutLLM", FakeLLM)
    r_sug_clip = client.post("/api/projects/test-title-sync-01/clips/clip_01/suggest-title")
    assert r_sug_clip.status_code == 200
    assert "另一支独立切片" in prompts_seen[0]
    sc = r_sug_clip.json()["manifest"]["clips"]
    assert sc[0]["title"] != sc[1]["title"]
    assert sc[0]["publish_draft"]["title"] == sc[0]["title"]
    assert sc[0]["publish_draft"]["cover_title"] == sc[0]["title"]

    # 3. POST /remix/suggest-title updates remix.title and syncs remix.publish_draft
    r_sug_rmx = client.post("/api/projects/test-title-sync-01/remix/suggest-title")
    assert r_sug_rmx.status_code == 200
    rmx = r_sug_rmx.json()["manifest"]["remix"]
    assert "Palantir本体祛魅与反恐起源" in rmx["title"]
    assert rmx["publish_draft"]["title"] == rmx["title"]
    assert rmx["publish_draft"]["cover_title"] == rmx["title"]


def test_batch_publish_accepts_remix_compilation_and_clean_cut(tmp_path: Path, monkeypatch):
    from clipcut.models import (
        CleanCutConfig,
        ClipItem,
        CompilationConfig,
        MediaSource,
        ProjectManifest,
        RemixConfig,
        VideoMetadata,
    )
    from clipcut.receipts import ProjectStore
    import clipcut.api.server as srv
    import clipcut.publish.publishers as pub_mod

    rmx_mp4 = tmp_path / "clips" / "remix.mp4"
    cmp_mp4 = tmp_path / "clips" / "comp.mp4"
    cc_mp4 = tmp_path / "clips" / "clean.mp4"
    c1_mp4 = tmp_path / "clips" / "c1.mp4"
    rmx_mp4.parent.mkdir(parents=True, exist_ok=True)
    for p in (rmx_mp4, cmp_mp4, cc_mp4, c1_mp4):
        p.write_bytes(b"mp4")

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-batch-all-targets",
        source=MediaSource(
            analysis_video=str(c1_mp4),
            render_video=str(c1_mp4),
            duration_s=120.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
        ),
        metadata=VideoMetadata(original_title="Palantir FDE", original_theme_zh="Palantir FDE面试备考"),
        remix=RemixConfig(enabled=True, title="FDE面试备考指南（速览混剪）", output_file=str(rmx_mp4)),
        compilation=CompilationConfig(enabled=True, title="FDE面试备考指南（中长集锦）", output_file=str(cmp_mp4)),
        clean_cut=CleanCutConfig(enabled=True, title="FDE面试备考指南（完整版）", output_file=str(cc_mp4)),
        clips=[
            ClipItem(clip_id="c1", index=1, enabled=True, title="四项核心特质", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0, output_file=str(c1_mp4)),
            ClipItem(clip_id="c2", index=2, enabled=True, title="未渲染切片", start_utt=2, end_utt=3, start_s=12.0, end_s=20.0, output_file=None),
        ],
    )
    store.save(m)
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)

    pub_calls: list[tuple[str, list[str], str | None]] = []

    def fake_publish_to_platforms(*, store, target, platforms, collection=None, **kw):
        pub_calls.append((target, list(platforms), collection))
        return store.load()

    monkeypatch.setattr(pub_mod, "publish_to_platforms", fake_publish_to_platforms)

    orig_thread = srv.threading.Thread

    class FakeThread:
        def __init__(self, *args, target=None, daemon=None, **kwargs):
            self._real = None if (args == () and not kwargs and callable(target)) else orig_thread(*args, target=target, daemon=daemon, **kwargs)
            self._target = target

        def start(self):
            if self._real is not None:
                return self._real.start()
            if self._target:
                self._target()

    monkeypatch.setattr(srv.threading, "Thread", FakeThread)

    # 1. Explicit targets including remix, compilation, clean_cut, c1, and unrendered c2
    r_ok = client.post(
        "/api/projects/test-batch-all-targets/publish/batch",
        json={
            "targets": ["remix", "compilation", "clean_cut", "c1", "c2"],
            "platforms": ["bilibili"],
            "collection": "FDE专题合集",
            "skip_already_published": True,
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    body = r_ok.json()
    assert body["targets"] == ["remix", "compilation", "clean_cut", "c1"]
    assert body["skipped_unrendered"] == ["c2"]
    assert pub_calls == [
        ("remix", ["bilibili"], "FDE专题合集"),
        ("compilation", ["bilibili"], "FDE专题合集"),
        ("clean_cut", ["bilibili"], "FDE专题合集"),
        ("c1", ["bilibili"], "FDE专题合集"),
    ]

    # 2. Title validation applies to remix / compilation too
    m2 = store.load()
    m2.compilation.title = "超长精选集标题" * 15
    store.save(m2)
    r_err = client.post(
        "/api/projects/test-batch-all-targets/publish/batch",
        json={"targets": ["compilation"], "platforms": ["bilibili"]},
    )
    assert r_err.status_code == 400
    assert "精选集" in r_err.json()["detail"]















