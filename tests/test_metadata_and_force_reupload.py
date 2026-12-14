from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from clipcut.api.server import app
import clipcut.api.server as srv
from clipcut.models import (
    ClipItem,
    ClipPlanConfig,
    MediaSource,
    ProjectManifest,
    PublishDraft,
    PublishRecord,
    SpeakerInfo,
    SpeakerTurn,
    Utterance,
    VideoMetadata,
)
from clipcut.pipeline import analyze as analyze_mod
from clipcut.pipeline import speakers as speakers_mod
from clipcut.pipeline import topic_clip as tc_mod
from clipcut.publish import publishers as pub_mod
from clipcut.receipts import ProjectStore


def _make_manifest(tmp_path: Path, *, mode: str = "by_topic") -> tuple[ProjectManifest, ProjectStore, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    vid = tmp_path / "interview.mp4"
    vid.write_bytes(b"video-bytes")
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_mp4 = out_dir / "01_clip.mp4"
    clip_mp4.write_bytes(b"clip-bytes")
    clip_mp4.with_suffix(".jpg").write_bytes(b"jpg-bytes")

    work = tmp_path / "work"
    store = ProjectStore(work)
    utts = [
        Utterance(id=0, start_s=0.0, end_s=8.0, en="Welcome Alex Good to Sourcery.", zh="欢迎 Alex Good 来到 Sourcery 节目。"),
        Utterance(id=1, start_s=8.5, end_s=28.0, en="Thanks Molly. Palantir ontology is overhyped.", zh="谢谢 Molly。我认为 Palantir 的本体概念被过度包装了。"),
        Utterance(id=2, start_s=28.5, end_s=45.0, en="AI deployments still depend on bespoke engineers.", zh="AI 落地依然依赖驻场工程师。"),
    ]
    manifest = ProjectManifest(
        project_id="meta-reupload-test",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=45.0,
            work_dir=str(work),
            output_dir=str(out_dir),
        ),
        metadata=VideoMetadata(
            original_title="Ex-Palantir Analyst on the Illusion of Ontology",
            channel="Sourcery",
            description="Guest: Alex Good, former Palantir analyst.",
            published_date="2026-04-01",
            metadata_source="info_json",
        ),
        utterances=utts,
        clip_plan=ClipPlanConfig(mode=mode, topic_query="Palantir", topic_min_seconds=20.0),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="前Palantir分析师拆解本体泡沫",
                cover_title="前分析师拆解Palantir本体",
                start_utt=0,
                end_utt=2,
                start_s=0.0,
                end_s=45.0,
                output_file=str(clip_mp4),
            )
        ],
    )
    store.save(manifest)
    return manifest, store, clip_mp4


def test_ensure_video_metadata_fills_empty_and_respects_manual_unless_forced(tmp_path: Path, monkeypatch):
    manifest, store, _ = _make_manifest(tmp_path)
    manifest.metadata.channel_zh = "手动频道名"
    manifest.metadata.original_theme_zh = manifest.metadata.original_title  # untranslated English
    store.save(manifest)

    calls: list[str] = []

    class FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            calls.append(prompt)
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=100,
                output_tokens=60,
                parsed={
                    "guest_zh": "亚历克斯·古德 (Alex Good)",
                    "channel_zh": "AI提取频道名",
                    "original_theme_zh": "前Palantir分析师拆解本体概念真相",
                    "full_summary_zh": "嘉宾 Alex Good 结合前 Palantir 一线经验剖析了本体概念的起源与商业局限。",
                },
            )

    monkeypatch.setattr(analyze_mod, "ClipCutLLM", FakeLLM)

    updated = analyze_mod.ensure_video_metadata(manifest, store, {}, "run_meta_1")
    assert updated is True
    assert len(calls) == 1
    assert manifest.metadata.guest_zh == "亚历克斯·古德 (Alex Good)"
    assert manifest.metadata.channel_zh == "手动频道名"  # preserved!
    assert manifest.metadata.original_theme_zh == "前Palantir分析师拆解本体概念真相"
    assert "Palantir" in manifest.metadata.full_summary_zh

    # Calling again when all fields are populated should be a no-op (no LLM call)
    assert analyze_mod.ensure_video_metadata(manifest, store, {}, "run_meta_2") is False
    assert len(calls) == 1

    # force=True overwrites even populated fields
    assert analyze_mod.ensure_video_metadata(manifest, store, {}, "run_meta_3", force=True) is True
    assert len(calls) == 2
    assert manifest.metadata.channel_zh == "AI提取频道名"


def test_by_speaker_and_by_topic_populate_metadata(tmp_path: Path, monkeypatch):
    manifest, store, _ = _make_manifest(tmp_path / "topic", mode="by_topic")

    class FakeTopicLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            if '"guest_zh"' in prompt:
                return SimpleNamespace(
                    provider="dashscope",
                    model="mock",
                    prompt_tokens=50,
                    output_tokens=40,
                    parsed={
                        "guest_zh": "Alex Good",
                        "channel_zh": "Sourcery 访谈",
                        "original_theme_zh": "前Palantir分析师谈本体幻觉",
                        "full_summary_zh": "深度讨论 Palantir 本体与 AI 工程落地。",
                    },
                )
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=80,
                output_tokens=50,
                elapsed_ms=20,
                parsed={
                    "parsed_query": {"logic_type": "single", "branches": ["Palantir"]},
                    "segments": [
                        {
                            "title": "本体概念的军事起源",
                            "title_en": "Military Origin of Ontology",
                            "slug": "ontology-origin",
                            "start_utt": 0,
                            "end_utt": 2,
                            "score": 9.0,
                            "reason": "Direct discussion",
                            "summary": "讨论本体概念。",
                            "hook": "开场直入",
                            "key_quote": "Ontology is overhyped.",
                        }
                    ],
                    "excluded": [],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", FakeTopicLLM)
    monkeypatch.setattr(analyze_mod, "ClipCutLLM", FakeTopicLLM)
    res_topic = tc_mod.run_topic_analyze(manifest, store, {}, "run_topic_meta")
    assert res_topic.metadata.guest_zh == "Alex Good"
    assert res_topic.metadata.channel_zh == "Sourcery 访谈"
    assert res_topic.metadata.original_theme_zh == "前Palantir分析师谈本体幻觉"
    assert res_topic.metadata.full_summary_zh != ""

    m_spk, s_spk, _ = _make_manifest(tmp_path / "speaker", mode="by_speaker")

    def fake_detect(m, st, cfg, run_id, force=False):
        m.speakers = [SpeakerInfo(speaker_id="S1", name="Alex Good", role="guest")]
        m.speaker_turns = [SpeakerTurn(turn_id="ST01", speaker_id="S1", speaker_name="Alex Good", start_utt=0, end_utt=2, start_s=0.0, end_s=45.0)]
        return m

    monkeypatch.setattr(speakers_mod, "detect_speakers_and_turns", fake_detect)
    monkeypatch.setattr(analyze_mod, "ClipCutLLM", FakeTopicLLM)
    res_spk = analyze_mod.run_analyze_stage(m_spk, s_spk, {}, "run_spk_meta")
    assert res_spk.metadata.guest_zh == "Alex Good"
    assert res_spk.metadata.channel_zh == "Sourcery 访谈"


def test_extract_metadata_endpoint(tmp_path: Path, monkeypatch):
    manifest, store, _ = _make_manifest(tmp_path)
    monkeypatch.setattr(srv, "_load_registry", lambda: {manifest.project_id: {"work_dir": str(store.work_dir)}})

    class FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=60,
                output_tokens=40,
                parsed={
                    "guest_zh": "亚历克斯·古德 (Alex Good)",
                    "channel_zh": "Sourcery",
                    "original_theme_zh": "前Palantir分析师揭秘本体概念",
                    "full_summary_zh": "嘉宾分享在一线使用 Palantir 本体工具链的真实经验。",
                },
            )

    monkeypatch.setattr(analyze_mod, "ClipCutLLM", FakeLLM)
    client = TestClient(app)
    r = client.post(f"/api/projects/{manifest.project_id}/metadata/extract", json={"force": True})
    assert r.status_code == 200
    body = r.json()
    assert body["updated"] is True
    assert body["manifest"]["metadata"]["guest_zh"] == "亚历克斯·古德 (Alex Good)"
    assert body["manifest"]["metadata"]["original_theme_zh"] == "前Palantir分析师揭秘本体概念"


def test_force_reupload_passes_replace_flags_and_preserves_bvid_on_error(tmp_path: Path, monkeypatch):
    manifest, store, clip_mp4 = _make_manifest(tmp_path)
    manifest.clips[0].publish_draft = PublishDraft(
        title="旧版标题",
        wechat_title="旧短标题",
        cover_title="旧封面标题",
        desc="旧版简介文案用于匹配草稿",
        tags=["AI"],
    )
    manifest.clips[0].publish_records = [
        PublishRecord(
            platform="bilibili",
            status="draft",
            mode="draft",
            title="旧版标题",
            url_or_id="https://www.bilibili.com/video/BV1AbCdEfGhJ",
            message="B站已存草稿/仅自己可见 (BV1AbCdEfGhJ)",
        ),
        PublishRecord(
            platform="wechat",
            status="draft",
            mode="draft",
            title="旧短标题",
            message="视频号已存草稿/仅自己可见",
        ),
    ]
    store.save(manifest)

    fake_bili = tmp_path / "bili_upload.py"
    fake_wx = tmp_path / "wechat_upload.py"
    fake_bili.write_text("# mock", encoding="utf-8")
    fake_wx.write_text("# mock", encoding="utf-8")

    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "bilibili": {"python": "python3", "script": fake_bili, "cookies": tmp_path / "cookies.json"},
            "wechat": {"python": "python3", "script": fake_wx, "profile_dir": tmp_path / "wx_profile"},
            "xiaohongshu": {"python": "python3", "script": None, "cookies": None},
        },
    )
    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kw: [])

    recorded_cmds: list[list[str]] = []

    def fake_run_success(cmd: list[str], env: dict[str, str], timeout_s: float, on_line):
        recorded_cmds.append(list(cmd))
        if str(fake_bili) in cmd:
            return 0, [">>> ✅ B站原稿件已替换影片与元数据: BV1AbCdEfGhJ"]
        return 0, [">>> 发现旧视频号草稿，正在删除后重新上传...", ">>> ✅ 旧视频号草稿已删除", ">>> 存草稿完成！"]

    monkeypatch.setattr(pub_mod, "_run_publish_process", fake_run_success)

    updated = pub_mod.publish_to_platforms(
        store=store,
        target="c1",
        platforms=["bilibili", "wechat"],
        title="新版B站长标题",
        wechat_title="新版短标题",
        cover_title="新版封面标题",
        desc="新版简介文案",
        tags=["AI", "Palantir"],
        is_public=False,
        collection="AI访谈精选",
        force_reupload=True,
    )

    bili_cmd = next(c for c in recorded_cmds if str(fake_bili) in c)
    wx_cmd = next(c for c in recorded_cmds if str(fake_wx) in c)

    assert "--replace-bvid" in bili_cmd
    assert bili_cmd[bili_cmd.index("--replace-bvid") + 1] == "BV1AbCdEfGhJ"

    assert "--replace-existing" in wx_cmd
    assert "--prev-desc" in wx_cmd
    assert wx_cmd[wx_cmd.index("--prev-desc") + 1] == "旧版简介文案用于匹配草稿"
    assert "--prev-title" in wx_cmd
    assert wx_cmd[wx_cmd.index("--prev-title") + 1] == "旧短标题"

    recs_by_plat = {r.platform: r for r in updated.clips[0].publish_records}
    assert recs_by_plat["bilibili"].url_or_id == "https://www.bilibili.com/video/BV1AbCdEfGhJ"
    assert "B站已替换影片与元数据" in recs_by_plat["bilibili"].message
    assert "视频号已重新上传" in recs_by_plat["wechat"].message

    # Failure during force re-upload must preserve previous BVID url_or_id
    def fake_run_fail(cmd: list[str], env: dict[str, str], timeout_s: float, on_line):
        return 1, ["network error"]

    monkeypatch.setattr(pub_mod, "_run_publish_process", fake_run_fail)
    failed = pub_mod.publish_to_platforms(
        store=store,
        target="c1",
        platforms=["bilibili"],
        title="第三次尝试标题",
        cover_title="第三次封面",
        desc="第三次简介",
        force_reupload=True,
    )
    bili_err_rec = next(r for r in failed.clips[0].publish_records if r.platform == "bilibili")
    assert bili_err_rec.status == "error"
    assert bili_err_rec.url_or_id == "https://www.bilibili.com/video/BV1AbCdEfGhJ"


def test_batch_publish_uncheck_skip_forces_reupload(tmp_path: Path, monkeypatch):
    manifest, store, _ = _make_manifest(tmp_path)
    seen_force: list[bool] = []

    def fake_publish_to_platforms(*, store, target, platforms, force_reupload=False, **kw):
        seen_force.append(force_reupload)
        return store.load()

    monkeypatch.setattr(pub_mod, "publish_to_platforms", fake_publish_to_platforms)
    pub_mod.publish_batch_targets(
        store=store,
        targets=["c1"],
        platforms=["bilibili"],
        skip_already_published=False,
    )
    assert seen_force == [True]
