from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from clipcut.api.server import app
import clipcut.api.server as srv
from clipcut.config import load_editorial_config
from clipcut.models import (
    ClipItem,
    CutSegment,
    MediaSource,
    ProjectManifest,
    RemixItem,
    Utterance,
    VideoMetadata,
)
from clipcut.pipeline.content_filter import (
    compute_clean_cut_render_hash,
    get_active_cut_segments,
    get_active_cut_spans,
    scan_cut_segments,
    should_use_precise_copy,
    subtract_cut_intervals,
)
from clipcut.pipeline.verify_and_plan import (
    compute_clip_render_hash,
    plan_remix_from_clips,
)
from clipcut.publish.publishers import _default_target_metadata
from clipcut.receipts import ProjectStore
from clipcut.render.renderer import (
    _render_clean_cut,
    _render_single_clip,
)


def _ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def _make_manifest(tmp_path: Path, video_path: str = "demo.mp4", duration_s: float = 30.0) -> tuple[ProjectManifest, ProjectStore]:
    store = ProjectStore(tmp_path)
    utts = [
        Utterance(id=0, start_s=0.0, end_s=2.0, en="Intro talk.", zh="开场介绍。"),
        Utterance(id=1, start_s=2.2, end_s=5.0, en="Sponsored by FooBar.", zh="本期由某某品牌赞助。"),
        Utterance(id=2, start_s=5.2, end_s=8.0, en="AI enterprise ontology discussion.", zh="企业本体架构核心讨论。"),
        Utterance(id=3, start_s=8.2, end_s=11.0, en="Sensitive geopolitical deterrence.", zh="涉政红线与军事威慑讨论。"),
        Utterance(id=4, start_s=11.2, end_s=15.0, en="Agent deployment practices.", zh="企业智能体落地实践经验。"),
    ]
    m = ProjectManifest(
        project_id="test-clean-01",
        source=MediaSource(
            render_video=video_path,
            analysis_video=video_path,
            output_dir=str(tmp_path / "out"),
            work_dir=str(tmp_path),
            duration_s=duration_s,
            width=640,
            height=360,
            fps=24.0,
        ),
        metadata=VideoMetadata(
            original_title="Enterprise AI Keynote",
            original_theme_zh="企业智能体实战",
            channel="DemoPod",
            channel_zh="科技播客",
            guest_zh="张三",
            metadata_source="manual",
        ),
        utterances=utts,
    )
    store.save(m)
    return m, store


def test_interval_helpers_and_mode_selection(tmp_path: Path):
    m, _ = _make_manifest(tmp_path, duration_s=30.0)
    # Default state before scanning: both unchecked
    assert m.clean_cut.cut_ads is False
    assert m.clean_cut.cut_political_sensitive is False

    m.cut_segments = [
        CutSegment(cut_id="c1", kind="ad", enabled=True, start_s=2.0, end_s=5.0),
        CutSegment(cut_id="c2", kind="political_sensitive", enabled=True, start_s=8.0, end_s=11.0),
        CutSegment(cut_id="c3", kind="ad", enabled=False, start_s=20.0, end_s=22.0),
    ]
    m.clean_cut.cut_ads = True
    m.clean_cut.cut_political_sensitive = True

    # Auto mode: precise copy disabled whenever an active political_sensitive cut exists
    assert should_use_precise_copy(m) is False
    assert len(get_active_cut_segments(m)) == 2
    assert get_active_cut_spans(m) == [(2.0, 5.0), (8.0, 11.0)]

    # Toggle political_sensitive off -> only ad stays active -> auto switches to fast precise copy
    m.clean_cut.cut_political_sensitive = False
    assert should_use_precise_copy(m) is True
    assert get_active_cut_spans(m) == [(2.0, 5.0)]

    kept = subtract_cut_intervals(0.0, 15.0, [(2.0, 5.0), (8.0, 11.0)], min_keep_s=0.4)
    assert kept == [(0.0, 2.0), (5.0, 8.0), (11.0, 15.0)]

    h1 = compute_clean_cut_render_hash(m)
    m.clean_cut.cut_political_sensitive = True
    h2 = compute_clean_cut_render_hash(m)
    assert h1 != h2


def test_scan_cut_segments_preserves_manual_and_snaps_tightly(tmp_path: Path, monkeypatch):
    m, store = _make_manifest(tmp_path, duration_s=16.0)
    m.cut_segments = [
        CutSegment(cut_id="m1", kind="ad", enabled=True, detector="manual", start_s=14.0, end_s=15.0, reason="手动保留")
    ]
    store.save(m)
    cfg = load_editorial_config()

    class FakeLLM:
        def __init__(self, _cfg):
            pass

        def generate_json(self, **kwargs):
            return SimpleNamespace(
                parsed={
                    "segments": [
                        {
                            "kind": "ad",
                            "subtype": "sponsor",
                            "start_utt": 1,
                            "end_utt": 1,
                            "severity": "high",
                            "reason": "赞助商口播",
                        },
                        {
                            "kind": "political_sensitive",
                            "subtype": "hard_redline",
                            "start_utt": 3,
                            "end_utt": 3,
                            "severity": "high",
                            "reason": "红线涉政",
                        },
                    ]
                },
                provider="dashscope",
                model="qwen3.8-max",
                prompt_tokens=10,
                output_tokens=10,
                elapsed_ms=5,
            )

    import clipcut.pipeline.content_filter as cf
    monkeypatch.setattr(cf, "ClipCutLLM", FakeLLM)
    monkeypatch.setattr(cf, "detect_visual_ad_spans", lambda _p: [(12.5, 13.5)])

    out = scan_cut_segments(m, store, cfg, "run_scan_1", scan_ads=True, scan_political=True, sensitivity="strict")
    assert len(out.cut_segments) == 4
    assert out.clean_cut.cut_ads is True
    assert out.clean_cut.cut_political_sensitive is True
    kinds = [(s.detector, s.kind) for s in out.cut_segments]
    assert ("llm", "ad") in kinds
    assert ("llm", "political_sensitive") in kinds
    assert ("visual", "ad") in kinds
    assert ("manual", "ad") in kinds
    # Political sensitive utterance 3 is [8.2, 11.0], previous ends 8.0, next starts 11.2 -> strictly within [8.0, 11.2]
    pol = next(s for s in out.cut_segments if s.kind == "political_sensitive")
    assert 8.0 <= pol.start_s <= 8.2
    assert 11.0 <= pol.end_s <= 11.2
    assert "（完整版）" in out.clean_cut.title
    assert out.clean_cut.scanned_at is not None


def test_linked_clip_hash_and_remix_exclusion(tmp_path: Path, monkeypatch):
    m, store = _make_manifest(tmp_path, duration_s=16.0)
    clip = ClipItem(clip_id="clip_01", index=1, enabled=True, title="Main", start_utt=2, end_utt=4, start_s=5.1, end_s=15.0)
    m.clips = [clip]
    m.cut_segments = [
        CutSegment(cut_id="cut_01", kind="political_sensitive", enabled=True, start_utt=3, end_utt=3, start_s=8.2, end_s=11.0)
    ]
    m.clean_cut.cut_political_sensitive = True
    store.save(m)

    h_no_cuts = compute_clip_render_hash(clip, m.source.render_video, None)
    h_with_cuts = compute_clip_render_hash(clip, m.source.render_video, get_active_cut_spans(m))
    assert h_no_cuts != h_with_cuts

    captured_prompts = []

    class FakeLLM:
        def __init__(self, _cfg):
            pass

        def generate_json(self, **kwargs):
            captured_prompts.append(kwargs["prompt"])
            return SimpleNamespace(
                parsed={
                    "remix_title": "合规混剪",
                    "editorial_thesis": "跳过敏感区间",
                    "themes": [
                        {
                            "theme_id": "TH01",
                            "group_label": "实战架构",
                            "card_title": "智能体落地",
                            "segments": [
                                {"source_clip_id": "clip_01", "role": "core", "beat_type": "punchline", "start_utt": 3, "end_utt": 3, "quote": ""},
                                {"source_clip_id": "clip_01", "role": "core", "beat_type": "punchline", "start_utt": 4, "end_utt": 4, "quote": "企业智能体落地实践经验。"},
                            ],
                        }
                    ],
                },
                provider="dashscope",
                model="qwen3.8-max",
                prompt_tokens=10,
                output_tokens=10,
                elapsed_ms=5,
            )

    import clipcut.pipeline.verify_and_plan as vp
    monkeypatch.setattr(vp, "ClipCutLLM", FakeLLM)
    cfg = load_editorial_config()
    out = plan_remix_from_clips(m, store, cfg, "run_rmx_test")
    assert len(captured_prompts) == 1
    assert "[已屏蔽广告/敏感区间]" in captured_prompts[0]
    assert "涉政红线" not in captured_prompts[0]
    # Segment referencing blocked utterance 3 must be dropped; utterance 4 survives
    assert len(out.remix.items) == 1
    assert out.remix.items[0].start_utt == 4


def test_real_ffmpeg_clean_cut_and_linked_clip_excision(tmp_path: Path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=navy:s=640x360:r=24:d=12",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=12",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src),
        ],
        check=True,
    )

    m, store = _make_manifest(tmp_path, video_path=str(src), duration_s=12.0)
    m.cut_segments = [
        CutSegment(cut_id="cut_01", kind="ad", enabled=True, start_s=1.0, end_s=3.0),
        CutSegment(cut_id="cut_02", kind="political_sensitive", enabled=True, start_s=7.0, end_s=9.0),
    ]
    m.clean_cut.cut_ads = True
    m.clean_cut.cut_political_sensitive = True
    store.save(m)
    cfg = load_editorial_config()

    # 1. Single clip [5.0, 11.0] overlaps [7.0, 9.0] -> kept 4.0s
    clip = ClipItem(clip_id="clip_01", index=1, enabled=True, title="DemoClip", start_utt=2, end_utt=4, start_s=5.0, end_s=11.0)
    clip_mp4 = tmp_path / "out" / "clip.mp4"
    ok, enc, err = _render_single_clip(src, clip, clip_mp4, fade_ms=25, use_vt=False, cut_spans=get_active_cut_spans(m), tmp_dir=tmp_path / "tmp")
    assert ok, err
    assert abs(_ffprobe_duration(clip_mp4) - 4.0) < 0.45

    # 2. Full Clean Cut excises [1,3] + [7,9] from 12s -> ~8.0s + cover JPG
    clean_mp4 = _render_clean_cut(m, store, cfg, use_vt=False, run_id="run_cc_test", published_date="2026-11-22")
    assert clean_mp4 is not None and clean_mp4.exists()
    assert abs(_ffprobe_duration(clean_mp4) - 8.0) < 0.55
    assert m.clean_cut.cover_file and Path(m.clean_cut.cover_file).exists()


def test_api_clean_cut_endpoints_and_publish_target(tmp_path: Path, monkeypatch):
    client = TestClient(app)
    m, store = _make_manifest(tmp_path, duration_s=30.0)
    clean_out = tmp_path / "out" / "clean.mp4"
    clean_out.parent.mkdir(parents=True, exist_ok=True)
    clean_out.write_bytes(b"cleanmp4" * 200)
    cover_out = clean_out.with_suffix(".jpg")
    cover_out.write_bytes(b"jpgdata")
    m.clean_cut.output_file = str(clean_out)
    m.clean_cut.cover_file = str(cover_out)
    m.clean_cut.title = "企业智能体净版"
    store.save(m)

    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    # PATCH: add manual political_sensitive segment; cut_ads requested True with 0 ads must stay False!
    r = client.patch(
        "/api/projects/test-clean-01/clean-cut",
        json={
            "enabled": True,
            "cut_ads": True,
            "cut_political_sensitive": True,
            "sensitivity": "strict",
            "apply_to_clips": True,
            "add_segment": {"kind": "political_sensitive", "start_s": 8.0, "end_s": 11.0, "reason": "测试标注"},
        },
    )
    assert r.status_code == 200
    body = r.json()["manifest"]
    assert body["clean_cut"]["enabled"] is True
    assert body["clean_cut"]["cut_ads"] is False
    assert body["clean_cut"]["cut_political_sensitive"] is True
    assert len(body["cut_segments"]) == 1
    seg_id = body["cut_segments"][0]["cut_id"]

    # Edit segment enabled state & delete
    r2 = client.patch(
        "/api/projects/test-clean-01/clean-cut",
        json={"segments": [{"cut_id": seg_id, "enabled": False, "start_s": 8.2, "end_s": 10.8}]},
    )
    assert r2.status_code == 200
    assert r2.json()["manifest"]["cut_segments"][0]["enabled"] is False

    # Media routes for clean_cut and clean_cut_cover
    r_vid = client.get("/api/projects/test-clean-01/media/clean_cut")
    assert r_vid.status_code == 200
    r_cov = client.get("/api/projects/test-clean-01/media/clean_cut_cover")
    assert r_cov.status_code == 200

    # Publish metadata lookup for clean_cut
    vpath, title, cover_title, desc, tags, recs = _default_target_metadata(store.load(), "clean_cut")
    assert vpath == clean_out
    assert title == "企业智能体净版"
    assert recs is not None

    # Delete segment -> no political_sensitive left -> cut_political_sensitive resets to False
    r3 = client.patch("/api/projects/test-clean-01/clean-cut", json={"delete_ids": [seg_id]})
    assert r3.status_code == 200
    assert r3.json()["manifest"]["cut_segments"] == []
    assert r3.json()["manifest"]["clean_cut"]["cut_political_sensitive"] is False

    # Edit utterance bounds via PATCH
    r4 = client.patch(
        "/api/projects/test-clean-01/clean-cut",
        json={"add_segment": {"kind": "political_sensitive", "start_s": 8.0, "end_s": 11.0, "reason": "tmp"}},
    )
    assert r4.status_code == 200
    sid2 = r4.json()["manifest"]["cut_segments"][0]["cut_id"]
    r5 = client.patch(
        "/api/projects/test-clean-01/clean-cut",
        json={"segments": [{"cut_id": sid2, "start_utt": 2, "end_utt": 3}]},
    )
    assert r5.status_code == 200
    assert r5.json()["manifest"]["cut_segments"][0]["start_utt"] == 2
    assert r5.json()["manifest"]["cut_segments"][0]["end_utt"] == 3

    # Trigger background scan & render endpoints
    import time
    called = {"scan": 0, "render": 0}

    def fake_scan(manifest, s, cfg, jid, **kw):
        called["scan"] += 1
        return manifest

    def fake_render(manifest, s, cfg, *, force=False):
        called["render"] += 1
        return True, str(clean_out)

    monkeypatch.setattr(srv, "scan_cut_segments", fake_scan)
    monkeypatch.setattr(srv, "render_clean_cut_and_cover", fake_render)

    r_scan = client.post(
        "/api/projects/test-clean-01/clean-cut/scan",
        json={"cut_ads": True, "cut_political_sensitive": True, "sensitivity": "strict"},
    )
    assert r_scan.status_code == 200 and r_scan.json()["started"] is True
    for _ in range(20):
        if not client.get("/api/projects/test-clean-01").json()["job"].get("running"):
            break
        time.sleep(0.05)

    r_ren = client.post("/api/projects/test-clean-01/clean-cut/render?force=true")
    assert r_ren.status_code == 200 and r_ren.json()["started"] is True
    for _ in range(20):
        if not client.get("/api/projects/test-clean-01").json()["job"].get("running"):
            break
        time.sleep(0.05)

    assert called["scan"] == 1
    assert called["render"] == 1


def test_default_scan_applicability_and_strategy_stage_order(tmp_path: Path, monkeypatch):
    import clipcut.pipeline.content_filter as cf
    import clipcut.pipeline.orchestrator as orch
    from clipcut.models import Candidate

    cfg = load_editorial_config()
    monkeypatch.setattr(cf, "detect_visual_ad_spans", lambda _p: [])

    # 1. Ads-only -> cut_ads=True, cut_political_sensitive=False (even when starting both False)
    m1, s1 = _make_manifest(tmp_path / "ads_only", duration_s=16.0)
    class FakeLLM_AdsOnly:
        def __init__(self, _cfg): pass
        def generate_json(self, **kw):
            return SimpleNamespace(
                parsed={"segments": [{"kind": "ad", "subtype": "sponsor", "start_utt": 1, "end_utt": 1, "reason": "sponsor"}]},
                provider="dashscope", model="qwen3.8-max", prompt_tokens=1, output_tokens=1, elapsed_ms=1,
            )
    monkeypatch.setattr(cf, "ClipCutLLM", FakeLLM_AdsOnly)
    out1 = scan_cut_segments(m1, s1, cfg, "r1")
    assert out1.clean_cut.cut_ads is True
    assert out1.clean_cut.cut_political_sensitive is False

    # 2. Clean video (0 ads, 0 sensitive) -> both remain False
    m2, s2 = _make_manifest(tmp_path / "clean", duration_s=16.0)
    class FakeLLM_None:
        def __init__(self, _cfg): pass
        def generate_json(self, **kw):
            return SimpleNamespace(
                parsed={"segments": []},
                provider="dashscope", model="qwen3.8-max", prompt_tokens=1, output_tokens=1, elapsed_ms=1,
            )
    monkeypatch.setattr(cf, "ClipCutLLM", FakeLLM_None)
    out2 = scan_cut_segments(m2, s2, cfg, "r2")
    assert out2.clean_cut.cut_ads is False
    assert out2.clean_cut.cut_political_sensitive is False

    # 3. Orchestrator strategy run executes scan_cuts -> analyze -> verify_and_plan and drops candidates inside cuts
    m3, s3 = _make_manifest(tmp_path / "orch", duration_s=120.0)
    executed: list[str] = []

    def fake_signals(m, store, rid):
        executed.append("signals")
        return m

    def fake_scan(m, store, _cfg, rid, **kw):
        executed.append("scan_cuts")
        m.cut_segments = [
            CutSegment(cut_id="cut_01", kind="political_sensitive", enabled=True, start_utt=3, end_utt=3, start_s=8.0, end_s=11.5)
        ]
        m.clean_cut.cut_ads = False
        m.clean_cut.cut_political_sensitive = True
        store.save(m)
        return m

    def fake_analyze(m, store, _cfg, rid):
        executed.append("analyze")
        # One candidate wholly inside the cut [8.0..11.5], one clean candidate across long utterances
        m.utterances = [
            Utterance(id=0, start_s=0.0, end_s=8.0, en="Safe intro", zh="安全开场段落。"),
            Utterance(id=1, start_s=8.0, end_s=11.5, en="Sensitive segment", zh="涉政敏感区间。"),
            Utterance(id=2, start_s=12.0, end_s=75.0, en="Long safe tech discussion", zh="企业AI工程深入实践总结。"),
        ]
        m.candidates = [
            Candidate(
                candidate_id="cand_bad", categories=["key_dialogue"], title="SensitiveOnly",
                start_utt=1, end_utt=1, reason="bad", summary="bad", score=8.0,
            ),
            Candidate(
                candidate_id="cand_good", categories=["key_dialogue"], title="SafeTech",
                start_utt=2, end_utt=2, reason="good", summary="good", score=8.5,
            ),
        ]
        store.save(m)
        return m

    monkeypatch.setattr(orch, "run_signals_stage", fake_signals)
    monkeypatch.setattr(orch, "scan_cut_segments", fake_scan)
    monkeypatch.setattr(orch, "run_analyze_stage", fake_analyze)
    import clipcut.pipeline.verify_and_plan as vp
    monkeypatch.setattr(vp, "plan_remix_from_clips", lambda m, store, _cfg, rid: m)

    res_m = orch.run_existing_project_stages(s3.work_dir, ["signals", "scan_cuts", "analyze", "verify_and_plan"], config_path=None)
    assert executed == ["signals", "scan_cuts", "analyze"]
    assert res_m.stages["scan_cuts"].status == "completed"
    assert [c.title for c in res_m.clips] == ["SafeTech"]
    bad_cand = next(c for c in res_m.candidates if c.candidate_id == "cand_bad")
    assert bad_cand.disposition == "dropped"


def test_sensitivity_profile_linkage_and_config_crud(tmp_path: Path, monkeypatch):
    import clipcut.config as cfg_mod
    from clipcut.pipeline.content_filter import (
        DEFAULT_POLITICAL_PROFILES,
        _build_filter_prompt,
    )

    real_yaml = cfg_mod.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    temp_yaml = tmp_path / "editorial.yaml"
    temp_yaml.write_text(real_yaml, encoding="utf-8")
    monkeypatch.setattr(cfg_mod, "DEFAULT_CONFIG_PATH", temp_yaml)

    cfg = load_editorial_config()
    m, store = _make_manifest(tmp_path, duration_s=30.0)
    m.cut_segments = [
        CutSegment(cut_id="cut_low", kind="political_sensitive", detector="llm", severity="low", start_s=2.0, end_s=5.0, reason="low"),
        CutSegment(cut_id="cut_med", kind="political_sensitive", detector="llm", severity="medium", start_s=8.0, end_s=11.0, reason="medium"),
        CutSegment(cut_id="cut_man", kind="political_sensitive", detector="manual", severity="low", start_s=12.0, end_s=13.0, reason="manual"),
    ]
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.sensitivity = "strict"
    store.save(m)

    # 1. Active segment filtering follows sensitivity profile; manual segments always stay active
    assert [s.cut_id for s in get_active_cut_segments(m, cfg)] == ["cut_low", "cut_med", "cut_man"]
    m.clean_cut.sensitivity = "balanced"
    assert [s.cut_id for s in get_active_cut_segments(m, cfg)] == ["cut_med", "cut_man"]
    m.clean_cut.sensitivity = "loose"
    assert [s.cut_id for s in get_active_cut_segments(m, cfg)] == ["cut_man"]

    # 2. Switching sensitivity without manual segments auto-toggles cut_political_sensitive & render_hash
    m.cut_segments = [s for s in m.cut_segments if s.detector != "manual"]
    m.clean_cut.sensitivity = "strict"
    m.clean_cut.cut_political_sensitive = True
    store.save(m)

    client = TestClient(app)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)

    r_bal = client.patch("/api/projects/test-clean-01/clean-cut", json={"sensitivity": "balanced"})
    assert r_bal.status_code == 200
    assert r_bal.json()["manifest"]["clean_cut"]["cut_political_sensitive"] is True
    hash_bal = r_bal.json()["manifest"]["clean_cut"]["render_hash"]

    r_loose = client.patch("/api/projects/test-clean-01/clean-cut", json={"sensitivity": "loose"})
    assert r_loose.status_code == 200
    cc_loose = r_loose.json()["manifest"]["clean_cut"]
    assert cc_loose["cut_political_sensitive"] is False
    assert cc_loose["render_hash"] != hash_bal

    r_back = client.patch("/api/projects/test-clean-01/clean-cut", json={"sensitivity": "strict"})
    assert r_back.status_code == 200
    assert r_back.json()["manifest"]["clean_cut"]["cut_political_sensitive"] is True

    # Updating individual segment severity from medium -> low drops it under balanced
    r_sev = client.patch(
        "/api/projects/test-clean-01/clean-cut",
        json={"sensitivity": "balanced", "segments": [{"cut_id": "cut_med", "severity": "low"}]},
    )
    assert r_sev.status_code == 200
    assert r_sev.json()["manifest"]["clean_cut"]["cut_political_sensitive"] is False

    # 3. Config CRUD & reset on /api/config/content-filter (stored in isolated temp_yaml)
    g_cfg = client.get("/api/config/content-filter")
    assert g_cfg.status_code == 200
    payload = g_cfg.json()
    assert set(payload["political_profiles"].keys()) == {"strict", "balanced", "loose"}

    # Add a rule to balanced, delete a rule from strict, change description in loose
    payload["default_sensitivity"] = "balanced"
    payload["political_profiles"]["balanced"]["rules"].append(
        {"id": "custom_chip", "name": "自定义规则", "severity": "medium", "description": "自定义测试拦截词条XYZ"}
    )
    payload["political_profiles"]["strict"]["rules"] = payload["political_profiles"]["strict"]["rules"][:-1]
    p_put = client.put("/api/config/content-filter", json=payload)
    assert p_put.status_code == 200
    assert p_put.json()["default_sensitivity"] == "balanced"
    assert any(r["id"] == "custom_chip" for r in p_put.json()["political_profiles"]["balanced"]["rules"])

    # Prompt uses updated config rules dynamically
    new_cfg = load_editorial_config()
    prompt_txt = _build_filter_prompt(
        m,
        m.utterances,
        scan_ads=True,
        scan_political=True,
        sensitivity="balanced",
        cfg=new_cfg,
    )
    assert "自定义测试拦截词条XYZ" in prompt_txt

    # Reset single profile restores defaults cleanly
    p_rst = client.post("/api/config/content-filter/reset", json={"profile": "balanced"})
    assert p_rst.status_code == 200
    bal_ids = [r["id"] for r in p_rst.json()["political_profiles"]["balanced"]["rules"]]
    assert "custom_chip" not in bal_ids
    assert bal_ids == [r["id"] for r in DEFAULT_POLITICAL_PROFILES["balanced"]["rules"]]


def test_resolve_segment_action_empty_disable_and_overlap_hashes(tmp_path: Path, monkeypatch):
    from clipcut.pipeline.content_filter import (
        describe_applied_filter,
        get_overlapping_mask_payload,
        redact_ass_dialogue_text,
        resolve_mask_audio_spans,
        resolve_segment_action,
        sync_all_render_hashes,
    )
    from clipcut.pipeline.verify_and_plan import (
        compute_compilation_render_hash,
        compute_remix_render_hash,
    )

    clean_mp4 = tmp_path / "clean.mp4"
    hs_mp4 = tmp_path / "clean_hardsub.mp4"
    clean_mp4.write_bytes(b"clean")
    hs_mp4.write_bytes(b"hardsub")

    m, store = _make_manifest(tmp_path, video_path=str(hs_mp4), duration_s=40.0)
    m.source.analysis_video = str(clean_mp4)
    seg_mask = CutSegment(
        cut_id="c1",
        kind="political_sensitive",
        enabled=True,
        recommended_action="mask",
        severity="low",
        sensitive_terms_zh=["中国"],
        sensitive_terms_en=["Chinese"],
        start_s=5.0,
        end_s=8.0,
        reason="顺带提及",
    )
    seg_del = CutSegment(
        cut_id="c2",
        kind="political_sensitive",
        enabled=True,
        recommended_action="delete",
        severity="high",
        start_s=20.0,
        end_s=24.0,
        reason="整段政论",
    )
    m.cut_segments = [seg_mask, seg_del]
    m.clean_cut.enabled = True
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.sensitivity = "strict"
    m.clean_cut.political_action = "auto"

    # auto honors recommended_action; per-segment action overrides; missing clean video falls back to delete
    assert resolve_segment_action(seg_mask, m) == "mask"
    assert resolve_segment_action(seg_del, m) == "delete"
    seg_del.action = "mask"
    assert resolve_segment_action(seg_del, m) == "mask"
    seg_del.action = "inherit"
    m.clean_cut.political_action = "mask"
    assert resolve_segment_action(seg_del, m) == "mask"
    m.clean_cut.political_action = "delete"
    assert resolve_segment_action(seg_mask, m) == "delete"
    m.clean_cut.political_action = "auto"
    assert resolve_segment_action(seg_mask, m, allow_mask=False) == "delete"

    # Overlapping hashes: c_safe [0..4] unaffected by [5..8] or [20..24], c_mask [4..10] changes when masked
    c_safe = ClipItem(clip_id="c1", index=1, enabled=True, title="Safe", start_utt=0, end_utt=0, start_s=0.0, end_s=4.0)
    c_mask = ClipItem(clip_id="c2", index=2, enabled=True, title="Masked", start_utt=1, end_utt=2, start_s=4.0, end_s=10.0)
    m.clips = [c_safe, c_mask]
    m.compilation.enabled = True
    m.remix.enabled = True
    m.remix.items = [RemixItem(remix_id="r1", order=1, enabled=True, group_label="g", card_title="c", start_utt=0, end_utt=0, start_s=0.0, end_s=4.0)]

    sync_all_render_hashes(m)
    safe_h_strict = c_safe.render_hash
    mask_h_strict = c_mask.render_hash
    rmx_h_strict = compute_remix_render_hash(m)
    comp_h_strict = compute_compilation_render_hash(m)
    assert get_overlapping_mask_payload(0.0, 4.0, m) == []
    assert len(get_overlapping_mask_payload(4.0, 10.0, m)) == 1
    assert "遮蔽" in describe_applied_filter(m, [(4.0, 10.0)])

    # Switch to loose -> passes seg_mask (severity=low): c_safe & rmx stay unchanged, c_mask & comp update!
    m.clean_cut.sensitivity = "loose"
    sync_all_render_hashes(m)
    assert c_safe.render_hash == safe_h_strict
    assert c_safe.render_hash != ""
    assert c_mask.render_hash != mask_h_strict
    assert compute_remix_render_hash(m) == rmx_h_strict
    assert compute_compilation_render_hash(m) != comp_h_strict

    # Empty active segments auto-disable clean_cut & reject manual render endpoint
    client = TestClient(app)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    m.cut_segments = [seg_mask]
    m.clean_cut.sensitivity = "strict"
    m.clean_cut.enabled = True
    store.save(m)
    r_patch = client.patch("/api/projects/test-clean-01/clean-cut", json={"sensitivity": "loose"})
    assert r_patch.status_code == 200
    assert r_patch.json()["manifest"]["clean_cut"]["enabled"] is False
    r_render_empty = client.post("/api/projects/test-clean-01/clean-cut/render")
    assert r_render_empty.status_code == 400
    cfg = load_editorial_config()
    assert _render_clean_cut(m, store, cfg, use_vt=False, run_id="r_empty") is None

    # ASS redaction preserves tags and newlines while masking Chinese & English terms
    raw_ass = (
        r"分析中国驱逐舰电磁辐射的{\fnCalibri}AI{\r}，你不可能\N"
        r"{\fnCalibri\fs36\c&H00FFFFFF}analyzing a Chinese destroyer's China signal,\Nlike China."
    )
    redacted = redact_ass_dialogue_text(raw_ass, ["中国"], ["Chinese", "China"])
    assert r"{\fnCalibri}AI{\r}" in redacted
    assert r"\N{\fnCalibri\fs36\c&H00FFFFFF}" in redacted
    assert "中国" not in redacted
    assert "Chinese" not in redacted
    assert "China" not in redacted
    assert "＊＊驱逐舰" in redacted

    # Word-level audio span lookup from transcribe_state.json + fallback interpolation
    ts_path = tmp_path / "transcribe_state.json"
    ts_path.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 5.0,
                        "end": 8.0,
                        "text": "analyzing a Chinese destroyer",
                        "words": [
                            {"start": 5.1, "end": 5.6, "word": "analyzing"},
                            {"start": 5.6, "end": 5.7, "word": "a"},
                            {"start": 5.8, "end": 6.25, "word": "Chinese"},
                            {"start": 6.25, "end": 6.9, "word": "destroyer"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    spans = resolve_mask_audio_spans(m, [seg_mask])
    assert len(spans) == 1
    assert abs(spans[0][0] - 5.76) < 0.05
    assert abs(spans[0][1] - 6.30) < 0.05
    ts_path.unlink()
    m.utterances = [Utterance(id=0, start_s=5.0, end_s=8.0, en="analyzing a Chinese destroyer", zh="分析中国驱逐舰")]
    spans_fb = resolve_mask_audio_spans(m, [seg_mask])
    assert len(spans_fb) == 1
    assert 5.0 <= spans_fb[0][0] < spans_fb[0][1] <= 8.5


def test_real_ffmpeg_mask_render_preserves_duration_and_bleeps(tmp_path: Path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return
    import numpy as np
    from clipcut.render.renderer import render_single_clip_and_cover

    clean_vid = tmp_path / "clean.mp4"
    hs_vid = tmp_path / "clean_hardsub.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=navy:s=640x360:r=24:d=6",
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clean_vid),
        ],
        check=True,
    )
    shutil.copyfile(clean_vid, hs_vid)

    ass_path = tmp_path / "clean.bi.ass"
    ass_path.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 640\nPlayResY: 360\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        "Style: TextTop,Arial,24,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,1,0,2,20,20,20,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:04.00,TextTop,,0,0,0,,分析中国驱逐舰技术\\N{\\fs18}analyzing a Chinese destroyer\n",
        encoding="utf-8",
    )
    (tmp_path / "transcribe_state.json").write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "start": 1.0,
                        "end": 4.0,
                        "text": "analyzing a Chinese destroyer",
                        "words": [
                            {"start": 1.2, "end": 1.8, "word": "analyzing"},
                            {"start": 1.8, "end": 1.9, "word": "a"},
                            {"start": 2.0, "end": 2.6, "word": "Chinese"},
                            {"start": 2.6, "end": 3.5, "word": "destroyer"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    m, store = _make_manifest(tmp_path, video_path=str(hs_vid), duration_s=6.0)
    m.source.analysis_video = str(clean_vid)
    m.source.subtitle_path = str(ass_path)
    m.source.subtitle_format = "ass"
    m.source.width = 640
    m.source.height = 360
    m.source.fps = 24.0
    m.utterances = [
        Utterance(id=0, start_s=0.0, end_s=1.0, en="Intro safe.", zh="安全开场。"),
        Utterance(id=1, start_s=1.0, end_s=4.0, en="analyzing a Chinese destroyer", zh="分析中国驱逐舰技术"),
        Utterance(id=2, start_s=4.0, end_s=6.0, en="Outro safe.", zh="安全结尾。"),
    ]
    m.cut_segments = [
        CutSegment(
            cut_id="cut_01",
            kind="political_sensitive",
            enabled=True,
            detector="llm",
            action="inherit",
            recommended_action="mask",
            sensitive_terms_zh=["中国"],
            sensitive_terms_en=["Chinese"],
            start_utt=1,
            end_utt=1,
            start_s=1.0,
            end_s=4.0,
            severity="high",
            reason="顺带提及敏感词",
        )
    ]
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.political_action = "auto"
    m.clean_cut.scanned_at = "2026-11-22T00:00:00+00:00"
    clip = ClipItem(clip_id="clip_01", index=1, enabled=True, title="MaskedClip", start_utt=0, end_utt=2, start_s=0.0, end_s=6.0)
    m.clips = [clip]
    store.save(m)

    cfg = load_editorial_config()
    ok, res = render_single_clip_and_cover(m, store, "clip_01", cfg, force=True)
    assert ok, res
    out_mp4 = Path(res)
    assert out_mp4.exists()
    assert abs(_ffprobe_duration(out_mp4) - 6.0) < 0.35
    assert "脱敏(遮蔽" in store.load().clips[0].rendered_filter_tag

    # Masked ASS should contain redacted Chinese/English and no raw "Chinese"
    masked_files = list((store.work_dir / "masked_subs").glob("masked_*.ass"))
    assert masked_files
    ass_txt = masked_files[0].read_text(encoding="utf-8")
    assert "＊＊驱逐舰" in ass_txt
    assert "******* destroyer" in ass_txt

    def _dom_freq(start_t: float, dur_t: float) -> float:
        pcm = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-ss", f"{start_t:.3f}", "-i", str(out_mp4),
                "-t", f"{dur_t:.3f}", "-f", "s16le", "-ac", "1", "-ar", "44100", "-",
            ]
        )
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
        spec = np.abs(np.fft.rfft(arr))
        freqs = np.fft.rfftfreq(len(arr), 1.0 / 44100.0)
        return float(freqs[int(np.argmax(spec))])

    f_safe = _dom_freq(0.3, 0.5)
    f_bleep = _dom_freq(2.05, 0.45)
    assert abs(f_safe - 220.0) < 25.0, f"expected 220Hz outside mask, got {f_safe}"
    assert abs(f_bleep - 880.0) < 25.0, f"expected 880Hz bleep inside mask, got {f_bleep}"


def test_llm_data_inspection_continues_dashscope_without_auto_gemini(monkeypatch):
    from clipcut.llm import ClipCutLLM, LLMCallResult

    llm = ClipCutLLM({})
    called: list[str] = []

    def fake_ds(*, model, **kw):
        called.append(f"dashscope:{model}")
        if model == "qwen3.8-max":
            raise RuntimeError('HTTP 400: {"error":{"code":"data_inspection_failed","message":"inappropriate content"}}')
        return LLMCallResult(
            text='{"segments": []}',
            parsed={"segments": []},
            model=model,
            provider="dashscope",
            prompt_tokens=1,
            output_tokens=1,
            elapsed_ms=1,
        )

    def fail_google(*, provider, model, **kw):
        raise AssertionError(f"Gemini should never be auto-called: {provider}:{model}")

    monkeypatch.setattr(llm, "_call_dashscope", fake_ds)
    monkeypatch.setattr(llm, "_call_google", fail_google)
    res = llm.generate_json(
        prompt="test",
        model="qwen3.8-max",
        provider="dashscope",
        fallback_models=["qwen4-max", "glm-5.3", "kimi-k3.1-pro"],
    )
    assert res.provider == "dashscope"
    assert res.model == "qwen4-max"
    assert called == ["dashscope:qwen3.8-max", "dashscope:qwen4-max"]


def test_reanchor_drifted_utterance_ids():
    from clipcut.models import Utterance
    from clipcut.pipeline.content_filter import _reanchor_hit_utterances, _term_in_utterance

    utts = [
        Utterance(id=0, start_s=0.0, end_s=3.0, zh="欢迎收看本期节目", en="Welcome to the show"),
        Utterance(id=1, start_s=3.0, end_s=7.0, zh="今天讨论国防工业软件", en="Today we discuss defense software"),
        Utterance(id=2, start_s=7.0, end_s=11.0, zh="这些系统需要长期验证", en="These systems exist across fleets"),
        Utterance(
            id=3,
            start_s=11.0,
            end_s=16.0,
            zh="比如分析中国驱逐舰的电磁信号",
            en="Like analyzing a Chinese destroyer's electromagnetic emissions",
        ),
        Utterance(id=4, start_s=16.0, end_s=20.0, zh="这能大幅提升态势感知能力", en="That improves situational awareness"),
    ]

    # Word-boundary guard: "xi" must not false-match "exist"
    assert _term_in_utterance("xi", utts[2]) is False

    # Drifted start_utt=0, end_utt=0 snaps back to u0003 by quote
    anchored = _reanchor_hit_utterances(
        utts,
        su=0,
        eu=0,
        chunk_lo=0,
        chunk_hi=4,
        quote="analyzing a Chinese destroyer's electromagnetic emissions",
        terms_zh=["中国"],
        terms_en=["Chinese"],
    )
    assert anchored == (3, 3)

    # Hallucinated quote + terms nowhere in chunk returns None
    dropped = _reanchor_hit_utterances(
        utts,
        su=0,
        eu=0,
        chunk_lo=0,
        chunk_hi=4,
        quote="Subscribe via NYT Audio app link in bio",
        terms_zh=[],
        terms_en=[],
    )
    assert dropped is None


def test_api_content_filter_default_political_action(monkeypatch):
    import copy
    from fastapi.testclient import TestClient
    import clipcut.api.server as srv

    mem_cfg: dict = {
        "content_filter": {
            "sensitivity": "strict",
            "political_action": "auto",
            "political_profiles": copy.deepcopy(srv.DEFAULT_POLITICAL_PROFILES),
        }
    }
    monkeypatch.setattr(srv, "load_editorial_config", lambda: copy.deepcopy(mem_cfg))

    def fake_save(cfg: dict):
        mem_cfg.clear()
        mem_cfg.update(copy.deepcopy(cfg))

    monkeypatch.setattr(srv, "save_editorial_config", fake_save)

    client = TestClient(srv.app)
    r0 = client.get("/api/config/content-filter")
    assert r0.status_code == 200
    d0 = r0.json()
    assert d0["default_political_action"] == "auto"
    assert set(d0["political_profiles"].keys()) == {"strict", "balanced", "loose"}

    # Partial PUT updates only default_political_action while keeping political_profiles intact
    r1 = client.put("/api/config/content-filter", json={"default_political_action": "mask"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["default_political_action"] == "mask"
    assert d1["default_sensitivity"] == "strict"
    assert len(d1["political_profiles"]["strict"]["rules"]) == len(srv.DEFAULT_POLITICAL_PROFILES["strict"]["rules"])

    # Invalid value returns 400
    r_bad = client.put("/api/config/content-filter", json={"default_political_action": "invalid_mode"})
    assert r_bad.status_code == 400


def test_prompt_enforces_brand_ad_and_target_country_rules(tmp_path: Path):
    from clipcut.pipeline.content_filter import _build_filter_prompt

    m, _ = _make_manifest(tmp_path, duration_s=30.0)
    prompt_txt = _build_filter_prompt(
        m,
        m.utterances,
        scan_ads=True,
        scan_political=True,
        sensitivity="balanced",
        cfg={"content_filter": {}},
    )
    assert "具体可识别的品牌名" in prompt_txt
    assert "商业赞助" in prompt_txt
    assert "俄罗斯" in prompt_txt and "朝鲜" in prompt_txt and "伊斯兰" in prompt_txt
    assert "Apple" in prompt_txt and "宇树科技" in prompt_txt


def test_filter_drops_generic_commercial_ad_and_empty_reason_low_political(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import clipcut.pipeline.content_filter as cf

    assert (
        cf._is_valid_ai_ad_hit(
            {"kind": "ad", "subtype": "sponsor", "brand": "商业软件"},
            "这间办公室，是商业赞助给我的。商业软件。",
            "提及商业赞助",
        )
        is False
    )
    assert (
        cf._is_valid_ai_ad_hit(
            {"kind": "ad", "subtype": "outro", "brand": ""},
            "这间办公室，是商业赞助给我的。商业软件。",
            "提及商业赞助和商业软件",
        )
        is False
    )
    assert (
        cf._is_valid_ai_ad_hit(
            {"kind": "ad", "subtype": "sponsor", "brand": "NordVPN"},
            "Use code DHH at nordvpn.com",
            "NordVPN 赞助口播",
        )
        is True
    )
    assert (
        cf._is_valid_ai_ad_hit(
            {"kind": "ad", "subtype": "sponsor"},
            "",
            "sponsor",
        )
        is True
    )

    m, store = _make_manifest(tmp_path, duration_s=16.0)
    monkeypatch.setattr(cf, "detect_visual_ad_spans", lambda _p: [])

    class FakeLLM_Noise:
        def __init__(self, _cfg):
            pass

        def generate_json(self, **kw):
            return SimpleNamespace(
                parsed={
                    "segments": [
                        {
                            "kind": "ad",
                            "subtype": "sponsor",
                            "brand": "商业软件",
                            "quote": "这间办公室",
                            "start_utt": 1,
                            "end_utt": 1,
                            "reason": "明确提及商业赞助和商业软件",
                        },
                        {
                            "kind": "political_sensitive",
                            "subtype": "borderline_stance",
                            "brand": "",
                            "quote": "welcome to today",
                            "start_utt": 0,
                            "end_utt": 0,
                            "severity": "low",
                            "reason": "",
                        },
                    ]
                },
                provider="gemini",
                model="gemini-2.5-flash",
                prompt_tokens=1,
                output_tokens=1,
                elapsed_ms=1,
            )

    monkeypatch.setattr(cf, "ClipCutLLM", FakeLLM_Noise)
    out = cf.scan_cut_segments(m, store, {"content_filter": {}}, "r_noise")
    assert out.cut_segments == []
    assert out.clean_cut.cut_ads is False
    assert out.clean_cut.cut_political_sensitive is False
    assert out.clean_cut.enabled is False


def test_filter_drops_speculative_non_target_political_hits():
    from clipcut.models import Utterance
    import clipcut.pipeline.content_filter as cf

    utts = [
        Utterance(id=0, start_s=0.0, end_s=4.0, zh="也许政府就该接管AI，避免两家公司垄断。", en="Maybe the government should just take it over."),
        Utterance(id=1, start_s=4.0, end_s=8.0, zh="Google 和 Meta 垄断市场非常反乌托邦。", en="Google and Meta duopoly is dystopian."),
        Utterance(id=2, start_s=8.0, end_s=12.0, zh="我两周前去中国参观了宇树科技，聊了AGI进度。", en="I went to China to visit Unitree and talked about AGI timelines."),
        Utterance(id=3, start_s=20.0, end_s=24.0, zh="习主席清洗军方并在台海周边制造危机。", en="Xi Jinping purged generals around the Taiwan Strait."),
        Utterance(id=4, start_s=30.0, end_s=34.0, zh="古巴政府的网络封锁政策遭到了批评。", en="Cuba's internet censorship policy was criticized."),
    ]

    # 1. Speculative "government" hit even if LLM labels target_country="中国" (no China/target in +/-3 utts -> wait: use separated indices or isolated slice)
    iso_utts = [utts[0], utts[1]]
    assert cf._is_valid_political_hit(
        {"kind": "political_sensitive", "target_country": "中国", "is_explicit_criticism": True},
        iso_utts,
        0,
        0,
        "Maybe the government should just take it over.",
        "可能引发对中国政府监管的联想",
    ) is False

    # 2. Non-target commercial critique
    assert cf._is_valid_political_hit(
        {"kind": "political_sensitive", "target_country": "非目标", "is_explicit_criticism": True},
        iso_utts,
        1,
        1,
        "Google and Meta duopoly is dystopian.",
        "垄断批评",
    ) is False

    # 3. Neutral China/Unitree visit where is_explicit_criticism is False
    assert cf._is_valid_political_hit(
        {"kind": "political_sensitive", "target_country": "中国", "is_explicit_criticism": False},
        [utts[2]],
        2,
        2,
        "我两周前去中国参观了宇树科技",
        "中性提及中国企业",
    ) is False

    # 4. Real China/Taiwan redline accepted
    assert cf._is_valid_political_hit(
        {"kind": "political_sensitive", "target_country": "中国 / 台海", "is_explicit_criticism": True},
        utts,
        3,
        3,
        "Xi Jinping purged generals around the Taiwan Strait.",
        "直接涉及中国领导人与台海危机",
    ) is True

    # 5. Another friendly country explicitly named in speech & target_country accepted (not hardcoded to a closed list)
    iso_cuba = [Utterance(id=0, start_s=0.0, end_s=4.0, zh="圣保罗和安道尔当地政府的财政预算引发了地方争议。", en="Andorra local fiscal budget controversy.")]
    assert cf._is_valid_political_hit(
        {"kind": "political_sensitive", "target_country": "安道尔", "is_explicit_criticism": True},
        iso_cuba,
        0,
        0,
        "安道尔当地政府的财政预算引发了地方争议",
        "对安道尔政府政策的批评",
    ) is True

    # 6. Legacy mock without grounding fields stays backwards-compatible
    assert cf._is_valid_political_hit(
        {"kind": "political_sensitive", "reason": "legacy mock"},
        iso_utts,
        0,
        0,
        "",
        "legacy mock",
    ) is True


def test_precise_mask_resolution_audio_spans_and_subtitle_redaction(tmp_path: Path):
    import json
    from clipcut.models import CutSegment, MediaSource, ProjectManifest, Utterance
    from clipcut.pipeline.content_filter import (
        build_masked_ass_file,
        describe_applied_filter,
        get_overlapping_mask_payload,
        resolve_mask_audio_spans,
        resolve_segment_action,
    )

    clean_mp4 = tmp_path / "src.mp4"
    render_mp4 = tmp_path / "src_hardsub.mp4"
    clean_mp4.write_bytes(b"clean")
    render_mp4.write_bytes(b"hardsub")

    ass_p = tmp_path / "src.bi.ass"
    ass_p.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,52,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,30,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:06.00,Default,,0,0,0,,俄罗斯是侵略者\\N{\\fs36\\c&HCCCCCC&}Russia invaded and is the aggressor\n"
        "Dialogue: 0,0:00:10.00,0:00:18.00,Default,,0,0,0,,纯背景讨论中国与美国没有任何敏感词汇\\N{\\fs36\\c&HCCCCCC&}Neutral background China US sentence\n"
        "Dialogue: 0,0:00:22.00,0:00:28.00,Default,,0,0,0,,中文独有敏感动词撒谎\\N{\\fs36\\c&HCCCCCC&}Context sentence\n",
        encoding="utf-8",
    )

    # Whisper timestamps alongside clean source
    (tmp_path / "transcribe_state.json").write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "words": [
                            {"word": "Russia", "start": 1.2, "end": 1.6},
                            {"word": "invaded", "start": 1.65, "end": 2.1},
                            {"word": "and", "start": 2.15, "end": 2.3},
                            {"word": "is", "start": 2.35, "end": 2.5},
                            {"word": "the", "start": 2.55, "end": 2.7},
                            {"word": "aggressor", "start": 2.75, "end": 3.3},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    m = ProjectManifest(
        project_id="test-precise-mask",
        source=MediaSource(
            render_video=str(render_mp4),
            analysis_video=str(clean_mp4),
            subtitle_path=str(ass_p),
            duration_s=40.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=[
            Utterance(id=0, start_s=1.0, end_s=6.0, zh="俄罗斯是侵略者", en="Russia invaded and is the aggressor"),
            Utterance(id=1, start_s=10.0, end_s=18.0, zh="纯背景讨论中国与美国没有任何敏感词汇", en="Neutral background China US sentence"),
            Utterance(id=2, start_s=22.0, end_s=28.0, zh="中文独有敏感动词撒谎", en="Context sentence"),
        ],
        cut_segments=[
            CutSegment(
                cut_id="cut_01",
                kind="political_sensitive",
                enabled=True,
                severity="high",
                recommended_action="delete",
                action="inherit",
                sensitive_terms_zh=["俄罗斯", "侵略者"],
                sensitive_terms_en=["Russia", "aggressor"],
                precise_terms_zh=["侵略者"],
                precise_terms_en=["invade", "aggressor"],
                precise_terms_extracted=True,
                start_utt=0,
                end_utt=0,
                start_s=1.0,
                end_s=8.0,
                reason="侵略定性",
            ),
            CutSegment(
                cut_id="cut_02",
                kind="political_sensitive",
                enabled=True,
                severity="medium",
                recommended_action="mask",
                action="inherit",
                sensitive_terms_zh=["中国", "美国"],
                sensitive_terms_en=["China", "US"],
                precise_terms_zh=[],
                precise_terms_en=[],
                precise_terms_extracted=True,
                start_utt=1,
                end_utt=1,
                start_s=10.0,
                end_s=18.0,
                reason="已提取精准词为空（不回退宽泛词表）",
            ),
            CutSegment(
                cut_id="cut_03",
                kind="political_sensitive",
                enabled=True,
                severity="high",
                recommended_action="delete",
                action="inherit",
                precise_terms_zh=["撒谎"],
                precise_terms_en=[],
                precise_terms_extracted=True,
                start_utt=2,
                end_utt=2,
                start_s=22.0,
                end_s=28.0,
                reason="中文定性词",
            ),
        ],
    )
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.sensitivity = "strict"
    m.clean_cut.political_action = "precise_mask"

    assert resolve_segment_action(m.cut_segments[0], m) == "precise_mask"
    assert resolve_segment_action(m.cut_segments[0], m, allow_mask=False) == "delete"
    assert "脱敏(精准遮蔽·严格)" in describe_applied_filter(m)

    # Precise mode: cut_01 mutes ONLY 'invaded' (~1.61-2.15) & 'aggressor' (~2.71-3.35), NOT 'Russia' or full 7s span!
    # cut_02 has empty precise terms -> NOT whole-segment muted!
    # cut_03 has ZH-only '撒谎' -> short capped window <= 2.0s inside 22-28s!
    spans_precise = resolve_mask_audio_spans(m, m.cut_segments)
    assert any(1.5 <= s <= 1.7 and 2.05 <= e <= 2.25 for s, e in spans_precise)
    assert any(2.65 <= s <= 2.8 and 3.25 <= e <= 3.45 for s, e in spans_precise)
    assert not any(1.0 <= s <= 1.3 for s, e in spans_precise)  # Russia NOT muted in precise mode
    assert not any(s >= 9.9 and e <= 18.1 for s, e in spans_precise)  # cut_02 NOT whole-segment muted
    cut3_spans = [(s, e) for s, e in spans_precise if 22.0 <= s <= 28.0]
    assert len(cut3_spans) == 1 and (cut3_spans[0][1] - cut3_spans[0][0]) <= 2.05

    ass_precise = build_masked_ass_file(m, m.cut_segments, tmp_path / "sub_out", hash_key="p1")
    assert ass_precise is not None
    txt_precise = ass_precise.read_text(encoding="utf-8")
    assert "俄罗斯是＊＊＊" in txt_precise
    assert "[已脱敏]" not in txt_precise  # cut_02 not blanket-redacted under precise_mask
    assert "纯背景讨论中国与美国没有任何敏感词汇" in txt_precise  # cut_02 extracted=[] must NOT fall back to sensitive_terms
    assert "Neutral background China US sentence" in txt_precise
    assert "中文独有敏感动词＊＊" in txt_precise

    payload_precise = get_overlapping_mask_payload(0.0, 30.0, m)
    assert payload_precise[0]["mode"] == "precise_mask"
    assert payload_precise[0]["terms_zh"] == ["侵略者"]

    # Switching back to legacy 'mask' mode uses sensitive_terms_zh/en ('Russia', '中国', 'US')
    m.clean_cut.political_action = "mask"
    assert resolve_segment_action(m.cut_segments[0], m) == "mask"
    spans_legacy = resolve_mask_audio_spans(m, m.cut_segments[:2])
    assert any(1.1 <= s <= 1.25 for s, e in spans_legacy)  # Russia IS muted in standard mask
    assert any(10.0 <= s <= 18.0 for s, e in spans_legacy)  # sensitive_terms China/US ARE muted in standard mask
    m.cut_segments[1].sensitive_terms_zh = []
    m.cut_segments[1].sensitive_terms_en = []
    spans_legacy_empty = resolve_mask_audio_spans(m, m.cut_segments[:2])
    assert any(abs(s - 10.0) < 0.05 and abs(e - 18.0) < 0.05 for s, e in spans_legacy_empty)  # whole-segment fallback preserved
    ass_legacy = build_masked_ass_file(m, m.cut_segments[:2], tmp_path / "sub_out", hash_key="m1")
    assert ass_legacy is not None and "[已脱敏]" in ass_legacy.read_text(encoding="utf-8")


def test_extract_precise_terms_endpoint_and_default_config(tmp_path: Path, monkeypatch):
    import copy
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    import clipcut.api.server as srv
    import clipcut.pipeline.content_filter as cf
    from clipcut.models import CutSegment, MediaSource, ProjectManifest, Utterance
    from clipcut.receipts import ProjectStore

    clean_mp4 = tmp_path / "src.mp4"
    render_mp4 = tmp_path / "src_hardsub.mp4"
    clean_mp4.write_bytes(b"clean")
    render_mp4.write_bytes(b"hardsub")

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="test-extract-precise",
        source=MediaSource(
            render_video=str(render_mp4),
            analysis_video=str(clean_mp4),
            duration_s=30.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=[
            Utterance(id=0, start_s=2.0, end_s=8.0, zh="习主席与普京正在观察台海局势。", en="Xi Jinping and Putin are watching Taiwan."),
        ],
        cut_segments=[
            CutSegment(
                cut_id="cut_01",
                kind="political_sensitive",
                enabled=True,
                severity="high",
                recommended_action="delete",
                sensitive_terms_zh=["习主席", "台海"],
                sensitive_terms_en=["Xi Jinping", "Taiwan"],
                start_utt=0,
                end_utt=0,
                start_s=2.0,
                end_s=8.0,
                reason="涉及领导人与台海",
            )
        ],
    )
    m.clean_cut.cut_political_sensitive = True
    store.save(m)

    mem_cfg: dict = {
        "content_filter": {
            "sensitivity": "balanced",
            "political_action": "auto",
            "political_profiles": copy.deepcopy(srv.DEFAULT_POLITICAL_PROFILES),
        }
    }
    monkeypatch.setattr(srv, "_get_store", lambda _pid: store)
    monkeypatch.setattr(srv, "load_editorial_config", lambda: copy.deepcopy(mem_cfg))
    monkeypatch.setattr(cf, "load_editorial_config", lambda: copy.deepcopy(mem_cfg))

    def fake_save(cfg: dict):
        mem_cfg.clear()
        mem_cfg.update(copy.deepcopy(cfg))

    monkeypatch.setattr(srv, "save_editorial_config", fake_save)

    class FakeLLM_Precise:
        def __init__(self, _cfg):
            pass

        def generate_json(self, **kw):
            return SimpleNamespace(
                parsed={
                    "items": [
                        {
                            "cut_id": "cut_01",
                            "precise_terms_zh": ["习主席", "不存在幻觉词"],
                            "precise_terms_en": ["Xi Jinping", "HallucinatedWord"],
                        }
                    ]
                },
                provider="gemini",
                model="gemini-2.5-flash",
                prompt_tokens=1,
                output_tokens=1,
                elapsed_ms=1,
            )

    monkeypatch.setattr(cf, "ClipCutLLM", FakeLLM_Precise)

    client = TestClient(srv.app)
    # 1. Config endpoint accepts precise_mask as default_political_action
    r_cfg = client.put("/api/config/content-filter", json={"default_political_action": "precise_mask"})
    assert r_cfg.status_code == 200
    assert r_cfg.json()["default_political_action"] == "precise_mask"

    # 2. Extract precise terms filters hallucinated words & stores verbatim terms
    r_ext = client.post("/api/projects/test-extract-precise/clean-cut/extract-precise-terms", json={})
    assert r_ext.status_code == 200
    d_ext = r_ext.json()
    assert d_ext["updated_count"] == 1
    seg = d_ext["manifest"]["cut_segments"][0]
    assert seg["precise_terms_zh"] == ["习主席"]
    assert seg["precise_terms_en"] == ["Xi Jinping"]
    assert seg["precise_terms_extracted"] is True

    # 3. PATCH /clean-cut persists precise_mask and manual edits to precise_terms_*
    r_patch = client.patch(
        "/api/projects/test-extract-precise/clean-cut",
        json={
            "political_action": "precise_mask",
            "segments": [
                {
                    "cut_id": "cut_01",
                    "action": "precise_mask",
                    "precise_terms_zh": ["习主席", "普京"],
                    "precise_terms_en": ["Xi Jinping", "Putin"],
                }
            ],
        },
    )
    assert r_patch.status_code == 200
    seg2 = r_patch.json()["manifest"]["cut_segments"][0]
    assert r_patch.json()["manifest"]["clean_cut"]["political_action"] == "precise_mask"
    assert seg2["action"] == "precise_mask"
    assert seg2["precise_terms_en"] == ["Xi Jinping", "Putin"]
    assert seg2["precise_terms_extracted"] is True

    # 4. Clearing precise_terms_* explicitly keeps precise_terms_extracted=True (no legacy fallback)
    r_clr = client.patch(
        "/api/projects/test-extract-precise/clean-cut",
        json={
            "segments": [
                {
                    "cut_id": "cut_01",
                    "precise_terms_zh": [],
                    "precise_terms_en": [],
                }
            ],
        },
    )
    assert r_clr.status_code == 200
    seg3 = r_clr.json()["manifest"]["cut_segments"][0]
    assert seg3["precise_terms_zh"] == []
    assert seg3["precise_terms_en"] == []
    assert seg3["precise_terms_extracted"] is True


def test_parse_provider_model_and_compliance_fallback_routing(monkeypatch):
    import pytest
    import clipcut.llm as llm_mod
    from clipcut.llm import ClipCutLLM, LLMCallResult, parse_provider_model
    from clipcut.pipeline.content_filter import _select_compliance_llm

    # 1. Bare DashScope & Gemini model inference regardless of default_provider
    assert parse_provider_model("glm-5.3", "gemini") == ("dashscope", "glm-5.3")
    assert parse_provider_model("qwen3.8-max", "gemini") == ("dashscope", "qwen3.8-max")
    assert parse_provider_model("kimi/kimi-k3.1-pro-highspeed", "gemini") == (
        "dashscope",
        "kimi/kimi-k3.1-pro-highspeed",
    )
    assert parse_provider_model("MiniMax/MiniMax-M3", "gemini") == ("dashscope", "MiniMax/MiniMax-M3")
    assert parse_provider_model("gemini-2.5-flash", "dashscope") == ("gemini", "gemini-2.5-flash")
    assert parse_provider_model("gemini-2.5-flash", "vertex") == ("vertex", "gemini-2.5-flash")
    assert parse_provider_model("bailian:qwen4-max", "gemini") == ("dashscope", "qwen4-max")

    # 2. _select_compliance_llm follows DashScope config strictly even if GEMINI_API_KEY exists
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-ds-key")
    cfg = {
        "models": {
            "text_provider": "dashscope",
            "text_model": "qwen3.8-max",
            "text_fallback_models": ["qwen4-max", "glm-5.3", "kimi-k3.1-pro"],
        }
    }
    llm, scan_prov, scan_mod, scan_fbs = _select_compliance_llm(cfg, prefer_gemini=True)
    assert scan_prov == "dashscope"
    assert scan_mod == "qwen3.8-max"
    assert scan_fbs == ["dashscope:qwen4-max", "dashscope:glm-5.3", "dashscope:kimi-k3.1-pro"]
    assert all(":" in fb for fb in scan_fbs)
    assert not any("gemini" in fb or "vertex" in fb for fb in scan_fbs)

    # 3a. Transient explicit Google timeout/503 retries once & succeeds without calling DashScope
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(llm_mod, "_sleep_cancellable", lambda _s: None)

    def fake_google_retry(*, provider: str, model: str, **_kw):
        calls.append((provider, model))
        if len(calls) == 1:
            raise RuntimeError("503 UNAVAILABLE: read timeout")
        return LLMCallResult(
            text='{"ok": true}',
            parsed={"ok": True},
            model=model,
            provider=provider,
            prompt_tokens=10,
            output_tokens=5,
            elapsed_ms=20,
        )

    def fail_if_dashscope(**_kw):
        raise AssertionError("DashScope should not be called after explicit Gemini retry succeeds")

    monkeypatch.setattr(llm, "_call_google", fake_google_retry)
    monkeypatch.setattr(llm, "_call_dashscope", fail_if_dashscope)
    res_ok = llm.generate_json(prompt="hi", model="gemini-2.5-flash", provider="gemini", fallback_models=scan_fbs)
    assert res_ok.parsed == {"ok": True}
    assert calls == [("gemini", "gemini-2.5-flash"), ("gemini", "gemini-2.5-flash")]

    # 3b. Permanent vertex 403 skips later vertex models; falls back to dashscope (never gemini:glm-5.3)
    calls_fb: list[tuple[str, str]] = []

    def fake_google_vertex_skip(*, provider: str, model: str, **_kw):
        calls_fb.append((provider, model))
        assert model != "glm-5.3", "Bare DashScope model must never route to gemini/vertex"
        if provider == "gemini" and model == "gemini-2.5-flash":
            raise RuntimeError("404 NOT_FOUND")
        if provider == "gemini" and model == "gemini-2.5-flash-lite":
            return LLMCallResult(
                text='{"ok": "lite"}',
                parsed={"ok": "lite"},
                model=model,
                provider=provider,
                prompt_tokens=5,
                output_tokens=5,
                elapsed_ms=10,
            )
        raise RuntimeError("403 PERMISSION_DENIED: billing required")

    monkeypatch.setattr(llm, "_call_google", fake_google_vertex_skip)
    res_lite = llm.generate_json(
        prompt="hi",
        model="gemini-2.5-flash",
        provider="gemini",
        fallback_models=["gemini:gemini-2.5-flash-lite", *scan_fbs],
    )
    assert res_lite.model == "gemini-2.5-flash-lite"

    calls_vx: list[tuple[str, str]] = []

    def fake_google_all_fail(*, provider: str, model: str, **_kw):
        calls_vx.append((provider, model))
        if provider == "vertex":
            raise RuntimeError("403 PERMISSION_DENIED: billing required")
        raise RuntimeError("429 RESOURCE_EXHAUSTED quota")

    ds_calls: list[str] = []

    def fake_dashscope_ok(*, model: str, **_kw):
        ds_calls.append(model)
        return LLMCallResult(
            text='{"ok": "ds"}',
            parsed={"ok": "ds"},
            model=model,
            provider="dashscope",
            prompt_tokens=5,
            output_tokens=5,
            elapsed_ms=10,
        )

    monkeypatch.setattr(llm, "_call_google", fake_google_all_fail)
    monkeypatch.setattr(llm, "_call_dashscope", fake_dashscope_ok)
    res_ds = llm.generate_json(
        prompt="hi",
        model="gemini-2.5-flash",
        provider="gemini",
        fallback_models=["vertex:gemini-2.5-flash", "vertex:gemini-2.5-pro", "glm-5.3"],
    )
    assert res_ds.provider == "dashscope" and res_ds.model == "glm-5.3"
    # Second vertex model skipped after first vertex 403 PERMISSION_DENIED
    assert ("vertex", "gemini-2.5-pro") not in calls_vx
    assert ds_calls == ["glm-5.3"]

    # 3c. Total failure after data_inspection_failed preserves primary error without auto-appending Gemini
    google_called_in_3c: list[tuple[str, str]] = []
    monkeypatch.setattr(
        llm,
        "_call_dashscope",
        lambda *, model, **_kw: (_ for _ in ()).throw(
            RuntimeError("HTTP 400: data_inspection_failed Input text data may contain inappropriate content")
        ),
    )
    monkeypatch.setattr(
        llm,
        "_call_google",
        lambda *, provider, model, **_kw: google_called_in_3c.append((provider, model)),
    )
    with pytest.raises(RuntimeError) as exc_info:
        llm.generate_json(
            prompt="hi",
            model="qwen3.8-max",
            provider="dashscope",
            fallback_models=["qwen4-max", "glm-5.3"],
        )
    err_txt = str(exc_info.value)
    assert "dashscope:qwen3.8-max -> HTTP 400: data_inspection_failed" in err_txt
    assert "dashscope:glm-5.3 -> HTTP 400: data_inspection_failed" in err_txt
    assert "gemini:" not in err_txt
    assert google_called_in_3c == []


def test_deterministic_hard_redline_guard_catches_missed_mentions_without_false_positives(tmp_path: Path, monkeypatch):
    import clipcut.pipeline.content_filter as cf
    from clipcut.pipeline.visual_ocr import match_hard_redline_text

    # Benign phrases must never trigger deterministic hard redlines
    for benign in (
        "我们要认真学习和总结经验，养成良好习惯。",
        "学习总结报告与实习回顾",
        "Taiwan Semi TSM gained 3% while NVIDIA rallied.",
        "Maybe the government should regulate monopolies in Part XI.",
    ):
        assert match_hard_redline_text(benign) == [], f"Unexpected false positive on: {benign}"

    # Hard redlines must match verbatim
    assert any(h["matched"] == "President Xi" for h in match_hard_redline_text("President Xi was waiting for me"))
    assert any(h["matched"] == "习主席" for h in match_hard_redline_text("习主席在舷梯下面等我"))
    assert any(h["matched"] == "Xi" for h in match_hard_redline_text("What did Xi say to Beijing?"))

    # Full scan_cut_segments merge behavior when LLM misses praise/question hits and misses adjacent utterance
    store = ProjectStore(tmp_path)
    vid = tmp_path / "demo_hardsub.mp4"
    vid.write_bytes(b"vid")
    utts = [
        Utterance(id=0, start_s=0.0, end_s=3.0, zh="今天我们讨论微软和英伟达业绩。", en="Today we discuss Microsoft and NVIDIA."),
        Utterance(id=1, start_s=4.0, end_s=8.0, zh="我下飞机时，习主席在舷梯下面等我。", en="President Xi was waiting for me at the stairway."),
        Utterance(id=2, start_s=9.0, end_s=11.0, zh="两家公司的营收增长非常稳健。", en="Both companies saw steady revenue growth."),
        Utterance(id=3, start_s=12.0, end_s=15.0, zh="除了习主席非常尊重他。", en="Other than President Xi has such respect."),
        Utterance(id=4, start_s=15.2, end_s=18.0, zh="那个城市非常干净一尘不染。", en="That city was immaculately clean."),
        Utterance(id=5, start_s=19.0, end_s=21.0, zh="资本支出周期仍在持续。", en="Capex cycle continues."),
        Utterance(id=6, start_s=22.0, end_s=25.0, zh="您有没有问过习主席这件事？", en="Did you ask President Xi about this?"),
        Utterance(id=7, start_s=26.0, end_s=28.0, zh="我们再看看下季度的预期。", en="Let us look at next quarter estimates."),
        Utterance(id=8, start_s=29.0, end_s=33.0, zh="如果我是总统，习主席肯定得考虑。", en="If I were president, she has to think."),
    ]
    m = ProjectManifest(
        project_id="test-guard-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video=str(vid),
            analysis_video=str(vid),
            output_dir=str(tmp_path / "clips"),
            duration_s=35.0,
        ),
        metadata=VideoMetadata(original_title="guard"),
        utterances=utts,
    )
    store.save(m)

    # Mock LLM that ONLY finds u0004 and u0008 (missing u0001, u0003, u0006, and missing "习主席" term on u0008)
    class PartialLLM:
        def __init__(self, _cfg):
            pass

        def generate_json(self, **kw):
            return SimpleNamespace(
                parsed={
                    "segments": [
                        {
                            "kind": "political_sensitive",
                            "severity": "medium",
                            "target_country": "中国",
                            "is_explicit_criticism": True,
                            "start_utt": 4,
                            "end_utt": 4,
                            "quote": "That city was immaculately clean.",
                            "reason": "对比中国城市",
                            "precise_terms_zh": ["一尘不染"],
                            "precise_terms_en": ["immaculately clean"],
                        },
                        {
                            "kind": "political_sensitive",
                            "severity": "high",
                            "target_country": "中国",
                            "is_explicit_criticism": True,
                            "start_utt": 8,
                            "end_utt": 8,
                            "quote": "she has to think",
                            "reason": "政治红线",
                            "precise_terms_zh": [],
                            "precise_terms_en": [],
                        },
                    ]
                },
                provider="gemini",
                model="gemini-2.5-flash",
                prompt_tokens=1,
                output_tokens=1,
                elapsed_ms=1,
            )

    monkeypatch.setattr(cf, "ClipCutLLM", PartialLLM)
    monkeypatch.setattr(cf, "detect_visual_ad_spans", lambda _p: [])
    monkeypatch.setattr(cf, "detect_visual_ocr_redline_segments", lambda *_a, **_kw: [])

    out = cf.scan_cut_segments(m, store, {"content_filter": {}}, "r_guard", scan_ads=False, scan_political=True)
    # Expect u0001, merged u0003-u0004, u0006, u0008 -> 4 high segments
    assert len(out.cut_segments) == 4
    assert all(seg.severity == "high" for seg in out.cut_segments)
    assert out.cut_segments[0].start_utt == 1 and out.cut_segments[0].end_utt == 1 and "习主席" in out.cut_segments[0].precise_terms_zh
    # Adjacent merge connected guard u0003 ("除了习主席") + LLM u0004 ("一尘不染")
    assert out.cut_segments[1].start_utt == 3 and out.cut_segments[1].end_utt == 4
    assert "习主席" in out.cut_segments[1].precise_terms_zh and "一尘不染" in out.cut_segments[1].precise_terms_zh
    # Guard caught question u0006 and filled missing term on u0008
    assert out.cut_segments[2].start_utt == 6 and "President Xi" in out.cut_segments[2].precise_terms_en
    assert out.cut_segments[3].start_utt == 8 and "习主席" in out.cut_segments[3].precise_terms_zh


def test_visual_ocr_segment_model_audio_exclusion_and_ffmpeg_blur_render(tmp_path: Path):
    import numpy as np
    from PIL import Image
    from clipcut.models import VisualMaskBox
    from clipcut.pipeline.content_filter import (
        get_overlapping_mask_payload,
        resolve_mask_audio_spans,
        resolve_segment_action,
    )
    from clipcut.render.renderer import _render_masked_span

    src_mp4 = tmp_path / "banner_test.mp4"
    # Build synthetic 4s 640x360 video with a sharp white square inside a dark red bottom bar (norm y ~ 0.72..0.84)
    r_mk = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=640x360:d=4.0:r=25",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=4.0:r=44100",
            "-vf",
            (
                "drawbox=x=0:y=258:w=640:h=44:color=darkred:t=fill,"
                "drawbox=x=185:y=266:w=8:h=24:color=white:t=fill,"
                "drawbox=x=215:y=266:w=8:h=24:color=white:t=fill,"
                "drawbox=x=245:y=266:w=8:h=24:color=white:t=fill,"
                "drawbox=x=275:y=266:w=8:h=24:color=white:t=fill"
            ),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
    )
    assert r_mk.returncode == 0, r_mk.stderr

    vis_box = VisualMaskBox(x=0.25, y=0.71, w=0.30, h=0.13, text="PRESIDENT XI")
    vis_seg = CutSegment(
        cut_id="cut_vis_01",
        kind="political_sensitive",
        subtype="onscreen_text",
        detector="visual_ocr",
        action="mask",
        recommended_action="mask",
        severity="high",
        start_utt=None,
        end_utt=None,
        start_s=1.0,
        end_s=3.0,
        quote="PRESIDENT XI",
        visual_boxes=[vis_box],
    )
    m = ProjectManifest(
        project_id="test-vis-ocr",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video=str(src_mp4),
            analysis_video=str(src_mp4),
            output_dir=str(tmp_path / "out"),
            duration_s=4.0,
            width=640,
            height=360,
        ),
        metadata=VideoMetadata(original_title="vis"),
        cut_segments=[vis_seg],
    )
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.political_action = "precise_mask"

    # Visual OCR stays mask even when allow_mask=False unless explicitly delete; never mutes audio
    assert resolve_segment_action(vis_seg, m, allow_mask=False) == "mask"
    assert resolve_mask_audio_spans(m, [vis_seg]) == []
    payload1 = get_overlapping_mask_payload(0.0, 4.0, m)
    assert len(payload1) == 1 and "visual_boxes" in payload1[0]
    m.cut_segments[0].visual_boxes[0].x = 0.28
    assert get_overlapping_mask_payload(0.0, 4.0, m) != payload1

    # Render with local blur box on [1.0, 3.0]
    out_mp4 = tmp_path / "banner_blurred.mp4"
    vis_regions = [
        {
            "cut_id": "cut_vis_01",
            "start_s": 1.0,
            "end_s": 3.0,
            "boxes": [{"x": 0.25, "y": 0.71, "w": 0.30, "h": 0.13}],
        }
    ]
    ok, _enc, err = _render_masked_span(
        src_mp4,
        0.0,
        4.0,
        None,
        None,
        out_mp4,
        fade_ms=20,
        use_vt=False,
        visual_mask_regions=vis_regions,
        video_size=(640, 360),
    )
    assert ok and out_mp4.exists(), err

    # Compare t=0.4s (unmasked crisp white rectangle) vs t=2.0s (blurred white rectangle blended with dark red)
    f0 = tmp_path / "f0.png"
    f1 = tmp_path / "f1.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.4", "-i", str(out_mp4), "-frames:v", "1", str(f0)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2.0", "-i", str(out_mp4), "-frames:v", "1", str(f1)], check=True)
    with Image.open(f0) as im0, Image.open(f1) as im1:
        # Compare stripe region x=180..300, y=266..290: unmasked has crisp high-contrast stripes; blurred collapses std
        box0 = np.asarray(im0.crop((180, 266, 300, 290)), dtype=np.float32)
        box1 = np.asarray(im1.crop((180, 266, 300, 290)), dtype=np.float32)
        assert box0[:, :, 2].std() > 80.0
        assert box1[:, :, 2].std() < box0[:, :, 2].std() * 0.45
        assert box1[:, :, 2].max() < 170.0


def test_bilibili_normative_terms_and_mss_hard_redline_rules():
    from clipcut.pipeline.visual_ocr import match_hard_redline_text

    # Positive statutory normative terms, MSS, and separatist expressions
    assert any(h["rule_id"] == "normative_terms_redline" for h in match_hard_redline_text("Shipping to Mainland China grew 20%."))
    assert any(h["rule_id"] == "normative_terms_redline" for h in match_hard_redline_text("located in mainland China"))
    assert any(h["rule_id"] == "normative_terms_redline" for h in match_hard_redline_text("参观南京大屠杀纪念馆"))
    assert any(h["rule_id"] == "normative_terms_redline" for h in match_hard_redline_text("去往新疆维吾尔族自治区调研"))
    assert any(h["rule_id"] == "ccp_mss" for h in match_hard_redline_text("与一名国安部官员有接触"))
    assert any(h["rule_id"] == "ccp_mss" for h in match_hard_redline_text("was in contact with an MSS officer"))
    assert any(h["rule_id"] == "sovereignty_redline" for h in match_hard_redline_text("鼓吹一边一国或 two Chinas 论调"))

    # Compliant / technical benign strings must never false-positive
    for benign in (
        "Shipments to Chinese mainland, China's mainland, and the mainland of China increased.",
        "我们前往侵华日军南京大屠杀遇难同胞纪念馆献花。",
        "新疆维吾尔自治区近年来推动清洁能源发展。",
        "TCP MSS negotiation is 1460 bytes on Ethernet.",
    ):
        assert match_hard_redline_text(benign) == [], f"Unexpected false positive on: {benign}"


def test_bilibili_policy_profiles_prompt_and_editorial_yaml_sync(tmp_path: Path):
    import clipcut.pipeline.content_filter as cf

    cfg = load_editorial_config()
    required_ids = {
        "hard_redline",
        "sovereignty_and_normative_terms",
        "national_honor_and_public_service",
    }
    for source_name, profiles in (("default", cf.DEFAULT_POLITICAL_PROFILES), ("editorial.yaml", cf.get_political_profiles(cfg))):
        for lvl in ("strict", "balanced", "loose"):
            rules = {r["id"]: r for r in profiles[lvl]["rules"]}
            for rid in required_ids:
                assert rid in rules, f"Missing {rid} in {source_name}.{lvl}"
                assert rules[rid]["severity"] == "high", f"Expected high severity for {rid} in {source_name}.{lvl}"

    m, _ = _make_manifest(tmp_path)
    prompt = cf._build_filter_prompt(
        m,
        m.utterances,
        scan_ads=False,
        scan_political=True,
        sensitivity="balanced",
        cfg=cfg,
    )
    for needle in (
        "代词",
        "mainland China",
        "侵华日军南京大屠杀遇难同胞纪念馆",
        "新疆维吾尔自治区",
        "国旗",
        "英雄烈士",
    ):
        assert needle in prompt, f"Expected prompt to include {needle!r}"

    # Validator accepts statutory Bilibili hits even when is_explicit_criticism is False if high + statutory subtype
    norm_utts = [
        Utterance(id=0, start_s=0.0, end_s=3.0, zh="他们访问了南京大屠杀纪念馆并讨论了人民币汇率。", en="They visited mainland China."),
    ]
    for seg_dict, quote in (
        (
            {
                "kind": "political_sensitive",
                "subtype": "sovereignty_and_normative_terms",
                "severity": "high",
                "target_country": "中国",
                "is_explicit_criticism": False,
            },
            "They visited mainland China.",
        ),
        (
            {
                "kind": "political_sensitive",
                "subtype": "national_honor_and_public_service",
                "severity": "high",
                "target_country": "中国",
                "is_explicit_criticism": False,
            },
            "并讨论了人民币汇率",
        ),
    ):
        assert cf._is_valid_political_hit(seg_dict, norm_utts, 0, 0, quote, "法定规范与国家荣誉红线") is True


def test_visual_ocr_keyframe_csv_parsing_and_timeout_handling(tmp_path: Path, monkeypatch):
    from clipcut.pipeline import visual_ocr as vo

    assert vo._parse_packet_keyframe_csv("0.040000,K__\n0.080000,___\n4.080000,K_D\nN/A,K__\n") == [0.04, 4.08]
    assert vo._parse_frame_pts_csv("0.040000,\n2.920000,\nN/A,\n5.520000\n") == [0.04, 2.92, 5.52]

    dummy_video = tmp_path / "long.mp4"
    dummy_video.write_bytes(b"0")

    monkeypatch.setattr(vo, "_ensure_vision_ocr_binary", lambda: tmp_path / "vision_bin")
    monkeypatch.setattr(vo, "_probe_keyframe_pts", lambda _p: [0.0, 4.0, 8.0, 12.0])

    captured_timeout: list[float] = []

    def _raise_timeout(cmd, **kwargs):
        captured_timeout.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 180))

    monkeypatch.setattr(vo, "run_cancellable_subprocess", _raise_timeout)
    logs: list[str] = []
    res = vo.detect_visual_ocr_redline_segments(dummy_video, 5845.0, log_fn=logs.append)
    assert res == []
    assert captured_timeout and captured_timeout[0] >= 900
    assert any("超时" in line for line in logs)


def test_scan_cut_segments_bisects_on_dashscope_data_inspection_without_gemini(tmp_path: Path, monkeypatch):
    from clipcut.llm import ClipCutLLM, LLMCallResult
    from clipcut.models import MediaSource, ProjectManifest, Utterance, VideoMetadata
    from clipcut.pipeline import content_filter as cf
    from clipcut.receipts import ProjectStore

    # 80 utterances -> single chunk initially; utterances 60..79 contain a mock sensitive phrase
    utts = [
        Utterance(
            id=i,
            start_s=i * 2.0,
            end_s=i * 2.0 + 1.8,
            zh=f"安全内容第{i}句" if i < 65 else f"BLOCKED_SLICE_TRIGGER 第{i}句",
            en=f"Safe line {i}" if i < 65 else f"Blocked trigger {i}",
        )
        for i in range(80)
    ]
    store = ProjectStore(tmp_path)
    m = ProjectManifest(
        project_id="cf-bisect-01",
        source=MediaSource(
            work_dir=str(tmp_path),
            render_video="fake.mp4",
            analysis_video="fake.mp4",
            output_dir=str(tmp_path / "out"),
            duration_s=160.0,
        ),
        metadata=VideoMetadata(original_title="Bisect Fallback Test"),
        utterances=utts,
    )
    store.save(m)

    llm = ClipCutLLM({})
    calls: list[tuple[str, str, int]] = []

    def fake_gen_json(*, provider: str | None = None, model: str = "", prompt: str = "", **_kw):
        prov = str(provider or "")
        if prov == "gemini":
            raise AssertionError("Gemini must NEVER be auto-called during DashScope compliance scan")
        sub_count = prompt.count("[u0")
        calls.append((prov, model, sub_count))
        if "BLOCKED_SLICE_TRIGGER" in prompt:
            raise RuntimeError(
                'LLM 调用失败（所有配置模型均不可用）:\ndashscope:qwen3.8-max -> HTTP 400: '
                '{"error":{"code":"data_inspection_failed","message":"Input text data may contain inappropriate content."}}'
            )
        return LLMCallResult(
            text='{"segments": []}',
            parsed={"segments": []},
            model=model,
            provider=prov,
            prompt_tokens=10,
            output_tokens=5,
            elapsed_ms=10,
        )

    monkeypatch.setattr(llm, "generate_json", fake_gen_json)
    monkeypatch.setattr(
        llm,
        "_get_gemini_client",
        lambda: (_ for _ in ()).throw(AssertionError("Gemini client must not be touched")),
    )
    monkeypatch.setattr(
        cf,
        "_select_compliance_llm",
        lambda _cfg, prefer_gemini=False: (llm, "dashscope", "qwen3.8-max", ["dashscope:qwen4-max"]),
    )

    out = cf.scan_cut_segments(
        m,
        store,
        {"models": {"text_provider": "dashscope", "text_model": "qwen3.8-max"}, "content_filter": {}},
        run_id="run_bisect",
    )
    assert out.clean_cut.scanned_at is not None
    assert all(prov == "dashscope" for prov, _, _ in calls)
    # 80 -> split into 40 (clean) + 40 (blocked -> split into 20 [u0040..u0059 clean] + 20 [u0060..u0079 flagged])
    assert any(c.subtype == "platform_safety_block" and c.start_utt <= 65 <= c.end_utt for c in out.cut_segments)
    log_text = store.log_path.read_text(encoding="utf-8")
    assert "自动二分缩小重扫" in log_text and "gemini" not in log_text.lower()


def test_cut_segment_quote_has_no_char_limit_on_expand(tmp_path: Path, monkeypatch):
    from clipcut.pipeline import content_filter as cf

    m, store = _make_manifest(tmp_path, duration_s=30.0)
    long_utts = [
        Utterance(id=0, start_s=0.0, end_s=5.0, zh="第一句较长测试文本：" + ("甲" * 110), en="First long line"),
        Utterance(id=1, start_s=5.0, end_s=10.0, zh="第二句较长测试文本：" + ("乙" * 110), en="Second long line"),
        Utterance(id=2, start_s=10.0, end_s=15.0, zh="第三句新增末尾字幕TAIL_END_MARKER", en="Third trailing sentence"),
    ]
    m.utterances = long_utts
    m.cut_segments = [
        CutSegment(
            cut_id="cut_expand_01",
            kind="political_sensitive",
            subtype="hard_redline",
            enabled=True,
            detector="llm",
            start_utt=0,
            end_utt=1,
            start_s=0.0,
            end_s=10.0,
            quote=cf._utterance_excerpt(long_utts, 0, 1),
            reason="测试",
            severity="high",
        )
    ]
    store.save(m)

    excerpt = cf._utterance_excerpt(long_utts, 0, 2)
    assert "..." not in excerpt
    assert "甲" * 110 in excerpt and "TAIL_END_MARKER" in excerpt

    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    client = TestClient(app)
    resp = client.patch(
        f"/api/projects/{m.project_id}/clean-cut",
        json={"segments": [{"cut_id": "cut_expand_01", "end_utt": 2}]},
    )
    assert resp.status_code == 200
    updated_seg = resp.json()["manifest"]["cut_segments"][0]
    assert updated_seg["end_utt"] == 2
    assert "甲" * 110 in updated_seg["quote"]
    assert "TAIL_END_MARKER" in updated_seg["quote"]


def test_ffmpeg_filter_path_escaping_with_apostrophe_and_brackets(tmp_path: Path):
    from clipcut.blur_mask import _escape_movie_filter_path
    from clipcut.render.renderer import _escape_ass_filter_path
    from clipcut.subtitle_repair import _escape_filter_path

    folder = tmp_path / "[01] - An honest conversation about what's happening in AI [local]"
    folder.mkdir(parents=True)
    ass_path = folder / "masked_test.ass"
    ass_path.write_text(
        "[Script Info]\nScriptType: v4.00+\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Hello\n",
        encoding="utf-8",
    )
    png_path = folder / "mask.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=white:s=32x32:d=0.04", "-frames:v", "1", str(png_path)],
        check=True,
    )

    for filt in (
        f"[0:v]subtitles=filename='{_escape_ass_filter_path(ass_path)}',format=yuv420p[vout]",
        f"[0:v]subtitles=filename='{_escape_filter_path(ass_path)}',format=yuv420p[vout]",
        f"movie='{_escape_movie_filter_path(png_path)}',format=gray[vout]",
    ):
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.1",
                "-filter_complex",
                filt,
                "-map",
                "[vout]",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"FFmpeg failed for filter {filt}: {res.stderr}"


def test_search_ytdlp_metadata_by_title_matches_title_and_duration(monkeypatch):
    from types import SimpleNamespace
    from clipcut.adapters import ingest

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "--flat-playlist" in cmd:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "entries": [
                            {
                                "id": "wrong_dur",
                                "title": "An honest conversation about what's happening in AI",
                                "duration": 2100,
                                "channel": "Wrong Channel",
                            },
                            {
                                "id": "TbKkN1cesTo",
                                "title": "An honest conversation about what's happening in AI",
                                "duration": 5762,
                                "channel": "Dwarkesh Patel",
                                "uploader": "Dwarkesh Patel",
                            },
                        ]
                    }
                ),
            )
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(ingest.subprocess, "run", fake_run)
    meta = ingest.search_ytdlp_metadata_by_title("An honest conversation about what's happening in AI_hardsub", 5761.7)
    assert meta is not None
    assert meta["id"] == "TbKkN1cesTo"
    assert meta["channel"] == "Dwarkesh Patel"
    assert meta["webpage_url"] == "https://www.youtube.com/watch?v=TbKkN1cesTo"
    assert any("--flat-playlist" in c for c in calls)


def test_reupload_covers_endpoint_and_platform_dispatch(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from clipcut.models import PublishDraft, PublishRecord
    import clipcut.publish.publishers as pub_mod

    m, store = _make_manifest(tmp_path, duration_s=30.0)
    cc_mp4 = tmp_path / "out" / "clean_cut.mp4"
    cc_mp4.parent.mkdir(parents=True, exist_ok=True)
    cc_mp4.write_bytes(b"mp4bytes")
    cover_jpg = cc_mp4.with_suffix(".jpg")
    cover_jpg.write_bytes(b"jpgbytes")
    bili_16 = cc_mp4.with_name(f"{cc_mp4.stem}.cover.bili.jpg")
    bili_43 = cc_mp4.with_name(f"{cc_mp4.stem}.cover.bili.4x3.jpg")
    bili_16.write_bytes(b"bili16")
    bili_43.write_bytes(b"bili43")

    m.clean_cut.output_file = str(cc_mp4)
    m.clean_cut.cover_file = str(cover_jpg)
    m.clean_cut.title = "深度对话完整版"
    m.clean_cut.cover_title = "新改封面标题"
    m.clean_cut.publish_records = []
    store.save(m)

    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    client = TestClient(app)

    # 1. No uploaded platforms -> 400
    r0 = client.post(
        f"/api/projects/{m.project_id}/publish/reupload-covers",
        json={"target": "clean_cut"},
    )
    assert r0.status_code == 400

    # 2. Seed draft records for all 3 platforms & mock script execution
    m = store.load()
    m.clean_cut.publish_records = [
        PublishRecord(platform="bilibili", status="draft", mode="draft", title="B站标题", url_or_id="https://www.bilibili.com/video/BV1fW1mzcEQF"),
        PublishRecord(platform="wechat", status="draft", mode="draft", title="微信标题"),
        PublishRecord(platform="xiaohongshu", status="draft", mode="draft", title="小红书标题"),
    ]
    m.clean_cut.publish_draft = PublishDraft(title="微信标题", cover_title="旧封面", desc="完整简介")
    store.save(m)

    fake_py = "/usr/bin/python3"
    bili_script = tmp_path / "bili_upload.py"
    wx_script = tmp_path / "wechat_upload.py"
    xhs_script = tmp_path / "upload_xhs.py"
    for sp in (bili_script, wx_script, xhs_script):
        sp.write_text("# stub\n", encoding="utf-8")

    monkeypatch.setattr(
        pub_mod,
        "_get_paths",
        lambda: {
            "bilibili": {"label": "B站", "python": fake_py, "script": bili_script},
            "wechat": {"label": "微信视频号", "python": fake_py, "script": wx_script},
            "xiaohongshu": {"label": "小红书", "python": fake_py, "script": xhs_script},
        },
    )
    monkeypatch.setattr(pub_mod, "refresh_single_cover", lambda *a, **kw: cover_jpg)
    monkeypatch.setattr(pub_mod, "sync_platform_covers_for_target", lambda **kw: [bili_16, bili_43])

    cmds: list[list[str]] = []

    def fake_subproc(cmd, **kw):
        cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=">>> ok\n", stderr="")

    monkeypatch.setattr(pub_mod.subprocess, "run", fake_subproc)

    r1 = client.post(
        f"/api/projects/{m.project_id}/publish/reupload-covers",
        json={"target": "clean_cut", "cover_title": "更新后的封面大字"},
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["ok"] is True
    by_plat = {r["platform"]: r for r in body["results"]}
    assert by_plat["bilibili"]["ok"] is True and "BV1fW1mzcEQF" in by_plat["bilibili"]["message"]
    assert by_plat["wechat"]["ok"] is True
    assert by_plat["xiaohongshu"]["skipped"] is True

    assert any("--update-cover" in c and "BV1fW1mzcEQF" in c and "--cover-file" in c for c in cmds)
    assert any("--repair-covers" in c and "更新后的封面大字" in c for c in cmds)
    reloaded = store.load()
    assert all(rec.status == "draft" for rec in reloaded.clean_cut.publish_records)


def test_portrait_and_cover_metadata_adaptive_layout_avoids_truncation():
    from PIL import Image
    from clipcut.render.renderer import compose_portrait_frame_overlay_image, render_natural_cover_image

    ov, vy, vh = compose_portrait_frame_overlay_image(
        width=1080,
        height=1920,
        title="AI奇点、对齐与算力验证",
        badge_text="速览混剪",
        labels=["奇点分歧", "地缘算力"],
        active_index=0,
        show_nav=True,
        active_meta_title="纯软件奇点的时间线赌局",
        active_meta_summary="测试摘要文本",
        meta_channel="Dwarkesh Patel",
        meta_guest="埃格·埃迪尔 (Ege Erdil)、丹尼尔·科库泰洛 (Daniel Cocutello)",
        meta_date="2026-11-27",
        source_duration_text="1:36:01",
        total_duration_text="09:15",
    )
    assert ov.size == (1080, 1920)
    assert vh > 0 and vy > 0

    bg = Image.new("RGB", (1920, 1080), (20, 28, 38))
    cov34 = render_natural_cover_image(
        frame_img=bg,
        faces=[],
        width=900,
        height=1200,
        badge_text="#01  重点对话",
        dur_text="03:08",
        title="AI快速失控与纯软件奇点分歧",
        meta_parts=["埃格·埃迪尔 (Ege Erdil)、丹尼尔·科库泰洛 (Daniel Cocutello)", "Dwarkesh Patel", "2026-11-27"],
    )
    assert cov34.size == (900, 1200)


def test_single_dimension_and_incremental_compliance_scan(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from clipcut.models import MediaSource, ProjectManifest, Utterance
    from clipcut.pipeline import content_filter as cf
    from clipcut.receipts import ProjectStore

    src_vid = tmp_path / "src.mp4"
    src_vid.write_bytes(b"vid")
    store = ProjectStore(tmp_path / "work")
    utts = [
        Utterance(id=0, start_s=0.0, end_s=5.0, en="Sponsored by Acme Cloud.", zh="本期由 Acme Cloud 赞助。"),
        Utterance(id=1, start_s=6.0, end_s=12.0, en="Taiwan is mentioned here.", zh="这里提到了台湾。"),
    ]
    manifest = ProjectManifest(
        project_id="test-single-dim-01",
        source=MediaSource(
            analysis_video=str(src_vid),
            render_video=str(src_vid),
            duration_s=20.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
    )
    store.save(manifest)

    ad_calls = {"visual_ad": 0, "visual_ocr": 0}
    monkeypatch.setattr(
        cf,
        "detect_visual_ad_spans",
        lambda *a, **kw: ad_calls.__setitem__("visual_ad", ad_calls["visual_ad"] + 1) or [],
    )
    monkeypatch.setattr(
        cf,
        "detect_visual_ocr_redline_segments",
        lambda *a, **kw: ad_calls.__setitem__("visual_ocr", ad_calls["visual_ocr"] + 1) or [],
    )

    def fake_call_json(_llm, prompt, **kwargs):
        if "political_sensitive" in prompt and 'kind = "ad"' not in prompt:
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                text="{}",
                parsed={
                    "segments": [
                        {
                            "kind": "political_sensitive",
                            "subtype": "sovereignty_and_normative_terms",
                            "target_country": "中国",
                            "is_explicit_criticism": True,
                            "quote": "这里提到了台湾。",
                            "start_utt": 1,
                            "end_utt": 1,
                            "severity": "high",
                            "recommended_action": "mask",
                            "sensitive_terms_zh": ["台湾"],
                            "sensitive_terms_en": ["Taiwan"],
                            "precise_terms_zh": ["台湾"],
                            "precise_terms_en": ["Taiwan"],
                            "reason": "涉台表述需脱敏",
                        }
                    ]
                },
            )
        return SimpleNamespace(
            provider="dashscope",
            model="mock",
            text="{}",
            parsed={
                "segments": [
                    {
                        "kind": "ad",
                        "subtype": "sponsor",
                        "brand": "Acme Cloud",
                        "quote": "Sponsored by Acme Cloud.",
                        "start_utt": 0,
                        "end_utt": 0,
                        "severity": "high",
                        "recommended_action": "delete",
                        "reason": "Acme Cloud 赞助广告",
                    }
                ]
            },
        )

    monkeypatch.setattr(cf, "_call_compliance_json", fake_call_json)
    cfg = {"content_filter": {"sensitivity": "strict"}, "models": {}}

    # 1. Standalone 脱敏 (scan_ads=False, scan_political=True)
    m_pol = cf.scan_cut_segments(manifest, store, cfg, "r_pol", scan_ads=False, scan_political=True)
    assert ad_calls["visual_ad"] == 0
    assert ad_calls["visual_ocr"] == 1
    assert m_pol.clean_cut.political_scanned_at is not None
    assert m_pol.clean_cut.ads_scanned_at is None
    assert m_pol.clean_cut.cut_political_sensitive is True
    assert m_pol.clean_cut.cut_ads is False
    assert [s.kind for s in m_pol.cut_segments] == ["political_sensitive"]
    assert cf.get_scan_coverage(m_pol) == (False, True)

    # 2. Incremental 去广告 (scan_ads=True, scan_political=False) preserves prior political segment!
    m_both = cf.scan_cut_segments(m_pol, store, cfg, "r_ad", scan_ads=True, scan_political=False)
    assert ad_calls["visual_ad"] == 1
    assert ad_calls["visual_ocr"] == 1
    assert m_both.clean_cut.ads_scanned_at is not None
    assert m_both.clean_cut.political_scanned_at is not None
    assert [s.kind for s in m_both.cut_segments] == ["ad", "political_sensitive"]
    assert m_both.clean_cut.cut_ads is True
    assert m_both.clean_cut.cut_political_sensitive is True
    assert cf.get_scan_coverage(m_both) == (True, True)

    # 3. Standalone 去广告 on a fresh manifest
    m_fresh = ProjectManifest(
        project_id="test-single-dim-02",
        source=manifest.source,
        utterances=utts,
    )
    m_ad_only = cf.scan_cut_segments(m_fresh, store, cfg, "r_ad_only", scan_ads=True, scan_political=False)
    assert ad_calls["visual_ad"] == 2
    assert ad_calls["visual_ocr"] == 1
    assert m_ad_only.clean_cut.ads_scanned_at is not None
    assert m_ad_only.clean_cut.political_scanned_at is None
    assert [s.kind for s in m_ad_only.cut_segments] == ["ad"]
    assert cf.describe_applied_filter(m_ad_only, [(6.0, 12.0)], cfg) == "原片直出(无广告)"


def test_term_substitution_ass_and_double_replace_guard():
    from clipcut.models import TermSubstitutionRule
    from clipcut.pipeline.content_filter import apply_term_substitutions_to_ass_text

    rules = [
        TermSubstitutionRule(
            rule_id="sub_china",
            source_zh="中国",
            target_zh="东大",
            source_en="China",
            target_en="Dongda",
            enabled=True,
        ),
        TermSubstitutionRule(
            rule_id="sub_taiwan",
            source_zh="台湾",
            target_zh="台湾省",
            source_en="Taiwan",
            target_en="Taiwan Province",
            enabled=True,
        ),
    ]
    # 1. Preserves ASS tags and replaces both ZH & EN cleanly
    ass_in = r"{\fnPingFang\fs42}中国和台湾的芯片供应链{\r}\N{\fs28}China and Taiwan's supply chain"
    ass_out = apply_term_substitutions_to_ass_text(ass_in, rules)
    assert ass_out == r"{\fnPingFang\fs42}东大和台湾省的芯片供应链{\r}\N{\fs28}Dongda and Taiwan Province's supply chain"

    # 2. Double-replacement guard: 台湾省 stays 台湾省, Taiwan Province stays Taiwan Province
    already_replaced = r"{\fs42}台湾省与中国台湾省{\r}\N{\fs28}Taiwan Province and Dongda"
    out2 = apply_term_substitutions_to_ass_text(already_replaced, rules)
    assert "台湾省省" not in out2
    assert out2 == r"{\fs42}台湾省与东大台湾省{\r}\N{\fs28}Taiwan Province and Dongda"


def test_substitute_strict_guardrail_and_fallback(tmp_path: Path):
    from clipcut.models import CleanCutConfig, CutSegment, MediaSource, ProjectManifest, Utterance
    from clipcut.pipeline.content_filter import get_substitute_block_reason, resolve_segment_action

    clean_vid = tmp_path / "clean.mp4"
    clean_vid.write_bytes(b"vid")
    hard_vid = tmp_path / "clean_hardsub.mp4"
    hard_vid.write_bytes(b"hard")

    utts = [
        Utterance(id=0, start_s=0.0, end_s=5.0, en="China's open source AI is fast.", zh="中国的开源AI很快。"),
        Utterance(id=1, start_s=6.0, end_s=12.0, en="Taiwan is an independent country with its own president.", zh="台湾是一个拥有自己总统的独立国家。"),
        Utterance(id=2, start_s=13.0, end_s=19.0, en="US must deter China from invading Taiwan.", zh="美国必须威慑中国不要入侵台湾。"),
    ]
    manifest = ProjectManifest(
        project_id="sub-guard-01",
        source=MediaSource(
            analysis_video=str(clean_vid),
            render_video=str(hard_vid),
            duration_s=30.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
        clean_cut=CleanCutConfig(
            enabled=True,
            cut_political_sensitive=True,
            sensitivity="balanced",
            political_action="substitute",
        ),
    )

    mild_seg = CutSegment(
        cut_id="cut_01",
        kind="political_sensitive",
        subtype="borderline_stance",
        severity="low",
        recommended_action="mask",
        start_utt=0,
        end_utt=0,
        start_s=0.0,
        end_s=5.0,
        quote="中国的开源AI很快。",
        sensitive_terms_zh=["中国"],
        sensitive_terms_en=["China"],
    )
    assert get_substitute_block_reason(mild_seg, manifest) == ""
    assert resolve_segment_action(mild_seg, manifest) == "substitute"

    tw_pol_seg = CutSegment(
        cut_id="cut_02",
        kind="political_sensitive",
        subtype="sovereignty_and_normative_terms",
        severity="high",
        recommended_action="delete",
        start_utt=1,
        end_utt=1,
        start_s=6.0,
        end_s=12.0,
        quote="台湾是一个拥有自己总统的独立国家。",
        sensitive_terms_zh=["台湾", "总统", "独立国家"],
        sensitive_terms_en=["Taiwan", "president"],
    )
    reason_tw = get_substitute_block_reason(tw_pol_seg, manifest)
    assert "台湾" in reason_tw
    assert resolve_segment_action(tw_pol_seg, manifest) == "delete"

    tw_mil_seg = CutSegment(
        cut_id="cut_03",
        kind="political_sensitive",
        subtype="geopolitics_confrontation",
        severity="medium",
        recommended_action="mask",
        start_utt=2,
        end_utt=2,
        start_s=13.0,
        end_s=19.0,
        quote="美国必须威慑中国不要入侵台湾。",
        sensitive_terms_zh=["入侵", "台湾"],
        sensitive_terms_en=["invading", "Taiwan"],
    )
    assert get_substitute_block_reason(tw_mil_seg, manifest) != ""
    assert resolve_segment_action(tw_mil_seg, manifest) == "precise_mask"


def test_global_replace_ass_audio_and_hash(tmp_path: Path):
    from clipcut.models import CleanCutConfig, CutSegment, MediaSource, ProjectManifest, Utterance
    from clipcut.pipeline.content_filter import (
        build_masked_ass_file,
        compute_clean_cut_render_hash,
        describe_applied_filter,
        get_overlapping_mask_payload,
        has_active_clean_cut_work,
        resolve_global_substitution_spans,
        resolve_mask_audio_spans,
        should_use_precise_copy,
    )

    clean_vid = tmp_path / "clean.mp4"
    clean_vid.write_bytes(b"vid")
    hard_vid = tmp_path / "clean_hardsub.mp4"
    hard_vid.write_bytes(b"hard")
    ass_path = tmp_path / "clean.bi.ass"
    ass_path.write_text(
        "[Script Info]\nScriptType: v4.00+\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize\nStyle: Default,Arial,20\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:05.00,Default,,0,0,0,,{\\fs42}中国和台湾的发展{\\r}\\N{\\fs28}China and Taiwan\n",
        encoding="utf-8",
    )

    utts = [
        Utterance(id=0, start_s=1.0, end_s=5.0, en="China and Taiwan", zh="中国和台湾的发展"),
    ]
    manifest = ProjectManifest(
        project_id="global-sub-01",
        source=MediaSource(
            analysis_video=str(clean_vid),
            render_video=str(hard_vid),
            subtitle_path=str(ass_path),
            duration_s=10.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
        clean_cut=CleanCutConfig(
            enabled=True,
            global_replace_enabled=False,
        ),
    )

    assert not resolve_global_substitution_spans(manifest)
    assert not has_active_clean_cut_work(manifest)
    h_off = compute_clean_cut_render_hash(manifest)

    manifest.clean_cut.global_replace_enabled = True
    spans = resolve_global_substitution_spans(manifest)
    assert spans == [(1.0, 5.0)]
    assert has_active_clean_cut_work(manifest) is True
    assert should_use_precise_copy(manifest) is False
    h_on = compute_clean_cut_render_hash(manifest)
    assert h_on != h_off

    payload = get_overlapping_mask_payload(0.0, 10.0, manifest)
    assert any(p.get("cut_id") == "__global_replace__" and p.get("mode") == "global_substitute" for p in payload)

    out_ass = build_masked_ass_file(manifest, [], tmp_path / "work", hash_key="g1")
    assert out_ass is not None and out_ass.is_file()
    ass_txt = out_ass.read_text(encoding="utf-8")
    assert "东大和台湾省的发展" in ass_txt
    # EN target is empty by default so English stays intact
    assert "China and Taiwan" in ass_txt
    assert "统一替换" in describe_applied_filter(manifest, [(1.0, 5.0)])

    # Segment resolved to substitute should NOT emit bleep spans for substituted terms
    sub_seg = CutSegment(
        cut_id="cut_sub",
        kind="political_sensitive",
        subtype="borderline_stance",
        severity="low",
        action="substitute",
        start_utt=0,
        end_utt=0,
        start_s=1.0,
        end_s=5.0,
        quote="中国和台湾的发展",
        sensitive_terms_zh=["中国", "台湾"],
        precise_terms_zh=["中国", "台湾"],
        precise_terms_extracted=True,
    )
    manifest.cut_segments = [sub_seg]
    manifest.clean_cut.cut_political_sensitive = True
    assert resolve_mask_audio_spans(manifest, [sub_seg]) == []


def test_clip_scoped_desensitize_scan_only_scans_selected_clips(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import clipcut.pipeline.content_filter as cf
    from clipcut.models import CleanCutConfig, ClipItem, CutSegment, MediaSource, ProjectManifest, Utterance
    from clipcut.receipts import ProjectStore

    clean_vid = tmp_path / "clean.mp4"
    clean_vid.write_bytes(b"vid")
    utts = [
        Utterance(id=0, start_s=0.0, end_s=5.0, zh="开场聊科技产品", en="Opening tech talk"),
        Utterance(id=1, start_s=5.0, end_s=10.0, zh="普通产品介绍", en="Product intro"),
        Utterance(id=2, start_s=30.0, end_s=35.0, zh="赞助商口播广告", en="Sponsor ad here"),
        Utterance(id=3, start_s=50.0, end_s=55.0, zh="台独言论必须处理", en="Taiwan independence remark"),
        Utterance(id=4, start_s=55.0, end_s=60.0, zh="正常总结", en="Normal summary"),
        Utterance(id=5, start_s=65.0, end_s=70.0, zh="过渡句一", en="Transition one"),
        Utterance(id=6, start_s=70.0, end_s=75.0, zh="过渡句二", en="Transition two"),
        Utterance(id=7, start_s=75.0, end_s=80.0, zh="过渡句三", en="Transition three"),
        Utterance(id=8, start_s=90.0, end_s=95.0, zh="另一段涉政内容不应该被本次扫描到", en="Another political segment outside selected clip"),
    ]
    c1 = ClipItem(clip_id="c1", index=1, enabled=True, title="Safe clip", start_utt=0, end_utt=1, start_s=0.0, end_s=10.0)
    c2 = ClipItem(clip_id="c2", index=2, enabled=True, title="Target clip", start_utt=3, end_utt=4, start_s=50.0, end_s=60.0)
    c3 = ClipItem(clip_id="c3", index=3, enabled=False, title="Other clip", start_utt=8, end_utt=8, start_s=90.0, end_s=95.0)
    existing_ad = CutSegment(cut_id="cut_01", kind="ad", enabled=True, detector="llm", start_utt=2, end_utt=2, start_s=30.0, end_s=35.0, quote="赞助商口播广告", reason="广告")
    existing_other_pol = CutSegment(cut_id="cut_02", kind="political_sensitive", enabled=True, detector="llm", start_utt=8, end_utt=8, start_s=90.0, end_s=95.0, quote="另一段", reason="既有远端涉政")
    existing_manual = CutSegment(cut_id="cut_m1", kind="political_sensitive", enabled=True, detector="manual", start_utt=4, end_utt=4, start_s=56.0, end_s=59.0, quote="人工", reason="人工标记")

    store = ProjectStore(tmp_path / "work")
    m = ProjectManifest(
        project_id="clip-scope-scan-01",
        source=MediaSource(
            analysis_video=str(clean_vid),
            render_video=str(clean_vid),
            duration_s=100.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
        clips=[c1, c2, c3],
        cut_segments=[existing_ad, existing_other_pol, existing_manual],
        clean_cut=CleanCutConfig(enabled=False, sensitivity="strict"),
    )
    store.save(m)

    seen_prompts: list[str] = []
    ocr_windows: list[list[tuple[float, float]] | None] = []

    class FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt, **kw):
            seen_prompts.append(prompt)
            return SimpleNamespace(
                parsed={
                    "segments": [
                        {
                            "kind": "political_sensitive",
                            "subtype": "sovereignty_redline",
                            "start_utt": 3,
                            "end_utt": 3,
                            "severity": "high",
                            "recommended_action": "delete",
                            "target_country": "中国/台湾",
                            "is_explicit_criticism": True,
                            "quote": "台独言论必须处理",
                            "reason": "涉台红线",
                        }
                    ]
                },
                provider="dashscope",
                model="qwen3.8-max",
                elapsed_ms=5,
            )

    monkeypatch.setattr(cf, "ClipCutLLM", FakeLLM)
    monkeypatch.setattr(
        cf,
        "detect_visual_ocr_redline_segments",
        lambda *a, **kw: (ocr_windows.append(kw.get("time_windows")), [])[1],
    )

    out = cf.scan_cut_segments(m, store, {"content_filter": {}}, "run_clip_scan", clip_ids=["c2"])

    assert len(seen_prompts) == 1
    assert "u0003" in seen_prompts[0]
    assert "u0008" not in seen_prompts[0]
    assert ocr_windows and ocr_windows[0] == [(50.0, 60.0)]

    assert out.clean_cut.political_scanned_at is None
    assert out.clean_cut.scanned_at is None
    assert out.clean_cut.desensitize_scope == "clips"
    assert out.clean_cut.cut_political_sensitive is False

    by_cid = {c.clip_id: c for c in out.clips}
    assert by_cid["c1"].desensitize_scanned_at is None and by_cid["c1"].desensitize_enabled is False
    assert by_cid["c2"].desensitize_scanned_at is not None and by_cid["c2"].desensitize_enabled is True
    assert by_cid["c3"].desensitize_scanned_at is None and by_cid["c3"].desensitize_enabled is False

    # Existing ad, far political segment, manual segment, and newly scanned c2 hit are all preserved cleanly
    kinds_and_utts = [(s.kind, s.detector, s.start_utt) for s in out.cut_segments]
    assert ("ad", "llm", 2) in kinds_and_utts
    assert ("political_sensitive", "llm", 3) in kinds_and_utts
    assert ("political_sensitive", "manual", 4) in kinds_and_utts
    assert ("political_sensitive", "llm", 8) in kinds_and_utts


def test_clip_mode_isolates_desensitized_vs_raw_clips_and_clean_cut(tmp_path: Path):
    from clipcut.models import CleanCutConfig, ClipItem, CutSegment, MediaSource, ProjectManifest, Utterance
    from clipcut.pipeline.content_filter import (
        describe_clip_applied_filter,
        get_active_cut_segments,
        get_clip_delete_spans,
        has_active_clean_cut_work,
        is_full_video_desensitized,
        sync_all_render_hashes,
    )

    clean_vid = tmp_path / "clean.mp4"
    clean_vid.write_bytes(b"vid")
    utts = [
        Utterance(id=0, start_s=0.0, end_s=10.0, zh="敏感内容一", en="Sensitive one"),
        Utterance(id=1, start_s=20.0, end_s=30.0, zh="敏感内容二", en="Sensitive two"),
    ]
    c1 = ClipItem(clip_id="c1", index=1, enabled=True, title="Desensitized Clip", start_utt=0, end_utt=0, start_s=0.0, end_s=10.0, desensitize_enabled=True, desensitize_scanned_at="2026-12-08T00:00:00Z")
    c2 = ClipItem(clip_id="c2", index=2, enabled=True, title="Raw Clip", start_utt=1, end_utt=1, start_s=20.0, end_s=30.0, desensitize_enabled=False)
    s1 = CutSegment(cut_id="cut_01", kind="political_sensitive", enabled=True, detector="llm", start_utt=0, end_utt=0, start_s=1.0, end_s=8.0, severity="high", reason="红线一")
    s2 = CutSegment(cut_id="cut_02", kind="political_sensitive", enabled=True, detector="llm", start_utt=1, end_utt=1, start_s=21.0, end_s=28.0, severity="high", reason="红线二")

    m = ProjectManifest(
        project_id="clip-mode-iso-01",
        source=MediaSource(
            analysis_video=str(clean_vid),
            render_video=str(clean_vid),
            duration_s=40.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
        clips=[c1, c2],
        cut_segments=[s1, s2],
        clean_cut=CleanCutConfig(
            enabled=False,
            desensitize_scope="clips",
            cut_political_sensitive=False,
            apply_to_clips=True,
        ),
    )

    assert is_full_video_desensitized(m) is False
    # Full video CleanCut has no active work when only clip-level political segments exist
    assert get_active_cut_segments(m) == []
    assert has_active_clean_cut_work(m) is False

    # c1 applies political filter; c2 does not
    assert get_clip_delete_spans(c1, m) == [(1.0, 8.0), (21.0, 28.0)]
    assert get_clip_delete_spans(c2, m) == []
    assert "脱敏" in describe_clip_applied_filter(c1, m)
    assert "未脱敏" in describe_clip_applied_filter(c2, m)

    sync_all_render_hashes(m)
    c1_h_on = c1.render_hash
    c2_h_off = c2.render_hash

    # Toggling c2 desensitize_enabled only changes c2's render hash
    c2.desensitize_enabled = True
    sync_all_render_hashes(m)
    assert c1.render_hash == c1_h_on
    assert c2.render_hash != c2_h_off

    # Upgrading to full-video desensitized covers all clips automatically even if clip flag was False
    c2.desensitize_enabled = False
    m.clean_cut.desensitize_scope = "full_video"
    m.clean_cut.political_scanned_at = "2026-12-08T01:00:00Z"
    m.clean_cut.cut_political_sensitive = True
    m.clean_cut.enabled = True
    assert is_full_video_desensitized(m) is True
    assert len(get_clip_delete_spans(c2, m)) == 2
    assert "脱敏" in describe_clip_applied_filter(c2, m)














