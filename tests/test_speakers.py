from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from clipcut.models import (
    ClipPlanConfig,
    MediaSource,
    ProjectManifest,
    SpeakerInfo,
    SpeakerTurn,
    Utterance,
)
from clipcut.pipeline import speakers as sp_mod
from clipcut.pipeline.analyze import run_analyze_stage
from clipcut.pipeline.verify_and_plan import run_verify_and_plan_stage
from clipcut.receipts import ProjectStore


def _make_manifest(tmp_path: Path, utts: list[Utterance]) -> tuple[ProjectManifest, ProjectStore]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    vid = tmp_path / "talk.mp4"
    vid.write_bytes(b"vid")
    work = tmp_path / "work"
    store = ProjectStore(work)
    dur = float(utts[-1].end_s) if utts else 60.0
    m = ProjectManifest(
        project_id="spk-test-01",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=dur,
            work_dir=str(work),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
        clip_plan=ClipPlanConfig(mode="by_speaker", speaker_min_seconds=20.0, merge_same_speaker_gap_s=8.0),
    )
    store.save(m)
    return m, store


def test_detect_speakers_single_and_chunked_roster_carryover(tmp_path: Path, monkeypatch):
    # 1. Single-pass detection
    utts_small = [
        Utterance(id=0, start_s=0.0, end_s=10.0, en="Welcome Roger.", zh="欢迎Roger。"),
        Utterance(id=1, start_s=10.5, end_s=40.0, en="China AI is moving fast.", zh="中国AI发展很快。"),
        Utterance(id=2, start_s=41.0, end_s=50.0, en="What about defense?", zh="防务方面呢？"),
    ]
    m1, store1 = _make_manifest(tmp_path / "s1", utts_small)

    class FakeLLM:
        def __init__(self, *a, **kw):
            self.calls = 0

        def generate_json(self, prompt: str, **kw):
            self.calls += 1
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=100,
                output_tokens=50,
                elapsed_ms=20,
                parsed={
                    "speakers": [
                        {"speaker_id": "SPK_01", "name": "Mark", "aliases": ["Host"], "role": "host", "sample_quote": "Welcome Roger."},
                        {"speaker_id": "SPK_02", "name": "Roger", "aliases": ["嘉宾Roger"], "role": "guest", "sample_quote": "China AI is moving fast."},
                    ],
                    "turns": [
                        {"turn_id": "T001", "speaker_id": "SPK_01", "start_utt": 0, "end_utt": 0, "title": "开场介绍", "summary": "欢迎嘉宾", "key_quote": "Welcome Roger.", "is_filler": True},
                        {"turn_id": "T002", "speaker_id": "SPK_02", "start_utt": 1, "end_utt": 1, "title": "谈AI发展速度", "summary": "分析AI进展", "key_quote": "China AI is moving fast.", "is_filler": False},
                        {"turn_id": "T003", "speaker_id": "SPK_01", "start_utt": 2, "end_utt": 2, "title": "追问防务", "summary": "提问防务", "key_quote": "What about defense?", "is_filler": False},
                    ],
                },
            )

    monkeypatch.setattr(sp_mod, "ClipCutLLM", FakeLLM)
    out1 = sp_mod.detect_speakers_and_turns(m1, store1, {"models": {}})
    assert len(out1.speakers) == 2
    assert out1.speakers[0].name == "Roger"  # sorted by total_duration_s descending (29.5s vs 19.0s)
    assert out1.utterances[1].speaker == "Roger"
    assert out1.utterances[2].speaker == "Mark"

    # 2. Chunked detection (>1200 utterances) with roster carryover
    utts_big = [
        Utterance(id=i, start_s=float(i * 2), end_s=float(i * 2 + 1.8), en=f"Line {i}.", zh=f"第{i}句。")
        for i in range(1300)
    ]
    m2, store2 = _make_manifest(tmp_path / "s2", utts_big)

    chunk_prompts: list[str] = []

    class ChunkedLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            chunk_prompts.append(prompt)
            if len(chunk_prompts) == 1:
                return SimpleNamespace(
                    provider="dashscope",
                    model="mock",
                    prompt_tokens=100,
                    output_tokens=50,
                    elapsed_ms=20,
                    parsed={
                        "speakers": [{"speaker_id": "SPK_A", "name": "Alice", "aliases": [], "role": "guest", "sample_quote": "Line 0."}],
                        "turns": [{"turn_id": "T1", "speaker_id": "SPK_A", "start_utt": 0, "end_utt": 899, "title": "上半场", "summary": "前半段", "is_filler": False}],
                    },
                )
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=100,
                output_tokens=50,
                elapsed_ms=20,
                parsed={
                    "speakers": [{"speaker_id": "SPK_OTHER", "name": "Alice", "aliases": [], "role": "guest"}],
                    "turns": [{"turn_id": "T2", "speaker_id": "SPK_OTHER", "start_utt": 870, "end_utt": 1299, "title": "下半场", "summary": "后半段", "is_filler": False}],
                },
            )

    monkeypatch.setattr(sp_mod, "ClipCutLLM", ChunkedLLM)
    out2 = sp_mod.detect_speakers_and_turns(m2, store2, {"models": {}})
    assert len(chunk_prompts) == 2
    assert "Alice" in chunk_prompts[1]
    assert len(out2.speakers) == 1
    assert out2.speakers[0].name == "Alice"
    assert out2.utterances[1299].speaker == "Alice"


def test_match_speaker_and_build_speaker_candidates(tmp_path: Path):
    sp_a = SpeakerInfo(speaker_id="SPK_01", name="Roger", aliases=["罗杰", "Guest Roger"], role="guest")
    sp_b = SpeakerInfo(speaker_id="SPK_02", name="Mark", aliases=["马克"], role="host")

    assert sp_mod.match_speaker(sp_a, []) is True
    assert sp_mod.match_speaker(sp_a, ["roger"]) is True
    assert sp_mod.match_speaker(sp_a, ["罗杰"]) is True
    assert sp_mod.match_speaker(sp_a, ["SPK_01"]) is True
    assert sp_mod.match_speaker(sp_a, ["Mark"]) is False

    utts = [
        Utterance(id=0, start_s=0.0, end_s=5.0, en="Intro.", zh="开场。", speaker="Mark"),
        Utterance(id=1, start_s=5.5, end_s=28.0, en="First point.", zh="第一点。", speaker="Roger"),
        Utterance(id=2, start_s=29.0, end_s=31.0, en="Right.", zh="对。", speaker="Mark"),
        Utterance(id=3, start_s=31.5, end_s=55.0, en="Second point.", zh="第二点。", speaker="Roger"),
        Utterance(id=4, start_s=56.0, end_s=85.0, en="Long rebuttal.", zh="长段回应。", speaker="Mark"),
        Utterance(id=5, start_s=86.0, end_s=115.0, en="Final view.", zh="最终观点。", speaker="Roger"),
        Utterance(id=6, start_s=116.0, end_s=124.0, en="Short closing.", zh="简短结束。", speaker="Roger"),
    ]
    m, _ = _make_manifest(tmp_path, utts)
    m.speakers = [sp_a, sp_b]
    m.speaker_turns = [
        SpeakerTurn(turn_id="T001", speaker_id="SPK_02", speaker_name="Mark", start_utt=0, end_utt=0, start_s=0.0, end_s=5.0, title="开场", is_filler=True),
        SpeakerTurn(turn_id="T002", speaker_id="SPK_01", speaker_name="Roger", start_utt=1, end_utt=1, start_s=5.5, end_s=28.0, title="论点一", is_filler=False),
        SpeakerTurn(turn_id="T003", speaker_id="SPK_02", speaker_name="Mark", start_utt=2, end_utt=2, start_s=29.0, end_s=31.0, title="附和", is_filler=True),
        SpeakerTurn(turn_id="T004", speaker_id="SPK_01", speaker_name="Roger", start_utt=3, end_utt=3, start_s=31.5, end_s=55.0, title="论点二", is_filler=False),
        SpeakerTurn(turn_id="T005", speaker_id="SPK_02", speaker_name="Mark", start_utt=4, end_utt=4, start_s=56.0, end_s=85.0, title="长段追问", is_filler=False),
        SpeakerTurn(turn_id="T006", speaker_id="SPK_01", speaker_name="Roger", start_utt=5, end_utt=5, start_s=86.0, end_s=115.0, title="结论", is_filler=False),
        SpeakerTurn(turn_id="T007", speaker_id="SPK_01", speaker_name="Roger", start_utt=6, end_utt=6, start_s=116.0, end_s=124.0, title="短收尾", is_filler=False),
    ]

    # All speakers (no target_speakers): T001 filler excluded; T002+T004 coalesce across 2s filler T003,
    # T005 separates T004 and T006, and T006+T007 coalesce within 8s!
    m.clip_plan.target_speakers = []
    cands_all = sp_mod.build_speaker_candidates(m, {})
    assert [(c.speaker, c.start_utt, c.end_utt) for c in cands_all] == [
        ("Roger", 1, 3),
        ("Mark", 4, 4),
        ("Roger", 5, 6),
    ]

    # Target only Roger: T002 and T004 merge across 2s filler T003 (<=8s), but NOT across 29s non-filler T005!
    m.clip_plan.target_speakers = ["Roger"]
    cands_roger = sp_mod.build_speaker_candidates(m, {})
    assert [(c.speaker, c.start_utt, c.end_utt) for c in cands_roger] == [
        ("Roger", 1, 3),
        ("Roger", 5, 6),
    ]

    # High min_seconds fallback when target speaker has only shorter turns
    m.clip_plan.speaker_min_seconds = 100.0
    cands_fallback = sp_mod.build_speaker_candidates(m, {})
    assert len(cands_fallback) >= 1
    assert all(c.speaker == "Roger" for c in cands_fallback)


def test_speaker_analyze_verify_and_fast_switch(tmp_path: Path, monkeypatch):
    utts = [
        Utterance(id=0, start_s=0.0, end_s=25.0, en="First speaker point one.", zh="第一人发言一，", speaker="Alice"),
        Utterance(id=1, start_s=25.5, end_s=50.0, en="Second speaker rebuttal.", zh="第二人反驳。", speaker="Bob"),
        Utterance(id=2, start_s=51.0, end_s=78.0, en="First speaker point two.", zh="第一人发言二。", speaker="Alice"),
    ]
    m, store = _make_manifest(tmp_path, utts)
    m.speakers = [
        SpeakerInfo(speaker_id="SPK_01", name="Alice", role="guest", turn_count=2, utterance_count=2, total_duration_s=52.0),
        SpeakerInfo(speaker_id="SPK_02", name="Bob", role="host", turn_count=1, utterance_count=1, total_duration_s=24.5),
    ]
    m.speaker_turns = [
        SpeakerTurn(turn_id="T001", speaker_id="SPK_01", speaker_name="Alice", start_utt=0, end_utt=0, start_s=0.0, end_s=25.0, title="Alice观点一"),
        SpeakerTurn(turn_id="T002", speaker_id="SPK_02", speaker_name="Bob", start_utt=1, end_utt=1, start_s=25.5, end_s=50.0, title="Bob追问"),
        SpeakerTurn(turn_id="T003", speaker_id="SPK_01", speaker_name="Alice", start_utt=2, end_utt=2, start_s=51.0, end_s=78.0, title="Alice观点二"),
    ]
    m.clip_plan.target_speakers = ["Alice"]
    store.save(m)

    # Ensure zero LLM calls during analyze (since speakers & turns exist) and verify (skip_remix=True)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda manifest, *a, **kw: manifest,
    )
    m_an = run_analyze_stage(m, store, {"models": {}}, "run_spk")
    assert len(m_an.candidates) == 2
    assert all(c.speaker == "Alice" for c in m_an.candidates)

    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}, "clip_selection": {"default_selected_max": 1}}, "run_spk")
    # Note u0 ends with comma '，', but u1 belongs to Bob so bounded ensure_sentence_completeness MUST NOT expand u0 into u1!
    assert len(m_vp.clips) == 2
    assert all(c.enabled for c in m_vp.clips)  # default_selected_max=1 ignored in speaker mode
    assert m_vp.clips[0].start_utt == 0
    assert m_vp.clips[0].end_utt == 0
    assert m_vp.clips[0].speaker == "Alice"
    assert "Alice" in m_vp.compilation.title

    # Fast switch to Bob without LLM
    m_vp.clip_plan.target_speakers = ["Bob"]
    m_bob = sp_mod.apply_speaker_plan_fast(m_vp, store, {"models": {}}, "run_bob")
    assert len(m_bob.clips) == 1
    assert m_bob.clips[0].speaker == "Bob"
    assert "Bob" in m_bob.compilation.title
