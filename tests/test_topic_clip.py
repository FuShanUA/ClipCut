from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from clipcut.models import (
    ClipPlanConfig,
    MediaSource,
    ProjectManifest,
    Utterance,
)
from clipcut.pipeline import topic_clip as tc_mod
from clipcut.pipeline.analyze import run_analyze_stage
from clipcut.pipeline.verify_and_plan import run_verify_and_plan_stage
from clipcut.receipts import ProjectStore


def _make_topic_manifest(
    tmp_path: Path,
    utts: list[Utterance],
    *,
    topic_query: str,
    min_seconds: float = 30.0,
    include_context: bool = True,
    auto_splice: bool = True,
    splice_min_keep_s: float = 2.0,
) -> tuple[ProjectManifest, ProjectStore]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    vid = tmp_path / "podcast.mp4"
    vid.write_bytes(b"vid")
    work = tmp_path / "work"
    store = ProjectStore(work)
    dur = float(utts[-1].end_s) if utts else 100.0
    m = ProjectManifest(
        project_id="topic-test-01",
        source=MediaSource(
            analysis_video=str(vid),
            render_video=str(vid),
            duration_s=dur,
            work_dir=str(work),
            output_dir=str(tmp_path / "out"),
        ),
        utterances=utts,
        clip_plan=ClipPlanConfig(
            mode="by_topic",
            topic_query=topic_query,
            topic_min_seconds=min_seconds,
            topic_include_context=include_context,
            topic_auto_splice=auto_splice,
            topic_splice_min_keep_s=splice_min_keep_s,
        ),
    )
    store.save(m)
    return m, store


def test_topic_semantic_implicit_context_and_passing_mention_exclusion(tmp_path: Path, monkeypatch):
    utts = [
        Utterance(id=0, start_s=0.0, end_s=10.0, en="How do you model enterprise data?", zh="你们怎么给企业数据建模？"),
        Utterance(id=1, start_s=10.5, end_s=45.0, en="Ontology maps objects, actions, and permissions across the enterprise.", zh="本体把企业里的对象、动作和权限完整映射起来。"),
        Utterance(id=2, start_s=46.0, end_s=58.0, en="That semantic layer is why deployment succeeds.", zh="这层语义层才是落地成功的关键。"),
        Utterance(id=3, start_s=60.0, end_s=95.0, en="Like Palantir or Microsoft, many firms hire engineers.", zh="就像Palantir或微软那样，很多公司都招工程师，但今天我们主要聊咖啡文化。"),
    ]
    m, store = _make_topic_manifest(tmp_path, utts, topic_query="Palantir相关")
    m.primary_topics = ["Palantir"]  # must NOT suppress topic_focus clips!
    store.save(m)

    captured_prompts: list[str] = []

    class FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            captured_prompts.append(prompt)
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=200,
                output_tokens=120,
                elapsed_ms=30,
                parsed={
                    "parsed_query": {
                        "logic_type": "single",
                        "branches": ["Palantir及其核心产品与范式"],
                        "implicit_concepts": ["本体", "Ontology", "Foundry", "AIP", "FDE"],
                        "passing_mention_exclusion": "仅举例点名Palantir但实际讨论无关话题的片段",
                    },
                    "segments": [
                        {
                            "title": "企业级本体与语义层架构解析",
                            "title_en": "Enterprise Ontology and Semantic Layer",
                            "slug": "enterprise-ontology-semantic-layer",
                            "start_utt": 0,
                            "end_utt": 2,
                            "matched_topics": ["Palantir相关"],
                            "semantic_link": "虽未直接出现Palantir字样，但深度讨论Palantir核心范式Ontology本体与语义层",
                            "context_start_note": "包含主持人u0000的提问铺垫",
                            "context_end_note": "延伸至u0002关于语义层价值的完整收尾",
                            "hook": "你们怎么给企业数据建模？",
                            "summary": "从主持人提问切入，阐释本体与语义层如何驱动企业落地。",
                            "key_quote": "本体把企业里的对象、动作和权限完整映射起来。",
                            "reason": "核心语义关联Palantir本体架构且上下文完整",
                            "score": 9.1,
                        }
                    ],
                    "excluded_mentions": [
                        {
                            "start_utt": 3,
                            "end_utt": 3,
                            "title": "顺带提及Palantir和微软",
                            "reason": "仅在开场举例顺带点名Palantir，实际讨论的是办公室咖啡文化",
                        }
                    ],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", FakeLLM)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda manifest, *a, **kw: manifest,
    )

    m_an = run_analyze_stage(m, store, {"models": {}, "hot_topics": {"primary_topic_dedup": True}}, "r_tp1")
    assert len(captured_prompts) == 1
    assert "Palantir相关" in captured_prompts[0]
    assert len(m_an.candidates) == 1
    assert m_an.candidates[0].categories == ["topic_focus"]
    assert m_an.candidates[0].matched_topics == ["Palantir相关"]
    assert m_an.candidates[0].start_utt == 0
    assert m_an.candidates[0].end_utt == 2
    assert any(t.dropped_reason and "咖啡文化" in t.dropped_reason for t in m_an.topic_map)

    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}}, "r_tp1")
    assert len(m_vp.clips) == 1
    assert m_vp.clips[0].enabled is True
    assert m_vp.clips[0].matched_topics == ["Palantir相关"]
    assert "Palantir相关" in m_vp.compilation.title


def test_topic_conditional_union_and_chunked_carryover(tmp_path: Path, monkeypatch):
    # 1. Union query: "Palantir或数据治理技术相关"
    utts = [
        Utterance(id=0, start_s=0.0, end_s=35.0, en="Palantir Foundry helps defense logistics.", zh="Palantir Foundry 助力防务后勤。"),
        Utterance(id=1, start_s=36.0, end_s=72.0, en="Structured data lineage and metadata governance.", zh="结构化数据血缘与元数据治理至关重要。"),
    ]
    m1, store1 = _make_topic_manifest(tmp_path / "u1", utts, topic_query="Palantir或数据治理技术相关")

    class UnionLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=150,
                output_tokens=100,
                elapsed_ms=25,
                parsed={
                    "parsed_query": {
                        "logic_type": "or_union",
                        "branches": ["Palantir", "数据治理技术"],
                        "implicit_concepts": ["结构化数据", "数据血缘", "元数据", "本体"],
                        "passing_mention_exclusion": "排除未实质展开的顺带提及",
                    },
                    "segments": [
                        {
                            "title": "Palantir Foundry 防务实践",
                            "start_utt": 0,
                            "end_utt": 0,
                            "matched_topics": ["Palantir"],
                            "semantic_link": "直接讨论Palantir Foundry核心应用",
                            "score": 8.8,
                        },
                        {
                            "title": "结构化数据血缘与元数据治理",
                            "start_utt": 1,
                            "end_utt": 1,
                            "matched_topics": ["数据治理技术"],
                            "semantic_link": "探讨结构化数据血缘与元数据，属数据治理技术核心",
                            "score": 8.6,
                        },
                    ],
                    "excluded_mentions": [],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", UnionLLM)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda manifest, *a, **kw: manifest,
    )
    m1_an = run_analyze_stage(m1, store1, {"models": {}}, "r_union")
    m1_vp = run_verify_and_plan_stage(m1_an, store1, {"models": {}, "clip_selection": {"default_selected_max": 1}}, "r_union")
    # All topic clips stay enabled regardless of default_selected_max
    assert len(m1_vp.clips) == 2
    assert all(c.enabled for c in m1_vp.clips)
    assert m1_vp.clips[0].matched_topics == ["Palantir"]
    assert m1_vp.clips[1].matched_topics == ["数据治理技术"]

    # 2. Chunked long video (>1200 utterances) carrying parsed_query and merging overlap
    utts_big = [
        Utterance(id=i, start_s=float(i * 2), end_s=float(i * 2 + 1.8), en=f"Utterance {i}.", zh=f"第{i}句。")
        for i in range(1300)
    ]
    m2, store2 = _make_topic_manifest(tmp_path / "u2", utts_big, topic_query="Palantir股票相关", min_seconds=20.0)
    prompts_big: list[str] = []

    class ChunkedTopicLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            prompts_big.append(prompt)
            if len(prompts_big) == 1:
                return SimpleNamespace(
                    provider="dashscope",
                    model="mock",
                    prompt_tokens=100,
                    output_tokens=60,
                    elapsed_ms=20,
                    parsed={
                        "parsed_query": {
                            "logic_type": "and_conditional",
                            "branches": ["Palantir", "股票估值/股价/财报"],
                            "implicit_concepts": ["PLTR", "市销率", "自由现金流"],
                            "passing_mention_exclusion": "只谈产品不谈股票估值的段落排除",
                        },
                        "segments": [
                            {
                                "title": "PLTR 估值与自由现金流拆解",
                                "start_utt": 865,
                                "end_utt": 890,
                                "matched_topics": ["Palantir股票相关"],
                                "semantic_link": "跨分块边界讨论PLTR估值",
                            }
                        ],
                        "excluded_mentions": [],
                    },
                )
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=100,
                output_tokens=60,
                elapsed_ms=20,
                parsed={
                    "segments": [
                        {
                            "title": "PLTR 估值与自由现金流拆解（续）",
                            "start_utt": 885,
                            "end_utt": 905,
                            "matched_topics": ["Palantir股票相关"],
                            "semantic_link": "延续分析财报增速",
                        }
                    ],
                    "excluded_mentions": [],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", ChunkedTopicLLM)
    m2_an = run_analyze_stage(m2, store2, {"models": {}}, "r_big")
    assert len(prompts_big) == 2
    assert "and_conditional" in prompts_big[1]
    assert len(m2_an.candidates) == 1
    assert m2_an.candidates[0].start_utt == 865
    assert m2_an.candidates[0].end_utt == 905


def test_topic_mode_zero_matches_clean_exit(tmp_path: Path, monkeypatch):
    utts = [
        Utterance(id=0, start_s=0.0, end_s=20.0, en="Weather is sunny today.", zh="今天天气不错。"),
    ]
    m, store = _make_topic_manifest(tmp_path, utts, topic_query="Palantir股票相关")

    class EmptyLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=80,
                output_tokens=30,
                elapsed_ms=10,
                parsed={
                    "parsed_query": {"logic_type": "and_conditional", "branches": ["Palantir", "股票"]},
                    "segments": [],
                    "excluded_mentions": [],
                },
            )

    remix_called = {"n": 0}
    monkeypatch.setattr(tc_mod, "ClipCutLLM", EmptyLLM)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda *a, **kw: remix_called.__setitem__("n", remix_called["n"] + 1),
    )

    m_an = run_analyze_stage(m, store, {"models": {}}, "r_zero")
    assert m_an.candidates == []
    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}}, "r_zero")
    assert m_vp.clips == []
    assert remix_called["n"] == 0


def _qa_splice_llm(monkeypatch, captured: list[str]) -> None:
    """FakeLLM 返回「提问 -> 长时间跑题 -> 支撑论证 -> 正面回答」结构及其 keep/drop 句段。"""

    class FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            captured.append(prompt)
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=300,
                output_tokens=200,
                elapsed_ms=40,
                parsed={
                    "parsed_query": {"logic_type": "single", "branches": ["招聘标准"]},
                    "segments": [
                        {
                            "title": "Alex 正面回答招聘看什么",
                            "title_en": "Alex on what hiring really tests",
                            "slug": "alex-hiring-answer",
                            "start_utt": 0,
                            "end_utt": 4,
                            "matched_topics": ["招聘标准"],
                            "semantic_link": "整段围绕该问题的问答主线",
                            "keep_ranges": [
                                {"start_utt": 0, "end_utt": 0, "role": "question", "note": "员工提问原句"},
                                {"start_utt": 3, "end_utt": 3, "role": "support", "note": "支撑回答的论证"},
                                {"start_utt": 4, "end_utt": 4, "role": "answer", "note": "正面回答两句"},
                            ],
                            "dropped_ranges": [
                                {"start_utt": 1, "end_utt": 2, "role": "other", "note": "跑题去讲了公司早期历史"},
                            ],
                            "hook": "你面试时到底在看什么？",
                            "summary": "员工提问后 Alex 绕了几分钟，最后正面回答招聘判断标准。",
                            "key_quote": "我看的是他能不能自己找到问题。",
                            "reason": "问答主线完整",
                            "score": 9.0,
                        }
                    ],
                    "excluded_mentions": [],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", FakeLLM)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda manifest, *a, **kw: manifest,
    )


def _qa_utts() -> list[Utterance]:
    return [
        Utterance(id=0, start_s=0.0, end_s=8.0, en="What do you actually test for in interviews?", zh="你面试时到底在看什么？"),
        Utterance(id=1, start_s=8.0, end_s=60.0, en="Back in 2004 we started in a basement.", zh="2004 年我们在地下室起步，那时候……"),
        Utterance(id=2, start_s=60.0, end_s=120.0, en="And our product has won many awards.", zh="我们的产品拿过很多奖，客户遍布全球……"),
        Utterance(id=3, start_s=120.0, end_s=150.0, en="The real filter is whether they find the problem themselves.", zh="真正的筛子是这个人能不能自己找到问题。"),
        Utterance(id=4, start_s=150.0, end_s=165.0, en="So we test for problem finding, not answers.", zh="所以我们考的是找问题的能力，不是背答案。"),
    ]


def test_topic_auto_splice_stitches_question_and_answer(tmp_path: Path, monkeypatch):
    captured: list[str] = []
    m, store = _make_topic_manifest(tmp_path, _qa_utts(), topic_query="招聘标准相关")
    _qa_splice_llm(monkeypatch, captured)

    m_an = run_analyze_stage(m, store, {"models": {}}, "r_sp1")
    assert "keep_ranges" in captured[0]
    assert len(m_an.candidates) == 1
    cand = m_an.candidates[0]
    assert [r.role for r in cand.keep_ranges] == ["question", "support", "answer"]
    assert cand.dropped_ranges and "公司早期历史" in cand.dropped_ranges[0].note

    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}}, "r_sp1")
    assert len(m_vp.clips) == 1
    clip = m_vp.clips[0]
    sp = clip.splice_edit
    assert sp is not None and sp.enabled is True
    enabled = [s for s in sp.segments if s.enabled]
    disabled = [s for s in sp.segments if not s.enabled]
    assert len(enabled) == 2
    assert enabled[0].start_s == 0.0 and enabled[0].end_s == 8.0
    assert enabled[0].label == "提问"
    assert enabled[1].start_s == 120.0 and enabled[1].end_s == 165.0
    assert disabled and any("公司早期历史" in (s.label or "") for s in disabled)
    # 跑题的 112 秒被挖掉，成片只剩问答主线
    assert sum(s.end_s - s.start_s for s in enabled) == 53.0
    assert any("自动拼接" in n for n in clip.notes)
    assert any("挖除理由" in n for n in clip.notes)


def test_topic_auto_splice_disabled_keeps_continuous_range(tmp_path: Path, monkeypatch):
    captured: list[str] = []
    m, store = _make_topic_manifest(tmp_path, _qa_utts(), topic_query="招聘标准相关", auto_splice=False)
    _qa_splice_llm(monkeypatch, captured)

    m_an = run_analyze_stage(m, store, {"models": {}}, "r_sp2")
    assert "不启用自动拼接" in captured[0]
    assert m_an.candidates[0].keep_ranges == []

    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}}, "r_sp2")
    assert len(m_vp.clips) == 1
    assert m_vp.clips[0].splice_edit is None
    assert m_vp.clips[0].end_s == 165.0


def test_topic_remix_mode_collapses_to_single_stitched_clip(tmp_path: Path, monkeypatch):
    """按主题混剪：全片只围绕一个话题挑句，产物是一支拼接片，不产集锦与 Remix 卡片。"""
    captured: list[str] = []
    m, store = _make_topic_manifest(tmp_path, _qa_utts(), topic_query="招聘标准相关")
    m.clip_plan.mode = "by_topic_remix"
    store.save(m)

    class TwoSegLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            captured.append(prompt)
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=10,
                output_tokens=10,
                elapsed_ms=5,
                parsed={
                    "parsed_query": {"logic_type": "single", "branches": ["招聘标准"]},
                    "segments": [
                        {
                            "title": "提问与第一层回答",
                            "start_utt": 0,
                            "end_utt": 2,
                            "keep_ranges": [
                                {"start_utt": 0, "end_utt": 0, "role": "question", "note": "提问"},
                                {"start_utt": 2, "end_utt": 2, "role": "answer", "note": "第一层回答"},
                            ],
                            "dropped_ranges": [
                                {"start_utt": 1, "end_utt": 1, "role": "other", "note": "跑题讲公司历史"}
                            ],
                            "score": 8.5,
                        },
                        {
                            "title": "收尾的正面回答",
                            "start_utt": 3,
                            "end_utt": 4,
                            "keep_ranges": [
                                {"start_utt": 3, "end_utt": 4, "role": "answer", "note": "收尾回答"}
                            ],
                            "dropped_ranges": [],
                            "score": 8.0,
                        },
                    ],
                    "excluded_mentions": [],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", TwoSegLLM)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda manifest, *a, **kw: manifest,
    )

    m_an = run_analyze_stage(m, store, {"models": {}}, "r_rm1")
    assert "单支混剪口径" in captured[0]
    assert len(m_an.candidates) == 1
    assert [r.role for r in m_an.candidates[0].keep_ranges] == ["question", "answer", "answer"]

    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}}, "r_rm1")
    assert len(m_vp.clips) == 1
    clip = m_vp.clips[0]
    assert clip.categories == ["topic_remix"]
    sp = clip.splice_edit
    assert sp is not None and sp.enabled
    enabled = [s for s in sp.segments if s.enabled]
    # u2 与 u3 在源时间上连续，应并成同一块；u0 与 u2 之间隔着被删句，保留接缝
    assert [(s.start_s, s.end_s) for s in enabled] == [(0.0, 8.0), (60.0, 165.0)]
    assert m_vp.remix.items == []
    assert m_vp.compilation.clip_ids == []
    assert m_vp.compilation.title == ""


def test_topic_auto_splice_effective_duration_gates_short_clip(tmp_path: Path, monkeypatch):
    """包络够长但拼接后过短时，按成片时长判定，转入 Remix 精选池而不是硬凑一支切片。"""
    m, store = _make_topic_manifest(tmp_path, _qa_utts(), topic_query="招聘标准相关")

    class ThinKeepLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=10,
                output_tokens=10,
                elapsed_ms=5,
                parsed={
                    "parsed_query": {"logic_type": "single", "branches": ["招聘标准"]},
                    "segments": [
                        {
                            "title": "只剩一句提问",
                            "start_utt": 0,
                            "end_utt": 4,
                            "keep_ranges": [{"start_utt": 0, "end_utt": 0, "role": "question", "note": "提问"}],
                            "dropped_ranges": [{"start_utt": 1, "end_utt": 4, "role": "other", "note": "全部跑题"}],
                            "score": 8.0,
                        }
                    ],
                    "excluded_mentions": [],
                },
            )

    monkeypatch.setattr(tc_mod, "ClipCutLLM", ThinKeepLLM)
    monkeypatch.setattr(
        "clipcut.pipeline.verify_and_plan.plan_remix_from_clips",
        lambda manifest, *a, **kw: manifest,
    )

    m_an = run_analyze_stage(m, store, {"models": {}}, "r_sp3")
    m_vp = run_verify_and_plan_stage(m_an, store, {"models": {}}, "r_sp3")
    assert m_vp.clips == []
    assert m_an.candidates[0].disposition == "remix_only"
    assert "成片时长" in m_an.candidates[0].disposition_reason
    assert m_vp.remix_only_pool and m_vp.remix_only_pool[0].candidate_id == "T01"
