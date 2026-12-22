from __future__ import annotations

import json
import re
import time
from typing import Any

from ..cancel import check_cancelled
from ..llm import ClipCutLLM, DEFAULT_TEXT_FALLBACK_MODELS
from ..models import (
    Candidate,
    KeepRange,
    ProjectManifest,
    TopicMapItem,
    Utterance,
)
from ..receipts import ProjectStore

TOPIC_CLIP_SYSTEM = """你是顶级专业视频总编与深度语义内容分析师。
你的任务是根据用户指定的「主题条件（topic_query）」，从完整带编号双语字幕中精准切出所有语义实质相关的完整对话片段。
必须严格遵循以下核心原则：
1. 【深层语义理解，绝非机械关键词匹配】：
   - 即使某段未出现字面词，只要实质讨论其核心概念、底层技术、代表产品或紧密关联实务，就必须识别并纳入（例如查“Palantir”时，讨论“本体 / Ontology / Foundry / AIP / 前线部署工程师 FDE / 企业语义层”均属强相关；查“数据治理技术”时，讨论“结构化数据建模 / 元数据 / 数据血缘 / 语义层 / 数据质量 / 主数据 / 访问权限治理”均应纳入）。
   - 反之，仅仅顺带点名（Passing Mention，例如举例“就像微软或 Palantir 那样”一笔带过却在谈无关话题）严禁切出，应记入 `excluded_mentions` 并写明排除理由。
2. 【复合逻辑与限定条件精确解析】：
   - 若用户要求“A与B / A的B / A股票相关”等**限定/交集条件**（AND / Conditional），必须同时满足主题实体与限定维度（例如“Palantir股票相关”只切谈及 Palantir 股价、估值、财报、市值、投资回报或资本市场表现的段落，排除纯聊产品架构或公司文化而无关股票投资的段落）。
   - 若用户要求“A或B / A、B相关”等**并集条件**（OR / Union），满足任意分支的实质讨论均应切出，并在 `matched_topics` 准确标出各自命中的子主题分支。
3. 【完整对话上下文铁律】：
   - 切片开头必须包含引出该议题的主持人提问、前提铺垫或话题转折（哪怕提问句本身未出现主题词）；
   - 切片结尾必须完整落在该论题的结论、回答收尾或包袱之后，不得在论证半截截断。
4. 【问答主线抽取，允许非连续拼接】：
   - 开启自动拼接（auto_splice = true）时，一个议题常见结构是「提问 → 长时间跑题或自我发挥 → 最后才正面回答」。此时不要整段保留，而要在 `keep_ranges` 里只列出对回答该问题真正承重的句段：引出议题的提问、正面回答本身、以及听懂该回答所必需的论证或案例。
   - 跑题、重复表述、与主题无关的自述与宣传、口头填充，写入 `dropped_ranges` 并写明理由。
   - 取舍标准是「删掉之后回答是否仍然成立、仍然听得懂」。承重的铺垫要留，可留可不留的一律删。
   - `keep_ranges` 按时间先后排列，且全部落在该 segment 的 start_utt ~ end_utt 之内。
5. 只输出严格合法的 JSON，不附加 Markdown 围栏或多余文字。"""

KEEP_RANGE_ROLES = ("question", "answer", "support", "context", "other")


def _fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, r = divmod(rem, 60)
    return f"{h}:{m:02d}:{r:02d}" if h else f"{m:02d}:{r:02d}"


def _make_slug(text: str) -> str:
    s = re.sub(r"[^\w\s-]", "", (text or "").lower())
    s = re.sub(r"[\s_]+", "-", s.strip())
    s = re.sub(r"-+", "-", s)
    return s[:48].rstrip("-") or "topic-clip"


def _format_topic_transcript(utts: list[Utterance]) -> str:
    lines: list[str] = []
    for u in utts:
        parts = []
        if u.zh:
            parts.append(u.zh)
        if u.en and u.en != u.zh:
            parts.append(u.en)
        body = " / ".join(parts) if parts else u.raw
        lines.append(f"[u{u.id:04d} {_fmt_ts(u.start_s)}-{_fmt_ts(u.end_s)}] {body}")
    return "\n".join(lines)


def _format_chapters(manifest: ProjectManifest) -> str:
    if not manifest.metadata.chapters:
        return "（原视频无官方章节）"
    return "\n".join(
        f"- Ch{c.index}: {_fmt_ts(c.start_s)}-{_fmt_ts(c.end_s)} | {c.title}"
        for c in manifest.metadata.chapters
    )


def _find_chapter_for_time(manifest: ProjectManifest, t_s: float) -> str:
    for ch in manifest.metadata.chapters:
        if ch.start_s <= t_s <= ch.end_s:
            return ch.title
    return ""


def _build_topic_clip_prompt(
    manifest: ProjectManifest,
    chunk: list[Utterance],
    *,
    topic_query: str,
    min_seconds: float,
    include_context: bool,
    auto_splice: bool = True,
    min_keep_s: float = 2.0,
    max_segments: int = 12,
    remix_mode: bool = False,
    parsed_query_hint: dict[str, Any] | None = None,
    chunk_idx: int = 0,
    total_chunks: int = 1,
) -> str:
    lo = chunk[0].id
    hi = chunk[-1].id
    chunk_note = (
        f"当前为第 {chunk_idx + 1}/{total_chunks} 分块（字幕编号 u{lo:04d} ~ u{hi:04d}）。"
        if total_chunks > 1
        else f"全片字幕编号 u{lo:04d} ~ u{hi:04d}。"
    )
    hint_block = (
        f"\n【首块已解析主题逻辑（后续分块必须沿用同一口径）】\n{json.dumps(parsed_query_hint, ensure_ascii=False, indent=2)}\n"
        if parsed_query_hint
        else ""
    )
    context_rule = (
        "4. **上下文完整性要求（include_context = true）**：\n"
        "   - `start_utt` 必须向前追溯至引出该话题的**主持人提问、前提背景或话题转折第一句**（即使该问句没有出现主题词）；\n"
        "   - `end_utt` 必须向后延伸至嘉宾把该主题核心论点讲完、主持人承接总结或正式切入下一无关主题之前；\n"
        "   - 在 `context_start_note` 和 `context_end_note` 分别写明为何从该句起、为何到该句止。"
        if include_context
        else "4. **边界紧凑要求（include_context = false）**：紧贴主题实质论述起止句切分，保证句意完整即可，不必拉入长段前序寒暄或铺垫。"
    )
    splice_rule = (
        "5. **自动拼接要求（auto_splice = true）**：`start_utt` ~ `end_utt` 只是该议题的外层包络，最终成片由 `keep_ranges` 按顺序拼接而成，因此必须为每个保留段落额外输出 `keep_ranges` 与 `dropped_ranges`：\n"
        "   - `keep_ranges` 按时间先后列出真正承重的句段，`role` 取 `question`（引出该议题的提问）/ `answer`（正面回答本身）/ `support`（支撑该回答的论证、数据或案例）/ `context`（听懂回答所必需的背景）/ `other`；\n"
        "   - 每段至少含一个 `question` 或 `answer` 句段；若该议题没有明确提问，就把核心论点句标为 `answer`；\n"
        "   - 嘉宾中途跑题、重复已说过的内容、与主题无关的自我宣传、口头填充，一律放进 `dropped_ranges`，`note` 要具体到「跑题去讲了 X」「重复前面的 Y」「与问题无关的公司宣传」这一级，不要写「无关内容」这种空话；\n"
        f"   - 单个 `keep_range` 建议 >= {min_keep_s:g} 秒，`keep_ranges` 总数不超过 {int(max_segments)} 段；相邻句段如果只隔一口气，就合并成一段；\n"
        "   - 取舍标准是「删掉之后回答是否仍然成立、仍然听得懂」，宁可少删也不要删到让回答断裂；被删区间不得与任何 `keep_range` 重叠。"
        if auto_splice
        else "5. **不启用自动拼接（auto_splice = false）**：整段连续保留，不要输出 `keep_ranges` 与 `dropped_ranges`。"
    )
    remix_rule = (
        "6. **单支混剪口径（topic_remix = true）**：本次只围绕这一个话题产出一支混剪，不产出多支独立切片。"
        "`keep_ranges` 以句群为单位、宁紧勿松：只保留直接承载该话题的句子，以及听懂它必需的最短铺垫；"
        "展开举例、重复强调、现场互动、过渡寒暄、自我宣传一律进 `dropped_ranges`。"
        "若同一话题在片中出现多次，全部并入同一条时间线，不要为每次出现单列段落。"
        if remix_mode
        else ""
    )
    ans_u = min(hi, lo + 12)
    if not auto_splice:
        splice_schema = ""
    else:
        # 示例区间必须自洽：被删段不得与保留段重叠，否则模型会照抄这个矛盾样例
        if hi - lo >= 3:
            dropped_example = (
                '      "dropped_ranges": [\n'
                f'        {{"start_utt": {lo + 1}, "end_utt": {min(ans_u - 1, hi - 1)}, "role": "other", '
                '"note": "中途跑题去讲了……，与该问题无承重关系"}}\n'
                "      ],\n"
            )
        else:
            dropped_example = '      "dropped_ranges": [],\n'
        splice_schema = (
            '      "keep_ranges": [\n'
            f'        {{"start_utt": {lo}, "end_utt": {lo}, "role": "question", "note": "引出该议题的提问原句"}},\n'
            f'        {{"start_utt": {ans_u}, "end_utt": {ans_u}, "role": "answer", "note": "正面回答的核心句"}}\n'
            "      ],\n"
            + dropped_example
        )

    return f"""请围绕用户指定主题对以下视频字幕进行深度语义分析与切片规划。

【用户指定主题条件（topic_query）】
{topic_query}

【视频元信息】
- 原标题: {manifest.metadata.original_title}
- 频道/来源: {manifest.metadata.channel or manifest.metadata.uploader or '未知'}
- 简介:
{(manifest.metadata.description or '')[:3500] or '（无简介）'}

【官方章节】
{_format_chapters(manifest)}
{hint_block}
【分析与选片要求】
1. {chunk_note}
2. 首先在 `parsed_query` 中精确拆解用户的主题条件：
   - `logic_type`：`"single"`（单一主题）、`"and_conditional"`（带限定/交集条件，如“Palantir股票相关”）、`"or_union"`（多主题并集，如“Palantir或数据治理技术相关”）或 `"complex"`；
   - `branches`：拆出各语义判断分支或必须同时满足的限定条件；
   - `implicit_concepts`：列出即使原文未提字面词也必须纳入的隐含关联概念（如：Palantir -> 本体/Ontology/Foundry/AIP/FDE；数据治理技术 -> 结构化数据/数据建模/元数据/血缘/数据质量/语义层/权限治理）；
   - `passing_mention_exclusion`：写明应排除的“顺带提及”或不满足全部限定条件的情况。
3. 遍历 u{lo:04d} ~ u{hi:04d}，找出所有符合上述语义逻辑与限定条件的完整对话段落写入 `segments`（建议每段时长 >= {int(min_seconds)} 秒；若确属完整紧凑高密度讨论也可保留）：
   - 对仅顺带点名一两句、或仅满足限定条件一半的段落，不要放入 `segments`，请记录到 `excluded_mentions` 并写明排除理由。
   - 每个保留段落的 `title` 必须写明该段独特的观点、案例或切面，严禁多个切片使用相同或高度雷同的标题，确保同一专辑内可一眼区分。
{context_rule}
{splice_rule}
{remix_rule}

【输出 JSON Schema】
{{
  "parsed_query": {{
    "logic_type": "single | and_conditional | or_union | complex",
    "branches": ["分支或限定条件1", "分支或限定条件2"],
    "implicit_concepts": ["隐含语义关联概念1", "隐含语义关联概念2"],
    "passing_mention_exclusion": "说明什么情况算顺带提及或不符合条件"
  }},
  "segments": [
    {{
      "title": "中文主题标题（<=22字，直击该段讨论的切题核心）",
      "title_en": "Concise English title",
      "slug": "concise-english-slug",
      "start_utt": {lo},
      "end_utt": {min(hi, lo + 12)},
      "matched_topics": ["命中的子主题分支名称"],
      "semantic_link": "具体说明本段如何满足语义关联/隐含概念/限定条件（即使未出现字面关键词）",
{splice_schema}      "context_start_note": "开头上下文说明（如：包含主持人关于……的提问）",
      "context_end_note": "结尾收尾说明（如：到嘉宾给出……结论后切走）",
      "hook": "start_utt 附近抓人开场原话",
      "summary": "50~80字中文简介",
      "key_quote": "本段最核心的一句原话",
      "reason": "入选与边界理由",
      "score": 8.6
    }}
  ],
  "excluded_mentions": [
    {{
      "start_utt": {lo},
      "end_utt": {lo},
      "title": "顺带提及/未达条件段落简述",
      "reason": "排除理由（如：仅顺带举例一笔带过 / 只聊文化未涉及股票估值）"
    }}
  ]
}}

【字幕全文】
{_format_topic_transcript(chunk)}"""


def _parse_utt_int(val: Any, fallback: int) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip().lower().lstrip("u")
        if s.isdigit():
            return int(s)
    return fallback


def _parse_keep_ranges(val: Any, lo: int, hi: int) -> list[KeepRange]:
    """Normalize model keep/drop ranges into clamped, ordered KeepRange objects."""
    out: list[KeepRange] = []
    if not isinstance(val, list):
        return out
    for item in val:
        if not isinstance(item, dict):
            continue
        su = _parse_utt_int(item.get("start_utt"), -1)
        eu = _parse_utt_int(item.get("end_utt"), su)
        if su < 0:
            continue
        if eu < su:
            su, eu = eu, su
        su = max(lo, min(su, hi))
        eu = max(su, min(eu, hi))
        role = str(item.get("role") or "other").strip().lower()
        if role not in KEEP_RANGE_ROLES:
            role = "other"
        out.append(
            KeepRange(
                start_utt=su,
                end_utt=eu,
                role=role,  # type: ignore[arg-type]
                note=str(item.get("note") or "").strip()[:200],
            )
        )
    out.sort(key=lambda r: (r.start_utt, r.end_utt))
    return out


def run_topic_analyze(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any],
    run_id: str = "topic_analyze",
) -> ProjectManifest:
    """Analyze utterances semantically for topic-focused clipping (`mode == 'by_topic'`)."""
    utts = manifest.utterances
    if not utts:
        raise ValueError("未找到字幕文件，无法按主题执行语义分析与切片")
    topic_query = str(getattr(manifest.clip_plan, "topic_query", "") or "").strip()
    if not topic_query:
        raise ValueError("请先填写需要围绕切分的主题条件（topic_query）")

    t0 = time.monotonic()
    models_cfg = cfg.get("models", {})
    llm = ClipCutLLM(models_cfg)
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model") or models_cfg.get("analyze_model") or "qwen3.8-max"
    fallback_models = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)

    min_seconds = max(10.0, float(getattr(manifest.clip_plan, "topic_min_seconds", 30.0) or 30.0))
    include_context = bool(getattr(manifest.clip_plan, "topic_include_context", True))
    auto_splice = bool(getattr(manifest.clip_plan, "topic_auto_splice", True))
    is_remix = getattr(manifest.clip_plan, "mode", "ai_auto") == "by_topic_remix"
    if is_remix:
        # 混剪模式的产物就是一支拼接片，自动拼接不可关
        auto_splice = True
    splice_min_keep_s = max(0.5, float(getattr(manifest.clip_plan, "topic_splice_min_keep_s", 2.0) or 2.0))
    splice_max_segments = max(2, int(getattr(manifest.clip_plan, "topic_splice_max_segments", 12) or 12))

    n_utts = len(utts)
    if n_utts <= 1200:
        chunks = [utts]
    else:
        chunks = []
        win = 900
        overlap = 60
        pos = 0
        while pos < n_utts:
            end = min(n_utts, pos + win)
            chunks.append(utts[pos:end])
            if end >= n_utts:
                break
            pos = max(pos + 1, end - overlap)

    parsed_query: dict[str, Any] = {}
    raw_segments: list[dict[str, Any]] = []
    raw_excluded: list[dict[str, Any]] = []
    used_model_label = f"{text_provider}:{text_model}"
    total_prompt_tok = 0
    total_out_tok = 0

    for idx, chunk in enumerate(chunks):
        check_cancelled()
        if store is not None:
            store.log(
                f"[topic_clip] 按主题「{topic_query}」语义分析分块 {idx + 1}/{len(chunks)} "
                f"(u{chunk[0].id:04d}-u{chunk[-1].id:04d}, 模型: {text_provider}:{text_model})"
            )
        prompt = _build_topic_clip_prompt(
            manifest,
            chunk,
            topic_query=topic_query,
            min_seconds=min_seconds,
            include_context=include_context,
            auto_splice=auto_splice,
            min_keep_s=splice_min_keep_s,
            max_segments=splice_max_segments,
            remix_mode=is_remix,
            parsed_query_hint=parsed_query or None,
            chunk_idx=idx,
            total_chunks=len(chunks),
        )
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=fallback_models,
            system_instruction=TOPIC_CLIP_SYSTEM,
            temperature=0.2,
            max_output_tokens=16384,
        )
        used_model_label = f"{res.provider}:{res.model}"
        total_prompt_tok += int(getattr(res, "prompt_tokens", 0) or 0)
        total_out_tok += int(getattr(res, "output_tokens", 0) or 0)
        data = res.parsed if isinstance(res.parsed, dict) else {}

        if not parsed_query and isinstance(data.get("parsed_query"), dict):
            parsed_query = dict(data["parsed_query"])

        chunk_lo = chunk[0].id
        chunk_hi = chunk[-1].id
        for seg in data.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            su = _parse_utt_int(seg.get("start_utt"), -1)
            eu = _parse_utt_int(seg.get("end_utt"), su)
            if su < 0:
                continue
            if eu < su:
                su, eu = eu, su
            su = max(chunk_lo, min(su, chunk_hi))
            eu = max(su, min(eu, chunk_hi))
            raw_segments.append(
                {
                    **seg,
                    "start_utt": su,
                    "end_utt": eu,
                    "keep_ranges": _parse_keep_ranges(seg.get("keep_ranges"), su, eu) if auto_splice else [],
                    "dropped_ranges": _parse_keep_ranges(seg.get("dropped_ranges"), su, eu) if auto_splice else [],
                }
            )

        for ex in data.get("excluded_mentions") or []:
            if not isinstance(ex, dict):
                continue
            su = _parse_utt_int(ex.get("start_utt"), -1)
            eu = _parse_utt_int(ex.get("end_utt"), su)
            if su < 0:
                continue
            if eu < su:
                su, eu = eu, su
            su = max(chunk_lo, min(su, chunk_hi))
            eu = max(su, min(eu, chunk_hi))
            raw_excluded.append(
                {
                    "start_utt": su,
                    "end_utt": eu,
                    "title": str(ex.get("title") or "顺带提及").strip(),
                    "reason": str(ex.get("reason") or "仅顺带提及或不符合主题限定条件").strip(),
                }
            )

    # Sort & merge overlapping / chunk-boundary segments
    raw_segments.sort(key=lambda s: (int(s["start_utt"]), int(s["end_utt"])))
    merged_segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        su = max(0, min(int(seg["start_utt"]), n_utts - 1))
        eu = max(su, min(int(seg["end_utt"]), n_utts - 1))
        mt = [str(x).strip() for x in (seg.get("matched_topics") or []) if str(x).strip()]
        if merged_segments and su <= merged_segments[-1]["end_utt"]:
            prev = merged_segments[-1]
            prev["end_utt"] = max(prev["end_utt"], eu)
            for t_name in mt:
                if t_name not in prev["matched_topics"]:
                    prev["matched_topics"].append(t_name)
            prev_link = str(prev.get("semantic_link") or "").strip()
            new_link = str(seg.get("semantic_link") or "").strip()
            if new_link and new_link not in prev_link:
                prev["semantic_link"] = f"{prev_link}；{new_link}".strip("；")
            if seg.get("context_end_note"):
                prev["context_end_note"] = seg["context_end_note"]
            for key in ("keep_ranges", "dropped_ranges"):
                extra = list(seg.get(key) or [])
                if extra:
                    prev[key] = sorted(
                        list(prev.get(key) or []) + extra,
                        key=lambda r: (r.start_utt, r.end_utt),
                    )
            try:
                prev["score"] = max(float(prev.get("score") or 7.5), float(seg.get("score") or 7.5))
            except (TypeError, ValueError):
                pass
        else:
            merged_segments.append(
                {
                    **seg,
                    "start_utt": su,
                    "end_utt": eu,
                    "matched_topics": mt or [topic_query],
                }
            )

    if is_remix and merged_segments:
        # 混剪模式：全片只围绕一个话题，把所有命中段落的保留句段并成一条时间线
        all_keep: list[Any] = []
        all_drop: list[Any] = []
        for seg in merged_segments:
            all_keep.extend(seg.get("keep_ranges") or [])
            all_drop.extend(seg.get("dropped_ranges") or [])
        all_keep.sort(key=lambda r: (r.start_utt, r.end_utt))
        all_drop.sort(key=lambda r: (r.start_utt, r.end_utt))
        base = dict(merged_segments[0])
        base["start_utt"] = min(int(s["start_utt"]) for s in merged_segments)
        base["end_utt"] = max(int(s["end_utt"]) for s in merged_segments)
        base["keep_ranges"] = all_keep
        base["dropped_ranges"] = all_drop
        base["title"] = str(base.get("title") or topic_query).strip()
        merged_segments = [base]

    def _eff_dur(seg: dict[str, Any]) -> float:
        """成片时长：启用拼接时按保留句段累计，否则按包络区间计。"""
        envelope = utts[seg["end_utt"]].end_s - utts[seg["start_utt"]].start_s
        if not auto_splice:
            return envelope
        total = 0.0
        last_end = -1.0
        for r in seg.get("keep_ranges") or []:
            s = float(utts[r.start_utt].start_s)
            e = float(utts[r.end_utt].end_s)
            if e <= max(s, last_end):
                continue
            total += e - max(s, last_end)
            last_end = max(last_end, e)
        return total if total > 0 else envelope

    # Filter by min_seconds with fallback if all matched segments are slightly shorter (>= 10s)
    qualifying = [seg for seg in merged_segments if _eff_dur(seg) >= min_seconds]
    if not qualifying and merged_segments:
        qualifying = [seg for seg in merged_segments if _eff_dur(seg) >= 10.0]
        if not qualifying:
            qualifying = [max(merged_segments, key=_eff_dur)]

    candidates: list[Candidate] = []
    topic_map: list[TopicMapItem] = []

    for idx, seg in enumerate(qualifying, 1):
        su = seg["start_utt"]
        eu = seg["end_utt"]
        tid = f"TP{idx:02d}"
        title = str(seg.get("title") or f"{topic_query} #{idx:02d}").strip()
        title_en = str(seg.get("title_en") or "").strip()
        slug = _make_slug(str(seg.get("slug") or title_en or title))
        mt = list(seg.get("matched_topics") or [topic_query])
        sem_link = str(seg.get("semantic_link") or "").strip()
        ctx_s = str(seg.get("context_start_note") or "").strip()
        ctx_e = str(seg.get("context_end_note") or "").strip()
        base_reason = str(seg.get("reason") or "").strip()
        reason_parts = [p for p in (sem_link, ctx_s, ctx_e, base_reason) if p]
        reason = " | ".join(reason_parts) or f"语义匹配主题：{topic_query}"
        summary = str(seg.get("summary") or sem_link or title).strip()
        hook = str(seg.get("hook") or (utts[su].zh or utts[su].en)).strip()
        key_quote = str(seg.get("key_quote") or hook).strip()
        ch_title = _find_chapter_for_time(manifest, utts[su].start_s)
        try:
            score_val = float(seg.get("score") or 8.2)
        except (TypeError, ValueError):
            score_val = 8.2

        keep_ranges = list(seg.get("keep_ranges") or []) if auto_splice else []
        dropped_ranges = list(seg.get("dropped_ranges") or []) if auto_splice else []
        if keep_ranges:
            kept_s = _eff_dur(seg)
            env_s = utts[eu].end_s - utts[su].start_s
            reason = (
                f"{reason} | 自动拼接：包络 {env_s:.0f}s 中保留 {len(keep_ranges)} 段共 {kept_s:.0f}s，"
                f"挖除跑题/重复 {max(0.0, env_s - kept_s):.0f}s"
            )

        candidates.append(
            Candidate(
                candidate_id=f"T{idx:02d}",
                topic_ids=[tid],
                categories=["topic_focus"],
                matched_hot_topics=[],
                matched_topics=mt,
                chapter_title=ch_title,
                title=title,
                title_en=title_en,
                slug=slug,
                start_utt=su,
                end_utt=eu,
                hook=hook,
                reason=reason,
                summary=summary,
                key_quote=key_quote,
                score=score_val,
                needs_multimodal_verify=False,
                disposition="pending",
                keep_ranges=keep_ranges,
                dropped_ranges=dropped_ranges,
            )
        )
        topic_map.append(
            TopicMapItem(
                topic_id=tid,
                start_utt=su,
                end_utt=eu,
                start_s=utts[su].start_s,
                end_s=utts[eu].end_s,
                chapter_title=ch_title,
                title=title,
                summary=summary,
                is_filler=False,
            )
        )

    # Add excluded passing mentions to topic_map with dropped_reason for auditability
    for ex_idx, ex in enumerate(raw_excluded, 1):
        su = max(0, min(int(ex["start_utt"]), n_utts - 1))
        eu = max(su, min(int(ex["end_utt"]), n_utts - 1))
        topic_map.append(
            TopicMapItem(
                topic_id=f"EX{ex_idx:02d}",
                start_utt=su,
                end_utt=eu,
                start_s=utts[su].start_s,
                end_s=utts[eu].end_s,
                chapter_title=_find_chapter_for_time(manifest, utts[su].start_s),
                title=f"[已排除] {ex['title']}",
                summary=ex["reason"],
                is_filler=False,
                dropped_reason=ex["reason"],
            )
        )

    topic_map.sort(key=lambda t: (t.start_utt, t.end_utt))

    try:
        from .analyze import ensure_video_metadata

        ensure_video_metadata(manifest, None, cfg, run_id)
    except Exception as exc:
        if store is not None:
            store.log(f"[topic_clip] 自动补全中文元数据跳过: {exc}")

    if not manifest.metadata.original_theme_zh and manifest.metadata.original_title:
        manifest.metadata.original_theme_zh = manifest.metadata.original_title
    manifest.primary_topics = []
    manifest.suppressed_hot_topics = []
    manifest.topic_map = topic_map
    manifest.candidates = candidates

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if store is not None:
        store.save(manifest)
        spliced_count = sum(1 for c in candidates if c.keep_ranges)
        summary = (
            f"按主题「{topic_query}」语义切片分析完成：命中 {len(candidates)} 支候选"
            + (f"，其中 {spliced_count} 支已自动拼接" if spliced_count else "")
            + f"（排除顺带提及/不符条件 {len(raw_excluded)} 处）"
        )
        store.log(f"[topic_clip] {summary}")
        store.append_receipt(
            run_id=run_id,
            stage="analyze",
            actor="ai",
            action="plan_by_topic",
            model=used_model_label,
            prompt_tokens=total_prompt_tok,
            output_tokens=total_out_tok,
            elapsed_ms=elapsed_ms,
            summary=summary,
            details={
                "mode": "by_topic",
                "topic_query": topic_query,
                "topic_min_seconds": min_seconds,
                "topic_include_context": include_context,
                "topic_auto_splice": auto_splice,
                "topic_splice_min_keep_s": splice_min_keep_s,
                "topic_splice_max_segments": splice_max_segments,
                "auto_spliced_candidates": spliced_count,
                "parsed_query": parsed_query,
                "matched_count": len(candidates),
                "excluded_count": len(raw_excluded),
            },
        )
    return manifest
