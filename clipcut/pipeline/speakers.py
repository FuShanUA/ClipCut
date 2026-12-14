from __future__ import annotations

import re
import time
from typing import Any

from ..cancel import check_cancelled
from ..llm import ClipCutLLM, DEFAULT_TEXT_FALLBACK_MODELS
from ..models import (
    Candidate,
    ProjectManifest,
    SpeakerInfo,
    SpeakerTurn,
    StageStatus,
    TopicMapItem,
    Utterance,
    utc_now_iso,
)
from ..receipts import ProjectStore

SPEAKER_DETECT_SYSTEM = """你是专业的音视频对话结构与发言人识别（Speaker Diarization）主编。
你的任务是根据视频元信息（标题、频道、嘉宾简介、章节）和带时间戳、停顿提示的全文双语字幕，准确识别所有说话人身份并划分连续发言轮次（Turns）。
必须严格遵循：
1. 尽量使用真实姓名或明确的节目身份（如「主持人 Mark」「嘉宾 Roger」「观众提问」），同一人在不同分块中必须复用同一 `speaker_id` 和 `name`。
2. 1~2 秒的简短插话/附和（如 "Yeah"、"Right"、"对"、"没错"）不要把正在发表长段论述的主发言人切碎，应归入主发言人的同一轮次。
3. 连续轮次必须按时间顺序覆盖字幕，起止句号 `start_utt` / `end_utt` 必须严格对应字幕里的 `[uXXXX]` 整数编号。
4. 只输出严格合法的 JSON，不要附加任何解释或 Markdown 围栏。"""


def _fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, r = divmod(rem, 60)
    return f"{h}:{m:02d}:{r:02d}" if h else f"{m:02d}:{r:02d}"


def _make_slug(text: str) -> str:
    s = re.sub(r"[^\w\s-]", "", (text or "").lower())
    s = re.sub(r"[\s_]+", "-", s.strip())
    s = re.sub(r"-+", "-", s)
    return s[:48].rstrip("-") or "speaker-clip"


def _format_speaker_transcript(utts: list[Utterance]) -> str:
    lines: list[str] = []
    for u in utts:
        pause_hint = ""
        if u.silence_before_ms >= 800:
            pause_hint = f" [停顿{u.silence_before_ms / 1000.0:.1f}s]"
        text_parts = []
        if u.zh:
            text_parts.append(u.zh)
        if u.en and u.en != u.zh:
            text_parts.append(u.en)
        body = " / ".join(text_parts) if text_parts else u.raw
        lines.append(f"[u{u.id:04d} {_fmt_ts(u.start_s)}-{_fmt_ts(u.end_s)}]{pause_hint} {body}")
    return "\n".join(lines)


def _format_chapters(manifest: ProjectManifest) -> str:
    if not manifest.metadata.chapters:
        return "（原视频无官方章节）"
    return "\n".join(
        f"- Ch{c.index}: {_fmt_ts(c.start_s)}-{_fmt_ts(c.end_s)} | {c.title}"
        for c in manifest.metadata.chapters
    )


def _build_speaker_prompt(
    manifest: ProjectManifest,
    chunk: list[Utterance],
    *,
    known_speakers: list[SpeakerInfo] | None = None,
    chunk_idx: int = 0,
    total_chunks: int = 1,
) -> str:
    lo = chunk[0].id
    hi = chunk[-1].id
    roster_text = "（暂无已知发言人，请从文本与简介中识别）"
    if known_speakers:
        roster_text = "\n".join(
            f"- {sp.speaker_id}: name={sp.name}, role={sp.role}, aliases={sp.aliases}"
            for sp in known_speakers
        )

    chunk_note = (
        f"当前为第 {chunk_idx + 1}/{total_chunks} 分块（字幕编号 u{lo:04d} ~ u{hi:04d}）。"
        if total_chunks > 1
        else f"全片字幕编号 u{lo:04d} ~ u{hi:04d}。"
    )

    return f"""请识别以下视频中的全部发言人，并按时间顺序将本段字幕划分为连续的发言轮次（Turns）。

【视频信息】
- 原标题: {manifest.metadata.original_title}
- 频道/来源: {manifest.metadata.channel or manifest.metadata.uploader or '未知'}
- 已知嘉宾信息: {manifest.metadata.guest_zh or '未指定'}
- 简介:
{(manifest.metadata.description or '')[:4000] or '（无简介）'}

【官方章节】
{_format_chapters(manifest)}

【已识别发言人名册（后续分块必须复用同一 speaker_id 与 name）】
{roster_text}

【任务要求】
1. {chunk_note}
2. 识别所有独立发言人并写入 `speakers`：
   - `speaker_id`：简短稳定 ID（如 `SPK_01`、`SPK_02`）
   - `name`：最准确的说话人称呼（优先英文或中文姓名，无法确定姓名时用「主持人」「嘉宾A」等明确身份）
   - `aliases`：可能的别名/简称/中英文名（如 `["Mark", "马克"]`）
   - `role`：`host | guest | panelist | narrator | audience | other`
   - `sample_quote`：该人有代表性的一句原话
3. 将 u{lo:04d} ~ u{hi:04d} 按时间先后切分为连续发言轮次 `turns`：
   - `turn_id`：`T001`, `T002`, ...
   - `speaker_id`：对应 `speakers` 中的 ID
   - `start_utt`、`end_utt`：整数句号（必须在 {lo}..{hi} 之间）
   - `title`：10~20字中文标题，概括该发言人这一轮核心观点
   - `summary`：1~2句中文概括该轮发言
   - `key_quote`：该轮最具代表性的一句原话
   - `is_filler`：纯鼓掌、开场客套介绍或主持人仅1句话的串场过门设为 `true`，实质论述设为 `false`
   - 合并简短 1~2 秒附和（如 "Yeah"/"Right"/"对"），不要把同一个人的完整发言打碎。

【输出 JSON Schema】
{{
  "speakers": [
    {{
      "speaker_id": "SPK_01",
      "name": "Mark",
      "aliases": ["主持人", "Mark"],
      "role": "host",
      "sample_quote": "代表性原话"
    }}
  ],
  "turns": [
    {{
      "turn_id": "T001",
      "speaker_id": "SPK_01",
      "start_utt": {lo},
      "end_utt": {min(hi, lo + 10)},
      "title": "开场引出今日核心议题",
      "summary": "简短概括这一轮发言重点",
      "key_quote": "原话摘录",
      "is_filler": false
    }}
  ]
}}

【带停顿提示字幕】
{_format_speaker_transcript(chunk)}"""


def _normalize_speaker_name(raw_name: str, speaker_id: str) -> str:
    s = str(raw_name or "").strip()
    return s or speaker_id


def _merge_aliases(existing: list[str], incoming: list[str], name: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for val in [name, *existing, *incoming]:
        s = str(val or "").strip()
        if not s:
            continue
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


def _find_matching_known_speaker(
    cand_id: str,
    cand_name: str,
    cand_aliases: list[str],
    roster: dict[str, SpeakerInfo],
) -> str | None:
    if cand_id in roster:
        return cand_id
    cand_tokens = {
        t.strip().lower()
        for t in [cand_name, *cand_aliases]
        if str(t or "").strip()
    }
    for existing_id, sp in roster.items():
        sp_tokens = {
            t.strip().lower()
            for t in [sp.name, *sp.aliases]
            if str(t or "").strip()
        }
        if cand_tokens & sp_tokens:
            return existing_id
    return None


def detect_speakers_and_turns(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any],
    run_id: str = "speakers",
    *,
    force: bool = False,
) -> ProjectManifest:
    """Identify distinct speakers and chronological speaker turns from bilingual utterances."""
    if not force and manifest.speakers and manifest.speaker_turns:
        return manifest
    utts = manifest.utterances
    if not utts:
        raise ValueError("未找到字幕文件，无法识别发言人与轮次")

    t0 = time.monotonic()
    models_cfg = cfg.get("models", {})
    llm = ClipCutLLM(models_cfg)
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model") or models_cfg.get("analyze_model") or "qwen3.8-max"
    fallback_models = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)

    n_utts = len(utts)
    if n_utts <= 1200:
        chunks = [utts]
    else:
        chunks = []
        win = 900
        overlap = 30
        pos = 0
        while pos < n_utts:
            end = min(n_utts, pos + win)
            chunks.append(utts[pos:end])
            if end >= n_utts:
                break
            pos = max(pos + 1, end - overlap)

    roster: dict[str, SpeakerInfo] = {}
    raw_turns: list[dict[str, Any]] = []
    used_model_label = f"{text_provider}:{text_model}"
    total_prompt_tok = 0
    total_out_tok = 0

    valid_roles = {"host", "guest", "panelist", "narrator", "audience", "other"}

    for idx, chunk in enumerate(chunks):
        check_cancelled()
        if store is not None:
            store.log(
                f"[speakers] 识别发言人与发言轮次分块 {idx + 1}/{len(chunks)} "
                f"(u{chunk[0].id:04d}-u{chunk[-1].id:04d}, 模型: {text_provider}:{text_model})"
            )
        prompt = _build_speaker_prompt(
            manifest,
            chunk,
            known_speakers=list(roster.values()) if roster else None,
            chunk_idx=idx,
            total_chunks=len(chunks),
        )
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=fallback_models,
            system_instruction=SPEAKER_DETECT_SYSTEM,
            temperature=0.15,
            max_output_tokens=16384,
        )
        used_model_label = f"{res.provider}:{res.model}"
        total_prompt_tok += int(getattr(res, "prompt_tokens", 0) or 0)
        total_out_tok += int(getattr(res, "output_tokens", 0) or 0)
        parsed = res.parsed if isinstance(res.parsed, dict) else {}

        local_id_map: dict[str, str] = {}
        for sp_idx, raw_sp in enumerate(parsed.get("speakers") or [], 1):
            if not isinstance(raw_sp, dict):
                continue
            raw_id = str(raw_sp.get("speaker_id") or f"SPK_{len(roster) + sp_idx:02d}").strip()
            raw_name = _normalize_speaker_name(str(raw_sp.get("name") or ""), raw_id)
            raw_aliases = [str(a).strip() for a in (raw_sp.get("aliases") or []) if str(a).strip()]
            role = str(raw_sp.get("role") or "guest").strip().lower()
            if role not in valid_roles:
                role = "guest"
            sample_q = str(raw_sp.get("sample_quote") or "").strip()

            matched_id = _find_matching_known_speaker(raw_id, raw_name, raw_aliases, roster)
            if matched_id:
                existing = roster[matched_id]
                existing.aliases = _merge_aliases(existing.aliases, raw_aliases, existing.name)
                if not existing.sample_quote and sample_q:
                    existing.sample_quote = sample_q
                local_id_map[raw_id] = matched_id
            else:
                new_id = raw_id
                if new_id in roster:
                    new_id = f"SPK_{len(roster) + 1:02d}"
                roster[new_id] = SpeakerInfo(
                    speaker_id=new_id,
                    name=raw_name,
                    aliases=_merge_aliases([], raw_aliases, raw_name),
                    role=role,  # type: ignore[arg-type]
                    sample_quote=sample_q,
                )
                local_id_map[raw_id] = new_id

        chunk_lo = chunk[0].id
        chunk_hi = chunk[-1].id
        for raw_t in parsed.get("turns") or []:
            if not isinstance(raw_t, dict):
                continue
            try:
                su = int(raw_t.get("start_utt", chunk_lo))
                eu = int(raw_t.get("end_utt", su))
            except (TypeError, ValueError):
                continue
            if eu < su:
                su, eu = eu, su
            su = max(chunk_lo, min(su, chunk_hi))
            eu = max(su, min(eu, chunk_hi))
            raw_sid = str(raw_t.get("speaker_id") or "").strip()
            mapped_sid = local_id_map.get(raw_sid) or raw_sid
            if mapped_sid not in roster:
                fallback_name = _normalize_speaker_name(str(raw_t.get("speaker_name") or ""), mapped_sid or "Speaker")
                mapped_sid = mapped_sid or f"SPK_{len(roster) + 1:02d}"
                roster[mapped_sid] = SpeakerInfo(
                    speaker_id=mapped_sid,
                    name=fallback_name,
                    aliases=[fallback_name],
                    role="guest",
                )
            raw_turns.append(
                {
                    "speaker_id": mapped_sid,
                    "start_utt": su,
                    "end_utt": eu,
                    "title": str(raw_t.get("title") or "").strip(),
                    "summary": str(raw_t.get("summary") or "").strip(),
                    "key_quote": str(raw_t.get("key_quote") or "").strip(),
                    "is_filler": bool(raw_t.get("is_filler", False)),
                }
            )

    # Sort chronologically and trim overlap across chunk boundaries
    raw_turns.sort(key=lambda t: (t["start_utt"], t["end_utt"]))
    deduped_turns: list[dict[str, Any]] = []
    for t in raw_turns:
        su = max(0, min(int(t["start_utt"]), n_utts - 1))
        eu = max(su, min(int(t["end_utt"]), n_utts - 1))
        if deduped_turns:
            prev = deduped_turns[-1]
            if su <= prev["end_utt"]:
                if eu <= prev["end_utt"]:
                    continue
                if prev["speaker_id"] == t["speaker_id"]:
                    prev["end_utt"] = eu
                    if t["summary"] and t["summary"] not in prev["summary"]:
                        prev["summary"] = f"{prev['summary']}；{t['summary']}".strip("；")
                    continue
                su = prev["end_utt"] + 1
                if su > eu:
                    continue
        deduped_turns.append({**t, "start_utt": su, "end_utt": eu})

    # Clear previous utterance speakers before re-assigning
    for u in utts:
        u.speaker = ""

    turns: list[SpeakerTurn] = []
    for idx, t in enumerate(deduped_turns, 1):
        su = t["start_utt"]
        eu = t["end_utt"]
        sp_info = roster[t["speaker_id"]]
        s_s = round(float(utts[su].start_s), 3)
        e_s = round(float(utts[eu].end_s), 3)
        for u_idx in range(su, eu + 1):
            utts[u_idx].speaker = sp_info.name
        turns.append(
            SpeakerTurn(
                turn_id=f"T{idx:03d}",
                speaker_id=sp_info.speaker_id,
                speaker_name=sp_info.name,
                start_utt=su,
                end_utt=eu,
                start_s=s_s,
                end_s=e_s,
                title=t["title"] or f"{sp_info.name} 发言",
                summary=t["summary"],
                key_quote=t["key_quote"] or (utts[su].zh or utts[su].en).strip(),
                is_filler=bool(t["is_filler"]),
            )
        )

    # Recompute stats per speaker
    for sp in roster.values():
        sp_turns = [tr for tr in turns if tr.speaker_id == sp.speaker_id]
        sp.turn_count = len(sp_turns)
        sp.utterance_count = sum((tr.end_utt - tr.start_utt + 1) for tr in sp_turns)
        sp.total_duration_s = round(sum(max(0.0, tr.end_s - tr.start_s) for tr in sp_turns), 1)
        if not sp.sample_quote and sp_turns:
            first_non_filler = next((tr for tr in sp_turns if not tr.is_filler), sp_turns[0])
            sp.sample_quote = first_non_filler.key_quote

    speakers_sorted = sorted(
        (sp for sp in roster.values() if sp.turn_count > 0),
        key=lambda sp: (-sp.total_duration_s, -sp.turn_count, sp.name),
    )
    if not speakers_sorted:
        speakers_sorted = list(roster.values())

    manifest.speakers = speakers_sorted
    manifest.speaker_turns = turns

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if store is not None:
        store.save(manifest)
        summary = (
            f"识别出 {len(speakers_sorted)} 位发言人、"
            f"{len(turns)} 段发言轮次（主发言人: {speakers_sorted[0].name if speakers_sorted else '无'}）"
        )
        store.log(f"[speakers] {summary}")
        store.append_receipt(
            run_id=run_id,
            stage="analyze",
            actor="ai",
            action="detect_speakers",
            model=used_model_label,
            prompt_tokens=total_prompt_tok,
            output_tokens=total_out_tok,
            elapsed_ms=elapsed_ms,
            summary=summary,
            details={
                "speakers": [sp.model_dump() for sp in speakers_sorted],
                "turn_count": len(turns),
            },
        )
    return manifest


def match_speaker(
    speaker: SpeakerInfo | str,
    target_queries: list[str],
    all_speakers: list[SpeakerInfo] | None = None,
) -> bool:
    """Return True if target_queries is empty or speaker matches any query by ID, name, or alias."""
    queries = [str(q or "").strip().lower() for q in (target_queries or []) if str(q or "").strip()]
    if not queries:
        return True

    tokens: list[str] = []
    if isinstance(speaker, SpeakerInfo):
        tokens.extend([speaker.speaker_id, speaker.name, *speaker.aliases])
    else:
        raw = str(speaker or "").strip()
        if raw:
            tokens.append(raw)
        if all_speakers:
            for sp in all_speakers:
                if raw.lower() in {sp.speaker_id.lower(), sp.name.lower(), *(a.lower() for a in sp.aliases)}:
                    tokens.extend([sp.speaker_id, sp.name, *sp.aliases])

    norm_tokens = [t.strip().lower() for t in tokens if str(t or "").strip()]
    for q in queries:
        for tok in norm_tokens:
            if q == tok or q in tok or tok in q:
                return True
    return False


def _intervening_blocks_merge(
    all_turns: list[SpeakerTurn],
    prev_turn: SpeakerTurn,
    next_turn: SpeakerTurn,
    merge_gap_s: float,
) -> bool:
    """Return True if an intervening turn of a different speaker exceeds merge_gap_s."""
    for t in all_turns:
        if t.start_utt <= prev_turn.end_utt or t.end_utt >= next_turn.start_utt:
            continue
        if t.speaker_id != next_turn.speaker_id:
            t_dur = max(0.0, t.end_s - t.start_s)
            if t_dur > merge_gap_s or not t.is_filler:
                return True
    return False


def build_speaker_candidates(
    manifest: ProjectManifest,
    cfg: dict[str, Any],
) -> list[Candidate]:
    """Build clip Candidates directly from detected speaker turns and clip_plan target_speakers."""
    _ = cfg
    utts = manifest.utterances
    turns = manifest.speaker_turns
    if not turns or not utts:
        return []

    plan = manifest.clip_plan
    target_queries = [str(s).strip() for s in (plan.target_speakers or []) if str(s).strip()]
    min_s = max(5.0, float(plan.speaker_min_seconds or 20.0))
    merge_gap_s = max(0.0, float(plan.merge_same_speaker_gap_s or 8.0))
    exclude_filler = bool(plan.exclude_filler_turns)

    speaker_by_id = {sp.speaker_id: sp for sp in manifest.speakers}

    matched_turns: list[SpeakerTurn] = []
    for tr in turns:
        if exclude_filler and tr.is_filler:
            continue
        sp_obj = speaker_by_id.get(tr.speaker_id) or tr.speaker_name
        if match_speaker(sp_obj, target_queries, manifest.speakers):
            matched_turns.append(tr)

    if not matched_turns:
        return []

    # Coalesce consecutive turns belonging to the SAME speaker within merge_gap_s
    blocks: list[dict[str, Any]] = []
    for tr in matched_turns:
        if blocks:
            prev_blk = blocks[-1]
            prev_tr: SpeakerTurn = prev_blk["last_turn"]
            gap_s = max(0.0, tr.start_s - prev_tr.end_s)
            if (
                tr.speaker_id == prev_blk["speaker_id"]
                and gap_s <= merge_gap_s
                and not _intervening_blocks_merge(turns, prev_tr, tr, merge_gap_s)
            ):
                prev_blk["turns"].append(tr)
                prev_blk["last_turn"] = tr
                prev_blk["end_utt"] = tr.end_utt
                prev_blk["end_s"] = tr.end_s
                continue
        blocks.append(
            {
                "speaker_id": tr.speaker_id,
                "speaker_name": tr.speaker_name,
                "turns": [tr],
                "last_turn": tr,
                "start_utt": tr.start_utt,
                "end_utt": tr.end_utt,
                "start_s": tr.start_s,
                "end_s": tr.end_s,
            }
        )

    qualifying = [b for b in blocks if (b["end_s"] - b["start_s"]) >= min_s]
    if not qualifying and target_queries:
        qualifying = [b for b in blocks if (b["end_s"] - b["start_s"]) >= 5.0]
        if not qualifying:
            qualifying = [max(blocks, key=lambda b: b["end_s"] - b["start_s"])]

    candidates: list[Candidate] = []
    for idx, blk in enumerate(qualifying, 1):
        su = max(0, min(int(blk["start_utt"]), len(utts) - 1))
        eu = max(su, min(int(blk["end_utt"]), len(utts) - 1))
        dur = max(0.0, blk["end_s"] - blk["start_s"])
        sp_name = str(blk["speaker_name"]).strip()
        blk_turns: list[SpeakerTurn] = blk["turns"]
        main_turn = max(blk_turns, key=lambda t: t.end_s - t.start_s)
        raw_title = (main_turn.title or "").strip()
        if not raw_title:
            title = f"{sp_name} 发言 #{idx:02d}"
        elif sp_name.lower() in raw_title.lower():
            title = raw_title
        else:
            title = f"{sp_name}：{raw_title}"
        if len(title) > 36:
            title = title[:35].rstrip(" ：:，,、") + "…"

        summary = "；".join(t.summary.strip() for t in blk_turns if t.summary.strip()) or main_turn.title
        hook = (utts[su].zh or utts[su].en).strip()
        key_quote = main_turn.key_quote or hook
        chapter_title = ""
        for ch in manifest.metadata.chapters:
            if ch.start_s <= blk["start_s"] <= ch.end_s:
                chapter_title = ch.title
                break

        candidates.append(
            Candidate(
                candidate_id=f"S{idx:02d}",
                topic_ids=[t.turn_id for t in blk_turns],
                categories=["speaker_turn"],
                matched_hot_topics=[],
                chapter_title=chapter_title,
                speaker=sp_name,
                title=title,
                title_en=f"{sp_name} #{idx:02d}",
                slug=_make_slug(f"{sp_name}-{main_turn.turn_id}"),
                start_utt=su,
                end_utt=eu,
                hook=hook,
                reason=f"按发言人切片：{sp_name}（{int(round(dur))}秒）",
                summary=summary[:180],
                key_quote=key_quote,
                score=round(min(9.8, 7.2 + min(2.4, dur / 120.0)), 1),
                needs_multimodal_verify=False,
                disposition="pending",
            )
        )
    return candidates


def sync_topic_map_from_speaker_turns(manifest: ProjectManifest) -> None:
    """Populate topic_map entries mirroring detected speaker turns for UI inspection."""
    manifest.topic_map = [
        TopicMapItem(
            topic_id=t.turn_id,
            start_utt=t.start_utt,
            end_utt=t.end_utt,
            start_s=t.start_s,
            end_s=t.end_s,
            title=f"[{t.speaker_name}] {t.title or '发言'}",
            summary=t.summary,
            is_filler=t.is_filler,
            filler_reason="串场/简短插话" if t.is_filler else "",
        )
        for t in manifest.speaker_turns
    ]


def apply_speaker_plan_fast(
    manifest: ProjectManifest,
    store: ProjectStore,
    cfg: dict[str, Any],
    run_id: str = "speaker_plan",
) -> ProjectManifest:
    """Rebuild speaker clips instantaneously from cached speaker_turns with zero LLM calls."""
    if not manifest.speaker_turns:
        raise ValueError("尚未识别发言人轮次，请先执行「识别发言人」")

    from .verify_and_plan import deduplicate_clip_titles, run_verify_and_plan_stage

    t0 = time.monotonic()
    manifest.clip_plan.mode = "by_speaker"
    sync_topic_map_from_speaker_turns(manifest)
    manifest.candidates = build_speaker_candidates(manifest, cfg)
    manifest.stages["analyze"] = StageStatus(
        status="completed",
        finished_at=utc_now_iso(),
        message=f"按发言人筛选完成：命中 {len(manifest.candidates)} 支候选",
    )
    store.save(manifest)

    manifest = run_verify_and_plan_stage(manifest, store, cfg, run_id, skip_remix=True)
    deduplicate_clip_titles(manifest.clips)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    manifest.stages["verify_and_plan"] = StageStatus(
        status="completed",
        finished_at=utc_now_iso(),
        elapsed_ms=elapsed_ms,
        message=f"按发言人定稿 {len(manifest.clips)} 支切片",
    )
    store.save(manifest)
    target_label = "、".join(manifest.clip_plan.target_speakers) if manifest.clip_plan.target_speakers else "全部发言人"
    store.append_receipt(
        run_id=run_id,
        stage="verify_and_plan",
        actor="human",
        action="apply_speaker_plan",
        elapsed_ms=elapsed_ms,
        summary=f"按发言人快速重算切片（目标: {target_label}）：生成 {len(manifest.clips)} 支切片",
        details={
            "target_speakers": manifest.clip_plan.target_speakers,
            "speaker_min_seconds": manifest.clip_plan.speaker_min_seconds,
            "clip_count": len(manifest.clips),
        },
    )
    return manifest
