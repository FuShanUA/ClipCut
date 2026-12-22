from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..blur_mask import blur_hash_payload, resolve_effective_blur_regions
from ..cancel import JobCancelledError, check_cancelled, run_cancellable_subprocess
from ..crop import crop_hash_payload, resolve_effective_crop
from ..llm import ClipCutLLM, DEFAULT_MULTIMODAL_FALLBACK_MODELS, DEFAULT_TEXT_FALLBACK_MODELS
from ..models import (
    BlurRegion,
    Candidate,
    Chapter,
    ClipItem,
    CropRect,
    KeepRange,
    MultimodalVerdict,
    ProjectManifest,
    RemixItem,
    SpliceConfig,
    TopicMapItem,
    Utterance,
    utc_now_iso,
)
from ..receipts import ProjectStore
from ..splice import (
    apply_cuts_to_ordered_spans,
    build_auto_splice_config,
    resolve_clip_splice_spans,
    resolve_seam_settings,
    splice_hash_payload,
    splice_total_duration,
)
from .content_filter import (
    clip_overlapping_cut_spans,
    compute_clean_cut_render_hash,
    get_active_cut_spans,
    get_active_delete_spans,
    get_clip_delete_spans,
    get_clip_mask_payload,
    get_overlapping_mask_payload,
    is_full_video_desensitized,
    merge_spans,
    subtract_cut_intervals,
)

DANGLING_START_PATTERNS = [
    re.compile(r"^(?:所以|但是|不过|而且|因此|也就是说|这就|那个|这个就是|刚才说的|第二点|第三点)"),
    re.compile(r"^(?:and\s+that'?s|so\s+that'?s|that'?s\s+why|but\s+that|which\s+is\s+why|like\s+i\s+said)", re.IGNORECASE),
]
TERMINAL_PUNCT_RE = re.compile(r"[。！？.!?…\"'”’\)]$")


def _load_audio_envelope(store: ProjectStore) -> tuple[np.ndarray, float]:
    p = store.work_dir / "audio_envelope.npz"
    if not p.exists():
        return np.zeros(0, dtype=np.float32), 0.02
    data = np.load(p)
    return data["rms"], float(data["hop_s"][0])


def snap_bounds_with_acoustic_guard(
    *,
    start_utt: int,
    end_utt: int,
    utterances: list[Utterance],
    rms: np.ndarray,
    hop_s: float,
    video_duration: float,
    cfg: dict[str, Any],
) -> tuple[float, float, int, int, list[str]]:
    """
    BaoCut-inspired pause-midpoint snapping with <40ms short-pause protection.
    Never cuts into neighboring words; snaps cleanly to lowest acoustic energy valley inside inter-utterance pause.
    """
    b_cfg = cfg.get("boundary", {})
    max_pre_s = float(b_cfg.get("max_pre_roll_ms", 350)) / 1000.0
    max_post_s = float(b_cfg.get("max_post_roll_ms", 450)) / 1000.0
    short_guard_s = float(b_cfg.get("short_pause_guard_ms", 40)) / 1000.0

    u_start = utterances[start_utt]
    u_end = utterances[end_utt]
    notes: list[str] = []

    # ── Start boundary ──
    raw_start = u_start.start_s
    prev_end = utterances[start_utt - 1].end_s if start_utt > 0 else 0.0
    gap_before = raw_start - prev_end

    if start_utt == 0:
        snapped_start = max(0.0, raw_start - min(0.15, raw_start))
    elif gap_before < short_guard_s:
        # Short pause (<40ms): keep strictly inside pause, favor not eating previous word
        snapped_start = max(prev_end, raw_start - max(0.0, gap_before * 0.25))
        notes.append(f"句首停顿仅 {int(max(0, gap_before) * 1000)}ms (<40ms)，已启用防吞字边界保护")
    else:
        win_lo = max(prev_end + 0.02, raw_start - min(max_pre_s, gap_before * 0.75))
        win_hi = raw_start
        midpoint = prev_end + min(gap_before * 0.5, max_pre_s)
        if rms.size > 0 and win_hi > win_lo + hop_s:
            i0 = max(0, int(win_lo / hop_s))
            i1 = min(rms.size, max(i0 + 1, int(win_hi / hop_s)))
            valley_idx = i0 + int(np.argmin(rms[i0:i1]))
            snapped_start = valley_idx * hop_s
        else:
            snapped_start = midpoint

    # ── End boundary ──
    raw_end = u_end.end_s
    next_start = utterances[end_utt + 1].start_s if end_utt + 1 < len(utterances) else video_duration
    gap_after = next_start - raw_end

    if end_utt + 1 >= len(utterances):
        snapped_end = min(video_duration, raw_end + min(0.25, max(0.0, video_duration - raw_end)))
    elif gap_after < short_guard_s:
        # Short pause (<40ms): strictly avoid eating next sentence start
        snapped_end = min(next_start, raw_end + max(0.0, gap_after * 0.25))
        notes.append(f"句尾停顿仅 {int(max(0, gap_after) * 1000)}ms (<40ms)，已启用防串入下句保护")
    else:
        win_lo = raw_end
        win_hi = min(next_start - 0.02, raw_end + min(max_post_s, gap_after * 0.75))
        midpoint = raw_end + min(gap_after * 0.5, max_post_s)
        if rms.size > 0 and win_hi > win_lo + hop_s:
            i0 = max(0, int(win_lo / hop_s))
            i1 = min(rms.size, max(i0 + 1, int(win_hi / hop_s)))
            valley_idx = i0 + int(np.argmin(rms[i0:i1]))
            snapped_end = valley_idx * hop_s
        else:
            snapped_end = midpoint

    snapped_start = round(max(0.0, snapped_start), 3)
    snapped_end = round(min(video_duration if video_duration > 0 else snapped_end, max(snapped_start + 0.5, snapped_end)), 3)
    delta_start_ms = int(round((snapped_start - raw_start) * 1000))
    delta_end_ms = int(round((snapped_end - raw_end) * 1000))
    return snapped_start, snapped_end, delta_start_ms, delta_end_ms, notes


def ensure_sentence_completeness(
    start_utt: int,
    end_utt: int,
    utterances: list[Utterance],
    *,
    speaker: str = "",
) -> tuple[int, int, list[str]]:
    """Expand start/end by 1-2 utterances if opening is dangling or closing is mid-sentence."""
    n = len(utterances)
    notes: list[str] = []
    su, eu = start_utt, end_utt
    spk_norm = speaker.strip().lower()

    def _same_speaker(idx: int) -> bool:
        if not spk_norm:
            return True
        u_spk = str(getattr(utterances[idx], "speaker", "") or "").strip().lower()
        return (not u_spk) or (u_spk == spk_norm)

    # Leading dangling check (at most 2 steps backward)
    for _ in range(2):
        if su <= 0 or not _same_speaker(su - 1):
            break
        txt = (utterances[su].zh or utterances[su].en).strip()
        is_dangling = any(p.search(txt) for p in DANGLING_START_PATTERNS)
        prev_txt = (utterances[su - 1].zh or utterances[su - 1].en).strip()
        prev_unfinished = bool(prev_txt) and not TERMINAL_PUNCT_RE.search(prev_txt)
        if is_dangling or prev_unfinished:
            su -= 1
            notes.append(f"句首存在上下文承接/断句，自动前移至 u{su:04d} 保持完整开场")
        else:
            break

    # Trailing completeness check (at most 2 steps forward)
    for _ in range(2):
        if eu + 1 >= n or not _same_speaker(eu + 1):
            break
        txt = (utterances[eu].zh or utterances[eu].en).strip()
        if txt and not TERMINAL_PUNCT_RE.search(txt):
            eu += 1
            notes.append(f"句尾未落在完整终结标点，自动后延至 u{eu:04d}")
        else:
            break

    return su, eu, notes


def compute_clip_render_hash(
    clip: ClipItem,
    render_video: str,
    cut_spans: list[tuple[float, float]] | None = None,
    subtitle_sha256: str = "",
    mask_payload: list[dict[str, Any]] | None = None,
    crop_rect: CropRect | None = None,
    blur_regions: list[BlurRegion] | None = None,
    manifest: ProjectManifest | None = None,
    cfg: dict[str, Any] | None = None,
    include_layout: bool = True,
) -> str:
    payload: dict[str, Any] = {
        "video": render_video,
        "start_s": round(clip.start_s, 3),
        "end_s": round(clip.end_s, 3),
        "title": clip.title,
        "title_en": clip.title_en,
        "slug": clip.slug,
        "index": clip.index,
        "subtitle_sha256": subtitle_sha256,
    }
    sp = resolve_clip_splice_spans(clip)
    if (sp_payload := splice_hash_payload(sp)) is not None:
        payload["splice_spans"] = sp_payload
        ov_raw: list[tuple[float, float]] = []
        for ss, se in sp or []:
            ov_raw.extend(clip_overlapping_cut_spans(ss, se, cut_spans))
        ov = merge_spans(ov_raw, max_gap_s=0.05) if ov_raw else []
    else:
        ov = clip_overlapping_cut_spans(clip.start_s, clip.end_s, cut_spans)
    if ov:
        payload["cut_spans"] = [[s, e] for s, e in ov]
    if mask_payload:
        payload["masks"] = mask_payload
    if (cp := crop_hash_payload(crop_rect)) is not None:
        payload["crop"] = cp
    if (bp := blur_hash_payload(blur_regions)) is not None:
        payload["blur_regions"] = bp
    # 接缝过渡方式只影响多段拼接的成片，单段切片不参与，避免无谓的渲染失效
    if (sp_payload and len(sp_payload) > 1) or ov:
        seam_mode, seam_s = resolve_seam_settings(cfg)
        payload["seam"] = [seam_mode, round(seam_s, 3)]
    if manifest is not None and include_layout:
        nav_fields = _resolve_nav_hash_fields("remix", cfg)
        if nav_fields["screen_layout"] == "portrait":
            payload["clip_portrait_template"] = "v1-portrait-frame"
            payload["screen_layout"] = "portrait"
            payload["nav_color_scheme"] = nav_fields["nav_color_scheme"]
            payload["nav_custom_accent"] = nav_fields["nav_custom_accent"]
            payload["parent_header_title"] = format_clip_parent_title(manifest, clip)
            payload["cover_title"] = clip.cover_title
            payload["summary"] = clip.summary
            payload["hook"] = clip.hook
            payload["key_quote"] = clip.key_quote
            payload["channel_zh"] = manifest.metadata.channel_zh or manifest.metadata.channel
            payload["guest_zh"] = manifest.metadata.guest_zh
            payload["published_date"] = manifest.metadata.published_date
            payload["source_duration_s"] = round(float(manifest.source.duration_s or 0.0), 1)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _remix_item_applies_political(
    item: RemixItem,
    manifest: ProjectManifest,
    clip_by_id: dict[str, ClipItem],
) -> bool:
    cc = manifest.clean_cut
    scope = str(getattr(cc, "desensitize_scope", "full_video") or "full_video")
    if scope == "full_video":
        return bool(cc.apply_to_clips and cc.cut_political_sensitive)
    src_clip = clip_by_id.get(item.source_clip_id) if item.source_clip_id else None
    if src_clip is not None:
        return bool(getattr(src_clip, "desensitize_enabled", False))
    return any(
        getattr(c, "desensitize_enabled", False)
        and min(float(c.end_s), float(item.end_s)) - max(float(c.start_s), float(item.start_s)) > 0.05
        for c in manifest.clips
    )


def _collect_remix_item_filters(
    items: list[RemixItem],
    manifest: ProjectManifest,
    clip_by_id: dict[str, ClipItem],
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    apply_links = bool(manifest.clean_cut.apply_to_clips)
    inc_ads = bool(apply_links and manifest.clean_cut.cut_ads)
    raw_deletes: list[tuple[float, float]] = []
    seen_masks: dict[str, dict[str, Any]] = {}
    for it in items:
        inc_pol = _remix_item_applies_political(it, manifest, clip_by_id)
        if not apply_links and not inc_pol:
            continue
        del_spans = get_active_delete_spans(
            manifest,
            include_political_override=inc_pol,
            include_ads_override=inc_ads,
        )
        raw_deletes.extend(clip_overlapping_cut_spans(it.start_s, it.end_s, del_spans))
        for m in get_overlapping_mask_payload(
            it.start_s,
            it.end_s,
            manifest,
            include_political_override=inc_pol,
            include_ads_override=inc_ads,
            include_global_replace=apply_links,
        ):
            seen_masks[str(m.get("cut_id") or len(seen_masks))] = m
    merged_del = [[round(a, 3), round(b, 3)] for a, b in merge_spans(raw_deletes, max_gap_s=0.05)]
    masks_sorted = sorted(seen_masks.values(), key=lambda x: (float(x.get("start_s", 0.0)), str(x.get("cut_id", ""))))
    return merged_del, masks_sorted


def _collect_compilation_clip_filters(
    clips: list[ClipItem],
    manifest: ProjectManifest,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    raw_deletes: list[tuple[float, float]] = []
    seen_masks: dict[str, dict[str, Any]] = {}
    for c in clips:
        del_spans = get_clip_delete_spans(c, manifest)
        sp = resolve_clip_splice_spans(c, manifest) or [(c.start_s, c.end_s)]
        for s, e in sp:
            raw_deletes.extend(clip_overlapping_cut_spans(s, e, del_spans))
        for m in get_clip_mask_payload(c, manifest):
            seen_masks[str(m.get("cut_id") or len(seen_masks))] = m
    merged_del = [[round(a, 3), round(b, 3)] for a, b in merge_spans(raw_deletes, max_gap_s=0.05)]
    masks_sorted = sorted(seen_masks.values(), key=lambda x: (float(x.get("start_s", 0.0)), str(x.get("cut_id", ""))))
    return merged_del, masks_sorted


GENERIC_COMPILATION_TITLES = {"", "切片精选集", "精选集", "精选合辑", "中长集锦"}
GENERIC_CLEAN_CUT_TITLES = {"", "全片净版", "全片（净版）", "全片（完整版）", "净版全片", "完整版", "全片"}
_GENERIC_REMIX_TITLES = {"", "高光混剪集锦", "全片高光集锦", "高光集锦", "速览混剪"}

COMPILATION_TITLE_SUFFIX = "（中长集锦）"
REMIX_TITLE_SUFFIX = "（速览混剪）"
CLEAN_CUT_TITLE_SUFFIX = "（完整版）"

_FORMAT_SUFFIX_RE = re.compile(
    r"(?:[\s·\-—]*[\(（]\s*(?:净版|完整版|中长集锦|速览混剪|精选|高光混剪|混剪)\s*[\)）]"
    r"|[\s·\-—]+(?:高光混剪|高光集锦|混剪集锦|速览混剪|中长集锦|切片精选集|全片净版|完整版|净版|混剪)"
    r"|(?:全片净版|净版))$",
)


def strip_format_title_suffix(text: str) -> str:
    s = str(text or "").strip()
    while s:
        nxt = _FORMAT_SUFFIX_RE.sub("", s).strip(" ·-—")
        if nxt == s:
            break
        s = nxt
    return s


def _ensure_format_suffix(raw: str, suffix: str, max_total_len: int = 30) -> str:
    core = strip_format_title_suffix(raw)
    if not core:
        return f"全片{suffix}"
    budget = max(8, max_total_len - len(suffix))
    return f"{_trim_zh_title(core, budget)}{suffix}"


def resolve_unified_base_title(manifest: ProjectManifest, raw_title: str = "") -> str:
    """Resolve one canonical shared Chinese base title for Compilation, Remix, and Clean Cut."""
    cleaned_raw = strip_format_title_suffix(raw_title)
    if (
        cleaned_raw
        and cleaned_raw not in GENERIC_COMPILATION_TITLES
        and cleaned_raw not in GENERIC_CLEAN_CUT_TITLES
        and cleaned_raw not in _GENERIC_REMIX_TITLES
        and not is_untranslated_clean_cut_title(manifest, cleaned_raw)
    ):
        return cleaned_raw

    for cand in (
        manifest.remix.title,
        manifest.metadata.original_theme_zh,
        manifest.compilation.title,
        manifest.clean_cut.title,
    ):
        stripped = strip_format_title_suffix(cand)
        if (
            stripped
            and stripped not in GENERIC_COMPILATION_TITLES
            and stripped not in GENERIC_CLEAN_CUT_TITLES
            and stripped not in _GENERIC_REMIX_TITLES
            and _has_cjk(stripped)
        ):
            return stripped

    comp_clips = get_compilation_clips(manifest) or list(manifest.clips)
    if comp_clips:
        first_zh = next((strip_format_title_suffix(c.title) for c in comp_clips if _has_cjk(c.title)), "")
        if first_zh:
            return first_zh

    orig_t = strip_format_title_suffix(manifest.metadata.original_title)
    if orig_t:
        return orig_t
    return "全片"


def resolve_clip_parent_base_title(manifest: ProjectManifest) -> str:
    """Resolve the shared parent video title for standalone clips, matching Remix's title."""
    for raw in (manifest.remix.cover_title, manifest.remix.title):
        stripped = strip_format_title_suffix(raw)
        if (
            stripped
            and stripped not in GENERIC_COMPILATION_TITLES
            and stripped not in GENERIC_CLEAN_CUT_TITLES
            and stripped not in _GENERIC_REMIX_TITLES
            and not is_untranslated_clean_cut_title(manifest, stripped)
        ):
            return stripped
    return resolve_unified_base_title(manifest)


def format_clip_parent_title(manifest: ProjectManifest, clip: ClipItem) -> str:
    """Format '<parent video title>（#NN）' for clip portrait headers and clip covers."""
    base = resolve_clip_parent_base_title(manifest).strip()
    seq = f"#{clip.index:02d}"
    if base:
        return f"{base}（{seq}）"
    fallback = (clip.cover_title or clip.title or "").strip()
    return f"{fallback}（{seq}）" if fallback else seq


def _has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))


def _trim_zh_title(text: str, max_len: int) -> str:
    s = str(text or "").strip()
    if len(s) <= max_len:
        return s
    head = s[:max_len]
    for sep in ("：", ":", "，", ",", "、", "；", ";", "·", "—", "-"):
        pos = head.rfind(sep)
        if pos >= max(4, max_len // 2):
            trimmed = head[:pos].strip(" ：:，,、；;·—-")
            if trimmed:
                return trimmed
    return head.rstrip(" ：:，,、；;·—-")


def is_untranslated_clean_cut_title(manifest: ProjectManifest, title: str | None = None) -> bool:
    """Return True if Clean Cut title is blank, generic, or an untranslated fallback from original_title."""
    t = str(manifest.clean_cut.title if title is None else title or "").strip()
    if t in GENERIC_CLEAN_CUT_TITLES:
        return True
    core = strip_format_title_suffix(t)
    if not core:
        return True
    if _has_cjk(core):
        return False
    orig = str(manifest.metadata.original_title or "").strip()
    if orig and (core.lower() == orig.lower() or orig.lower().startswith(core.lower())):
        return True
    if _has_cjk(manifest.metadata.original_theme_zh):
        return True
    return False


def _ensure_clean_cut_suffix(raw: str, max_total_len: int = 30) -> str:
    return _ensure_format_suffix(raw, CLEAN_CUT_TITLE_SUFFIX, max_total_len=max_total_len)


def build_default_clean_cut_title(manifest: ProjectManifest, raw_title: str = "") -> str:
    """Derive a concise Chinese Clean Cut title with unified （完整版） suffix."""
    base = resolve_unified_base_title(manifest, raw_title)
    if not _has_cjk(base):
        orig_t = strip_format_title_suffix(manifest.metadata.original_title)
        return f"{orig_t}{CLEAN_CUT_TITLE_SUFFIX}" if orig_t else f"全片{CLEAN_CUT_TITLE_SUFFIX}"
    return _ensure_format_suffix(base, CLEAN_CUT_TITLE_SUFFIX, max_total_len=30)


def build_default_remix_title(manifest: ProjectManifest, raw_title: str = "") -> str:
    """Derive a concise Chinese Remix title sharing the unified base title + （速览混剪）."""
    base = resolve_unified_base_title(manifest, raw_title)
    return _ensure_format_suffix(base, REMIX_TITLE_SUFFIX, max_total_len=30)


def distill_clean_cut_title(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any] | None = None,
    run_id: str = "cleancut_title",
    llm: ClipCutLLM | None = None,
) -> str:
    """Use LLM (with deterministic fallback) to generate a concise Chinese Clean Cut title."""
    fallback_title = build_default_clean_cut_title(manifest)
    resolved_cfg = cfg or {}
    models_cfg = resolved_cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model", "qwen3.8-max")
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)
    llm = llm or ClipCutLLM(models_cfg)

    topic_lines = "\n".join(
        f"- {t.title}: {(t.summary or '')[:70]}"
        for t in manifest.topic_map[:10]
        if not t.is_filler and t.title
    )
    if not topic_lines and manifest.clips:
        topic_lines = "\n".join(
            f"- {c.title}: {(c.summary or c.hook or '')[:70]}"
            for c in manifest.clips[:10]
            if c.title
        )
    if not topic_lines and manifest.utterances:
        topic_lines = "\n".join(
            f"- {(u.zh or u.en or '').strip()[:80]}"
            for u in manifest.utterances[:20]
            if (u.zh or u.en or "").strip()
        )

    prompt = f"""请为下面这部完整访谈/节目的“全片净版”拟定一个准确、有吸引力的中文标题。

【节目信息】
- 嘉宾: {manifest.metadata.guest_zh or "未知"}
- 栏目: {manifest.metadata.channel_zh or manifest.metadata.channel or "未知"}
- 原片标题: {manifest.metadata.original_title or ""}
- 原片简介: {(manifest.metadata.description or "")[:300]}
- 核心中文主题: {manifest.metadata.original_theme_zh or ""}

【全片核心内容摘要】
{topic_lines or "（暂无分段摘要）"}

【要求】
- 必须使用自然流畅的简体中文，严禁直接照抄英文原标题；
- 主体长度 <= 22 个汉字，突出核心人物、焦点事件或核心矛盾；
- 结尾可自然附带“（净版）”或保留完整句意，严禁“全网最全”“独家揭秘”等空洞套话；
- 仅输出合法 JSON：{{"clean_cut_title": "..."}}"""

    distilled = ""
    used_model = f"{text_provider}:{text_model}"
    elapsed_ms = 0
    try:
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是深耕科技与商业财经访谈的资深总编，只输出合法 JSON。",
            temperature=0.25,
            max_output_tokens=512,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        cand = str(parsed.get("clean_cut_title") or "").strip()
        if cand and cand not in GENERIC_CLEAN_CUT_TITLES and _has_cjk(cand):
            distilled = _ensure_clean_cut_suffix(cand, max_total_len=28)
        used_model = f"{getattr(res, 'provider', text_provider)}:{getattr(res, 'model', text_model)}"
        elapsed_ms = int(getattr(res, "elapsed_ms", 0) or 0)
    except Exception:
        distilled = ""

    final_title = distilled or fallback_title
    cc = manifest.clean_cut
    was_up_to_date = bool(
        cc.output_file and Path(cc.output_file).exists() and cc.render_hash == cc.last_rendered_hash
    )
    cc.title = final_title
    cc.render_hash = compute_clean_cut_render_hash(manifest, cfg)
    if was_up_to_date:
        cc.last_rendered_hash = cc.render_hash

    if store is not None:
        store.save(manifest)
        store.append_receipt(
            run_id=run_id,
            stage="human_edit",
            actor="ai" if distilled else "system",
            action="distill_clean_cut_title",
            model=used_model if distilled else "",
            elapsed_ms=elapsed_ms,
            summary=f"提炼全片净版标题：{final_title}",
        )
    return final_title


def build_default_compilation_title(manifest: ProjectManifest, raw_title: str = "") -> str:
    """Derive a concise thematic Chinese title for Compilation sharing the unified base title + （中长集锦）."""
    mode = getattr(manifest.clip_plan, "mode", "ai_auto")
    if mode == "by_speaker":
        targets = [str(s).strip() for s in (manifest.clip_plan.target_speakers or []) if str(s).strip()]
        if targets:
            return f"{'、'.join(targets)} 发言精华合集"
    elif mode == "by_topic":
        tq = str(getattr(manifest.clip_plan, "topic_query", "") or "").strip()
        if tq:
            return f"「{_trim_zh_title(tq, 18)}」主题精选合集"
    base = resolve_unified_base_title(manifest, raw_title)
    if base == "全片" and not (manifest.metadata.original_theme_zh or manifest.metadata.original_title or manifest.clips):
        return f"切片精选{COMPILATION_TITLE_SUFFIX}"
    return _ensure_format_suffix(base, COMPILATION_TITLE_SUFFIX, max_total_len=30)


def _dedup_title_key(title: str) -> str:
    return re.sub(r"\s+", "", (title or "").strip()).lower()


def deduplicate_clip_titles(clips: list[ClipItem]) -> None:
    """Ensure clips in the same project/album never share identical titles."""
    zh_nums = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]
    groups: dict[str, list[ClipItem]] = {}
    for clip in clips:
        key = _dedup_title_key(clip.title)
        if not key:
            continue
        groups.setdefault(key, []).append(clip)

    used_keys = {_dedup_title_key(c.title) for c in clips if _dedup_title_key(c.title)}
    for key, group in groups.items():
        if len(group) < 2:
            continue
        used_keys.discard(key)
        for idx, clip in enumerate(group, start=1):
            base = (clip.title or "").strip().rstrip("，,。.;；:：")
            suffix = (
                ("（上）" if idx == 1 else "（下）")
                if len(group) == 2
                else f"（{zh_nums[idx - 1] if idx <= len(zh_nums) else idx}）"
            )
            cand = f"{base}{suffix}"
            while _dedup_title_key(cand) in used_keys:
                cand = f"{base}（#{clip.index:02d}）"
                if _dedup_title_key(cand) in used_keys:
                    cand = f"{base}（{clip.clip_id}）"
                    break
            clip.title = cand
            used_keys.add(_dedup_title_key(cand))


def distill_clip_title(
    manifest: ProjectManifest,
    clip_id: str,
    store: ProjectStore | None,
    cfg: dict[str, Any] | None = None,
    run_id: str = "clip_title",
) -> str:
    """Use LLM (with deterministic fallback) to regenerate a distinct Chinese title for one clip."""
    clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
    if clip is None:
        raise ValueError(f"未找到切片: {clip_id}")

    other_clips = [c for c in manifest.clips if c.clip_id != clip.clip_id and (c.title or "").strip()]
    other_titles = [c.title.strip() for c in other_clips]

    utts_in_range = [
        u
        for u in manifest.utterances
        if clip.start_utt <= u.id <= clip.end_utt and (u.zh or u.en or "").strip()
    ]
    if not utts_in_range and manifest.utterances:
        utts_in_range = [
            u
            for u in manifest.utterances
            if u.end_s > clip.start_s and u.start_s < clip.end_s and (u.zh or u.en or "").strip()
        ]
    picked_utts = _pick_spread_items(utts_in_range, 24)
    transcript_lines = "\n".join(
        f"- [u{u.id:04d}] {(u.zh or u.en or '').strip()[:100]}"
        for u in picked_utts
    )

    resolved_cfg = cfg or {}
    models_cfg = resolved_cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model", "qwen3.8-max")
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)
    llm = ClipCutLLM(models_cfg)

    other_block = "\n".join(f"- {t}" for t in other_titles) or "（暂无其他切片）"
    prompt = f"""请为下面这一支独立视频切片重新拟定一个高信息密度、准确且具差异化的中文标题。

【节目背景】
- 嘉宾: {manifest.metadata.guest_zh or "未知"}
- 栏目: {manifest.metadata.channel_zh or manifest.metadata.channel or "未知"}
- 原片标题: {manifest.metadata.original_title or ""}
- 核心主题: {manifest.metadata.original_theme_zh or ""}

【本切片信息（#{clip.index:02d} · {_fmt_ts(clip.start_s)}–{_fmt_ts(clip.end_s)}）】
- 发言人: {clip.speaker or "未标注"}
- 章节: {clip.chapter_title or "无"}
- 原标题: {clip.title}
- 摘要: {clip.summary or "无"}
- 金句/开头: {clip.key_quote or clip.hook or "无"}
- 字幕节选:
{transcript_lines or "（无字幕节选）"}

【同专辑其他切片已有标题（严禁重复或高度雷同，必须明确区分视角/论点）】
{other_block}

【要求】
- 长度 <= 22 个汉字/字符，开门见山写出本段独有的核心观点、案例或冲突；
- 严禁与上述同专辑其他切片标题重复、同义反复或仅做微调；
- 不要加“#01”“片段一”等机械序号前缀；
- 仅输出合法 JSON：{{"clip_title": "..."}}"""

    distilled = ""
    used_model = f"{text_provider}:{text_model}"
    elapsed_ms = 0
    try:
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是深耕科技与商业财经访谈的资深总编，擅长提炼精准且彼此区分度极高的独立标题，只输出合法 JSON。",
            temperature=0.35,
            max_output_tokens=512,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        cand = str(parsed.get("clip_title") or "").strip()
        if cand:
            distilled = cand[:28].strip()
        used_model = f"{getattr(res, 'provider', text_provider)}:{getattr(res, 'model', text_model)}"
        elapsed_ms = int(getattr(res, "elapsed_ms", 0) or 0)
    except Exception:
        distilled = ""

    fallback_raw = (clip.summary or clip.key_quote or clip.hook or clip.title or f"片段 {clip.index:02d}").strip()
    final_title = distilled or fallback_raw[:24].rstrip("，,。.;；:：")
    clip.title = final_title
    other_keys = {_dedup_title_key(t) for t in other_titles if _dedup_title_key(t)}
    if _dedup_title_key(clip.title) in other_keys:
        deduplicate_clip_titles(manifest.clips)

    if clip.publish_draft is not None:
        clip.publish_draft.title = clip.title
        clip.publish_draft.wechat_title = ""
        if not (clip.cover_title or "").strip():
            clip.publish_draft.cover_title = clip.title
        clip.publish_draft.updated_at = utc_now_iso()

    manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
    manifest.remix.render_hash = compute_remix_render_hash(manifest)
    if store is not None:
        store.save(manifest)
        store.append_receipt(
            run_id=run_id,
            stage="human_edit",
            actor="ai" if distilled else "system",
            action="distill_clip_title",
            model=used_model if distilled else "",
            elapsed_ms=elapsed_ms,
            summary=f"重新生成切片 #{clip.index:02d} 标题：{clip.title}",
        )
    return clip.title


def distill_remix_title(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any] | None = None,
    run_id: str = "remix_title",
) -> str:
    """Use LLM (with deterministic fallback) to regenerate a Chinese Remix title."""
    enabled_items = [it for it in sorted(manifest.remix.items, key=lambda x: x.order) if it.enabled]
    fallback_title = build_default_remix_title(manifest)
    resolved_cfg = cfg or {}
    models_cfg = resolved_cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model", "qwen3.8-max")
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)
    llm = ClipCutLLM(models_cfg)

    item_lines = "\n".join(
        f"- [{it.group_label or it.role}] {it.card_title}: {(it.quote or it.reason or '')[:70]}"
        for it in enabled_items[:12]
    )
    if not item_lines and manifest.clips:
        item_lines = "\n".join(
            f"- #{c.index:02d} {c.title}: {(c.summary or c.hook or '')[:70]}"
            for c in manifest.clips[:10]
        )

    prompt = f"""请为下面这支“高光速览混剪”重新拟定一个凝练、有冲击力的中文标题。

【节目信息】
- 嘉宾: {manifest.metadata.guest_zh or "未知"}
- 栏目: {manifest.metadata.channel_zh or manifest.metadata.channel or "未知"}
- 原片标题: {manifest.metadata.original_title or ""}
- 核心主题: {manifest.metadata.original_theme_zh or ""}
- 总编主旨: {manifest.remix.editorial_thesis or "无"}

【混剪段落】
{item_lines or "（暂无段落明细）"}

【要求】
- 长度 <= 22 个汉字/字符，提炼核心冲突或金句张力；
- 不要自带“（速览混剪）”后缀（系统会自动统一追加）；
- 仅输出合法 JSON：{{"remix_title": "..."}}"""

    distilled = ""
    used_model = f"{text_provider}:{text_model}"
    elapsed_ms = 0
    try:
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是深耕科技与商业财经访谈的资深总编，只输出合法 JSON。",
            temperature=0.35,
            max_output_tokens=512,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        cand = str(parsed.get("remix_title") or "").strip()
        if cand:
            distilled = _ensure_format_suffix(cand, REMIX_TITLE_SUFFIX, max_total_len=30)
        used_model = f"{getattr(res, 'provider', text_provider)}:{getattr(res, 'model', text_model)}"
        elapsed_ms = int(getattr(res, "elapsed_ms", 0) or 0)
    except Exception:
        distilled = ""

    final_title = distilled or fallback_title
    manifest.remix.title = final_title
    if manifest.remix.publish_draft is not None:
        manifest.remix.publish_draft.title = final_title
        manifest.remix.publish_draft.wechat_title = ""
        if not (manifest.remix.cover_title or "").strip():
            manifest.remix.publish_draft.cover_title = final_title
        manifest.remix.publish_draft.updated_at = utc_now_iso()
    manifest.remix.render_hash = compute_remix_render_hash(manifest)
    if store is not None:
        store.save(manifest)
        store.append_receipt(
            run_id=run_id,
            stage="human_edit",
            actor="ai" if distilled else "system",
            action="distill_remix_title",
            model=used_model if distilled else "",
            elapsed_ms=elapsed_ms,
            summary=f"重新生成混剪标题：{final_title}",
        )
    return final_title


def distill_compilation_title(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any] | None = None,
    run_id: str = "comp_title",
) -> str:
    """Use LLM (with deterministic fallback) to distill a thematic Chinese title for selected Compilation clips."""
    clips = get_compilation_clips(manifest) or list(manifest.clips)
    fallback_title = build_default_compilation_title(manifest)
    if not clips:
        manifest.compilation.title = fallback_title
        manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
        if store is not None:
            store.save(manifest)
        return fallback_title

    resolved_cfg = cfg or {}
    models_cfg = resolved_cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model", "qwen3.8-max")
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)
    llm = ClipCutLLM(models_cfg)

    clip_lines = "\n".join(
        f"- #{c.index:02d} [{c.title}]（{round(max(0.0, c.end_s - c.start_s) / 60.0, 1)}m）: {(c.summary or c.hook or '')[:80]}"
        for c in clips[:12]
    )
    prompt = f"""请为下面由多支独立切片串联而成的长视频合辑提炼一个凝练、吸引点开的中文标题。

【访谈信息】
- 嘉宾: {manifest.metadata.guest_zh or "未知"}
- 栏目: {manifest.metadata.channel_zh or manifest.metadata.channel or "未知"}
- 原片标题: {manifest.metadata.original_title or ""}
- 核心主题: {manifest.metadata.original_theme_zh or ""}

【合辑包含的 {len(clips)} 支精选切片】
{clip_lines}

【要求】
- 长度 <= 22 个汉字/字符，信息密度高，体现核心矛盾、人物或关键议题；
- 严禁包含“切片精选集”“合辑第X集”“全网最全”等空洞字眼；
- 仅输出合法 JSON：{{"compilation_title": "..."}}"""

    distilled = ""
    used_model = f"{text_provider}:{text_model}"
    elapsed_ms = 0
    try:
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是深耕科技与商业财经访谈的资深总编，只输出合法 JSON。",
            temperature=0.25,
            max_output_tokens=512,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        cand = str(parsed.get("compilation_title") or "").strip()
        if cand and cand not in GENERIC_COMPILATION_TITLES:
            distilled = _ensure_format_suffix(cand, COMPILATION_TITLE_SUFFIX, max_total_len=30)
        used_model = f"{getattr(res, 'provider', text_provider)}:{getattr(res, 'model', text_model)}"
        elapsed_ms = int(getattr(res, "elapsed_ms", 0) or 0)
    except Exception:
        distilled = ""

    final_title = distilled or fallback_title
    manifest.compilation.title = final_title
    manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
    if store is not None:
        store.save(manifest)
        store.append_receipt(
            run_id=run_id,
            stage="human_edit",
            actor="ai" if distilled else "system",
            action="distill_compilation_title",
            model=used_model if distilled else "",
            elapsed_ms=elapsed_ms,
            summary=f"提炼精选集标题：{final_title}",
        )
    return final_title


def get_compilation_clips(manifest: ProjectManifest) -> list[ClipItem]:
    """Return Compilation's selected clips (independent clip_ids if set, else legacy clip.enabled fallback)."""
    by_id = {c.clip_id: c for c in manifest.clips}
    if manifest.compilation.clip_ids is not None:
        return [by_id[cid] for cid in manifest.compilation.clip_ids if cid in by_id]
    return [c for c in manifest.clips if c.enabled]


def _format_program_context(manifest: ProjectManifest) -> str:
    guest = str(manifest.metadata.guest_zh or "").strip()
    channel = str(manifest.metadata.channel_zh or manifest.metadata.channel or "").strip()
    theme = str(manifest.metadata.original_theme_zh or "").strip()
    if guest and channel:
        return f"{guest}做客{channel}的访谈"
    if channel:
        return f"{channel}本期节目"
    if guest:
        return f"{guest}本期访谈"
    if theme:
        return f"《{theme}》"
    return "本期节目"


def _pick_spread_items(items: list[Any], max_count: int) -> list[Any]:
    if max_count <= 0 or not items:
        return []
    if len(items) <= max_count:
        return list(items)
    if max_count == 1:
        return [items[0]]
    indices: list[int] = []
    for i in range(max_count):
        idx = round(i * (len(items) - 1) / (max_count - 1))
        if idx not in indices:
            indices.append(idx)
    return [items[idx] for idx in indices]


def _dedupe_labels(labels: list[str], max_count: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        s = str(raw or "").strip()
        if not s:
            continue
        key = re.sub(r"\s+", "", s).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= max_count:
            break
    return out


def build_default_clean_cut_description(
    manifest: ProjectManifest,
    *,
    ignore_cached: bool = False,
) -> str:
    """Build an audience-facing Chinese full-video description for Clean Cut without editing parameters."""
    if not ignore_cached:
        cached = str(manifest.clean_cut.publish_desc or "").strip()
        if cached:
            return cached
        full_summary = str(manifest.metadata.full_summary_zh or "").strip()
        if full_summary:
            return full_summary

    lead = _format_program_context(manifest)
    theme = str(manifest.metadata.original_theme_zh or "").strip()
    if theme and theme not in lead:
        if lead.endswith(("访谈", "节目")):
            opening = f"本期为{lead}完整版，核心围绕“{theme}”展开深入对话。"
        else:
            opening = f"本期带来{lead}完整内容，核心围绕“{theme}”展开深入对话。"
    else:
        opening = f"本期为{lead}完整内容。"

    topics = [
        t
        for t in manifest.topic_map
        if not t.is_filler and (str(t.title or "").strip() or str(t.summary or "").strip())
    ]
    detail_line = ""
    if topics:
        if len(topics) <= 3:
            parts: list[str] = []
            total_len = 0
            for t in topics:
                frag = str(t.summary or t.title or "").strip().rstrip("。；;")
                if not frag:
                    continue
                if total_len + len(frag) > 260 and parts:
                    break
                parts.append(frag)
                total_len += len(frag) + 1
            if parts:
                detail_line = f"全片重点探讨：{'；'.join(parts)}。"
        else:
            picked = _pick_spread_items(topics, 6)
            titles = _dedupe_labels(
                [str(t.title or t.summary[:24] or "").strip().rstrip("。；;") for t in picked],
                6,
            )
            if titles:
                detail_line = f"全片涵盖：{'；'.join(titles)}等核心议题。"
    elif manifest.clips:
        picked_clips = _pick_spread_items(list(manifest.clips), 6)
        titles = _dedupe_labels(
            [str(c.title or "").strip().rstrip("。；;") for c in picked_clips],
            6,
        )
        if titles:
            detail_line = f"全片涵盖：{'；'.join(titles)}等核心议题。"
    else:
        raw_desc = str(manifest.metadata.description or "").strip()
        if raw_desc and _has_cjk(raw_desc):
            detail_line = raw_desc[:220]

    return f"{opening}\n{detail_line}".strip() if detail_line else opening


def build_default_remix_description(
    manifest: ProjectManifest,
    *,
    ignore_cached: bool = False,
) -> str:
    """Build an audience-facing Chinese description for AI Remix highlighting featured segments."""
    if not ignore_cached:
        cached = str(manifest.remix.publish_desc or "").strip()
        if cached:
            return cached

    sorted_items = sorted(manifest.remix.items, key=lambda x: x.order)
    active_items = [it for it in sorted_items if it.enabled] or sorted_items
    clip_by_id = {c.clip_id: c for c in manifest.clips}

    raw_labels: list[str] = []
    for it in active_items:
        src_title = ""
        if it.source_clip_id and it.source_clip_id in clip_by_id:
            src_title = str(clip_by_id[it.source_clip_id].title or "").strip()
        cand = (
            str(it.card_title or "").strip()
            or str(it.group_label or "").strip()
            or src_title
            or str(it.quote or "").strip()[:36]
        )
        if cand:
            raw_labels.append(cand)
    unique_labels = _dedupe_labels(raw_labels, 8)
    lead = _format_program_context(manifest)
    if unique_labels:
        opening = f"本视频为{lead}的高光混剪，浓缩串联全片核心观点与高能片段："
        bullets = "\n".join(f"{idx}. {label}" for idx, label in enumerate(unique_labels, 1))
        return f"{opening}\n{bullets}"
    return f"本视频为{lead}的高光混剪，提炼全片最具看点的核心观点与精彩对话。"


def build_default_compilation_description(
    manifest: ProjectManifest,
    *,
    ignore_cached: bool = False,
) -> str:
    """Build an audience-facing Chinese description for Compilation listing its selected clips."""
    if not ignore_cached:
        cached = str(manifest.compilation.publish_desc or "").strip()
        if cached:
            return cached

    selected_clips = get_compilation_clips(manifest)
    titles = _dedupe_labels(
        [str(c.title or c.cover_title or "").strip() for c in selected_clips],
        12,
    )
    lead = _format_program_context(manifest)
    if titles:
        opening = f"本视频为{lead}的精选片段合辑，完整收录以下核心内容："
        bullets = "\n".join(f"{idx}. {title}" for idx, title in enumerate(titles, 1))
        return f"{opening}\n{bullets}"
    return f"本视频为{lead}的精选片段合辑，收录全片核心精彩对话。"


def build_default_target_description(
    manifest: ProjectManifest,
    target: str,
    *,
    ignore_cached: bool = False,
) -> str:
    """Resolve default audience-facing description for clean_cut, remix, compilation, or a clip."""
    if target == "clean_cut":
        return build_default_clean_cut_description(manifest, ignore_cached=ignore_cached)
    if target == "remix":
        return build_default_remix_description(manifest, ignore_cached=ignore_cached)
    if target == "compilation":
        return build_default_compilation_description(manifest, ignore_cached=ignore_cached)
    for clip in manifest.clips:
        if clip.clip_id == target:
            return str(clip.summary or clip.reason or clip.title or "").strip()
    raise ValueError(f"未找到目标切片或成片: {target}")


def distill_target_publish_description(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any] | None,
    target: str,
    run_id: str = "pub_desc",
) -> str:
    """Use LLM (with deterministic fallback) to distill a natural Chinese publish description."""
    target_clip: ClipItem | None = None
    if target not in ("clean_cut", "remix", "compilation"):
        target_clip = next((c for c in manifest.clips if c.clip_id == target), None)
        if target_clip is None:
            raise ValueError(f"未找到目标切片或成片: {target}")

    fallback_desc = build_default_target_description(manifest, target, ignore_cached=True)
    resolved_cfg = cfg or {}
    models_cfg = resolved_cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model", "qwen3.8-max")
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)
    llm = ClipCutLLM(models_cfg)

    guest = manifest.metadata.guest_zh or "未知"
    channel = manifest.metadata.channel_zh or manifest.metadata.channel or "未知"
    theme = manifest.metadata.original_theme_zh or manifest.metadata.original_title or ""

    if target == "clean_cut":
        topic_lines = "\n".join(
            f"- {t.title}: {t.summary}"
            for t in manifest.topic_map
            if not t.is_filler and (t.title or t.summary)
        )
        if not topic_lines and manifest.clips:
            topic_lines = "\n".join(
                f"- {c.title}: {(c.summary or c.hook or '')[:90]}"
                for c in manifest.clips
                if c.title
            )
        if not topic_lines and manifest.utterances:
            topic_lines = "\n".join(
                f"- {(u.zh or u.en or '').strip()[:80]}"
                for u in _pick_spread_items(manifest.utterances, 24)
                if (u.zh or u.en or "").strip()
            )
        prompt = f"""请为下面这部完整访谈/节目的“全片完整版”撰写一段面向观众的视频简介文案（120~220字）。

【节目信息】
- 嘉宾: {guest}
- 栏目: {channel}
- 核心主题: {theme}
- 原片简介: {(manifest.metadata.description or "")[:300]}

【全片话题脉络】
{topic_lines or "（暂无分段摘要）"}

【写作要求】
- 使用自然流畅、信息密度高的简体中文，写给平台观众看：讲清人物/节目背景、核心议题与主要观点/结论；
- 严禁出现任何剪辑/合规技术参数或内部处理词（如“广告”“删敏”“遮蔽”“剪除”“净版参数”“字幕句数”“切片数”等）；
- 严禁空洞营销套话；
- 仅输出合法 JSON：{{"description": "..."}}"""
    elif target == "remix":
        sorted_items = sorted(manifest.remix.items, key=lambda x: x.order)
        active_items = [it for it in sorted_items if it.enabled] or sorted_items
        seen_segs: set[str] = set()
        seg_lines_list: list[str] = []
        clip_by_id = {c.clip_id: c for c in manifest.clips}
        for it in active_items:
            src_title = clip_by_id[it.source_clip_id].title if it.source_clip_id in clip_by_id else ""
            title_part = str(it.card_title or it.group_label or src_title or "").strip()
            detail_part = str(it.macro_intent or it.reason or it.quote or "").strip()[:90]
            dedupe_key = re.sub(r"\s+", "", f"{title_part}|{detail_part}").lower()
            if dedupe_key in seen_segs:
                continue
            seen_segs.add(dedupe_key)
            seg_lines_list.append(f"- {title_part}: {detail_part}" if title_part else f"- {detail_part}")
        prompt = f"""请为下面这支“高光混剪”视频撰写一段面向观众的简体中文简介文案（100~220字）。

【节目信息】
- 嘉宾: {guest}
- 栏目: {channel}
- 混剪标题: {manifest.remix.title or theme}

【混剪串联的核心片段】
{chr(10).join(seg_lines_list) or "（暂无片段明细）"}

【写作要求】
- 明确说明本视频为全片的高光混剪，并用清晰条理介绍片中串联的核心片段与亮点观点；
- 严禁抄录后台编导术语或技术参数（如“舍弃旁支”“避免流水账”“BGM”“段落数”“切片参数”等）；
- 仅输出合法 JSON：{{"description": "..."}}"""
    elif target == "compilation":
        comp_clips = get_compilation_clips(manifest)
        clip_lines = "\n".join(
            f"- {c.title}: {(c.summary or c.hook or '')[:90]}"
            for c in comp_clips
            if c.title or c.summary
        )
        prompt = f"""请为下面这支“精选片段合辑”长视频撰写一段面向观众的简体中文简介文案（100~260字）。

【节目信息】
- 嘉宾: {guest}
- 栏目: {channel}
- 合辑标题: {manifest.compilation.title or theme}

【收录的精选片段】
{clip_lines or "（暂无片段明细）"}

【写作要求】
- 明确说明本视频为访谈的精选片段合辑，并清晰介绍所收录的各个核心片段内容，帮助观众快速了解看点；
- 严禁使用“独立切片”“共X支”或时长、渲染等技术参数口吻；
- 仅输出合法 JSON：{{"description": "..."}}"""
    else:
        assert target_clip is not None
        prompt = f"""请为下面这支访谈精彩片段撰写一段面向观众的简体中文简介文案（80~160字）。

【节目与片段信息】
- 嘉宾: {guest}
- 栏目: {channel}
- 片段标题: {target_clip.title}
- 现有摘要: {target_clip.summary or ""}
- 开场钩子: {target_clip.hook or ""}
- 核心金句: {target_clip.key_quote or ""}

【写作要求】
- 自然流畅的简体中文，直接交代谈话核心问题与嘉宾关键判断；
- 严禁技术参数、时间戳或后台字段词；
- 仅输出合法 JSON：{{"description": "..."}}"""

    distilled = ""
    used_model = f"{text_provider}:{text_model}"
    elapsed_ms = 0
    try:
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是深耕科技与商业财经访谈的资深总编，只输出合法 JSON。",
            temperature=0.3,
            max_output_tokens=1024,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        cand = str(parsed.get("description") or "").strip()
        if cand and _has_cjk(cand):
            distilled = cand
        used_model = f"{getattr(res, 'provider', text_provider)}:{getattr(res, 'model', text_model)}"
        elapsed_ms = int(getattr(res, "elapsed_ms", 0) or 0)
    except Exception:
        distilled = ""

    final_desc = distilled or fallback_desc
    if target == "clean_cut":
        manifest.clean_cut.publish_desc = final_desc
        manifest.metadata.full_summary_zh = final_desc
    elif target == "remix":
        manifest.remix.publish_desc = final_desc
    elif target == "compilation":
        manifest.compilation.publish_desc = final_desc
    elif target_clip is not None:
        target_clip.summary = final_desc

    if store is not None:
        store.save(manifest)
        store.append_receipt(
            run_id=run_id,
            stage="human_edit",
            actor="ai" if distilled else "system",
            action="distill_publish_desc",
            model=used_model if distilled else "",
            elapsed_ms=elapsed_ms,
            summary=f"提炼 {target} 发布简介（{len(final_desc)} 字）",
        )
    return final_desc


def distill_wechat_short_title(
    title: str,
    *,
    manifest: ProjectManifest | None = None,
    target: str = "",
    cfg: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Smart-shorten a long Chinese/English title into a <=16-char WeChat Channels title.

    Returns `(short_title, source)` where source is `"original" | "llm" | "rule"`.
    """
    from ..publish.publishers import (
        WECHAT_TITLE_MAX_CHARS,
        clean_wechat_title_chars,
        smart_shorten_wechat_title_rule,
    )

    raw = str(title or "").strip()
    if not raw:
        return "", "original"
    cleaned_raw = clean_wechat_title_chars(raw)
    if cleaned_raw and len(cleaned_raw) <= WECHAT_TITLE_MAX_CHARS:
        return cleaned_raw, "original"

    fallback = smart_shorten_wechat_title_rule(raw, max_chars=WECHAT_TITLE_MAX_CHARS)
    resolved_cfg = cfg or {}
    models_cfg = resolved_cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model", "qwen3.8-max")
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)

    guest = ""
    theme = ""
    target_hint = ""
    if manifest is not None:
        guest = (manifest.metadata.guest_zh or "").strip()
        theme = (manifest.metadata.original_theme_zh or manifest.metadata.original_title or "").strip()
        if target and target not in ("clean_cut", "remix", "compilation"):
            clip_obj = next((c for c in manifest.clips if c.clip_id == target), None)
            if clip_obj and clip_obj.summary:
                target_hint = clip_obj.summary.strip()[:120]

    ctx_lines = [f"- 长标题: {raw}"]
    if guest:
        ctx_lines.append(f"- 嘉宾: {guest}")
    if theme:
        ctx_lines.append(f"- 节目主题: {theme}")
    if target_hint:
        ctx_lines.append(f"- 内容摘要: {target_hint}")

    prompt = (
        "请将下面的视频长标题智能精炼为【微信视频号短标题】，严格满足字数与标点规范：\n\n"
        + "\n".join(ctx_lines)
        + "\n\n【硬性要求】\n"
        f"- 必须严格不超过 {WECHAT_TITLE_MAX_CHARS} 个字符（含汉字、英文字母、数字、空格与标点，建议 8~15 字），绝对禁止截断半句话或半个英文单词；\n"
        "- 保留长标题的核心主体、关键矛盾或结论，不要变成空洞口号；去掉“（速览混剪）”“（净版）”“某某高管：”等冗余前缀后缀；\n"
        "- 仅可使用汉字、英文字母、数字、空格、书名号《》、中文冒号：、加号+、问号?、百分号%；禁用逗号、顿号、破折号、竖线；\n"
        '- 仅输出合法 JSON：{"wechat_title": "..."}'
    )
    try:
        llm = ClipCutLLM(models_cfg)
        res = llm.generate_json(
            prompt=prompt,
            model=text_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是资深科技财经短视频总编，擅长提炼精准且不超过16字的视频号短标题，只输出合法 JSON。",
            temperature=0.2,
            max_output_tokens=256,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        cand = clean_wechat_title_chars(str(parsed.get("wechat_title") or ""))
        if 4 <= len(cand) <= WECHAT_TITLE_MAX_CHARS:
            return cand, "llm"
        if len(cand) > WECHAT_TITLE_MAX_CHARS:
            shortened_cand = smart_shorten_wechat_title_rule(cand, max_chars=WECHAT_TITLE_MAX_CHARS)
            if 4 <= len(shortened_cand) <= WECHAT_TITLE_MAX_CHARS:
                return shortened_cand, "llm"
    except Exception:
        pass
    return fallback, "rule"


def resolve_remix_source_mode(manifest: ProjectManifest) -> str:
    """Resolve effective Remix source mode: compilation (default) | manual_clips | prompt | ai_auto."""
    raw = str(getattr(manifest.remix, "source_mode", "compilation") or "compilation").strip().lower()
    if raw not in ("compilation", "manual_clips", "prompt", "ai_auto"):
        raw = "compilation"
    # Backwards compatibility for legacy manifests/tests that only set source_clip_ids
    if raw == "compilation" and manifest.remix.source_clip_ids is not None:
        return "manual_clips" if len(manifest.remix.source_clip_ids) > 0 else "ai_auto"
    return raw


def get_remix_source_clips(manifest: ProjectManifest) -> tuple[list[ClipItem], bool]:
    """Return (candidate_clips, user_filtered) for AI Remix planning according to source_mode."""
    mode = resolve_remix_source_mode(manifest)
    if mode == "ai_auto":
        return list(manifest.clips), False
    if mode == "prompt":
        return list(manifest.clips), False
    if mode == "manual_clips":
        if manifest.remix.source_clip_ids is not None:
            by_id = {c.clip_id: c for c in manifest.clips}
            picked = [by_id[cid] for cid in manifest.remix.source_clip_ids if cid in by_id]
            if picked:
                return picked, True
        enabled_clips = [c for c in manifest.clips if c.enabled]
        if enabled_clips:
            return enabled_clips, True
        return list(manifest.clips), False
    # Default: "compilation" — strictly follow clips selected in Compilation
    comp_clips = get_compilation_clips(manifest)
    if comp_clips:
        return comp_clips, True
    return list(manifest.clips), False


def compute_remix_source_signature(manifest: ProjectManifest) -> str:
    source_clips, user_filtered = get_remix_source_clips(manifest)
    eff_mode = resolve_remix_source_mode(manifest)
    payload: dict[str, Any] = {
        "mode": eff_mode if eff_mode in ("prompt", "ai_auto") else ("selected" if user_filtered else "auto_all"),
        "source_mode": eff_mode,
        "custom_prompt": (manifest.remix.custom_prompt or "").strip() if eff_mode == "prompt" else "",
        "clips": [
            {"id": c.clip_id, "start_utt": c.start_utt, "end_utt": c.end_utt}
            for c in source_clips
        ],
        "pool_ids": [] if user_filtered else [p.candidate_id for p in manifest.remix_only_pool],
    }
    if source_clips:
        hit_del, _ = _collect_compilation_clip_filters(source_clips, manifest)
        if hit_del:
            payload["active_cuts"] = hit_del
    elif manifest.clean_cut.apply_to_clips and manifest.utterances:
        n_u = len(manifest.utterances)
        intervals: list[tuple[float, float]] = []
        for p in manifest.remix_only_pool:
            if 0 <= p.start_utt <= p.end_utt < n_u:
                intervals.append((manifest.utterances[p.start_utt].start_s, manifest.utterances[p.end_utt].end_s))
        del_spans = get_active_delete_spans(manifest)
        raw_deletes: list[tuple[float, float]] = []
        for s, e in intervals:
            raw_deletes.extend(clip_overlapping_cut_spans(s, e, del_spans))
        hit_del = [[round(a, 3), round(b, 3)] for a, b in merge_spans(raw_deletes, max_gap_s=0.05)]
        if hit_del:
            payload["active_cuts"] = hit_del
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _resolve_nav_hash_fields(target: str = "remix", cfg: dict[str, Any] | None = None) -> dict[str, str]:
    try:
        if cfg is not None:
            nav = (cfg.get("navigation", {}) or {})
        else:
            from ..config import load_editorial_config

            nav = load_editorial_config().get("navigation", {}) or {}
    except Exception:
        nav = {}
    valid_styles = ("top_nav", "both", "title_card")
    base_style = str(nav.get("style") or "top_nav").strip().lower()
    if base_style not in valid_styles:
        base_style = "top_nav"
    key = "compilation_style" if target == "compilation" else "remix_style"
    style = str(nav.get(key) or base_style).strip().lower()
    if style not in valid_styles:
        style = base_style
    screen_layout = str(nav.get("screen_layout") or "portrait").strip().lower()
    if screen_layout not in ("portrait", "landscape"):
        screen_layout = "portrait"
    scheme = str(nav.get("color_scheme") or "tiffany").strip().lower()
    custom_accent = str(nav.get("custom_accent") or "#0ABAB5").strip().upper()
    progress_bar = str(nav.get("progress_bar") or "global").strip().lower()
    if progress_bar not in ("off", "segment", "global"):
        progress_bar = "global"
    return {
        "nav_style": style,
        "screen_layout": screen_layout,
        "nav_color_scheme": scheme,
        "nav_custom_accent": custom_accent if scheme == "custom" else "",
        "nav_progress_bar": progress_bar,
    }


def compute_remix_render_hash(manifest: ProjectManifest) -> str:
    r = manifest.remix
    enabled_items = [it for it in sorted(r.items, key=lambda x: x.order) if it.enabled]
    nav_fields = _resolve_nav_hash_fields("remix")
    clip_by_id = {c.clip_id: c for c in manifest.clips}
    proj_cp = crop_hash_payload(resolve_effective_crop(manifest))
    proj_bp = blur_hash_payload(resolve_effective_blur_regions(manifest))
    item_entries: list[dict[str, Any]] = []
    for it in enabled_items:
        entry: dict[str, Any] = {
            "id": it.remix_id,
            "order": it.order,
            "theme_id": it.theme_id,
            "group": it.group_label,
            "card": it.card_title,
            "start_s": round(it.start_s, 3),
            "end_s": round(it.end_s, 3),
        }
        src_clip = clip_by_id.get(it.source_clip_id) if it.source_clip_id else None
        item_cp = crop_hash_payload(resolve_effective_crop(manifest, src_clip))
        if item_cp != proj_cp:
            entry["crop"] = item_cp
        item_bp = blur_hash_payload(resolve_effective_blur_regions(manifest, src_clip))
        if item_bp != proj_bp:
            entry["blur_regions"] = item_bp
        item_entries.append(entry)
    if r.card_mode == "every":
        nav_seg_count = len(enabled_items)
    else:
        nav_seg_count = len(
            {(it.group_label or "").strip() or (it.theme_id or "").strip() or it.remix_id for it in enabled_items}
        )
    effective_top_nav = bool(
        nav_fields["nav_style"] in ("top_nav", "both") and r.card_mode != "none" and nav_seg_count > 1
    )
    payload: dict[str, Any] = {
        "video": manifest.source.render_video,
        "card_template": "v6-top-nav-bar" if nav_fields["nav_style"] in ("top_nav", "both") else "v6-title-card",
        "effective_top_nav": effective_top_nav,
        **nav_fields,
        "channel_zh": manifest.metadata.channel_zh or manifest.metadata.channel,
        "guest_zh": manifest.metadata.guest_zh,
        "published_date": manifest.metadata.published_date,
        "card_mode": r.card_mode,
        "card_duration_s": r.card_duration_s,
        "card_fade_s": r.card_fade_s,
        "enable_sfx": r.enable_sfx,
        "enable_bgm": r.enable_bgm,
        "bgm_volume": r.bgm_volume,
        "sfx_volume": r.sfx_volume,
        "bgm_path": r.bgm_path,
        "sfx_path": r.sfx_path,
        "items": item_entries,
    }
    if proj_cp is not None:
        payload["crop"] = proj_cp
    if proj_bp is not None:
        payload["blur_regions"] = proj_bp
    hit_del, hit_masks = _collect_remix_item_filters(enabled_items, manifest, clip_by_id)
    if hit_del:
        payload["active_cuts"] = hit_del
    if hit_masks:
        payload["masks"] = hit_masks
    if not r.manual_script_locked and r.planned_source_signature:
        cur_sig = compute_remix_source_signature(manifest)
        if r.planned_source_signature != cur_sig:
            payload["pending_replan_for"] = cur_sig
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def compute_compilation_render_hash(manifest: ProjectManifest) -> str:
    comp = manifest.compilation
    enabled_clips = get_compilation_clips(manifest)
    nav_fields = _resolve_nav_hash_fields("compilation")
    proj_cp = crop_hash_payload(resolve_effective_crop(manifest))
    proj_bp = blur_hash_payload(resolve_effective_blur_regions(manifest))
    clip_entries: list[dict[str, Any]] = []
    for c in enabled_clips:
        entry: dict[str, Any] = {
            "id": c.clip_id,
            "title": c.title,
            "cover_title": c.cover_title,
            "start_s": round(c.start_s, 3),
            "end_s": round(c.end_s, 3),
        }
        clip_cp = crop_hash_payload(resolve_effective_crop(manifest, c))
        if clip_cp != proj_cp:
            entry["crop"] = clip_cp
        clip_bp = blur_hash_payload(resolve_effective_blur_regions(manifest, c))
        if clip_bp != proj_bp:
            entry["blur_regions"] = clip_bp
        if (sp_payload := splice_hash_payload(resolve_clip_splice_spans(c, manifest))) is not None:
            entry["splice_spans"] = sp_payload
        clip_entries.append(entry)
    effective_top_nav = bool(nav_fields["nav_style"] in ("top_nav", "both") and len(enabled_clips) > 1)
    payload: dict[str, Any] = {
        "video": manifest.source.render_video,
        "nav_template": "v6-top-nav-bar" if nav_fields["nav_style"] in ("top_nav", "both") else "v6-title-card",
        "effective_top_nav": effective_top_nav,
        **nav_fields,
        "channel_zh": manifest.metadata.channel_zh or manifest.metadata.channel,
        "guest_zh": manifest.metadata.guest_zh,
        "published_date": manifest.metadata.published_date,
        "title": comp.title,
        "cover_title": comp.cover_title,
        "card_duration_s": comp.card_duration_s,
        "card_fade_s": comp.card_fade_s,
        "clips": clip_entries,
    }
    if proj_cp is not None:
        payload["crop"] = proj_cp
    if proj_bp is not None:
        payload["blur_regions"] = proj_bp
    hit_del, hit_masks = _collect_compilation_clip_filters(enabled_clips, manifest)
    if hit_del:
        payload["active_cuts"] = hit_del
    if hit_masks:
        payload["masks"] = hit_masks
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _extract_verify_preview(video_path: Path, start_s: float, end_s: float, out_path: Path) -> bool:
    """Cut a tiny 480p 2fps + 64k mono clip (capped at 75s around peak) for cheap multimodal verification."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = min(75.0, max(5.0, end_s - start_s))
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-vf",
        "fps=2,scale=-2:480",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "32",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        str(out_path),
    ]
    # 4K sources can take over a minute to decode even when the preview is tiny.
    res = run_cancellable_subprocess(cmd, capture_output=True, text=True, timeout=240)
    return res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024


def _verify_exciting_candidates(
    manifest: ProjectManifest,
    store: ProjectStore,
    cfg: dict[str, Any],
    llm: ClipCutLLM,
    run_id: str,
) -> None:
    models_cfg = cfg.get("models", {})
    mm_provider = models_cfg.get("multimodal_provider", "dashscope")
    verify_model = models_cfg.get("multimodal_model") or models_cfg.get("verify_model") or "qwen3-vl-plus"
    mm_fallbacks = list(models_cfg.get("multimodal_fallback_models") or DEFAULT_MULTIMODAL_FALLBACK_MODELS)
    max_checks = int(models_cfg.get("max_multimodal_checks", 8))

    to_verify = [c for c in manifest.candidates if c.needs_multimodal_verify]
    to_verify.sort(key=lambda c: c.score, reverse=True)
    to_verify = to_verify[:max_checks]

    if not to_verify:
        store.append_receipt(
            run_id=run_id,
            stage="verify_and_plan",
            actor="system",
            action="multimodal_verify_skip",
            summary="无需要多模态复核的情绪/动作候选段",
        )
        return

    analysis_video = Path(manifest.source.analysis_video)
    preview_dir = store.work_dir / "verify_previews"
    utts = manifest.utterances

    verdicts_summary: list[dict[str, Any]] = []
    for cand in to_verify:
        check_cancelled()
        s_t = utts[cand.start_utt].start_s
        e_t = utts[cand.end_utt].end_s
        preview_path = preview_dir / f"{cand.candidate_id}.mp4"
        store.log(f"[verify_and_plan] 多模态复核 {cand.candidate_id}: {cand.title} ({s_t:.1f}s-{e_t:.1f}s)")

        ok = _extract_verify_preview(analysis_video, s_t, e_t, preview_path)
        if not ok:
            cand.multimodal = MultimodalVerdict(
                status="unverified",
                error="ffmpeg 提取低码率复核预览失败",
            )
            continue

        video_bytes = preview_path.read_bytes()
        prompt = f"""你正在复核一段被标记为「精彩对话（情绪高涨/大笑/大幅度动作/激烈论辩）」的视频片段。
片段标题：{cand.title}
初筛理由：{cand.reason}

请真实观看画面并聆听声音，严格判断该片段是否确实具备以下至少一项强表现力：
1. 明显大笑、发自内心的幽默互动或强烈表情变化；
2. 明显的大幅度肢体动作、手势强调或情绪激动；
3. 激烈的论辩、打断、反问、提高音量或锋利交锋。

严格输出 JSON：
{{
  "verdict": "pass | downgrade | reject",
  "intensity_score": 0.0,
  "seen_motion": "具体描述你在画面中实际看到的表情、手势或肢体动作",
  "heard_emotion": "具体描述你在声音中听到的笑声、语调起伏、抢话或辩论张力",
  "evidence": "一句总结判定依据（若只是平淡讲述，应给 downgrade 或 reject）"
}}"""
        try:
            res = llm.generate_json(
                prompt=prompt,
                model=verify_model,
                provider=mm_provider,
                fallback_models=mm_fallbacks,
                temperature=0.1,
                max_output_tokens=1024,
                media_bytes=video_bytes,
                media_mime="video/mp4",
            )
            d = res.parsed if isinstance(res.parsed, dict) else {}
            v = str(d.get("verdict", "pass")).lower()
            if v not in ("pass", "downgrade", "reject"):
                v = "pass"
            cand.multimodal = MultimodalVerdict(
                status=v,  # type: ignore[arg-type]
                model=f"{res.provider}:{res.model}",
                seen_motion=str(d.get("seen_motion") or ""),
                heard_emotion=str(d.get("heard_emotion") or ""),
                intensity_score=float(d.get("intensity_score") or 0.0),
                evidence=str(d.get("evidence") or ""),
                clip_preview_path=str(preview_path),
            )
            verdicts_summary.append(
                {
                    "candidate_id": cand.candidate_id,
                    "title": cand.title,
                    "verdict": v,
                    "intensity_score": cand.multimodal.intensity_score,
                    "seen_motion": cand.multimodal.seen_motion,
                    "heard_emotion": cand.multimodal.heard_emotion,
                    "evidence": cand.multimodal.evidence,
                }
            )
            store.append_receipt(
                run_id=run_id,
                stage="verify_and_plan",
                actor="ai",
                action="multimodal_verify",
                model=f"{res.provider}:{res.model}",
                prompt_tokens=res.prompt_tokens,
                output_tokens=res.output_tokens,
                elapsed_ms=res.elapsed_ms,
                summary=f"多模态复核 {cand.candidate_id} [{v.upper()}] (强度 {cand.multimodal.intensity_score:.1f}): {cand.multimodal.evidence[:90]}",
                details=verdicts_summary[-1],
            )
        except JobCancelledError:
            raise
        except Exception as exc:
            cand.multimodal = MultimodalVerdict(
                status="unverified",
                clip_preview_path=str(preview_path),
                error=str(exc),
            )
            store.append_receipt(
                run_id=run_id,
                stage="verify_and_plan",
                actor="system",
                action="multimodal_verify",
                summary=f"多模态复核 {cand.candidate_id} 超时或失败，标记 unverified 继续流程",
                error=str(exc),
            )


def _interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    if inter <= 0:
        return 0.0
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _merge_overlapping_candidates(
    cands: list[Candidate],
    utterances: list[Utterance],
    iou_thresh: float,
) -> list[Candidate]:
    # Higher score wins primary metadata; merge overlapping intervals
    ordered = sorted(cands, key=lambda c: c.score, reverse=True)
    kept: list[Candidate] = []
    for c in ordered:
        c0, c1 = utterances[c.start_utt].start_s, utterances[c.end_utt].end_s
        merged = False
        for k in kept:
            k0, k1 = utterances[k.start_utt].start_s, utterances[k.end_utt].end_s
            iou = _interval_iou(c0, c1, k0, k1)
            if iou >= iou_thresh:
                # Merge categories, hot topics, and topic IDs into stronger candidate
                for cat in c.categories:
                    if cat not in k.categories:
                        k.categories.append(cat)
                for ht in c.matched_hot_topics:
                    if ht not in k.matched_hot_topics:
                        k.matched_hot_topics.append(ht)
                for tid in c.topic_ids:
                    if tid not in k.topic_ids:
                        k.topic_ids.append(tid)
                for key in ("keep_ranges", "dropped_ranges"):
                    extra = list(getattr(c, key, None) or [])
                    if extra:
                        combined = list(getattr(k, key, None) or []) + extra
                        combined.sort(key=lambda r: (r.start_utt, r.end_utt))
                        setattr(k, key, combined)
                c.disposition = "merged"
                c.disposition_reason = f"与更强候选 {k.candidate_id} 重叠度 {iou:.2f} >= {iou_thresh}，已合并标签"
                merged = True
                break
        if not merged:
            kept.append(c)
    kept.sort(key=lambda c: c.start_utt)
    return kept


def _norm_chapter_name(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def _pick_stronger_multimodal(a: MultimodalVerdict, b: MultimodalVerdict) -> MultimodalVerdict:
    rank = {"pass": 4, "downgrade": 3, "not_required": 2, "unverified": 1, "reject": 0}
    ra = (rank.get(a.status, 0), float(a.intensity_score or 0.0))
    rb = (rank.get(b.status, 0), float(b.intensity_score or 0.0))
    return a if ra >= rb else b


def _consolidate_adjacent_candidates(
    cands: list[Candidate],
    utterances: list[Utterance],
    manifest: ProjectManifest,
    cfg: dict[str, Any],
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """
    Merge adjacent short/medium fragments within the same chapter or narrative arc
    so long interviews produce cohesive standalone clips rather than micro-fragments.
    """
    if len(cands) <= 1 or not utterances:
        return sorted(cands, key=lambda c: (c.start_utt, c.end_utt)), []

    dur_cfg = cfg.get("clip_duration", {})
    min_s = float(dur_cfg.get("min_seconds", 90))
    max_s = float(dur_cfg.get("max_seconds", 360))
    ideal_max_s = float(dur_cfg.get("ideal_max_seconds", 270))
    max_gap_s = float(dur_cfg.get("adjacent_merge_max_gap_s", 12.0))
    trigger_s = float(dur_cfg.get("adjacent_merge_trigger_seconds", 135.0))

    chapters = manifest.metadata.chapters or []
    dur_total = float(manifest.source.duration_s or 0.0)
    avg_ch_s = (dur_total / len(chapters)) if chapters and dur_total > 0 else 0.0
    is_dense_chapters = len(chapters) > 18 or (len(chapters) >= 12 and avg_ch_s < 150.0) or (len(chapters) >= 4 and avg_ch_s < 90.0)

    ordered = sorted(cands, key=lambda c: (c.start_utt, c.end_utt))
    consolidated: list[Candidate] = []
    merge_logs: list[dict[str, Any]] = []

    for curr in ordered:
        if not consolidated:
            consolidated.append(curr)
            continue

        prev = consolidated[-1]
        p0, p1 = utterances[prev.start_utt].start_s, utterances[prev.end_utt].end_s
        c0, c1 = utterances[curr.start_utt].start_s, utterances[curr.end_utt].end_s
        prev_dur = max(0.0, p1 - p0)
        curr_dur = max(0.0, c1 - c0)
        gap = c0 - p1
        combined_dur = max(p1, c1) - min(p0, c0)

        ch_prev = _norm_chapter_name(prev.chapter_title)
        ch_curr = _norm_chapter_name(curr.chapter_title)
        same_chapter = bool(ch_prev and ch_curr and ch_prev == ch_curr)
        both_have_diff_chapter = bool(ch_prev and ch_curr and ch_prev != ch_curr)

        should_merge = False
        if gap <= max_gap_s and combined_dur <= max_s:
            if same_chapter:
                should_merge = prev_dur < trigger_s or curr_dur < trigger_s
            elif both_have_diff_chapter:
                should_merge = (
                    is_dense_chapters
                    and gap <= 2.0
                    and min(prev_dur, curr_dur) < min_s
                    and combined_dur <= ideal_max_s
                )
            else:
                should_merge = gap <= min(max_gap_s, 6.0) and (
                    min(prev_dur, curr_dur) < min_s or (prev_dur < trigger_s and curr_dur < trigger_s)
                )

        if not should_merge:
            consolidated.append(curr)
            continue

        primary, secondary = (curr, prev) if curr.score > prev.score else (prev, curr)
        primary.start_utt = min(prev.start_utt, curr.start_utt)
        primary.end_utt = max(prev.end_utt, curr.end_utt)
        primary.hook = prev.hook or curr.hook
        for tid in prev.topic_ids + curr.topic_ids:
            if tid not in primary.topic_ids:
                primary.topic_ids.append(tid)
        for cat in prev.categories + curr.categories:
            if cat not in primary.categories:
                primary.categories.append(cat)
        for ht in prev.matched_hot_topics + curr.matched_hot_topics:
            if ht not in primary.matched_hot_topics:
                primary.matched_hot_topics.append(ht)
        primary.score = max(float(prev.score), float(curr.score))
        primary.needs_multimodal_verify = bool(prev.needs_multimodal_verify or curr.needs_multimodal_verify)
        primary.multimodal = _pick_stronger_multimodal(prev.multimodal, curr.multimodal)
        if secondary.title and secondary.title not in primary.summary and len(primary.summary) < 120:
            primary.summary = f"{primary.summary}（合并涵盖：{secondary.title}）".strip()
        if not primary.chapter_title:
            primary.chapter_title = prev.chapter_title or curr.chapter_title

        secondary.disposition = "merged"
        secondary.disposition_reason = (
            f"相邻短切片自动聚合至 {primary.candidate_id}（间隔 {gap:.1f}s，合并后 {combined_dur:.0f}s）"
        )
        consolidated[-1] = primary
        merge_logs.append(
            {
                "primary": primary.candidate_id,
                "merged": secondary.candidate_id,
                "chapter": primary.chapter_title,
                "gap_s": round(gap, 1),
                "combined_s": round(combined_dur, 1),
            }
        )

    return consolidated, merge_logs


REMIX_SYSTEM = """你是顶级财经与科技视频总编，负责把一部深度长访谈的已定稿精华切片，策展并浓缩成一支结构清晰、论证充分、有叙事节奏的高光集锦。
核心策展原则：
1. 精选策展，不做全片简介：宁缺毋滥，主动舍弃平淡、常规历史回顾或重复段落（填入 dropped_clips），绝不为了覆盖每条切片而均匀切碎。
2. 宏观立意优先，严禁“把载体当主张”：结合全片主题、章节标题与前情话题地图提炼宏观核心命题。嘉宾常借具体部门/产品/生活案例（如借 HR 问卷或代码库分析演示“超越简单问数的企业决策 AI 能力”）论证更大的技术或商业判断；板块标题与卡片文案必须提炼宏观核心观点，绝不能把表层举例场景写成嘉宾对该领域的主张。
3. 标题-正文严格一致与立场忠实：所有标题（segment_title / card_title / group_label / remix_title）提及的概念、对比与实体必须真实出现在最终选中的台词区间内；严格区分主持人提问靶子与嘉宾本人原话表态，不强加未说出的点名批评，不拔高克制表述。
4. 非均匀弹性节奏与完整叙事单元：不需要开场 Hook。按内容性质自然伸缩——独立尖锐论断（punchline，约 8~22 秒）、设问与完整论证（qa_argument，约 25~65 秒，严禁只留问题不给答案）、完整案例演示（case_demo，约 35~85 秒，含场景前提、反直觉转折与价值落点）。在预算允许时合理分配各主题时长，避免第一段独占全部预算导致后续主题被裁。
5. 主题板块聚合插卡：每个主题板块（theme）可串联 1~2 段紧密衔接的小节并共用同一张板块转场卡片，避免频繁黑屏打断叙事。
6. 严格基于给定字幕句号选段，总时长严格不超过原片总时长的 1/10。严格输出合法 JSON。"""


def _fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _parse_utt_int(val: Any, default: int = 0) -> int:
    if isinstance(val, int):
        return val
    digits = re.findall(r"\d+", str(val or ""))
    return int(digits[0]) if digits else default


def _clean_match_text(text: str) -> str:
    return re.sub(r"\s+|[^\w\u4e00-\u9fff]", "", text.lower())


def _match_span_pair(
    q_clean: str,
    utterances: list[Utterance],
    lo: int,
    hi: int,
    max_span: int,
    max_span_s: float,
) -> tuple[int, int]:
    """Find best matching utterance window in [lo, hi] using substring coverage and 2-gram Dice F1."""
    if not q_clean or lo > hi:
        return lo, lo
    q_grams = {q_clean[i : i + 2] for i in range(max(1, len(q_clean) - 1))}
    best_score = -1.0
    best_pair = (lo, min(hi, lo))

    for i in range(lo, hi + 1):
        limit = min(max_span, hi - i + 1)
        for span in range(1, limit + 1):
            j = i + span - 1
            if span > 1 and (utterances[j].end_s - utterances[i].start_s) > max_span_s:
                break
            cand_txt = "".join((utterances[k].zh or "") + (utterances[k].en or "") for k in range(i, j + 1))
            cand_clean = _clean_match_text(cand_txt)
            if not cand_clean:
                continue
            if q_clean in cand_clean or cand_clean in q_clean:
                coverage = min(len(q_clean), len(cand_clean)) / max(len(q_clean), len(cand_clean), 1)
                score = 5.0 + 5.0 * coverage - 0.05 * span
            else:
                c_grams = {cand_clean[k : k + 2] for k in range(max(1, len(cand_clean) - 1))}
                inter = len(q_grams & c_grams)
                score = (2.0 * inter) / max(1, len(q_grams) + len(c_grams))
            if score > best_score:
                best_score = score
                best_pair = (i, j)
    return best_pair


def _match_quote_to_utterances(
    quote: str,
    utterances: list[Utterance],
    allowed_start: int,
    allowed_end: int,
    max_span_s: float = 90.0,
) -> tuple[int, int]:
    """Find the utterance window inside [allowed_start, allowed_end] best matching quote (supports '...' anchors)."""
    if not utterances:
        return 0, 0
    lo = max(0, min(allowed_start, len(utterances) - 1))
    hi = max(lo, min(allowed_end, len(utterances) - 1))

    # Handle "opening quote...closing quote" format used for longer multi-sentence excerpts
    parts = [_clean_match_text(p) for p in re.split(r"\.{3,}|…+", quote) if _clean_match_text(p)]
    if len(parts) >= 2:
        su, _ = _match_span_pair(parts[0], utterances, lo, hi, max_span=2, max_span_s=max_span_s)
        _, eu = _match_span_pair(parts[-1], utterances, su, hi, max_span=2, max_span_s=max_span_s)
        while eu > su and (utterances[eu].end_s - utterances[su].start_s) > max_span_s:
            eu -= 1
        return su, max(su, eu)

    q_clean = parts[0] if parts else _clean_match_text(quote)
    if not q_clean:
        return lo, min(hi, lo + 1)
    return _match_span_pair(q_clean, utterances, lo, hi, max_span=12, max_span_s=max_span_s)


def _compute_clip_bridge_window(
    clip: ClipItem,
    all_clips: list[ClipItem],
    topic_map: list[TopicMapItem],
    chapters: list[Chapter],
    utterances: list[Utterance],
) -> int:
    """
    Compute optional same-chapter pre-context boundary before clip.start_utt.
    Excludes all prior clips (including disabled ones) and filler topics, capped at 25 utts / 95s.
    """
    if clip.start_utt <= 0 or not utterances:
        return clip.start_utt

    prev_boundary = 0
    for other in all_clips:
        if other.clip_id == clip.clip_id:
            continue
        if other.start_utt < clip.start_utt:
            prev_boundary = max(
                prev_boundary,
                other.end_utt + 1 if other.end_utt < clip.start_utt else clip.start_utt,
            )

    for topic in topic_map:
        if topic.is_filler and topic.start_utt < clip.start_utt:
            prev_boundary = max(
                prev_boundary,
                topic.end_utt + 1 if topic.end_utt < clip.start_utt else clip.start_utt,
            )

    matched_ch: Chapter | None = None
    if clip.chapter_title and chapters:
        target_ch = clip.chapter_title.strip()
        matched_ch = next((ch for ch in chapters if ch.title.strip() == target_ch), None)

    bridge_lo = max(prev_boundary, clip.start_utt - 25)
    clip_start_s = utterances[clip.start_utt].start_s
    while bridge_lo < clip.start_utt:
        if (clip_start_s - utterances[bridge_lo].start_s) > 95.0:
            bridge_lo += 1
        elif matched_ch is not None and utterances[bridge_lo].start_s < matched_ch.start_s:
            bridge_lo += 1
        else:
            break

    return min(clip.start_utt, max(0, bridge_lo))


def _card_fee_for_item(card_mode: str, card_dur_base: float, has_items: bool, next_key: str, last_key: str | None) -> float:
    if card_mode == "every":
        return card_dur_base
    if card_mode == "group":
        return card_dur_base if (not has_items or next_key != last_key) else 0.0
    return 0.0


def _blocked_utterance_ids(utterances: list[Utterance], cut_spans: list[tuple[float, float]]) -> set[int]:
    if not cut_spans:
        return set()
    blocked: set[int] = set()
    for u in utterances:
        if any(cs < u.end_s - 0.05 and ce > u.start_s + 0.05 for cs, ce in cut_spans):
            blocked.add(u.id)
    return blocked


def _remix_theme_key(theme_id: str, group_label: str, fallback: str) -> str:
    return theme_id.strip() or group_label.strip() or fallback


def _build_remix_candidate_blocks(
    manifest: ProjectManifest,
    enabled_clips: list[ClipItem],
    clip_bounds: dict[str, tuple[int, int]],
    *,
    user_filtered: bool = True,
    blocked_utts: set[int] | None = None,
) -> list[str]:
    utts = manifest.utterances
    blocked = blocked_utts or set()
    blocks: list[str] = []
    for c in enabled_clips:
        allowed_lo, allowed_hi = clip_bounds[c.clip_id]
        lines = []
        emitted_skip = False
        if allowed_lo < c.start_utt:
            lines.append(f"  [同章前情铺垫（句号 {allowed_lo}..{c.start_utt - 1}，仅当正文缺乏主语/工具背景时从此处起选）]")
            for uid in range(allowed_lo, c.start_utt):
                if uid in blocked:
                    if not emitted_skip:
                        lines.append("  [已屏蔽广告/敏感区间]")
                        emitted_skip = True
                    continue
                emitted_skip = False
                u = utts[uid]
                dur_u = max(0.5, u.end_s - u.start_s)
                lines.append(f"  [句号={u.id} | {_fmt_ts(u.start_s)} | 单句长{dur_u:.1f}s] {u.zh or u.en}")
            lines.append(f"  [切片正文（句号 {c.start_utt}..{c.end_utt}）]")
            emitted_skip = False
        for uid in range(c.start_utt, allowed_hi + 1):
            if uid in blocked:
                if not emitted_skip:
                    lines.append("  [已屏蔽广告/敏感区间]")
                    emitted_skip = True
                continue
            emitted_skip = False
            u = utts[uid]
            dur_u = max(0.5, u.end_s - u.start_s)
            sig = f" <<{','.join(u.signal_tags)}>>" if u.signal_tags else ""
            lines.append(f"  [句号={u.id} | {_fmt_ts(u.start_s)} | 单句长{dur_u:.1f}s] {u.zh or u.en}{sig}")

        mm_note = c.multimodal_status if c.multimodal_status != "not_required" else "未需复核"
        blocks.append(
            f"### Clip {c.clip_id} (可用句号 {allowed_lo}..{allowed_hi} | 章节: {c.chapter_title or '无'} | "
            f"分类: {','.join(c.categories)} | 多模态: {mm_note}) | {c.title}\n"
            f"- 切片简介: {c.summary}\n"
            f"- 入选理由: {c.reason}\n"
            + "\n".join(lines)
        )

    if not user_filtered:
        for p in manifest.remix_only_pool:
            lines = []
            emitted_skip = False
            for uid in range(p.start_utt, p.end_utt + 1):
                if uid in blocked:
                    if not emitted_skip:
                        lines.append("  [已屏蔽广告/敏感区间]")
                        emitted_skip = True
                    continue
                emitted_skip = False
                u = utts[uid]
                dur_u = max(0.5, u.end_s - u.start_s)
                lines.append(f"  [句号={u.id} | {_fmt_ts(u.start_s)} | 单句长{dur_u:.1f}s] {u.zh or u.en}")
            if not any("[句号=" in ln for ln in lines):
                continue
            blocks.append(
                f"### ShortHighlight {p.candidate_id} (可用句号 {p.start_utt}..{p.end_utt} | 分类: {','.join(p.categories)}) | {p.title}\n"
                f"- 简介: {p.summary}\n"
                + "\n".join(lines)
            )
    return blocks


def _compute_remix_budget_params(
    manifest: ProjectManifest,
    cfg: dict[str, Any],
    enabled_clips: list[ClipItem],
    *,
    user_filtered: bool = True,
) -> dict[str, Any]:
    r_cfg = cfg.get("remix", {})
    src_dur = max(60.0, float(manifest.source.duration_s or 600.0))
    max_ratio = float(r_cfg.get("max_duration_ratio", 0.10))
    min_ratio = float(r_cfg.get("target_min_ratio", 0.065))
    hard_cap_s = src_dur * max_ratio
    target_max = max(35, int(round(hard_cap_s)))
    target_min = max(25, int(round(src_dur * min_ratio)))
    max_excerpt_s = float(r_cfg.get("max_excerpt_seconds", 90))
    max_themes_cfg = int(r_cfg.get("max_themes", 6))
    max_excerpts_cfg = int(r_cfg.get("max_excerpts", 12))

    est_max_themes = min(max_themes_cfg, max(2, int(round(target_max / 65))))
    est_min_themes = max(2, min(est_max_themes, est_max_themes - 2))
    est_max_excerpts = min(max_excerpts_cfg, max(3, int(round(target_max / 34))))
    est_min_excerpts = max(2, min(est_max_excerpts, int(round(target_max / 60))))

    pool_count = 0 if user_filtered else len(manifest.remix_only_pool)
    multi_theme_budget = est_min_themes >= 2 and (len(enabled_clips) + pool_count) >= 2 and hard_cap_s >= 70.0
    per_theme_budget_s = max(30, int((hard_cap_s - est_min_themes * 1.5) / max(1, est_min_themes)))
    prompt_seg_cap_s = min(int(max_excerpt_s), max(45, int(hard_cap_s * 0.55)))
    return {
        "src_dur": src_dur,
        "hard_cap_s": hard_cap_s,
        "target_max": target_max,
        "target_min": target_min,
        "max_excerpt_s": max_excerpt_s,
        "est_max_themes": est_max_themes,
        "est_min_themes": est_min_themes,
        "est_max_excerpts": est_max_excerpts,
        "est_min_excerpts": est_min_excerpts,
        "multi_theme_budget": multi_theme_budget,
        "per_theme_budget_s": per_theme_budget_s,
        "prompt_seg_cap_s": prompt_seg_cap_s,
    }


def _build_remix_macro_prompt(
    manifest: ProjectManifest,
    cfg: dict[str, Any],
    enabled_clips: list[ClipItem],
    clip_bounds: dict[str, tuple[int, int]],
    user_filtered: bool = True,
    blocked_utts: set[int] | None = None,
) -> tuple[str, int, int, float]:
    bp = _compute_remix_budget_params(manifest, cfg, enabled_clips, user_filtered=user_filtered)
    src_dur = bp["src_dur"]
    hard_cap_s = bp["hard_cap_s"]
    target_max = bp["target_max"]
    target_min = bp["target_min"]
    max_excerpt_s = bp["max_excerpt_s"]
    est_max_themes = bp["est_max_themes"]
    est_min_themes = bp["est_min_themes"]
    est_max_excerpts = bp["est_max_excerpts"]
    est_min_excerpts = bp["est_min_excerpts"]
    multi_theme_budget = bp["multi_theme_budget"]
    per_theme_budget_s = bp["per_theme_budget_s"]
    prompt_seg_cap_s = bp["prompt_seg_cap_s"]

    ch_lines = [
        f"- Ch{ch.index:02d} ({_fmt_ts(ch.start_s)}–{_fmt_ts(ch.end_s)}): {ch.title}"
        for ch in manifest.metadata.chapters
    ]
    topic_clip_map: dict[str, str] = {}
    for c in enabled_clips:
        for t in manifest.topic_map:
            if not (t.end_utt < c.start_utt or t.start_utt > c.end_utt):
                topic_clip_map.setdefault(t.topic_id, c.clip_id)

    tm_lines = []
    for t in manifest.topic_map:
        if t.is_filler:
            continue
        link = t.selected_clip_id or topic_clip_map.get(t.topic_id) or "未单切(可作同章前情)"
        tm_lines.append(
            f"- {t.topic_id} [{link}] u{t.start_utt}..u{t.end_utt} ({_fmt_ts(t.start_s)}–{_fmt_ts(t.end_s)}) "
            f"| 章节:{t.chapter_title or '无'} | {t.title} — {t.summary}"
        )

    blocks = _build_remix_candidate_blocks(
        manifest,
        enabled_clips,
        clip_bounds,
        user_filtered=user_filtered,
        blocked_utts=blocked_utts,
    )

    eff_mode = resolve_remix_source_mode(manifest)
    custom_prompt = (manifest.remix.custom_prompt or "").strip()
    if eff_mode == "prompt" and custom_prompt:
        source_note = (
            f"【策展切片来源：按用户 Prompt 定向提取】用户的混剪需求如下：\n"
            f">>> {custom_prompt}\n"
            f"请严格围绕上述 Prompt 指定的主题、观点或关注点，从下方全部候选切片与短高光中精准提取最相关的高光片段；"
            f"与 Prompt 无关的片段一律舍弃并写入 dropped_clips，按叙事逻辑组织主题板块。"
        )
    elif eff_mode == "compilation" and user_filtered:
        source_note = (
            f"【策展切片来源：基于精选集锦】严格只从以下精选集锦包含的 {len(enabled_clips)} 支切片"
            f"（及其同章前情铺垫）中提炼高光速览片段，并严格按下方切片从上到下的顺序编排主题板块顺序。"
        )
    elif user_filtered:
        source_note = (
            f"【策展切片来源：手动勾选片段】用户已手动勾选以下 {len(enabled_clips)} 支切片；"
            f"严格只从这几支已勾选切片（及其同章前情铺垫）中选择高光片段，并严格按下方切片从上到下的先后顺序编排主题板块顺序。"
        )
    else:
        source_note = (
            "【策展切片来源：全片 AI 自主精选】请以首席总编视角，自主从以下全部候选切片与短高光中遴选最反映全片主旨、"
            "最具争议反直觉或最精彩的片段组合，总时长严格精选控制在目标区间内。"
        )

    budget_rule = ""
    if multi_theme_budget:
        compact_hint = (
            "由于总硬上限不超过 160 秒且需覆盖 ≥2 个主题，每个主题优先只选 1 个最精华完整段（约 30~58 秒），确保全部主题都能完整落地在硬上限内，严禁第 1 段独占超过总预算 55%。"
            if hard_cap_s <= 160.0
            else "请均衡控制各主题时长，避免前序主题吞噬过多预算导致后续主题被硬上限整段裁掉。"
        )
        budget_rule = (
            f"5. **多主题时长分配铁律**：规划 {est_min_themes}~{est_max_themes} 个主题时，每个主题预算约 {per_theme_budget_s} 秒，单段严格不超过 {prompt_seg_cap_s} 秒；{compact_hint}\n"
        )

    prompt = f"""请以首席总编视角，基于全片宏观背景与以下候选切片，策划一支总时长约 {target_min}~{target_max} 秒（硬上限 ≤{target_max} 秒，即原片 1/10）、分为 {est_min_themes}~{est_max_themes} 个主题板块、共 {est_min_excerpts}~{est_max_excerpts} 个弹性完整小段的 Remix 高光集锦。
{source_note}

【全片宏观语境】
- 原视频标题: {manifest.metadata.original_title}
- 核心中文主题: {manifest.metadata.original_theme_zh or manifest.metadata.original_title}
- 嘉宾: {manifest.metadata.guest_zh or '未知'} | 频道: {manifest.metadata.channel_zh or manifest.metadata.channel or '未知'}
- 主话题去重集合: {manifest.primary_topics}
- 原片总长: {int(src_dur)} 秒（1/10 上限 = {target_max} 秒）
- 原片简介:
{manifest.metadata.description[:2000] or '（无简介）'}

【官方章节结构】
{chr(10).join(ch_lines) or '（无官方章节）'}

【全片话题脉络（非寒暄部分，含未单切的章节铺垫）】
{chr(10).join(tm_lines) or '（见下方切片正文）'}

【核心策展铁律】
1. **精选策展，不做全片简介**：主动舍弃平淡过渡、常识性历史回顾或内容重复的切片并写入 `dropped_clips`；把时间预算留给全片最犀利、反直觉、数据密度最高或交锋最精彩的 {est_min_themes}~{est_max_themes} 个板块。
2. **宏观立意优先，严禁“把载体当主张”**：提炼 `group_label` 和 `card_title` 时，必须站在**所属章节与全片主旨**的高度归纳嘉宾真正要证明的技术/商业命题！例如若嘉宾在“Agentic AI 实机演示”章节用内部 HR 调查、代码库或组织沟通记录作为分析样本来演示 AI 如何靠 Ontology 打破问答瓶颈、超越传统“问数”实现企业级决策推理，板块卡片必须总结“企业决策AI / 超越问数的智能分析”这类宏观洞察，严禁把表层举例误写成嘉宾对“HR管理/员工福利”有某种主张，并在 `surface_example_guard` 字段自检。
3. **非均匀弹性节奏与完整叙事单元**：
   - 不需要刻意设计开场 Hook，直接进入第 1 个主题板块（每个主题板块前插入 1 张转场卡片）。
   - 根据论证需要自由控制单段时长（单段上限 {int(max_excerpt_s)} 秒），严禁机械均匀切成 10 秒碎片：
     * `punchline`（8~22秒）：独立成立的尖锐判断或反直觉金句；
     * `qa_argument`（25~65秒）：完整保留“主持提问/反驳 + 嘉宾核心回应与论据”（有问必有答，不能只抛问题）；
     * `case_demo`（35~85秒）：完整保留“背景与工具前提 + 具体数据/对比转折 + 最终价值落点”；如果切片正文一开头直接进入举例缺少前提（如未交代演示的工具是什么），请从对应块的 `[同章前情铺垫]` 起选！
   - 开头严禁悬空代词/承接词起句，结尾必须停在完整结论句之后。
4. **板块聚合与句号规范**：
   - 同一 `theme` 内的 `segments`（1~2 段）必须同一章节/同一宏观议题，它们**共用该板块的 1 张转场标题卡**；
   - `start_utt` / `end_utt` 必须填写方括号中的**整数句号**（如 `[句号=336 | ...]` 填 `336`），落在对应 `source_clip_id` 的可用句号范围内，严禁重复句号；`quote` 用 `"开头原文...结尾原文"` 锚定首尾。
{budget_rule}6. **标题-正文严格一致铁律**：`segment_title`、`theme.card_title`、`group_label` 提及的所有实体、对比与论断，必须真实出现在对应 `start_utt..end_utt` 选中的字幕原话内，严禁把切片中未选入后半段的论点提前写进标题。
7. **立场归属与措辞忠实铁律**：严格区分“主持人抛出的争议人物/案例”与“嘉宾本人的实际表态”。若主持人提及某人物（如马斯克限制 Starlink）而嘉宾并未点名指责、仅从原则层面阐述边界（如“未经选举的科技高管不应做微观军事决策”），标题与 `editorial_thesis` 严禁写成“批评/抨击某人”，必须客观忠实原话立场与语气。

【输出 JSON Schema】
{{
  "remix_title": "整支高光集锦中文标题（≤22字）",
  "compilation_title": "切片精选集中文标题（≤22字，概括多支精选切片核心主题与看点，不出现‘切片精选集’字样）",
  "editorial_thesis": "2~3句总编策展思路（说明重点突出哪几大看点、为何舍弃其余平淡或背景段）",
  "dropped_clips": [
    {{
      "clip_id": "clip_01",
      "reason": "为何不在精华高光混剪中占用时长"
    }}
  ],
  "themes": [
    {{
      "theme_id": "TH01",
      "group_label": "3~7字板块短标签",
      "card_title": "6~18字宏观观点卡片标题",
      "macro_intent": "嘉宾在这一部分真正想证明的宏观命题",
      "surface_example_guard": "这段用到了什么表层举例/场景，确认卡片未把举例写成该领域主张",
      "segments": [
        {{
          "source_clip_id": "clip_03",
          "role": "core | hot_topic | exciting",
          "beat_type": "punchline | qa_argument | case_demo",
          "segment_title": "6~18字仅概括本小段选中原话的准确标题",
          "start_utt": 320,
          "end_utt": 377,
          "quote": "开头原话...结尾原话",
          "narrative_check": "确认前提/设问与结论/反转完整，独立观看能听懂"
        }}
      ]
    }}
  ]
}}

【可选定稿切片与前情正文】
{chr(10).join(blocks)}"""
    return prompt, target_min, target_max, hard_cap_s


def _materialize_remix_items(
    data: dict[str, Any],
    *,
    manifest: ProjectManifest,
    store: ProjectStore,
    cfg: dict[str, Any],
    clip_bounds: dict[str, tuple[int, int]],
    user_filtered: bool,
    blocked_utts: set[int],
    hard_cap_s: float,
    multi_theme_budget: bool,
    rms: np.ndarray,
    hop_s: float,
    active_cuts: list[tuple[float, float]],
    override_max_excerpt_s: float | None = None,
) -> tuple[list[RemixItem], list[dict[str, Any]], dict[str, Any]]:
    utts = manifest.utterances
    n_utts = len(utts)
    r_cfg = cfg.get("remix", {})
    max_excerpt_s = float(r_cfg.get("max_excerpt_seconds", 90))

    flat_raw_items: list[dict[str, Any]] = []
    theme_audit_logs: list[dict[str, Any]] = []
    raw_themes = data.get("themes")
    if isinstance(raw_themes, list) and raw_themes:
        for t_idx, th in enumerate(raw_themes):
            if not isinstance(th, dict):
                continue
            t_id = str(th.get("theme_id") or f"TH{t_idx + 1:02d}").strip()
            g_label = str(th.get("group_label") or "高光精选").strip()[:14]
            c_title = str(th.get("card_title") or g_label).strip()[:24]
            m_intent = str(th.get("macro_intent") or "").strip()
            s_guard = str(th.get("surface_example_guard") or "").strip()
            segs = th.get("segments") or []
            theme_audit_logs.append(
                {
                    "theme_id": t_id,
                    "group_label": g_label,
                    "card_title": c_title,
                    "macro_intent": m_intent,
                    "surface_example_guard": s_guard,
                    "segment_count": len(segs) if isinstance(segs, list) else 0,
                }
            )
            if not isinstance(segs, list):
                continue
            for seg in segs:
                if isinstance(seg, dict):
                    flat_raw_items.append(
                        {
                            **seg,
                            "theme_id": t_id,
                            "group_label": g_label,
                            "card_title": c_title,
                            "macro_intent": m_intent,
                        }
                    )
    else:
        for raw_it in data.get("items") or []:
            if isinstance(raw_it, dict):
                flat_raw_items.append(raw_it)

    def _resolve_raw_clip_id(raw_it: dict[str, Any]) -> tuple[str, int, int, bool]:
        src_cid = str(raw_it.get("source_clip_id") or "").strip()
        su = _parse_utt_int(raw_it.get("start_utt"), -1)
        eu = _parse_utt_int(raw_it.get("end_utt"), su)
        if eu < su:
            su, eu = eu, su
        if src_cid not in clip_bounds:
            inferred_cid = ""
            if su >= 0:
                best_overlap = 0
                for cid, (clo, chi) in clip_bounds.items():
                    ov = max(0, min(eu, chi) - max(su, clo) + 1)
                    if ov > best_overlap:
                        best_overlap = ov
                        inferred_cid = cid
            if inferred_cid:
                src_cid = inferred_cid
            elif user_filtered:
                return "", su, eu, False
        return src_cid, su, eu, True

    planned_in_bounds_themes: set[str] = set()
    theme_planned_counts: dict[str, int] = {}
    for idx_r, raw_it in enumerate(flat_raw_items):
        _, su_r, eu_r, ok_bounds = _resolve_raw_clip_id(raw_it)
        if not ok_bounds:
            continue
        if (
            blocked_utts
            and su_r >= 0
            and all(u_idx in blocked_utts for u_idx in range(su_r, eu_r + 1))
        ):
            continue
        tk = _remix_theme_key(
            str(raw_it.get("theme_id") or ""),
            str(raw_it.get("group_label") or ""),
            f"TH_ROW_{idx_r + 1}",
        )
        planned_in_bounds_themes.add(tk)

    if override_max_excerpt_s is not None:
        effective_max_excerpt_s = float(override_max_excerpt_s)
    else:
        effective_max_excerpt_s = (
            min(max_excerpt_s, max(50.0, hard_cap_s * 0.60))
            if (multi_theme_budget and len(planned_in_bounds_themes) >= 2)
            else max_excerpt_s
        )

    items: list[RemixItem] = []
    used_utts: set[int] = set()
    valid_roles = {"core", "hot_topic", "exciting", "hook", "finale"}
    valid_beats = {"punchline", "qa_argument", "case_demo"}

    card_mode = str(r_cfg.get("card_mode", manifest.remix.card_mode) or "group")
    card_dur_base = float(r_cfg.get("card_duration_s", manifest.remix.card_duration_s)) if card_mode != "none" else 0.0
    accumulated_s = 0.0
    last_group_key: str | None = None
    dropped_by_budget = 0
    trimmed_by_obj: dict[int, bool] = {}
    seg_title_by_obj: dict[int, str] = {}

    for raw_it in flat_raw_items:
        src_cid, su, eu, ok_bounds = _resolve_raw_clip_id(raw_it)
        if not ok_bounds:
            continue
        quote_raw = str(raw_it.get("quote") or "").strip()
        allowed_lo, allowed_hi = clip_bounds.get(src_cid, (0, n_utts - 1))

        in_bounds = allowed_lo <= su <= allowed_hi and allowed_lo <= eu <= allowed_hi
        raw_dur = (utts[eu].end_s - utts[su].start_s) if in_bounds else 0.0
        # Safeguard A: only realign via quote text if outside source bounds or >1.5x effective_max_excerpt_s
        if not in_bounds or raw_dur > effective_max_excerpt_s * 1.5:
            if quote_raw:
                su, eu = _match_quote_to_utterances(
                    quote_raw, utts, allowed_lo, allowed_hi, max_span_s=effective_max_excerpt_s
                )
            else:
                su = max(allowed_lo, min(su, allowed_hi))
                eu = min(allowed_hi, su + 3)

        # Safeguard B: enforce effective_max_excerpt_s by trimming trailing utterances on sentence boundaries
        was_trimmed = False
        while eu > su and (utts[eu].end_s - utts[su].start_s) > effective_max_excerpt_s:
            eu -= 1
            was_trimmed = True
        if was_trimmed:
            while eu > su:
                tail_txt = (utts[eu].zh or utts[eu].en).strip()
                if tail_txt and TERMINAL_PUNCT_RE.search(tail_txt):
                    break
                eu -= 1

        # Sentence completeness guard without creeping into used_utts or before allowed_lo
        cand_su, cand_eu, _ = ensure_sentence_completeness(su, eu, utts)
        if was_trimmed:
            cand_eu = eu
        cand_su = max(allowed_lo, cand_su)
        cand_eu = min(n_utts - 1, cand_eu)
        if (
            not any(u_idx in used_utts for u_idx in range(cand_su, cand_eu + 1))
            and (utts[cand_eu].end_s - utts[cand_su].start_s) <= effective_max_excerpt_s + 8.0
        ):
            su, eu = cand_su, cand_eu

        # Trim/drop utterances blocked by active ad/political cuts when apply_to_clips is enabled
        if blocked_utts:
            while su <= eu and su in blocked_utts:
                su += 1
            while eu >= su and eu in blocked_utts:
                eu -= 1
            if su > eu:
                continue

        # Safeguard C: trim edge overlap against used_utts; skip if >50% overlapped
        orig_count = max(1, eu - su + 1)
        overlap_count = sum(1 for u_idx in range(su, eu + 1) if u_idx in used_utts)
        if overlap_count / orig_count > 0.5:
            continue
        while su <= eu and su in used_utts:
            su += 1
        while eu >= su and eu in used_utts:
            eu -= 1
        if su > eu or any(u_idx in used_utts for u_idx in range(su, eu + 1)):
            continue

        group_label_val = str(raw_it.get("group_label") or "高光精选").strip()[:14]
        theme_id_val = str(raw_it.get("theme_id") or "").strip()
        next_group_key = group_label_val or theme_id_val or f"rmx_{len(items) + 1:02d}"
        item_card_fee = _card_fee_for_item(card_mode, card_dur_base, bool(items), next_group_key, last_group_key)

        s_t, e_t, _, _, _ = snap_bounds_with_acoustic_guard(
            start_utt=su,
            end_utt=eu,
            utterances=utts,
            rms=rms,
            hop_s=hop_s,
            video_duration=manifest.source.duration_s,
            cfg=cfg,
        )
        if active_cuts and not subtract_cut_intervals(s_t, e_t, active_cuts, min_keep_s=4.0):
            continue
        seg_dur = max(0.5, e_t - s_t)
        tk_curr = _remix_theme_key(theme_id_val, group_label_val, f"rmx_{len(items) + 1:02d}")
        theme_planned_counts[tk_curr] = theme_planned_counts.get(tk_curr, 0) + 1

        # Safeguard D: strictly enforce <= 1/10 hard cap without chopping full arguments into 1-sentence fragments
        if items and (accumulated_s + seg_dur + item_card_fee) > hard_cap_s:
            trimmed_fit = False
            cand_eu = eu
            is_second_theme = len(items) == 1 and next_group_key != last_group_key
            max_trim_s = seg_dur * (0.30 if is_second_theme else 0.20)
            min_trimmed_dur = 18.0 if is_second_theme else 15.0
            while cand_eu > su:
                cand_eu -= 1
                t_s, t_e, _, _, _ = snap_bounds_with_acoustic_guard(
                    start_utt=su,
                    end_utt=cand_eu,
                    utterances=utts,
                    rms=rms,
                    hop_s=hop_s,
                    video_duration=manifest.source.duration_s,
                    cfg=cfg,
                )
                new_dur = t_e - t_s
                if (seg_dur - new_dur) > max_trim_s or new_dur < min_trimmed_dur:
                    break
                tail_txt = (utts[cand_eu].zh or utts[cand_eu].en).strip()
                if (accumulated_s + new_dur + item_card_fee) <= hard_cap_s and tail_txt and TERMINAL_PUNCT_RE.search(tail_txt):
                    eu, s_t, e_t, seg_dur = cand_eu, t_s, t_e, new_dur
                    trimmed_fit = True
                    was_trimmed = True
                    break
            if not trimmed_fit:
                dropped_by_budget += 1
                continue

        for u_idx in range(su, eu + 1):
            used_utts.add(u_idx)
        accumulated_s += seg_dur + item_card_fee
        last_group_key = next_group_key

        role = str(raw_it.get("role", "core"))
        if role not in valid_roles or role in ("hook", "finale"):
            role = "core"
        beat_type = str(raw_it.get("beat_type") or "").strip()
        if beat_type not in valid_beats:
            beat_type = ""
        order_num = len(items) + 1
        actual_quote = " ".join((utts[k].zh or utts[k].en).strip() for k in range(su, eu + 1)).strip()
        item_obj = RemixItem(
            remix_id=f"rmx_{order_num:02d}",
            order=order_num,
            enabled=True,
            source_clip_id=src_cid or None,
            theme_id=theme_id_val,
            beat_type=beat_type,  # type: ignore[arg-type]
            role=role,  # type: ignore[arg-type]
            group_label=group_label_val,
            card_title=str(raw_it.get("card_title") or group_label_val).strip()[:24],
            macro_intent=str(raw_it.get("macro_intent") or "").strip(),
            start_utt=su,
            end_utt=eu,
            start_s=s_t,
            end_s=e_t,
            quote=actual_quote or quote_raw,
            reason=str(raw_it.get("narrative_check") or raw_it.get("reason") or "").strip(),
        )
        items.append(item_obj)
        trimmed_by_obj[id(item_obj)] = was_trimmed
        seg_title_raw = str(raw_it.get("segment_title") or "").strip()
        if seg_title_raw:
            seg_title_by_obj[id(item_obj)] = seg_title_raw

    is_custom_order = any(
        manifest.clips[i].start_s > manifest.clips[i + 1].start_s
        for i in range(len(manifest.clips) - 1)
    )
    if items and (user_filtered or is_custom_order):
        clip_pos = {c.clip_id: i for i, c in enumerate(manifest.clips)}
        fallback_pos = len(manifest.clips)
        items = [
            it
            for _, it in sorted(
                enumerate(items),
                key=lambda pair: (clip_pos.get(pair[1].source_clip_id or "", fallback_pos), pair[0]),
            )
        ]
        for idx, it in enumerate(items, 1):
            it.order = idx
            it.remix_id = f"rmx_{idx:02d}"

    theme_kept_counts: dict[str, int] = {}
    for it in items:
        tk = _remix_theme_key(it.theme_id, it.group_label, it.remix_id)
        theme_kept_counts[tk] = theme_kept_counts.get(tk, 0) + 1
    for it in items:
        tk = _remix_theme_key(it.theme_id, it.group_label, it.remix_id)
        if theme_planned_counts.get(tk, 0) >= 2 and theme_kept_counts.get(tk, 0) == 1:
            seg_t = seg_title_by_obj.get(id(it), "")
            if seg_t:
                it.card_title = seg_t[:24]

    trimmed_seg_ids = [it.remix_id for it in items if trimmed_by_obj.get(id(it), False)]
    stats: dict[str, Any] = {
        "planned_in_bounds_themes": planned_in_bounds_themes,
        "theme_planned_counts": theme_planned_counts,
        "theme_kept_counts": theme_kept_counts,
        "dropped_by_budget": dropped_by_budget,
        "trimmed_seg_ids": trimmed_seg_ids,
        "accumulated_s": accumulated_s,
    }
    return items, theme_audit_logs, stats


def _review_single_segment_remix(
    *,
    first_data: dict[str, Any],
    first_items: list[RemixItem],
    first_stats: dict[str, Any],
    manifest: ProjectManifest,
    store: ProjectStore,
    cfg: dict[str, Any],
    candidate_clips: list[ClipItem],
    candidate_pool: list[Candidate],
    clip_bounds: dict[str, tuple[int, int]],
    user_filtered: bool,
    blocked_utts: set[int],
    hard_cap_s: float,
    multi_theme_budget: bool,
    rms: np.ndarray,
    hop_s: float,
    active_cuts: list[tuple[float, float]],
    llm: ClipCutLLM,
    remix_model: str,
    text_provider: str,
    text_fallbacks: list[str],
) -> tuple[dict[str, Any], list[RemixItem], list[dict[str, Any]], dict[str, Any], bool]:
    """Re-evaluate when a multi-source Remix collapses to 1 segment after budget clipping."""
    surviving = first_items[0]
    surv_dur = max(0.0, surviving.end_s - surviving.start_s)
    seg_min_s = max(22, int(round(hard_cap_s * 0.28)))
    seg_max_s = max(35, int(round(hard_cap_s * 0.45)))
    speech_cap_s = max(40, int(round(hard_cap_s - 5.0)))
    blocks = _build_remix_candidate_blocks(
        manifest,
        candidate_clips,
        clip_bounds,
        user_filtered=user_filtered,
        blocked_utts=blocked_utts,
    )

    review_prompt = f"""首稿 Remix 经时长硬上限（≤ {int(hard_cap_s)} 秒）校验后，仅幸存 **1 个片段**（`{surviving.source_clip_id or 'pool'}` {surv_dur:.1f}s，卡片「{surviving.card_title}」，因预算裁掉 {first_stats.get('dropped_by_budget', 0)} 个片段）。
请对全片可用片段做一次总编复查，从以下两条路径二选一：
- **路径 A（优先尝试提炼 2 个主题）**：若候选切片足以提炼 **2 个不同主题**，请为每个主题精挑 **1 个**核心完整小段（每段控制在 **{seg_min_s}~{seg_max_s} 秒**，2 段人声总长 ≤ **{speech_cap_s} 秒**），确保两个主题都能完整落地在硬上限内，设 `"single_theme_confirmed": false`。
- **路径 B（确认只适合单主题）**：若审视所有候选后认为其余内容平淡或硬凑会破坏完整论证，可保留 1 个主题 1 个片段，但必须设 `"single_theme_confirmed": true`，且必须保证 `card_title`、`segment_title`、`remix_title` 与 `editorial_thesis` 100% 忠实于该幸存片段的实际台词，不夹带未选入话题。

【全片语境】
- 原视频标题: {manifest.metadata.original_title}
- 核心中文主题: {manifest.metadata.original_theme_zh or manifest.metadata.original_title}
- 主话题去重集合: {manifest.primary_topics}
- 铁律：遵守「标题-正文严格一致铁律」与「立场归属与措辞忠实铁律」。

【输出 JSON Schema】
{{
  "single_theme_confirmed": false,
  "remix_title": "整支高光集锦中文标题（≤22字）",
  "editorial_thesis": "2~3句总编策展思路（只阐述实际入选片段的内容）",
  "dropped_clips": [{{"clip_id": "clip_02", "reason": "舍弃理由"}}],
  "themes": [
    {{
      "theme_id": "TH01",
      "group_label": "3~7字板块短标签",
      "card_title": "6~18字宏观观点卡片标题",
      "macro_intent": "该片段真正论证的命题",
      "segments": [
        {{
          "source_clip_id": "clip_01",
          "role": "core | hot_topic | exciting",
          "beat_type": "punchline | qa_argument | case_demo",
          "segment_title": "6~18字仅概括本小段选中原话的准确标题",
          "start_utt": 48,
          "end_utt": 63,
          "quote": "开头原话...结尾原话",
          "narrative_check": "确认完整自洽"
        }}
      ]
    }}
  ]
}}

【可用候选切片正文】
{chr(10).join(blocks)}"""

    try:
        check_cancelled()
        rev_res = llm.generate_json(
            prompt=review_prompt,
            model=remix_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction=REMIX_SYSTEM,
            temperature=0.2,
            max_output_tokens=6144,
        )
        rev_data = rev_res.parsed if isinstance(rev_res.parsed, dict) else {}
        if not rev_data:
            return first_data, first_items, [], first_stats, False
        rev_max_excerpt = min(
            float(cfg.get("remix", {}).get("max_excerpt_seconds", 90)),
            max(42.0, hard_cap_s * 0.46),
        )
        rev_items, rev_logs, rev_stats = _materialize_remix_items(
            rev_data,
            manifest=manifest,
            store=store,
            cfg=cfg,
            clip_bounds=clip_bounds,
            user_filtered=user_filtered,
            blocked_utts=blocked_utts,
            hard_cap_s=hard_cap_s,
            multi_theme_budget=multi_theme_budget,
            rms=rms,
            hop_s=hop_s,
            active_cuts=active_cuts,
            override_max_excerpt_s=rev_max_excerpt,
        )
        confirmed_single = bool(rev_data.get("single_theme_confirmed", False))
        if len(rev_items) >= 2 or (len(rev_items) == 1 and confirmed_single):
            return rev_data, rev_items, rev_logs, rev_stats, True
    except JobCancelledError:
        raise
    except Exception:
        pass
    return first_data, first_items, [], first_stats, False


def _reconcile_remix_titles_with_transcript(
    *,
    items: list[RemixItem],
    manifest: ProjectManifest,
    remix_title: str,
    editorial_thesis: str,
    llm: ClipCutLLM,
    remix_model: str,
    text_provider: str,
    text_fallbacks: list[str],
) -> tuple[str, str, bool]:
    """Audit and rewrite Remix titles/thesis against actual surviving utterances after truncation or drops."""
    utts = manifest.utterances
    seg_payload = []
    for it in items:
        lines = []
        for uid in range(it.start_utt, it.end_utt + 1):
            if 0 <= uid < len(utts):
                u = utts[uid]
                zh = (u.zh or "").strip()
                en = (u.en or "").strip()
                txt = f"{zh} / {en}" if (zh and en and zh != en) else (zh or en)
                lines.append(f"[u{u.id}] {txt}")
        seg_payload.append(
            {
                "remix_id": it.remix_id,
                "theme_id": it.theme_id,
                "group_label": it.group_label,
                "card_title": it.card_title,
                "reason": it.reason,
                "actual_transcript": "\n".join(lines),
            }
        )

    audit_prompt = f"""以下 Remix 混剪经过时长裁切或片段筛选，部分原本规划的后续内容已被删减。请你作为严格的总编审校员，逐句对照每段**实际保留的字幕原话（actual_transcript）**，核查标题与总编思路是否存在“文题不符”或“立场越界”。

【待审校文案】
- remix_title: {remix_title}
- editorial_thesis: {editorial_thesis}
- 实际保留片段:
{json.dumps(seg_payload, ensure_ascii=False, indent=2)}

【审校铁律】
1. **标题-正文严格一致**：若 `card_title`、`group_label`、`remix_title`、`editorial_thesis` 或 `reason` 提及了在 `actual_transcript` 中**根本未出现**的概念、实体、对比或已被裁掉的主题（例如标题写“开放权重微调将终结闭源双寡头”，但实录只讲欧美 AI 采用率鸿沟），必须重写为严格忠实于实录的准确文案！
2. **立场归属与措辞忠实**：若主持人提问引出某人物（如马斯克限制 Starlink）而嘉宾原话并未点名批评、仅作原则性陈述，严禁写成“点名批评/抨击某人”，须忠实保持原话克制立场。
3. 若某字段已完全忠实准确，可保持原样。

【输出 JSON Schema】
{{
  "remix_title": "校对后的整支集锦标题（≤22字，不含‘速览混剪’后缀）",
  "editorial_thesis": "校对后的2~3句总编策展思路（仅概括实际保留片段）",
  "items": [
    {{
      "remix_id": "rmx_01",
      "group_label": "3~7字板块短标签",
      "card_title": "6~18字与actual_transcript严格一致的卡片标题",
      "reason": "1~2句叙事说明"
    }}
  ]
}}"""

    try:
        check_cancelled()
        res = llm.generate_json(
            prompt=audit_prompt,
            model=remix_model,
            provider=text_provider,
            fallback_models=text_fallbacks,
            system_instruction="你是严谨的视频审校总编，只根据实际保留的中英双语台词核对并修正标题与文案，严禁脑补未出现的内容。严格输出合法 JSON。",
            temperature=0.15,
            max_output_tokens=4096,
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        if not parsed:
            return remix_title, editorial_thesis, False
        new_title = str(parsed.get("remix_title") or "").strip() or remix_title
        new_thesis = str(parsed.get("editorial_thesis") or "").strip() or editorial_thesis
        by_id = {it.remix_id: it for it in items}
        for raw_it in parsed.get("items") or []:
            if not isinstance(raw_it, dict):
                continue
            rid = str(raw_it.get("remix_id") or "").strip()
            target = by_id.get(rid)
            if target is None:
                continue
            if str(raw_it.get("group_label") or "").strip():
                target.group_label = str(raw_it["group_label"]).strip()[:14]
            if str(raw_it.get("card_title") or "").strip():
                target.card_title = str(raw_it["card_title"]).strip()[:24]
            if str(raw_it.get("reason") or "").strip():
                target.reason = str(raw_it["reason"]).strip()
        return new_title, new_thesis, True
    except JobCancelledError:
        raise
    except Exception:
        return remix_title, editorial_thesis, False


def plan_remix_from_clips(
    manifest: ProjectManifest,
    store: ProjectStore,
    cfg: dict[str, Any],
    run_id: str,
) -> ProjectManifest:
    """Plan curated macro-context Remix AFTER clips are finalized (also callable after human edits)."""
    utts = manifest.utterances
    candidate_clips, user_filtered = get_remix_source_clips(manifest)
    candidate_pool = [] if user_filtered else list(manifest.remix_only_pool)
    if not candidate_clips and not candidate_pool:
        manifest.remix.items = []
        manifest.remix.editorial_thesis = ""
        manifest.remix.manual_script_locked = False
        manifest.remix.planned_source_signature = compute_remix_source_signature(manifest)
        manifest.remix.render_hash = compute_remix_render_hash(manifest)
        store.save(manifest)
        return manifest

    r_cfg = cfg.get("remix", {})
    bp = _compute_remix_budget_params(manifest, cfg, candidate_clips, user_filtered=user_filtered)
    multi_theme_budget = bp["multi_theme_budget"]
    clip_bounds: dict[str, tuple[int, int]] = {}
    for c in candidate_clips:
        bridge_lo = _compute_clip_bridge_window(c, manifest.clips, manifest.topic_map, manifest.metadata.chapters, utts)
        allowed_lo = bridge_lo if (c.start_utt - bridge_lo >= 2) else c.start_utt
        clip_bounds[c.clip_id] = (allowed_lo, c.end_utt)
    for p in candidate_pool:
        clip_bounds[p.candidate_id] = (p.start_utt, p.end_utt)

    active_cuts = get_active_delete_spans(manifest, cfg) if manifest.clean_cut.apply_to_clips else []
    blocked_utts = _blocked_utterance_ids(utts, active_cuts)
    prompt, _, _, hard_cap_s = _build_remix_macro_prompt(
        manifest, cfg, candidate_clips, clip_bounds, user_filtered=user_filtered, blocked_utts=blocked_utts
    )

    models_cfg = cfg.get("models", {})
    text_provider = models_cfg.get("text_provider", "dashscope")
    remix_model = models_cfg.get("remix_model") or models_cfg.get("text_model") or "qwen3.8-max"
    text_fallbacks = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)
    llm = ClipCutLLM(models_cfg)
    check_cancelled()
    res = llm.generate_json(
        prompt=prompt,
        model=remix_model,
        provider=text_provider,
        fallback_models=text_fallbacks,
        system_instruction=REMIX_SYSTEM,
        temperature=0.25,
        max_output_tokens=8192,
    )
    data = res.parsed if isinstance(res.parsed, dict) else {}

    rms, hop_s = _load_audio_envelope(store)
    items, theme_audit_logs, stats = _materialize_remix_items(
        data,
        manifest=manifest,
        store=store,
        cfg=cfg,
        clip_bounds=clip_bounds,
        user_filtered=user_filtered,
        blocked_utts=blocked_utts,
        hard_cap_s=hard_cap_s,
        multi_theme_budget=multi_theme_budget,
        rms=rms,
        hop_s=hop_s,
        active_cuts=active_cuts,
    )

    single_segment_reviewed = False
    total_sources = len(candidate_clips) + len(candidate_pool)
    if (
        len(items) == 1
        and hard_cap_s >= 70.0
        and (
            stats["dropped_by_budget"] > 0
            or len(stats["planned_in_bounds_themes"]) >= 2
            or total_sources >= 2
        )
    ):
        rev_data, rev_items, rev_logs, rev_stats, used_rev = _review_single_segment_remix(
            first_data=data,
            first_items=items,
            first_stats=stats,
            manifest=manifest,
            store=store,
            cfg=cfg,
            candidate_clips=candidate_clips,
            candidate_pool=candidate_pool,
            clip_bounds=clip_bounds,
            user_filtered=user_filtered,
            blocked_utts=blocked_utts,
            hard_cap_s=hard_cap_s,
            multi_theme_budget=multi_theme_budget,
            rms=rms,
            hop_s=hop_s,
            active_cuts=active_cuts,
            llm=llm,
            remix_model=remix_model,
            text_provider=text_provider,
            text_fallbacks=text_fallbacks,
        )
        if used_rev:
            data = rev_data
            items = rev_items
            theme_audit_logs = rev_logs or theme_audit_logs
            stats = rev_stats
            single_segment_reviewed = True

    raw_remix_title = str(data.get("remix_title") or data.get("compilation_title") or "").strip()
    raw_thesis = str(data.get("editorial_thesis") or "").strip()

    surviving_theme_keys = {_remix_theme_key(it.theme_id, it.group_label, it.remix_id) for it in items}
    needs_title_reconcile = bool(
        items
        and (
            stats["dropped_by_budget"] > 0
            or stats["trimmed_seg_ids"]
            or len(surviving_theme_keys) < len(stats["planned_in_bounds_themes"])
            or any(
                stats["theme_kept_counts"].get(tk, 0) < cnt
                for tk, cnt in stats["theme_planned_counts"].items()
            )
        )
    )
    title_reconciled = False
    if needs_title_reconcile:
        raw_remix_title, raw_thesis, title_reconciled = _reconcile_remix_titles_with_transcript(
            items=items,
            manifest=manifest,
            remix_title=raw_remix_title,
            editorial_thesis=raw_thesis,
            llm=llm,
            remix_model=remix_model,
            text_provider=text_provider,
            text_fallbacks=text_fallbacks,
        )

    accumulated_s = float(stats["accumulated_s"])
    unified_base = resolve_unified_base_title(manifest, raw_remix_title)
    manifest.remix.title = build_default_remix_title(manifest, unified_base)
    manifest.remix.cover_title = ""
    if (manifest.compilation.title or "").strip() in GENERIC_COMPILATION_TITLES:
        manifest.compilation.title = build_default_compilation_title(manifest, unified_base)
        manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
    if (manifest.cut_segments or manifest.clean_cut.scanned_at) and is_untranslated_clean_cut_title(
        manifest, manifest.clean_cut.title
    ):
        manifest.clean_cut.title = build_default_clean_cut_title(manifest, unified_base)
    manifest.remix.editorial_thesis = raw_thesis
    manifest.remix.card_mode = r_cfg.get("card_mode", manifest.remix.card_mode)
    manifest.remix.card_duration_s = float(r_cfg.get("card_duration_s", manifest.remix.card_duration_s))
    manifest.remix.card_fade_s = float(r_cfg.get("card_fade_s", manifest.remix.card_fade_s))
    manifest.remix.enable_sfx = bool(r_cfg.get("enable_sfx", manifest.remix.enable_sfx))
    manifest.remix.enable_bgm = bool(r_cfg.get("enable_bgm", manifest.remix.enable_bgm))
    manifest.remix.bgm_volume = float(r_cfg.get("bgm_volume", manifest.remix.bgm_volume))
    manifest.remix.sfx_volume = float(r_cfg.get("sfx_volume", manifest.remix.sfx_volume))
    manifest.remix.items = items
    manifest.remix.publish_desc = ""
    manifest.remix.manual_script_locked = False
    manifest.remix.planned_source_signature = compute_remix_source_signature(manifest)
    manifest.remix.render_hash = compute_remix_render_hash(manifest)

    total_speech_s = sum(max(0.0, it.end_s - it.start_s) for it in items)
    planned_theme_count = len(theme_audit_logs) or len(stats["planned_in_bounds_themes"])
    surviving_theme_count = len({(it.group_label or it.theme_id or it.remix_id) for it in items})
    check_cancelled()
    store.save(manifest)
    store.append_receipt(
        run_id=run_id,
        stage="verify_and_plan",
        actor="ai",
        action="plan_remix",
        model=f"{res.provider}:{res.model}",
        prompt_tokens=res.prompt_tokens,
        output_tokens=res.output_tokens,
        elapsed_ms=res.elapsed_ms,
        summary=f"Remix 策展完成：{surviving_theme_count} 个板块 / {len(items)} 小段，纯人声 {total_speech_s:.1f}s，预估总长 {accumulated_s:.1f}s（上限 {hard_cap_s:.1f}s）",
        details={
            "remix_title": manifest.remix.title,
            "editorial_thesis": manifest.remix.editorial_thesis,
            "dropped_clips": data.get("dropped_clips") or [],
            "theme_count": surviving_theme_count,
            "planned_theme_count": planned_theme_count,
            "single_segment_reviewed": single_segment_reviewed,
            "title_reconciled": title_reconciled,
            "themes": theme_audit_logs,
            "excerpt_count": len(items),
            "total_speech_seconds": round(total_speech_s, 1),
            "estimated_total_seconds": round(accumulated_s, 1),
            "hard_cap_seconds": round(hard_cap_s, 1),
        },
    )
    return manifest


def run_verify_and_plan_stage(
    manifest: ProjectManifest,
    store: ProjectStore,
    cfg: dict[str, Any],
    run_id: str,
    *,
    skip_remix: bool = False,
) -> ProjectManifest:
    models_cfg = cfg.get("models", {})
    llm = ClipCutLLM(models_cfg)
    utts = manifest.utterances
    rms, hop_s = _load_audio_envelope(store)
    is_speaker_mode = getattr(manifest.clip_plan, "mode", "ai_auto") == "by_speaker"
    plan_mode = getattr(manifest.clip_plan, "mode", "ai_auto")
    is_topic_mode = plan_mode in ("by_topic", "by_topic_remix")
    is_topic_remix = plan_mode == "by_topic_remix"

    # 1. Targeted multimodal verification for exciting_dialogue candidates
    if not is_speaker_mode and not is_topic_mode:
        _verify_exciting_candidates(manifest, store, cfg, llm, run_id)
    check_cancelled()

    # 2. Filter rejected pure-exciting candidates & cut-dominated candidates BEFORE merging
    active_cuts = get_active_delete_spans(manifest, cfg) if manifest.clean_cut.apply_to_clips else []
    surviving: list[Candidate] = []
    remix_only_pool: list[Candidate] = []
    for c in manifest.candidates:
        if c.multimodal.status == "reject":
            other_cats = [x for x in c.categories if x != "exciting_dialogue"]
            if not other_cats:
                c.disposition = "dropped"
                c.disposition_reason = f"多模态复核淘汰: {c.multimodal.evidence}"
                continue
            else:
                c.categories = other_cats  # type: ignore[arg-type]
        if active_cuts and utts and 0 <= c.start_utt <= c.end_utt < len(utts):
            raw_s = utts[c.start_utt].start_s
            raw_e = utts[c.end_utt].end_s
            raw_dur = max(0.0, raw_e - raw_s)
            kept_spans = subtract_cut_intervals(raw_s, raw_e, active_cuts, min_keep_s=0.4)
            kept_dur = sum(ke - ks for ks, ke in kept_spans)
            if kept_dur < min(15.0, raw_dur * 0.25):
                c.disposition = "dropped"
                c.disposition_reason = "候选区间主要由已识别广告/政治敏感内容构成，已自动过滤"
                continue
        if c.disposition == "remix_only":
            remix_only_pool.append(c)
        else:
            surviving.append(c)

    # 3. Overlap merge + adjacent fragment consolidation
    dur_cfg = cfg.get("clip_duration", {})
    iou_thresh = float(dur_cfg.get("overlap_merge_iou", 0.35))
    min_s = float(dur_cfg.get("min_seconds", 90))
    max_s = float(dur_cfg.get("max_seconds", 360))
    short_max_s = float(dur_cfg.get("short_highlight_max_seconds", 75))

    if is_speaker_mode:
        merged_cands = sorted(surviving, key=lambda c: (c.start_utt, c.end_utt))
    elif is_topic_mode:
        merged_cands = _merge_overlapping_candidates(surviving, utts, iou_thresh)
    else:
        merged_cands = _merge_overlapping_candidates(surviving, utts, iou_thresh)
        merged_cands, adj_merge_logs = _consolidate_adjacent_candidates(merged_cands, utts, manifest, cfg)
        if adj_merge_logs:
            store.append_receipt(
                run_id=run_id,
                stage="verify_and_plan",
                actor="system",
                action="consolidate_adjacent_candidates",
                summary=f"同章/紧邻碎片自动聚合：合并 {len(adj_merge_logs)} 对短切片，收敛为 {len(merged_cands)} 支完整候选",
                details={"merges": adj_merge_logs},
            )

    # 4. Sentence completeness + acoustic pause-midpoint snapping + duration checks
    clips: list[ClipItem] = []
    snap_logs: list[dict[str, Any]] = []
    video_dur_s = float(manifest.source.duration_s or 0.0)
    if is_speaker_mode:
        short_floor_s = max(5.0, float(getattr(manifest.clip_plan, "speaker_min_seconds", 20.0) or 20.0))
    elif is_topic_mode:
        short_floor_s = max(10.0, float(getattr(manifest.clip_plan, "topic_min_seconds", 30.0) or 30.0))
    else:
        short_floor_s = min(short_max_s, 55.0) if (0 < video_dur_s < 1200) else short_max_s
    topic_auto_splice = True if is_topic_remix else (
        bool(getattr(manifest.clip_plan, "topic_auto_splice", True)) if is_topic_mode else False
    )
    topic_splice_min_keep_s = max(0.5, float(getattr(manifest.clip_plan, "topic_splice_min_keep_s", 2.0) or 2.0))
    topic_splice_max_segments = max(2, int(getattr(manifest.clip_plan, "topic_splice_max_segments", 12) or 12))

    for cand in merged_cands:
        cand_speaker = str(getattr(cand, "speaker", "") or "").strip()
        su, eu, comp_notes = ensure_sentence_completeness(
            cand.start_utt,
            cand.end_utt,
            utts,
            speaker=cand_speaker if is_speaker_mode else "",
        )
        s_t, e_t, d_start, d_end, guard_notes = snap_bounds_with_acoustic_guard(
            start_utt=su,
            end_utt=eu,
            utterances=utts,
            rms=rms,
            hop_s=hop_s,
            video_duration=manifest.source.duration_s,
            cfg=cfg,
        )
        dur = e_t - s_t

        # 主题模式：把模型标出的承重句段拼成成片，挖除区间以 disabled 段留痕，工作台可逐段恢复
        splice_cfg: SpliceConfig | None = None
        eff_dur = dur
        keep_ranges = list(getattr(cand, "keep_ranges", None) or [])
        if topic_auto_splice and keep_ranges:
            # 完整性守卫外扩出的句首/句尾是系统补的上下文，必须一并保留，
            # 否则成片会以「所以我们先从这开始吧」这类承接词开场。
            if su < cand.start_utt:
                keep_ranges.insert(
                    0,
                    KeepRange(
                        start_utt=su,
                        end_utt=max(su, cand.start_utt - 1),
                        role="context",
                        note="句首完整性守卫补入的上下文",
                    ),
                )
            if eu > cand.end_utt:
                keep_ranges.append(
                    KeepRange(
                        start_utt=min(eu, cand.end_utt + 1),
                        end_utt=eu,
                        role="context",
                        note="句尾完整性守卫补入的收尾",
                    ),
                )
            splice_cfg = build_auto_splice_config(
                utts,
                keep_ranges,
                envelope_start_s=s_t,
                envelope_end_s=e_t,
                min_keep_s=topic_splice_min_keep_s,
                max_segments=topic_splice_max_segments,
                dropped_ranges=list(getattr(cand, "dropped_ranges", None) or []),
            )
            if splice_cfg is not None:
                eff_dur = splice_total_duration(
                    [(s.start_s, s.end_s) for s in splice_cfg.segments if s.enabled]
                )

        if active_cuts:
            base_spans = (
                [(s.start_s, s.end_s) for s in splice_cfg.segments if s.enabled]
                if splice_cfg is not None
                else [(s_t, e_t)]
            )
            kept_spans = apply_cuts_to_ordered_spans(base_spans, active_cuts, min_keep_s=0.4)
            kept_dur = sum(ke - ks for ks, ke in kept_spans)
            if kept_dur < min(15.0, eff_dur * 0.25):
                cand.disposition = "dropped"
                cand.disposition_reason = "候选区间主要由已识别广告/政治敏感内容构成，已自动过滤"
                continue

        # Route short punchlines/fragments to remix_only_pool rather than cluttering standalone clips
        if eff_dur < short_floor_s and not (
            (is_speaker_mode and manifest.clip_plan.target_speakers and eff_dur >= 5.0)
            or (is_topic_mode and eff_dur >= 10.0)
        ):
            cand.disposition = "remix_only"
            cand.disposition_reason = (
                f"成片时长 {eff_dur:.1f}s 短于独立切片下限 ({int(short_floor_s)}s)，转入 Remix 精选池（避免碎片化）"
            )
            remix_only_pool.append(cand)
            continue

        notes = comp_notes + guard_notes
        if splice_cfg is not None:
            kept_n = sum(1 for s in splice_cfg.segments if s.enabled)
            removed = [s for s in splice_cfg.segments if not s.enabled]
            notes.append(
                f"AI 自动拼接：保留 {kept_n} 段共 {eff_dur:.0f}s，"
                f"挖除 {len(removed)} 段共 {max(0.0, dur - eff_dur):.0f}s（剪接时间轴可逐段恢复）"
            )
            drop_notes = [
                str(s.label).strip()
                for s in removed
                if str(s.label or "").strip() and str(s.label).strip() != "已挖除"
            ]
            if drop_notes:
                notes.append("挖除理由：" + "；".join(drop_notes[:3]))
        if cand.multimodal.status == "pass":
            notes.append(f"多模态已看画面确认：{cand.multimodal.evidence[:70]}")
        elif cand.multimodal.status == "downgrade":
            notes.append(f"多模态复核强度偏弱（已降权保留）：{cand.multimodal.evidence[:70]}")
        elif cand.multimodal.status == "unverified":
            notes.append("多模态复核未完成（超时/错误），当前仅凭声画指标与文本保留")

        if not is_speaker_mode and not is_topic_mode and dur > max_s + 20:
            notes.append(f"时长 {dur:.0f}s 略超 {int(max_s)}s 上限（为保持完整论证未强行腰斩，可在工作台微调）")

        idx = len(clips) + 1
        clip_id = f"clip_{idx:02d}"
        clip = ClipItem(
            clip_id=clip_id,
            index=idx,
            enabled=True,
            categories=list(cand.categories),
            matched_hot_topics=list(cand.matched_hot_topics),
            matched_topics=list(getattr(cand, "matched_topics", None) or []),
            chapter_title=cand.chapter_title,
            speaker=cand_speaker,
            title=cand.title,
            title_en=cand.title_en,
            slug=cand.slug,
            hook=cand.hook or (utts[su].zh or utts[su].en),
            reason=cand.reason,
            summary=cand.summary,
            key_quote=cand.key_quote,
            notes=notes,
            start_utt=su,
            end_utt=eu,
            start_s=s_t,
            end_s=e_t,
            snap_delta_start_ms=d_start,
            snap_delta_end_ms=d_end,
            multimodal_status=cand.multimodal.status,
            score=float(cand.score),
            splice_edit=splice_cfg,
        )
        clip_masks = get_overlapping_mask_payload(clip.start_s, clip.end_s, manifest, cfg) if manifest.clean_cut.apply_to_clips else []
        clip.render_hash = compute_clip_render_hash(
            clip,
            manifest.source.render_video,
            active_cuts,
            manifest.source.subtitle_sha256,
            mask_payload=clip_masks,
            crop_rect=resolve_effective_crop(manifest, clip),
            blur_regions=resolve_effective_blur_regions(manifest, clip),
            manifest=manifest,
            cfg=cfg,
        )
        clips.append(clip)
        cand.disposition = "selected"
        cand.disposition_reason = (
            f"定稿为 {clip_id} ({eff_dur:.1f}s"
            + (f"，自动拼接自 {dur:.1f}s 包络" if splice_cfg is not None else "")
            + ")"
        )

        # Link back to topic_map
        for t in manifest.topic_map:
            if t.topic_id in cand.topic_ids:
                t.selected_clip_id = clip_id
                t.dropped_reason = ""

        snap_logs.append(
            {
                "clip_id": clip_id,
                "title": clip.title,
                "orig_utts": [cand.start_utt, cand.end_utt],
                "final_utts": [su, eu],
                "snap_delta_ms": [d_start, d_end],
                "duration_s": round(dur, 1),
            }
        )

    deduplicate_clip_titles(clips)
    manifest.clips = clips
    manifest.remix_only_pool = remix_only_pool

    sel_cfg = cfg.get("clip_selection", {})
    default_max = int(sel_cfg.get("default_selected_max", 6))
    if not is_speaker_mode and not is_topic_mode and len(clips) > default_max:
        curated = select_curated_top_clips(manifest, n=default_max)
        curated_ids = {c.clip_id: tag for c, tag in curated}
        for clip in clips:
            if clip.clip_id in curated_ids:
                clip.enabled = True
                clip.curation_tag = curated_ids[clip.clip_id]
            else:
                clip.enabled = False
                clip.curation_tag = ""
                clip.notes.append(f"长片候选较多（共 {len(clips)} 支）：已智能策划预选 Top {default_max}，本切片保留策略，可在工作台按需启用")
    else:
        for clip in clips:
            clip.enabled = True
            clip.curation_tag = ""

    if is_topic_remix:
        # 混剪模式只保留一支拼接片：不产集锦、不产 Remix 卡片，产物就是这支混剪本身
        clips = clips[:1]
        for clip in clips:
            clip.categories = ["topic_remix"]
            clip.enabled = True
            clip.curation_tag = ""
        manifest.clips = clips
        manifest.compilation.clip_ids = []
        manifest.compilation.title = ""
        manifest.compilation.publish_desc = ""
        manifest.remix.items = []
        manifest.remix.editorial_thesis = ""
        manifest.remix.render_hash = compute_remix_render_hash(manifest)
    else:
        manifest.compilation.clip_ids = [c.clip_id for c in clips if c.enabled]
        manifest.compilation.publish_desc = ""
        if is_speaker_mode or is_topic_mode or (manifest.compilation.title or "").strip() in GENERIC_COMPILATION_TITLES:
            manifest.compilation.title = build_default_compilation_title(manifest)
    manifest.compilation.render_hash = compute_compilation_render_hash(manifest)

    check_cancelled()
    store.save(manifest)
    store.append_receipt(
        run_id=run_id,
        stage="verify_and_plan",
        actor="system",
        action="finalize_clips_and_snap",
        summary=f"定稿独立切片 {len(clips)} 支（短高光入 Remix 池 {len(remix_only_pool)} 支），全部完成完整句校验与静音中点吸附",
        details={"clips_snapping": snap_logs},
    )

    # 5. Plan Remix strictly after clips are finalized
    if is_topic_mode and not clips:
        manifest.remix.items = []
        manifest.remix.editorial_thesis = ""
        manifest.remix.render_hash = compute_remix_render_hash(manifest)
        store.save(manifest)
        return manifest
    if not skip_remix and not is_topic_remix:
        check_cancelled()
        manifest = plan_remix_from_clips(manifest, store, cfg, run_id)
    return manifest


def select_curated_top_clips(
    manifest: ProjectManifest,
    n: int = 5,
) -> list[tuple[ClipItem, str]]:
    """
    Select Top N clips covering diverse editorial pillars rather than flat chronological order:
    1. Core Theme (最反映全片主旨/核心痛点)
    2. Controversy & Debunking (最具争议/打破行业共识)
    3. Exciting Dialogue (最精彩交锋/声画表现力)
    4. Hardcore Production Use Case (硬核落地实操/量化价值)
    5. Highest Overall (综合王牌高分)
    """
    clips = manifest.clips
    if not clips:
        return []
    if len(clips) <= n:
        return [(c, "⭐ 精选") for c in clips]

    orig_title = manifest.metadata.original_title or ""

    def _score_theme(c: ClipItem) -> float:
        text = f"{c.title} {c.summary} {c.reason} {c.hook}"
        s = c.score
        # Keyword overlap with original title
        for word in re.findall(r"[\w]+", orig_title):
            if len(word) >= 2 and word.lower() in text.lower():
                s += 0.4
        # Core thematic pain points / keywords
        if re.search(r"看不到|机密|数据|合规|隐私|看不见|无法查看|无法看到|数据室|data room", text, flags=re.IGNORECASE):
            s += 2.0
        if re.search(r"智能体|工作流|编排|Agent|系统架构|模拟世界", text, flags=re.IGNORECASE):
            s += 1.0
        return s

    def _score_controversy(c: ClipItem) -> float:
        text = f"{c.title} {c.summary} {c.reason} {c.hook} {c.key_quote}"
        s = c.score
        if re.search(r"初级律师|消失|计费|按小时|合伙制|不可拥有|阻碍|危机|辩论|存亡|冲击|替代|证伪|抗拒|瓶颈|收费", text, flags=re.IGNORECASE):
            s += 2.5
        return s

    def _score_exciting(c: ClipItem) -> float:
        s = c.score
        if "exciting_dialogue" in c.categories:
            s += 2.2
        if c.multimodal_status == "pass":
            s += 1.2
        return s

    def _score_practice(c: ClipItem) -> float:
        s = c.score
        if "hot_topic" in c.categories:
            s += 1.5
        text = f"{c.title} {c.summary} {c.reason} {c.hook}"
        if re.search(r"FDE|前线部署|表格审查|开放权重|检索|起草|万份合同|原语|落地|实操|量化|成本|ROI|准确率", text, flags=re.IGNORECASE):
            s += 1.5
        return s

    selected: list[tuple[ClipItem, str]] = []
    used_ids: set[str] = set()

    slots = [
        ("🔥 核心主题", _score_theme),
        ("⚡ 行业争议", _score_controversy),
        ("💥 精彩交锋", _score_exciting),
        ("🛠 硬核实操", _score_practice),
        ("⭐ 综合王牌", lambda c: c.score),
    ]

    for label, scoring_fn in slots:
        if len(selected) >= n:
            break
        available = [c for c in clips if c.clip_id not in used_ids]
        if not available:
            break
        best = max(available, key=scoring_fn)
        selected.append((best, label))
        used_ids.add(best.clip_id)

    # Fill remaining slots up to n from remaining highest scored
    while len(selected) < n:
        available = [c for c in clips if c.clip_id not in used_ids]
        if not available:
            break
        best = max(available, key=lambda c: c.score)
        selected.append((best, "⭐ 推荐精选"))
        used_ids.add(best.clip_id)

    return selected
