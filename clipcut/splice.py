from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .models import SpliceConfig, SpliceSegment

if TYPE_CHECKING:
    from .models import ClipItem, KeepRange, ProjectManifest, Utterance

MIN_SPLICE_SEGMENT_S = 0.2

# 自动拼接时两段之间小于该间隔就视为同一句群，直接连起来。阈值取正常句间停顿量级，
# 否则字幕句之间的呼吸停顿会被切成一秒上下的碎片，成片全是无意义跳剪。
AUTO_SPLICE_MERGE_GAP_S = 2.0

# 挖除总量低于该值就不值得拼接：包络经声学吸附后会比字幕句边界宽出零点几秒，
# 若照实生成剪接记录，整段连续的切片也会被标成"已剪接"，还可能为不到一秒的收益引入跳剪。
MIN_AUTO_SPLICE_GAIN_S = 1.5

# 短于该值的挖除区间不在时间轴上留「已删段」条目。
MIN_DISABLED_CHIP_S = 0.8

KEEP_ROLE_LABELS: dict[str, str] = {
    "question": "提问",
    "answer": "正面回答",
    "support": "支撑论证",
    "context": "背景铺垫",
    "other": "其他",
}

SEAM_MODES = ("hard", "fade", "dip")

# 相邻保留段在源时间上间隔小于该值时视为同一段连续讲话（只是被分成两个编辑单元），
# 这类接缝保持硬切；只有真正跳过内容的接缝才套用 seam_mode 的过渡。
SEAM_CONTIGUOUS_GAP_S = 1.0


def resolve_seam_settings(cfg: dict[str, Any] | None = None) -> tuple[str, float]:
    """Return (seam_mode, seam_fade_seconds) used when joining multiple kept spans.

    fade=相邻段交叉淡化（默认），dip=每段首尾压黑渐入渐出（成片时长不变），hard=硬切。
    配置缺失或非法时回退到 fade / 0.2s，保证老工程打开即有新观感。
    """
    if cfg is None:
        from .config import load_editorial_config

        cfg = load_editorial_config()
    b = cfg.get("boundary") or {}
    mode = str(b.get("seam_mode") or "fade").strip().lower()
    if mode not in SEAM_MODES:
        mode = "fade"
    try:
        ms = float(b.get("seam_fade_ms") or 200)
    except (TypeError, ValueError):
        ms = 200.0
    return mode, min(1.5, max(0.05, ms / 1000.0))


def manifest_duration_s(manifest: ProjectManifest) -> float:
    """Return total source duration in seconds, falling back to last utterance end."""
    dur = max(0.0, float(manifest.source.duration_s or 0.0))
    if dur <= 0.0 and manifest.utterances:
        dur = max(0.0, float(manifest.utterances[-1].end_s or 0.0))
    return dur


def sanitize_splice_segments(
    segments: list[SpliceSegment],
    min_t: float,
    max_t: float,
    *,
    min_dur: float = MIN_SPLICE_SEGMENT_S,
) -> list[SpliceSegment]:
    """Clamp segment bounds into [min_t, max_t], preserve exact order, and ensure unique seg_id."""
    lo = max(0.0, float(min_t))
    hi = float(max_t)
    has_upper = hi > lo
    min_span = max(0.05, float(min_dur))

    out: list[SpliceSegment] = []
    used_ids: set[str] = set()
    for idx, seg in enumerate(segments, start=1):
        s = float(seg.start_s)
        e = float(seg.end_s)
        if s < lo:
            s = lo
        if has_upper:
            s = min(s, hi)
            e = min(e, hi)
        s = round(s, 3)
        e = round(max(s, e), 3)
        if e - s < min_span:
            continue

        cand_id = str(seg.seg_id or "").strip()
        if not cand_id or cand_id in used_ids:
            n = idx
            cand_id = f"s_{n:02d}"
            while cand_id in used_ids:
                n += 1
                cand_id = f"s_{n:02d}"
        used_ids.add(cand_id)

        out.append(
            SpliceSegment(
                seg_id=cand_id,
                start_s=s,
                end_s=e,
                enabled=bool(seg.enabled),
                label=str(seg.label or "").strip(),
            )
        )
    return out


def is_identity_splice(
    segments: list[SpliceSegment],
    range_start: float,
    range_end: float,
    *,
    tol: float = 0.08,
) -> bool:
    """Return True if enabled segments in exact order cover [range_start, range_end] continuously."""
    enabled = [s for s in segments if s.enabled]
    if not enabled:
        return False

    merged: list[tuple[float, float]] = []
    for seg in enabled:
        s = float(seg.start_s)
        e = float(seg.end_s)
        if e <= s:
            return False
        if not merged:
            merged.append((s, e))
            continue
        prev_s, prev_e = merged[-1]
        # Must be strictly non-reordered and contiguous (gap <= 0.05s, no overlap regression)
        if s < prev_e - 0.05 or s - prev_e > 0.05:
            return False
        merged[-1] = (prev_s, max(prev_e, e))

    if len(merged) != 1:
        return False
    s0, e0 = merged[0]
    return abs(s0 - float(range_start)) <= tol and abs(e0 - float(range_end)) <= tol


def resolve_effective_splice_spans(
    splice_cfg: SpliceConfig | None,
    range_start: float,
    range_end: float,
    *,
    clamp_min: float = 0.0,
    clamp_max: float | None = None,
    min_dur: float = MIN_SPLICE_SEGMENT_S,
) -> list[tuple[float, float]] | None:
    """Resolve ordered kept spans when splice_cfg represents a non-identity edit, else None."""
    if splice_cfg is None or not splice_cfg.enabled or not splice_cfg.segments:
        return None
    hi = float(clamp_max) if clamp_max is not None else float(range_end)
    sanitized = sanitize_splice_segments(splice_cfg.segments, clamp_min, hi, min_dur=min_dur)
    enabled_segs = [s for s in sanitized if s.enabled]
    if not enabled_segs:
        return None
    if is_identity_splice(enabled_segs, range_start, range_end):
        return None
    return [(s.start_s, s.end_s) for s in enabled_segs]


def apply_cuts_to_ordered_spans(
    spans: list[tuple[float, float]],
    cut_spans: list[tuple[float, float]] | None,
    *,
    min_keep_s: float = 0.25,
) -> list[tuple[float, float]]:
    """Subtract compliance cut_spans from each span in order without merging or reordering spans."""
    from .pipeline.content_filter import subtract_cut_intervals

    out: list[tuple[float, float]] = []
    for s, e in spans:
        if float(e) <= float(s):
            continue
        out.extend(subtract_cut_intervals(float(s), float(e), cut_spans, min_keep_s=min_keep_s))
    return out


def resolve_clip_splice_spans(
    clip: ClipItem,
    manifest: ProjectManifest | None = None,
) -> list[tuple[float, float]] | None:
    """Resolve effective ordered splice spans for a ClipItem, or None if unedited."""
    if clip.splice_edit is None or not clip.splice_edit.enabled or not clip.splice_edit.segments:
        return None
    if manifest is not None:
        clamp_max = manifest_duration_s(manifest)
    else:
        seg_max = max((float(s.end_s) for s in clip.splice_edit.segments), default=clip.end_s)
        clamp_max = max(float(clip.end_s), seg_max)
    return resolve_effective_splice_spans(
        clip.splice_edit,
        float(clip.start_s),
        float(clip.end_s),
        clamp_min=0.0,
        clamp_max=clamp_max,
    )


def resolve_project_splice_spans(manifest: ProjectManifest) -> list[tuple[float, float]] | None:
    """Resolve effective ordered splice spans for the project source (Clean Cut), or None."""
    total_dur = manifest_duration_s(manifest)
    return resolve_effective_splice_spans(
        manifest.splice_edit,
        0.0,
        total_dur,
        clamp_min=0.0,
        clamp_max=total_dur,
    )


def has_active_project_splice(manifest: ProjectManifest) -> bool:
    """Return True if project-level splice_edit modifies the full video."""
    return resolve_project_splice_spans(manifest) is not None


def splice_hash_payload(spans: list[tuple[float, float]] | None) -> list[list[float]] | None:
    """Return canonical JSON-serializable span list for render-hash calculation, or None."""
    if not spans:
        return None
    return [[round(float(s), 3), round(float(e), 3)] for s, e in spans]


def splice_total_duration(spans: list[tuple[float, float]]) -> float:
    """Return total duration in seconds across ordered spans."""
    return sum(max(0.0, float(e) - float(s)) for s, e in spans)


def build_splice_segments_from_ranges(
    utts: list[Utterance],
    ranges: list[KeepRange],
    *,
    min_keep_s: float = 2.0,
    max_segments: int = 12,
    merge_gap_s: float = AUTO_SPLICE_MERGE_GAP_S,
) -> list[SpliceSegment]:
    """Turn utterance-level keep ranges into ordered splice segments with jump-cut guard rails.

    短于 `min_keep_s` 的碎片会被丢弃，但提问与正面回答即使很短也保留，否则整支切片会失去问答骨架。
    相邻段间隔小于 `merge_gap_s` 时直接连成一段，段数超过 `max_segments` 时优先合并间隔最小的一对。
    """
    if not utts or not ranges:
        return []
    last_idx = len(utts) - 1
    raw: list[tuple[float, float, str]] = []
    for r in ranges:
        try:
            su = int(getattr(r, "start_utt", -1))
            eu = int(getattr(r, "end_utt", -1))
        except (TypeError, ValueError):
            continue
        if su < 0 or eu < 0:
            continue
        su = min(su, last_idx)
        eu = max(su, min(eu, last_idx))
        s = float(utts[su].start_s or 0.0)
        e = float(utts[eu].end_s or 0.0)
        if e - s < MIN_SPLICE_SEGMENT_S:
            continue
        role = str(getattr(r, "role", "") or "support").strip().lower()
        if role not in KEEP_ROLE_LABELS:
            role = "other"
        raw.append((round(s, 3), round(e, 3), role))

    if not raw:
        return []
    raw.sort(key=lambda x: (x[0], x[1]))

    min_keep = max(MIN_SPLICE_SEGMENT_S, float(min_keep_s))
    filtered = [sp for sp in raw if (sp[1] - sp[0]) >= min_keep or sp[2] in ("question", "answer")]
    if not filtered:
        filtered = [max(raw, key=lambda sp: sp[1] - sp[0])]

    merged: list[list[Any]] = []
    gap = max(0.05, float(merge_gap_s))
    for s, e, role in filtered:
        if merged and s - merged[-1][1] <= gap:
            prev = merged[-1]
            prev[1] = max(float(prev[1]), e)
            if role not in prev[2]:
                prev[2].append(role)
        else:
            merged.append([s, e, [role]])

    cap = max(1, int(max_segments))
    while len(merged) > cap:
        # 合并间隔最小的一对，尽量保住语义上分得开的段落
        best_i = 0
        best_gap = float(merged[1][0]) - float(merged[0][1])
        for i in range(1, len(merged) - 1):
            g = float(merged[i + 1][0]) - float(merged[i][1])
            if g < best_gap:
                best_gap, best_i = g, i
        cur, nxt = merged[best_i], merged[best_i + 1]
        roles = list(cur[2]) + [r for r in nxt[2] if r not in cur[2]]
        merged[best_i : best_i + 2] = [[cur[0], max(float(cur[1]), float(nxt[1])), roles]]

    out: list[SpliceSegment] = []
    for idx, (s, e, roles) in enumerate(merged, start=1):
        label = "+".join(KEEP_ROLE_LABELS.get(r, r) for r in roles)
        out.append(
            SpliceSegment(
                seg_id=f"s_{idx:02d}",
                start_s=round(float(s), 3),
                end_s=round(float(e), 3),
                enabled=True,
                label=label[:40],
            )
        )
    return out


def spans_complement(
    envelope_start: float,
    envelope_end: float,
    segments: list[SpliceSegment],
    *,
    min_dur: float = 0.3,
) -> list[tuple[float, float]]:
    """Return ordered spans inside the envelope that no enabled segment covers."""
    lo = float(envelope_start)
    hi = float(envelope_end)
    if hi <= lo:
        return []
    covered = sorted(
        (max(lo, float(s.start_s)), min(hi, float(s.end_s)))
        for s in segments
        if s.enabled and float(s.end_s) > float(s.start_s)
    )
    out: list[tuple[float, float]] = []
    cur = lo
    for s, e in covered:
        if s > cur + min_dur:
            out.append((round(cur, 3), round(s, 3)))
        cur = max(cur, e)
    if hi > cur + min_dur:
        out.append((round(cur, 3), round(hi, 3)))
    return out


def _match_drop_note(
    start_s: float,
    end_s: float,
    dropped_ranges: list[KeepRange] | None,
    utts: list[Utterance],
) -> str:
    """Pick the model's drop reason that overlaps a removed span the most."""
    if not dropped_ranges or not utts:
        return ""
    best_note = ""
    best_ov = 0.0
    for r in dropped_ranges:
        try:
            rs = float(utts[min(max(int(r.start_utt), 0), len(utts) - 1)].start_s)
            re_ = float(utts[min(max(int(r.end_utt), 0), len(utts) - 1)].end_s)
        except (TypeError, ValueError, IndexError):
            continue
        ov = min(float(end_s), re_) - max(float(start_s), rs)
        note = str(getattr(r, "note", "") or "").strip()
        if ov > best_ov and note:
            best_ov, best_note = ov, note
    return best_note[:60]


def build_auto_splice_config(
    utts: list[Utterance],
    keep_ranges: list[KeepRange],
    *,
    envelope_start_s: float,
    envelope_end_s: float,
    min_keep_s: float = 2.0,
    max_segments: int = 12,
    dropped_ranges: list[KeepRange] | None = None,
    include_disabled: bool = True,
) -> SpliceConfig | None:
    """Build an enabled SpliceConfig from utterance-level keep ranges, or None if nothing to splice.

    被挖除的区间以 `enabled=False` 段一并写入，工作台因此能直接看到删了哪几段、为什么删，
    并可一键恢复；渲染只取 enabled 段。
    """
    segs = build_splice_segments_from_ranges(
        utts,
        keep_ranges,
        min_keep_s=min_keep_s,
        max_segments=max_segments,
    )
    lo = round(float(envelope_start_s), 3)
    hi = round(float(envelope_end_s), 3)
    clipped: list[SpliceSegment] = []
    for s in segs:
        ns = min(max(s.start_s, lo), hi)
        ne = min(max(s.end_s, lo), hi)
        if ne - ns < MIN_SPLICE_SEGMENT_S:
            continue
        clipped.append(SpliceSegment(seg_id=s.seg_id, start_s=round(ns, 3), end_s=round(ne, 3), enabled=True, label=s.label))
    if not clipped:
        return None
    removed = spans_complement(lo, hi, clipped)
    removed_dur = sum(max(0.0, e - s) for s, e in removed)
    if removed_dur < MIN_AUTO_SPLICE_GAIN_S or is_identity_splice(clipped, lo, hi):
        return None

    all_segs: list[SpliceSegment] = list(clipped)
    if include_disabled:
        chip_n = 0
        for ds, de in removed:
            if de - ds < MIN_DISABLED_CHIP_S:
                # 声学吸附留下的零点几秒边角不进时间轴，避免「已挖除 0.5s」这种噪声条目
                continue
            chip_n += 1
            note = _match_drop_note(ds, de, dropped_ranges, utts)
            all_segs.append(
                SpliceSegment(
                    seg_id=f"d_{chip_n:02d}",
                    start_s=round(ds, 3),
                    end_s=round(de, 3),
                    enabled=False,
                    label=note or "已挖除",
                )
            )
    all_segs.sort(key=lambda s: (s.start_s, s.end_s))
    return SpliceConfig(enabled=True, segments=all_segs)
