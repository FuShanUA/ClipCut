from __future__ import annotations

from typing import TYPE_CHECKING

from .models import SpliceConfig, SpliceSegment

if TYPE_CHECKING:
    from .models import ClipItem, ProjectManifest

MIN_SPLICE_SEGMENT_S = 0.2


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
