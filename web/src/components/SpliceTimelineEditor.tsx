import { useEffect, useMemo, useRef, useState } from "react";
import type { ClipItem, CutSegment, SpliceSegment, Utterance } from "../types";

export interface SpliceTimelineEditorProps {
  scope: "project" | "clip";
  canSwitchScope: boolean;
  onScopeChange: (scope: "project" | "clip") => void;
  activeClip: ClipItem | null;
  durationS: number;
  currentTime: number;
  utterances: Utterance[];
  cutSegments: CutSegment[];
  segments: SpliceSegment[];
  dirty: boolean;
  hasSavedSplice: boolean;
  saving: boolean;
  previewSpliceOrder: boolean;
  onPreviewSpliceOrderChange: (v: boolean) => void;
  instructBusy: boolean;
  instructMessage: string;
  onInstruct: (instruction: string) => void;
  fitNonce: number;
  onSegmentsChange: (next: SpliceSegment[]) => void;
  onSeek: (t: number, autoPlay?: boolean) => void;
  onPlayFromStart: () => void;
  onSave: () => void;
  onSaveAndRender: () => void;
  onSaveAsNewClip: (title: string) => void;
  onResetToOriginal: () => void;
  onClearSaved: () => void;
  onClose: () => void;
}

const MIN_SEG_DUR = 0.2;

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function fmtSec(sec: number): string {
  const s = Math.max(0, sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const rStr = rem < 10 ? `0${rem.toFixed(1)}` : rem.toFixed(1);
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${rStr}`;
  }
  return `${String(m).padStart(2, "0")}:${rStr}`;
}

function fmtShort(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function nextSegId(existing: SpliceSegment[]): string {
  const used = new Set(existing.map((s) => s.seg_id));
  let idx = existing.length + 1;
  while (used.has(`s_${String(idx).padStart(2, "0")}`)) {
    idx += 1;
  }
  return `s_${String(idx).padStart(2, "0")}`;
}

function areSegmentsReordered(enabled: SpliceSegment[]): boolean {
  for (let i = 1; i < enabled.length; i++) {
    if (enabled[i].start_s < enabled[i - 1].start_s - 0.05) {
      return true;
    }
  }
  return false;
}

function carveOutRange(
  segs: SpliceSegment[],
  cutStart: number,
  cutEnd: number,
  edgeSnap = 0.0
): SpliceSegment[] {
  const cs = round3(cutStart);
  const ce = round3(cutEnd);
  if (ce - cs < MIN_SEG_DUR) return segs;
  const next: SpliceSegment[] = [];
  let carvedAdded = false;
  const used = new Set(segs.map((x) => x.seg_id));
  let gen = segs.length + 1;
  const allocId = () => {
    while (used.has(`s_${String(gen).padStart(2, "0")}`)) gen += 1;
    const id = `s_${String(gen).padStart(2, "0")}`;
    used.add(id);
    return id;
  };

  for (const seg of segs) {
    if (!seg.enabled) {
      next.push(seg);
      continue;
    }
    const ovS = Math.max(seg.start_s, cs);
    const ovE = Math.min(seg.end_s, ce);
    if (ovE - ovS <= 0.02) {
      next.push(seg);
      continue;
    }
    const leftDur = ovS - seg.start_s;
    const rightDur = seg.end_s - ovE;
    const effLeft = leftDur >= Math.max(MIN_SEG_DUR, edgeSnap) ? leftDur : 0;
    const effRight = rightDur >= Math.max(MIN_SEG_DUR, edgeSnap) ? rightDur : 0;

    if (effLeft > 0) {
      next.push({
        ...seg,
        end_s: round3(ovS),
      });
    }
    if (!carvedAdded) {
      const disStart = effLeft > 0 ? ovS : seg.start_s;
      const disEnd = effRight > 0 ? ovE : seg.end_s;
      if (disEnd - disStart >= MIN_SEG_DUR) {
        next.push({
          seg_id: effLeft === 0 && effRight === 0 ? seg.seg_id : allocId(),
          start_s: round3(disStart),
          end_s: round3(disEnd),
          enabled: false,
          label: seg.label || "",
        });
      }
      carvedAdded = true;
    }
    if (effRight > 0) {
      next.push({
        seg_id: effLeft === 0 && carvedAdded ? allocId() : allocId(),
        start_s: round3(ovE),
        end_s: round3(seg.end_s),
        enabled: true,
        label: seg.label || "",
      });
    }
  }
  return next;
}

export default function SpliceTimelineEditor({
  scope,
  canSwitchScope,
  onScopeChange,
  activeClip,
  durationS,
  currentTime,
  utterances,
  cutSegments,
  segments,
  dirty,
  hasSavedSplice,
  saving,
  previewSpliceOrder,
  onPreviewSpliceOrderChange,
  instructBusy,
  instructMessage,
  onInstruct,
  fitNonce,
  onSegmentsChange,
  onSeek,
  onPlayFromStart,
  onSave,
  onSaveAndRender,
  onSaveAsNewClip,
  onResetToOriginal,
  onClearSaved,
  onClose,
}: SpliceTimelineEditorProps) {
  const [zoom, setZoom] = useState(1);
  const [expandFullRange, setExpandFullRange] = useState(false);
  const [selectedSegId, setSelectedSegId] = useState<string | null>(
    () => segments[0]?.seg_id ?? null
  );
  const [markIn, setMarkIn] = useState<number | null>(null);
  const [markOut, setMarkOut] = useState<number | null>(null);
  const [undoStack, setUndoStack] = useState<SpliceSegment[][]>([]);
  const [showSubtitles, setShowSubtitles] = useState(false);
  const [showFinetune, setShowFinetune] = useState(false);
  const [subFilter, setSubFilter] = useState("");
  const [showNewClipInput, setShowNewClipInput] = useState(false);
  const [newClipTitle, setNewClipTitle] = useState("");
  const [dragSegId, setDragSegId] = useState<string | null>(null);
  const [dragOverSegId, setDragOverSegId] = useState<string | null>(null);
  const [instructText, setInstructText] = useState("");
  const [followPlayhead, setFollowPlayhead] = useState(false);
  const pendingScrollRef = useRef<number | null>(null);

  const trackRef = useRef<HTMLDivElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const dragCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    setUndoStack([]);
    setMarkIn(null);
    setMarkOut(null);
    setExpandFullRange(false);
    setShowFinetune(false);
    setShowNewClipInput(false);
    setNewClipTitle("");
    setInstructText("");
    setSelectedSegId((prev) =>
      prev && segments.some((s) => s.seg_id === prev) ? prev : segments[0]?.seg_id ?? null
    );
  }, [scope, activeClip?.clip_id]);

  useEffect(() => {
    if (!selectedSegId || !segments.some((s) => s.seg_id === selectedSegId)) {
      setSelectedSegId(segments[0]?.seg_id ?? null);
    }
  }, [segments, selectedSegId]);

  useEffect(() => {
    return () => {
      if (dragCleanupRef.current) dragCleanupRef.current();
    };
  }, []);

  const enabledSegs = useMemo(() => segments.filter((s) => s.enabled), [segments]);
  const disabledSegs = useMemo(() => segments.filter((s) => !s.enabled), [segments]);
  const selectedSeg = useMemo(
    () => segments.find((s) => s.seg_id === selectedSegId) || null,
    [segments, selectedSegId]
  );

  const [rangeStart, rangeEnd] = useMemo(() => {
    const safeDur = Math.max(1, durationS || 1);
    if (scope === "clip" && activeClip && !expandFullRange) {
      let lo = Math.max(0, activeClip.start_s);
      let hi = Math.min(safeDur, Math.max(lo + 1, activeClip.end_s));
      for (const s of segments) {
        lo = Math.min(lo, s.start_s);
        hi = Math.max(hi, s.end_s);
      }
      return [round3(Math.max(0, lo)), round3(Math.min(safeDur, Math.max(lo + 1, hi)))];
    }
    return [0, round3(safeDur)];
  }, [scope, activeClip, expandFullRange, durationS, segments]);

  const rangeDur = Math.max(0.5, rangeEnd - rangeStart);
  const originalDur =
    scope === "clip" && activeClip
      ? Math.max(0.2, activeClip.end_s - activeClip.start_s)
      : Math.max(0.2, durationS || rangeDur);
  const keptDur = useMemo(
    () => enabledSegs.reduce((acc, s) => acc + Math.max(0, s.end_s - s.start_s), 0),
    [enabledSegs]
  );
  const reordered = useMemo(() => areSegmentsReordered(enabledSegs), [enabledSegs]);

  const enabledOrderMap = useMemo(() => {
    const map = new Map<string, number>();
    let idx = 1;
    for (const s of segments) {
      if (s.enabled) {
        map.set(s.seg_id, idx++);
      }
    }
    return map;
  }, [segments]);

  function commitSegments(next: SpliceSegment[]) {
    setUndoStack((prev) => [...prev.slice(-29), segments.map((s) => ({ ...s }))]);
    onSegmentsChange(next);
  }

  function scrollToTime(t: number) {
    const vp = viewportRef.current;
    if (!vp || rangeDur <= 0) return;
    const innerW = vp.clientWidth * zoom;
    const pct = (t - rangeStart) / rangeDur;
    vp.scrollLeft = Math.max(0, pct * innerW - vp.clientWidth / 2);
  }

  function fitRange(s: number, e: number) {
    const span = Math.max(2, e - s);
    const target = Math.min(Math.max(3, rangeDur), span * 1.7);
    const z = Math.min(60, Math.max(1, rangeDur / target));
    pendingScrollRef.current = (s + e) / 2;
    setZoom(Math.round(z * 2) / 2);
  }

  useEffect(() => {
    if (pendingScrollRef.current === null) return;
    const t = pendingScrollRef.current;
    pendingScrollRef.current = null;
    scrollToTime(t);
  }, [zoom, rangeStart, rangeEnd]);

  useEffect(() => {
    if (fitNonce <= 0) return;
    const first = segments.find((s) => s.enabled);
    if (first) fitRange(first.start_s, Math.min(first.end_s, first.start_s + 30));
    // fitNonce 变化时才重新定位
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitNonce]);

  useEffect(() => {
    if (!followPlayhead) return;
    const vp = viewportRef.current;
    if (!vp || rangeDur <= 0) return;
    const innerW = vp.clientWidth * zoom;
    const x = ((currentTime - rangeStart) / rangeDur) * innerW;
    if (x < vp.scrollLeft + 24 || x > vp.scrollLeft + vp.clientWidth - 24) {
      scrollToTime(currentTime);
    }
  }, [currentTime, followPlayhead, zoom, rangeStart, rangeDur]);

  function handleUndo() {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((st) => st.slice(0, -1));
    onSegmentsChange(prev);
  }

  function timeToPct(t: number): number {
    return Math.max(0, Math.min(100, ((t - rangeStart) / rangeDur) * 100));
  }

  function clientXToTime(clientX: number): number {
    const el = trackRef.current;
    if (!el) return currentTime;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return round2(rangeStart + ratio * rangeDur);
  }

  function handleSplitAt(splitTime: number) {
    const t = round3(splitTime);
    const hitIdx = segments.findIndex(
      (s) => s.enabled && t > s.start_s + MIN_SEG_DUR && t < s.end_s - MIN_SEG_DUR
    );
    if (hitIdx < 0) return;
    const hit = segments[hitIdx];
    const newId = nextSegId(segments);
    const left: SpliceSegment = { ...hit, end_s: t };
    const right: SpliceSegment = {
      seg_id: newId,
      start_s: t,
      end_s: hit.end_s,
      enabled: true,
      label: hit.label || "",
    };
    const next = [...segments];
    next.splice(hitIdx, 1, left, right);
    commitSegments(next);
    setSelectedSegId(newId);
  }

  function handleDeleteSegment(segId: string) {
    if (enabledSegs.length <= 1 && enabledSegs[0]?.seg_id === segId) return;
    const next = segments.map((s) => (s.seg_id === segId ? { ...s, enabled: false } : s));
    commitSegments(next);
  }

  function handleRestoreSegment(segId: string) {
    const next = segments.map((s) => (s.seg_id === segId ? { ...s, enabled: true } : s));
    commitSegments(next);
    setSelectedSegId(segId);
  }

  function handleRemoveSegmentPermanently(segId: string) {
    const target = segments.find((s) => s.seg_id === segId);
    if (!target) return;
    if (target.enabled && enabledSegs.length <= 1) return;
    commitSegments(segments.filter((s) => s.seg_id !== segId));
  }

  function handleMoveEnabledSegment(segId: string, dir: -1 | 1) {
    const enabledIndices: number[] = [];
    segments.forEach((s, idx) => {
      if (s.enabled) enabledIndices.push(idx);
    });
    const pos = enabledIndices.findIndex((idx) => segments[idx].seg_id === segId);
    if (pos < 0) return;
    const targetPos = pos + dir;
    if (targetPos < 0 || targetPos >= enabledIndices.length) return;
    const a = enabledIndices[pos];
    const b = enabledIndices[targetPos];
    const next = [...segments];
    [next[a], next[b]] = [next[b], next[a]];
    commitSegments(next);
  }

  function handleReorderDrop(sourceId: string, targetId: string) {
    if (!sourceId || sourceId === targetId) return;
    const srcIdx = segments.findIndex((s) => s.seg_id === sourceId);
    const dstIdx = segments.findIndex((s) => s.seg_id === targetId);
    if (srcIdx < 0 || dstIdx < 0) return;
    const next = [...segments];
    const [moved] = next.splice(srcIdx, 1);
    next.splice(dstIdx, 0, moved);
    commitSegments(next);
  }

  function adjustSegmentEdge(segId: string, edge: "start" | "end", nextVal: number) {
    const maxLim = Math.max(rangeEnd, durationS || rangeEnd);
    const next = segments.map((s) => {
      if (s.seg_id !== segId) return s;
      if (edge === "start") {
        const clamped = round3(Math.max(0, Math.min(s.end_s - MIN_SEG_DUR, nextVal)));
        return { ...s, start_s: clamped };
      }
      const clamped = round3(Math.min(maxLim, Math.max(s.start_s + MIN_SEG_DUR, nextVal)));
      return { ...s, end_s: clamped };
    });
    commitSegments(next);
  }

  function startScrubPointer(e: React.PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return;
    e.preventDefault();
    const initialT = clientXToTime(e.clientX);
    onSeek(initialT, false);
    const onMove = (ev: PointerEvent) => {
      onSeek(clientXToTime(ev.clientX), false);
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      dragCleanupRef.current = null;
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    dragCleanupRef.current = onUp;
  }

  function startTrimHandlePointer(
    e: React.PointerEvent<HTMLDivElement>,
    seg: SpliceSegment,
    edge: "start" | "end"
  ) {
    e.stopPropagation();
    e.preventDefault();
    setSelectedSegId(seg.seg_id);
    const baseSnapshot = segments.map((s) => ({ ...s }));
    let latest = baseSnapshot;
    const maxLim = Math.max(rangeEnd, durationS || rangeEnd);

    const onMove = (ev: PointerEvent) => {
      const t = clientXToTime(ev.clientX);
      latest = baseSnapshot.map((s) => {
        if (s.seg_id !== seg.seg_id) return s;
        if (edge === "start") {
          return {
            ...s,
            start_s: round2(Math.max(rangeStart, Math.min(s.end_s - MIN_SEG_DUR, t))),
          };
        }
        return {
          ...s,
          end_s: round2(Math.min(maxLim, Math.max(s.start_s + MIN_SEG_DUR, t))),
        };
      });
      onSegmentsChange(latest);
      onSeek(
        edge === "start"
          ? latest.find((x) => x.seg_id === seg.seg_id)?.start_s ?? t
          : latest.find((x) => x.seg_id === seg.seg_id)?.end_s ?? t,
        false
      );
    };

    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      dragCleanupRef.current = null;
      const before = baseSnapshot.find((x) => x.seg_id === seg.seg_id);
      const after = latest.find((x) => x.seg_id === seg.seg_id);
      if (before && after && (before.start_s !== after.start_s || before.end_s !== after.end_s)) {
        setUndoStack((prev) => [...prev.slice(-29), baseSnapshot]);
      }
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    dragCleanupRef.current = onUp;
  }

  const validMarkRange =
    markIn !== null && markOut !== null && markOut - markIn >= MIN_SEG_DUR
      ? [round3(markIn), round3(markOut)]
      : null;

  function handleCarveMarked() {
    if (!validMarkRange) return;
    const [ms, me] = validMarkRange;
    const next = carveOutRange(segments, ms, me, 0);
    if (next.filter((s) => s.enabled).length === 0) return;
    commitSegments(next);
    setMarkIn(null);
    setMarkOut(null);
  }

  function handleAppendMarked() {
    if (!validMarkRange) return;
    const [ms, me] = validMarkRange;
    const id = nextSegId(segments);
    commitSegments([
      ...segments,
      { seg_id: id, start_s: ms, end_s: me, enabled: true, label: "" },
    ]);
    setSelectedSegId(id);
    setMarkIn(null);
    setMarkOut(null);
  }

  function handleKeepOnlyMarked() {
    if (!validMarkRange) return;
    const [ms, me] = validMarkRange;
    const next: SpliceSegment[] = [];
    let idx = 1;
    if (ms - rangeStart >= MIN_SEG_DUR) {
      next.push({
        seg_id: `s_${String(idx++).padStart(2, "0")}`,
        start_s: rangeStart,
        end_s: ms,
        enabled: false,
      });
    }
    const keepId = `s_${String(idx++).padStart(2, "0")}`;
    next.push({
      seg_id: keepId,
      start_s: ms,
      end_s: me,
      enabled: true,
    });
    if (rangeEnd - me >= MIN_SEG_DUR) {
      next.push({
        seg_id: `s_${String(idx++).padStart(2, "0")}`,
        start_s: me,
        end_s: rangeEnd,
        enabled: false,
      });
    }
    commitSegments(next);
    setSelectedSegId(keepId);
    setMarkIn(null);
    setMarkOut(null);
  }

  const rulerTicks = useMemo(() => {
    const count = Math.min(24, Math.max(4, Math.round(6 * zoom)));
    const out: { pct: number; label: string }[] = [];
    for (let i = 0; i <= count; i++) {
      const t = rangeStart + (rangeDur * i) / count;
      out.push({ pct: (i / count) * 100, label: fmtShort(t) });
    }
    return out;
  }, [rangeStart, rangeDur, zoom]);

  const visibleCutTicks = useMemo(
    () =>
      cutSegments.filter(
        (c) => c.enabled && c.end_s > rangeStart && c.start_s < rangeEnd
      ),
    [cutSegments, rangeStart, rangeEnd]
  );

  const rangeUtterances = useMemo(() => {
    const q = subFilter.trim().toLowerCase();
    return utterances.filter((u) => {
      if (u.end_s <= rangeStart || u.start_s >= rangeEnd) return false;
      if (!q) return true;
      return (
        (u.zh || "").toLowerCase().includes(q) ||
        (u.en || "").toLowerCase().includes(q)
      );
    });
  }, [utterances, rangeStart, rangeEnd, subFilter]);

  function isUtteranceKept(u: Utterance): boolean {
    const dur = Math.max(0.05, u.end_s - u.start_s);
    let overlap = 0;
    for (const s of enabledSegs) {
      const ov = Math.min(u.end_s, s.end_s) - Math.max(u.start_s, s.start_s);
      if (ov > 0) overlap += ov;
    }
    return overlap >= Math.min(0.2, dur * 0.4);
  }

  function handleToggleUtterance(u: Utterance, keep: boolean) {
    if (!keep) {
      const next = carveOutRange(segments, u.start_s, u.end_s, 0.25);
      if (next.filter((s) => s.enabled).length === 0) return;
      commitSegments(next);
      return;
    }
    // Restore disabled overlapping segments if any, else append a new enabled segment
    let restoredAny = false;
    const next = segments.map((s) => {
      if (!s.enabled && Math.min(s.end_s, u.end_s) - Math.max(s.start_s, u.start_s) > 0.05) {
        restoredAny = true;
        return { ...s, enabled: true };
      }
      return s;
    });
    if (restoredAny) {
      commitSegments(next);
    } else {
      const id = nextSegId(segments);
      commitSegments([
        ...segments,
        {
          seg_id: id,
          start_s: round3(Math.max(0, u.start_s)),
          end_s: round3(Math.max(u.start_s + MIN_SEG_DUR, u.end_s)),
          enabled: true,
          label: (u.zh || u.en || "").slice(0, 18),
        },
      ]);
    }
  }

  function getSegSubtitleSnippet(seg: SpliceSegment): string {
    if (seg.label) return seg.label;
    const hit = utterances.find(
      (u) => u.end_s > seg.start_s + 0.05 && u.start_s < seg.end_s - 0.05 && (u.zh || u.en).trim()
    );
    if (!hit) return "";
    const txt = (hit.zh || hit.en).trim();
    return txt.length > 22 ? `${txt.slice(0, 22)}…` : txt;
  }

  const canSplitAtPlayhead = segments.some(
    (s) => s.enabled && currentTime > s.start_s + MIN_SEG_DUR && currentTime < s.end_s - MIN_SEG_DUR
  );
  const deltaS = keptDur - originalDur;

  return (
    <div className="splice-panel splice-panel-compact">
      {/* Row 1: Header & Save Actions */}
      <div className="splice-toolbar">
        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
          <span className="visual-edit-tag visual-edit-tag-crop">剪接</span>
          {canSwitchScope && (
            <select
              aria-label="剪接作用域"
              className="compact-select"
              value={scope}
              onChange={(e) => onScopeChange(e.target.value as "project" | "clip")}
            >
              <option value="clip">当前切片</option>
              <option value="project">原片全片</option>
            </select>
          )}
          {scope === "clip" && activeClip && (
            <button
              type="button"
              className={`sm ${expandFullRange ? "primary" : ""}`}
              onClick={() => setExpandFullRange((v) => !v)}
              title="展开到原片全片范围，以便从切片外再挑选片段拼接进来"
            >
              {expandFullRange ? "已展开全片" : "全片范围"}
            </button>
          )}
          <span className="tag" style={{ background: "rgba(34, 211, 238, 0.14)", color: "#67e8f9" }}>
            保留 {enabledSegs.length}段 · {fmtSec(keptDur)}/{fmtSec(originalDur)}
            {Math.abs(deltaS) >= 0.1 ? ` (${deltaS > 0 ? "+" : ""}${deltaS.toFixed(1)}s)` : ""}
          </span>
          {reordered && (
            <span className="tag hot_topic" title="保留段当前播放顺序与原片时间顺序不同">
              已重排
            </span>
          )}
          {dirty && (
            <span className="tag dirty">未保存</span>
          )}
        </div>

        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
          <button
            type="button"
            className="sm primary"
            disabled={saving || enabledSegs.length === 0}
            onClick={onSave}
          >
            {saving ? "保存中..." : "保存剪接"}
          </button>
          <button
            type="button"
            className="sm"
            disabled={saving || enabledSegs.length === 0}
            onClick={onSaveAndRender}
          >
            保存并渲染
          </button>
          {!showNewClipInput ? (
            <button
              type="button"
              className="sm"
              disabled={saving || enabledSegs.length === 0}
              onClick={() => setShowNewClipInput(true)}
            >
              另存为切片
            </button>
          ) : (
            <span style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
              <input
                type="text"
                value={newClipTitle}
                onChange={(e) => setNewClipTitle(e.target.value)}
                placeholder="新切片标题（留空自动）"
                style={{ width: 150, padding: "2px 6px", fontSize: 11 }}
              />
              <button
                type="button"
                className="sm primary"
                disabled={saving || enabledSegs.length === 0}
                onClick={() => {
                  onSaveAsNewClip(newClipTitle);
                  setShowNewClipInput(false);
                  setNewClipTitle("");
                }}
              >
                确认
              </button>
              <button
                type="button"
                className="sm"
                onClick={() => {
                  setShowNewClipInput(false);
                  setNewClipTitle("");
                }}
              >
                取消
              </button>
            </span>
          )}
          <button
            type="button"
            className="sm"
            disabled={saving}
            onClick={onResetToOriginal}
            title="还原到打开编辑器前的初始状态"
          >
            还原
          </button>
          {hasSavedSplice && (
            <button
              type="button"
              className="sm danger"
              disabled={saving}
              onClick={onClearSaved}
              title="清除已保存的剪接记录"
            >
              清除
            </button>
          )}
          <button type="button" className="sm" onClick={onClose}>
            关闭
          </button>
        </div>
      </div>

      {/* Row 1.5: 自然语言剪接指令（仅切片作用域） */}
      {scope === "clip" && activeClip && (
        <div className="splice-toolbar splice-toolbar-sub splice-instruct-row">
          <span className="visual-edit-tag visual-edit-tag-blur">指令</span>
          <input
            type="text"
            className="splice-instruct-input"
            aria-label="剪接指令"
            value={instructText}
            disabled={instructBusy}
            placeholder="一句话说清怎么改，如：删掉他讲公司历史那段 / 只留提问和最后的正面回答 / 把结尾那句挪到最前面"
            onChange={(e) => setInstructText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && instructText.trim() && !instructBusy) {
                e.preventDefault();
                onInstruct(instructText);
                setInstructText("");
              }
            }}
          />
          <button
            type="button"
            className="sm primary"
            disabled={instructBusy || !instructText.trim()}
            title="按句解析指令并直接更新下方剪接段，仍可继续手工微调或撤销"
            onClick={() => {
              onInstruct(instructText);
              setInstructText("");
            }}
          >
            {instructBusy ? "解析中..." : "AI 调整"}
          </button>
          {instructMessage && (
            <span className="splice-instruct-msg" title={instructMessage}>
              {instructMessage}
            </span>
          )}
        </div>
      )}

      {/* Row 2: Editing Toolstrip */}
      <div className="splice-toolbar splice-toolbar-sub">
        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
          <button
            type="button"
            className="sm"
            disabled={!canSplitAtPlayhead}
            onClick={() => handleSplitAt(currentTime)}
            title="在当前播放指针位置将所在保留段切分为两段"
          >
            ✂ 切分 ({fmtShort(currentTime)})
          </button>
          <button
            type="button"
            className={`sm ${markIn !== null ? "primary" : ""}`}
            onClick={() => {
              const t = round2(currentTime);
              setMarkIn(t);
              if (markOut !== null && markOut <= t) setMarkOut(null);
            }}
            title="以当前指针设入点"
          >
            [ 入点{markIn !== null ? ` ${fmtShort(markIn)}` : ""}
          </button>
          <button
            type="button"
            className={`sm ${markOut !== null ? "primary" : ""}`}
            onClick={() => {
              const t = round2(currentTime);
              setMarkOut(t);
              if (markIn !== null && markIn >= t) setMarkIn(null);
            }}
            title="以当前指针设出点"
          >
            ] 出点{markOut !== null ? ` ${fmtShort(markOut)}` : ""}
          </button>
          {validMarkRange && (
            <>
              <button
                type="button"
                className="sm danger"
                disabled={enabledSegs.length === 0}
                onClick={handleCarveMarked}
              >
                删区间
              </button>
              <button
                type="button"
                className="sm"
                onClick={handleAppendMarked}
                title="将该区间追加为输出序列中的新保留段"
              >
                + 保留段
              </button>
              <button type="button" className="sm" onClick={handleKeepOnlyMarked}>
                仅留区间
              </button>
              <button
                type="button"
                className="sm"
                onClick={() => {
                  setMarkIn(null);
                  setMarkOut(null);
                }}
              >
                清标记
              </button>
            </>
          )}
          <span className="toolbar-sep" />
          <button
            type="button"
            className="sm"
            disabled={enabledSegs.length === 0}
            onClick={onPlayFromStart}
            title="按当前剪接顺序从头预览播放"
          >
            ▶ 预览
          </button>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={previewSpliceOrder}
              onChange={(e) => onPreviewSpliceOrderChange(e.target.checked)}
            />
            跳过删段
          </label>
          <button
            type="button"
            className="sm"
            disabled={undoStack.length === 0}
            onClick={handleUndo}
            title="撤销上一步剪接操作"
          >
            ↩ 撤销{undoStack.length > 0 ? `(${undoStack.length})` : ""}
          </button>
        </div>

        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11 }}>
            缩放
            <input
              type="range"
              min={1}
              max={60}
              step={0.5}
              value={zoom}
              onChange={(e) => setZoom(Number(e.target.value))}
              style={{ width: 56 }}
            />
            <span className="mono">{zoom}x</span>
          </label>
          {selectedSeg && (
            <button
              type="button"
              className="sm"
              onClick={() => fitRange(selectedSeg.start_s, selectedSeg.end_s)}
              title="放大并定位到选中片段，句子级片段需要局部放大才好操作"
            >
              聚焦选中段
            </button>
          )}
          <button
            type="button"
            className="sm"
            onClick={() => scrollToTime(currentTime)}
            title="保持当前缩放，把播放指针居中"
          >
            聚焦指针
          </button>
          <label
            style={{ display: "inline-flex", alignItems: "center", gap: 3, fontSize: 11, color: "var(--text-2)", cursor: "pointer" }}
            title="播放时时间轴自动滚动跟随指针"
          >
            <input
              type="checkbox"
              checked={followPlayhead}
              onChange={(e) => setFollowPlayhead(e.target.checked)}
            />
            跟随指针
          </label>
          {selectedSeg && (
            <button
              type="button"
              className={`sm ${showFinetune ? "primary" : ""}`}
              onClick={() => setShowFinetune((v) => !v)}
              title="展开或收起选中片段的 ±0.1s/±0.5s 边界微调"
            >
              微调边界
            </button>
          )}
          {utterances.length > 0 && (
            <button
              type="button"
              className={`sm ${showSubtitles ? "primary" : ""}`}
              onClick={() => setShowSubtitles((v) => !v)}
              title="展开或收起字幕联动面板"
            >
              字幕联动 ({rangeUtterances.length})
            </button>
          )}
        </div>
      </div>

      {/* Interactive Timeline */}
      <div className="splice-timeline-viewport" ref={viewportRef}>
        <div
          ref={trackRef}
          className="splice-timeline-inner"
          style={{ width: `${zoom * 100}%` }}
        >
          {/* Ruler */}
          <div className="splice-ruler" onPointerDown={startScrubPointer}>
            {rulerTicks.map((tk, i) => (
              <div
                key={i}
                className="splice-ruler-tick"
                style={{ left: `${tk.pct}%` }}
              >
                <span>{tk.label}</span>
              </div>
            ))}
          </div>

          {/* Track */}
          <div className="splice-track" onPointerDown={startScrubPointer}>
            {/* Compliance cut hint bars */}
            {visibleCutTicks.map((cs) => {
              const left = timeToPct(Math.max(rangeStart, cs.start_s));
              const right = timeToPct(Math.min(rangeEnd, cs.end_s));
              const w = Math.max(0.3, right - left);
              return (
                <div
                  key={cs.cut_id}
                  className="splice-compliance-mark"
                  style={{ left: `${left}%`, width: `${w}%` }}
                  title={`合规标记 ${fmtShort(cs.start_s)}–${fmtShort(cs.end_s)} ${cs.reason || ""}`}
                />
              );
            })}

            {/* Marked in-out range highlight */}
            {validMarkRange && (
              <div
                className="splice-mark-range"
                style={{
                  left: `${timeToPct(validMarkRange[0])}%`,
                  width: `${Math.max(0.4, timeToPct(validMarkRange[1]) - timeToPct(validMarkRange[0]))}%`,
                }}
              />
            )}

            {/* Segments mapped on source timeline */}
            {segments.map((seg) => {
              if (seg.end_s <= rangeStart || seg.start_s >= rangeEnd) return null;
              const left = timeToPct(Math.max(rangeStart, seg.start_s));
              const right = timeToPct(Math.min(rangeEnd, seg.end_s));
              const width = Math.max(0.8, right - left);
              const orderNum = enabledOrderMap.get(seg.seg_id);
              const isSelected = seg.seg_id === selectedSegId;
              return (
                <div
                  key={seg.seg_id}
                  className={`splice-seg ${seg.enabled ? "enabled" : "disabled"} ${isSelected ? "selected" : ""}`}
                  style={{ left: `${left}%`, width: `${width}%` }}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    setSelectedSegId(seg.seg_id);
                    onSeek(seg.start_s, false);
                  }}
                  onDoubleClick={(e) => {
                    e.stopPropagation();
                    if (seg.enabled) fitRange(seg.start_s, seg.end_s);
                    else handleRestoreSegment(seg.seg_id);
                  }}
                  title={
                    seg.enabled
                      ? `#${orderNum} ${fmtSec(seg.start_s)}–${fmtSec(seg.end_s)} (${(seg.end_s - seg.start_s).toFixed(1)}s)${seg.label ? `｜${seg.label}` : ""}`
                      : `已删段 ${fmtSec(seg.start_s)}–${fmtSec(seg.end_s)}${seg.label ? `｜${seg.label}` : ""}（双击恢复）`
                  }
                >
                  {seg.enabled && (
                    <div
                      className="splice-handle left"
                      onPointerDown={(e) => startTrimHandlePointer(e, seg, "start")}
                      title="拖拽调整起点"
                    />
                  )}
                  <div className="splice-seg-body">
                    {seg.enabled ? (
                      <>
                        <span className="splice-seg-badge">#{orderNum}</span>
                        <span className="splice-seg-dur">
                          {(seg.end_s - seg.start_s).toFixed(1)}s
                        </span>
                        {seg.label && <span className="splice-seg-label">{seg.label}</span>}
                      </>
                    ) : (
                      <span className="splice-seg-dur">{seg.label ? `已删·${seg.label}` : "已删"}</span>
                    )}
                  </div>
                  {seg.enabled && (
                    <div
                      className="splice-handle right"
                      onPointerDown={(e) => startTrimHandlePointer(e, seg, "end")}
                      title="拖拽调整终点"
                    />
                  )}
                </div>
              );
            })}

            {/* Playhead */}
            {currentTime >= rangeStart && currentTime <= rangeEnd && (
              <div
                className="splice-playhead"
                style={{ left: `${timeToPct(currentTime)}%` }}
              />
            )}
          </div>
        </div>
      </div>

      {/* Row 4: Compact Single-Line Ordered Sequence Strip & Deleted Chips */}
      <div className="splice-order-strip">
        <div className="splice-order-chips scroller">
          {enabledSegs.map((seg, idx) => {
            const isSelected = seg.seg_id === selectedSegId;
            const snippet = getSegSubtitleSnippet(seg);
            return (
              <div
                key={seg.seg_id}
                draggable
                onDragStart={() => setDragSegId(seg.seg_id)}
                onDragOver={(e) => {
                  e.preventDefault();
                  if (dragSegId && dragSegId !== seg.seg_id) {
                    setDragOverSegId(seg.seg_id);
                  }
                }}
                onDragLeave={() => {
                  if (dragOverSegId === seg.seg_id) setDragOverSegId(null);
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  if (dragSegId) handleReorderDrop(dragSegId, seg.seg_id);
                  setDragSegId(null);
                  setDragOverSegId(null);
                }}
                onDragEnd={() => {
                  setDragSegId(null);
                  setDragOverSegId(null);
                }}
                onClick={() => {
                  setSelectedSegId(seg.seg_id);
                  onSeek(seg.start_s, false);
                  if (seg.end_s - seg.start_s <= 12) fitRange(seg.start_s, seg.end_s);
                }}
                className={`splice-order-chip ${isSelected ? "selected" : ""} ${
                  dragOverSegId === seg.seg_id ? "drag-over" : ""
                }`}
                title={snippet ? `拖拽排序，点击跳起点｜${snippet}` : "拖拽调整拼接顺序，点击跳转起点"}
              >
                <span className="splice-seg-badge">#{idx + 1}</span>
                <span className="mono" style={{ fontSize: 11 }}>
                  {fmtShort(seg.start_s)}–{fmtShort(seg.end_s)}
                </span>
                <span className="mono" style={{ fontSize: 10, color: "var(--text-2)" }}>
                  {(seg.end_s - seg.start_s).toFixed(1)}s
                </span>
                {seg.label && (
                  <span className="splice-seg-label" style={{ maxWidth: 130 }}>
                    {seg.label}
                  </span>
                )}
                <span
                  style={{ display: "inline-flex", gap: 2, marginLeft: 2 }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    className="sm chip-btn"
                    disabled={idx === 0}
                    onClick={() => handleMoveEnabledSegment(seg.seg_id, -1)}
                    title="前移"
                  >
                    ←
                  </button>
                  <button
                    type="button"
                    className="sm chip-btn"
                    disabled={idx === enabledSegs.length - 1}
                    onClick={() => handleMoveEnabledSegment(seg.seg_id, 1)}
                    title="后移"
                  >
                    →
                  </button>
                  <button
                    type="button"
                    className="sm danger chip-btn"
                    disabled={enabledSegs.length <= 1}
                    onClick={() => handleDeleteSegment(seg.seg_id)}
                    title="删除此段（可随时恢复）"
                  >
                    ×
                  </button>
                </span>
              </div>
            );
          })}
          {disabledSegs.length > 0 && (
            <>
              <span className="toolbar-sep" />
              {disabledSegs.map((ds) => (
                <span key={ds.seg_id} className="splice-deleted-chip">
                  <span className="mono">{fmtShort(ds.start_s)}–{fmtShort(ds.end_s)}</span>
                  {ds.label && <span className="splice-deleted-reason">{ds.label}</span>}
                  <button type="button" className="sm chip-btn" onClick={() => handleRestoreSegment(ds.seg_id)}>
                    恢复
                  </button>
                </span>
              ))}
            </>
          )}
        </div>

        {/* Optional Fine-tune Selected Segment Drawer */}
        {showFinetune && selectedSeg && (
          <div className="splice-finetune-row">
            <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
              <span style={{ fontSize: 11, color: "var(--text-1)", fontWeight: 600 }}>
                微调 {selectedSeg.enabled ? `#${enabledOrderMap.get(selectedSeg.seg_id)}` : "已删段"}:
              </span>
              <span className="mono" style={{ fontSize: 11 }}>起点 {fmtSec(selectedSeg.start_s)}</span>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "start", selectedSeg.start_s - 0.5)}>-0.5s</button>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "start", selectedSeg.start_s - 0.1)}>-0.1s</button>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "start", selectedSeg.start_s + 0.1)}>+0.1s</button>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "start", selectedSeg.start_s + 0.5)}>+0.5s</button>
              <button type="button" className="sm" onClick={() => onSeek(selectedSeg.start_s, false)}>跳起点</button>
              <span className="mono" style={{ fontSize: 11, marginLeft: 4 }}>终点 {fmtSec(selectedSeg.end_s)}</span>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "end", selectedSeg.end_s - 0.5)}>-0.5s</button>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "end", selectedSeg.end_s - 0.1)}>-0.1s</button>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "end", selectedSeg.end_s + 0.1)}>+0.1s</button>
              <button type="button" className="sm" onClick={() => adjustSegmentEdge(selectedSeg.seg_id, "end", selectedSeg.end_s + 0.5)}>+0.5s</button>
              <button type="button" className="sm" onClick={() => onSeek(selectedSeg.end_s, false)}>跳终点</button>
              {selectedSeg.enabled ? (
                <button
                  type="button"
                  className="sm danger"
                  disabled={enabledSegs.length <= 1}
                  onClick={() => handleDeleteSegment(selectedSeg.seg_id)}
                >
                  删除此段
                </button>
              ) : (
                <button type="button" className="sm primary" onClick={() => handleRestoreSegment(selectedSeg.seg_id)}>
                  恢复此段
                </button>
              )}
              <button
                type="button"
                className="sm"
                disabled={selectedSeg.enabled && enabledSegs.length <= 1}
                onClick={() => handleRemoveSegmentPermanently(selectedSeg.seg_id)}
                title="从时间轴列表彻底移除该条目"
              >
                彻底移除
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Optional Subtitle Linkage Drawer */}
      {showSubtitles && utterances.length > 0 && (
        <div className="splice-sub-drawer">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <input
              type="text"
              placeholder="筛选字幕关键词..."
              value={subFilter}
              onChange={(e) => setSubFilter(e.target.value)}
              style={{ width: 180, padding: "2px 8px", fontSize: 11 }}
            />
            <span style={{ fontSize: 11, color: "var(--text-2)" }}>
              取消勾选字幕行将自动挖除该句；点击时间跳转并可在句首切分或设入/出点
            </span>
          </div>
          <div className="splice-sub-list scroller">
            {rangeUtterances.slice(0, 260).map((u) => {
              const kept = isUtteranceKept(u);
              const isCur = currentTime >= u.start_s && currentTime <= u.end_s + 0.12;
              return (
                <div
                  key={u.id}
                  className={`splice-sub-row ${kept ? "" : "cut"} ${isCur ? "playing" : ""}`}
                >
                  <input
                    type="checkbox"
                    checked={kept}
                    onChange={(e) => handleToggleUtterance(u, e.target.checked)}
                    title={kept ? "取消勾选以删去该句" : "勾选恢复该句"}
                  />
                  <span
                    className="utt-time"
                    onClick={() => onSeek(u.start_s, false)}
                    title="点击跳转"
                  >
                    {fmtShort(u.start_s)}
                  </span>
                  <div className="splice-sub-text" onClick={() => onSeek(u.start_s, false)}>
                    <span>{u.zh || u.en}</span>
                    {u.zh && u.en && (
                      <span style={{ color: "var(--text-2)", marginLeft: 6, fontSize: 11 }}>
                        {u.en}
                      </span>
                    )}
                  </div>
                  <div style={{ display: "flex", gap: 3 }}>
                    <button
                      type="button"
                      className="sm"
                      onClick={() => handleSplitAt(u.start_s)}
                      title="在该句起点切分"
                    >
                      ✂
                    </button>
                    <button
                      type="button"
                      className="sm"
                      onClick={() => setMarkIn(round2(u.start_s))}
                      title="设入点 ["
                    >
                      [
                    </button>
                    <button
                      type="button"
                      className="sm"
                      onClick={() => setMarkOut(round2(u.end_s))}
                      title="设出点 ]"
                    >
                      ]
                    </button>
                  </div>
                </div>
              );
            })}
            {rangeUtterances.length > 260 && (
              <div style={{ fontSize: 11, color: "var(--text-2)", padding: 6 }}>
                仅显示前 260 句，可使用上方关键词筛选定位。
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
