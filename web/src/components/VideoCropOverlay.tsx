import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, RefObject, SyntheticEvent } from "react";
import type {
  BlurEffectStyle,
  BlurRegion,
  BlurShape,
  BlurTrackMode,
  DetectedTargetBox,
} from "../types";

export interface NormalizedCropRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const BLUR_EFFECT_OPTIONS: {
  id: BlurEffectStyle;
  label: string;
  desc: string;
}[] = [
  { id: "frosted_light", label: "浅色磨砂", desc: "毛玻璃高光磨砂，适合遮盖浅底字幕或台标" },
  { id: "frosted_dark", label: "深色磨砂", desc: "暗色半透磨砂，适合遮盖深色背景或底部字幕" },
  { id: "gaussian", label: "高斯模糊", desc: "柔和纯高斯虚化，无纹理过渡" },
  { id: "soft_mosaic", label: "磨砂马赛克", desc: "像素化+柔化模糊，兼顾强遮挡与顺滑" },
  { id: "mosaic", label: "像素马赛克", desc: "经典硬朗块状马赛克" },
  { id: "solid_dark", label: "纯色遮罩", desc: "纯深色实底彻底覆盖" },
];

export const BLUR_SHAPE_OPTIONS: {
  id: BlurShape;
  label: string;
  desc: string;
}[] = [
  { id: "rect", label: "矩形", desc: "标准矩形遮蔽框" },
  { id: "circle", label: "圆形", desc: "像素正圆形遮蔽（适合头像、徽标）" },
  { id: "ellipse", label: "椭圆形", desc: "可任意拉伸宽高比的椭圆遮蔽" },
  { id: "polygon", label: "任意圈选", desc: "鼠标自由勾画任意轮廓区域" },
];

export const BLUR_TRACK_OPTIONS: {
  id: BlurTrackMode;
  label: string;
  desc: string;
}[] = [
  { id: "static", label: "固定位置", desc: "位置固定不变（默认）" },
  { id: "face", label: "跟随人脸", desc: "先点选目标人脸，再双向追踪人脸移动" },
  { id: "person", label: "跟随整个人", desc: "先点选目标人物，再双向追踪整个人移动" },
  { id: "object", label: "其他运动物体", desc: "先在画面大致框选/圈选物体，再追踪其移动" },
];

export function blurEffectLabel(effect: BlurEffectStyle): string {
  return BLUR_EFFECT_OPTIONS.find((o) => o.id === effect)?.label || "浅色磨砂";
}

export function blurShapeLabel(shape?: BlurShape): string {
  return BLUR_SHAPE_OPTIONS.find((o) => o.id === (shape || "rect"))?.label || "矩形";
}

export function blurTrackLabel(mode?: BlurTrackMode): string {
  if (mode === "auto" || mode === "animal") return "其他运动物体";
  return BLUR_TRACK_OPTIONS.find((o) => o.id === (mode || "static"))?.label || "固定位置";
}

export function transformPolygonPoints(
  points: number[][] | undefined,
  srcBox: NormalizedCropRect,
  dstBox: NormalizedCropRect
): number[][] {
  if (!points || points.length === 0) return [];
  const sw = Math.max(1e-4, srcBox.w);
  const sh = Math.max(1e-4, srcBox.h);
  return points.map((pt) => [
    clamp(dstBox.x + ((pt[0] - srcBox.x) / sw) * dstBox.w, 0, 1),
    clamp(dstBox.y + ((pt[1] - srcBox.y) / sh) * dstBox.h, 0, 1),
  ]);
}

function simplifyPolygon(pts: number[][], eps = 0.007, maxPts = 48): number[][] {
  if (pts.length <= 3) return pts;
  const rdp = (arr: number[][]): number[][] => {
    if (arr.length <= 2) return arr;
    const a = arr[0];
    const b = arr[arr.length - 1];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy) || 1e-9;
    let maxDist = 0;
    let maxIdx = 0;
    for (let i = 1; i < arr.length - 1; i++) {
      const dist = Math.abs(dy * arr[i][0] - dx * arr[i][1] + b[0] * a[1] - b[1] * a[0]) / len;
      if (dist > maxDist) {
        maxDist = dist;
        maxIdx = i;
      }
    }
    if (maxDist > eps) {
      const left = rdp(arr.slice(0, maxIdx + 1));
      const right = rdp(arr.slice(maxIdx));
      return [...left.slice(0, -1), ...right];
    }
    return [a, b];
  };
  let simplified = rdp(pts);
  if (simplified.length > maxPts) {
    const step = simplified.length / maxPts;
    const picked: number[][] = [];
    for (let i = 0; i < maxPts; i++) {
      picked.push(simplified[Math.min(simplified.length - 1, Math.floor(i * step))]);
    }
    simplified = picked;
  }
  return simplified.map((p) => [round4(clamp(p[0], 0, 1)), round4(clamp(p[1], 0, 1))]);
}

export function resolveBlurRegionAtTime(
  region: BlurRegion,
  t: number
): { x: number; y: number; w: number; h: number; visible: boolean } {
  const kfs = region.track_keyframes || [];
  if (!region.track_mode || region.track_mode === "static" || kfs.length === 0) {
    return { x: region.x, y: region.y, w: region.w, h: region.h, visible: region.enabled };
  }
  if (!region.enabled) {
    return { x: region.x, y: region.y, w: region.w, h: region.h, visible: false };
  }
  if (kfs.length === 1 || t <= kfs[0].t) {
    const k = kfs[0];
    return { x: k.x, y: k.y, w: k.w, h: k.h, visible: k.visible };
  }
  if (t >= kfs[kfs.length - 1].t) {
    const k = kfs[kfs.length - 1];
    return { x: k.x, y: k.y, w: k.w, h: k.h, visible: k.visible };
  }
  let lo = 0;
  let hi = kfs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (kfs[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const a = kfs[lo];
  const b = kfs[hi];
  if (!a.visible && !b.visible) return { x: a.x, y: a.y, w: a.w, h: a.h, visible: false };
  if (a.visible && !b.visible) {
    return { x: a.x, y: a.y, w: a.w, h: a.h, visible: t - a.t < (b.t - a.t) * 0.5 };
  }
  if (!a.visible && b.visible) {
    return { x: b.x, y: b.y, w: b.w, h: b.h, visible: b.t - t <= (b.t - a.t) * 0.5 };
  }
  const alpha = clamp((t - a.t) / Math.max(1e-5, b.t - a.t), 0, 1);
  return {
    x: a.x + (b.x - a.x) * alpha,
    y: a.y + (b.y - a.y) * alpha,
    w: a.w + (b.w - a.w) * alpha,
    h: a.h + (b.h - a.h) * alpha,
    visible: true,
  };
}

export function blurEffectOnlyStyle(region: BlurRegion): CSSProperties {
  const norm = Math.max(0.1, Math.min(1.0, (region.strength || 60) / 100));
  const pxBlur = Math.round(6 + norm * 22);
  if (region.effect === "solid_dark") {
    return { background: "#0B0F18" };
  }
  if (region.effect === "gaussian") {
    return {
      backdropFilter: `blur(${pxBlur}px)`,
      WebkitBackdropFilter: `blur(${pxBlur}px)`,
      background: "rgba(15, 23, 42, 0.06)",
    };
  }
  if (region.effect === "frosted_light") {
    return {
      backdropFilter: `blur(${pxBlur}px) saturate(1.15) brightness(1.08)`,
      WebkitBackdropFilter: `blur(${pxBlur}px) saturate(1.15) brightness(1.08)`,
      background:
        "linear-gradient(135deg, rgba(255,255,255,0.28), rgba(226,232,240,0.20))",
    };
  }
  if (region.effect === "frosted_dark") {
    return {
      backdropFilter: `blur(${pxBlur}px) saturate(0.9) brightness(0.82)`,
      WebkitBackdropFilter: `blur(${pxBlur}px) saturate(0.9) brightness(0.82)`,
      background: "rgba(11, 15, 24, 0.44)",
    };
  }
  const cell = Math.round(8 + norm * 14);
  if (region.effect === "mosaic") {
    return {
      backdropFilter: `blur(${Math.max(4, Math.round(pxBlur * 0.45))}px) contrast(1.15)`,
      WebkitBackdropFilter: `blur(${Math.max(4, Math.round(pxBlur * 0.45))}px) contrast(1.15)`,
      backgroundColor: "rgba(15, 23, 42, 0.16)",
      backgroundImage: `repeating-linear-gradient(0deg, rgba(255,255,255,0.10) 0 1px, transparent 1px ${cell}px), repeating-linear-gradient(90deg, rgba(0,0,0,0.14) 0 1px, transparent 1px ${cell}px)`,
      backgroundSize: `${cell}px ${cell}px`,
    };
  }
  return {
    backdropFilter: `blur(${Math.max(6, Math.round(pxBlur * 0.7))}px) saturate(1.05)`,
    WebkitBackdropFilter: `blur(${Math.max(6, Math.round(pxBlur * 0.7))}px) saturate(1.05)`,
    backgroundColor: "rgba(15, 23, 42, 0.22)",
    backgroundImage: `repeating-linear-gradient(0deg, rgba(255,255,255,0.06) 0 1px, transparent 1px ${cell}px), repeating-linear-gradient(90deg, rgba(255,255,255,0.06) 0 1px, transparent 1px ${cell}px)`,
    backgroundSize: `${cell}px ${cell}px`,
  };
}

function computeCircleSvgRadii(
  dispBox: NormalizedCropRect,
  natSize: { w: number; h: number }
): { rx: number; ry: number } {
  const pw = Math.max(1, dispBox.w * Math.max(16, natSize.w));
  const ph = Math.max(1, dispBox.h * Math.max(16, natSize.h));
  const diam = Math.min(pw, ph);
  return {
    rx: (diam / pw) * 50,
    ry: (diam / ph) * 50,
  };
}

export function buildBlurMaskDataUrl(
  region: BlurRegion,
  dispBox: NormalizedCropRect,
  natSize: { w: number; h: number }
): "empty" | string | null {
  const shape = region.shape || "rect";
  const avoidY = region.avoid_subtitle_y;
  const hasAvoid = typeof avoidY === "number" && avoidY > 0 && avoidY < 1;
  if (hasAvoid && dispBox.y >= avoidY) {
    return "empty";
  }
  const hasCut = hasAvoid && dispBox.y + dispBox.h > avoidY;
  if (shape === "rect" && !hasCut) {
    return null;
  }

  let defs = "";
  let fillAttr = 'fill="white"';
  if (hasCut && typeof avoidY === "number") {
    const keepPct = clamp(((avoidY - dispBox.y) / Math.max(1e-4, dispBox.h)) * 100, 0, 100);
    const fadeStart = Math.max(0, keepPct - 2.5);
    defs =
      `<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="100">` +
      `<stop offset="0%" stop-color="white" stop-opacity="1"/>` +
      `<stop offset="${fadeStart.toFixed(2)}%" stop-color="white" stop-opacity="1"/>` +
      `<stop offset="${keepPct.toFixed(2)}%" stop-color="white" stop-opacity="0"/>` +
      `<stop offset="100%" stop-color="white" stop-opacity="0"/>` +
      `</linearGradient></defs>`;
    fillAttr = 'fill="url(#g)"';
  }

  let shapeEl = `<rect x="0" y="0" width="100" height="100" ${fillAttr}/>`;
  if (shape === "ellipse") {
    shapeEl = `<ellipse cx="50" cy="50" rx="50" ry="50" ${fillAttr}/>`;
  } else if (shape === "circle") {
    const { rx, ry } = computeCircleSvgRadii(dispBox, natSize);
    shapeEl = `<ellipse cx="50" cy="50" rx="${rx.toFixed(2)}" ry="${ry.toFixed(2)}" ${fillAttr}/>`;
  } else if (shape === "polygon" && region.points && region.points.length >= 3) {
    const pts = transformPolygonPoints(region.points, region, dispBox);
    const bw = Math.max(1e-4, dispBox.w);
    const bh = Math.max(1e-4, dispBox.h);
    const ptAttr = pts
      .map(
        (p) =>
          `${(((p[0] - dispBox.x) / bw) * 100).toFixed(2)},${(((p[1] - dispBox.y) / bh) * 100).toFixed(2)}`
      )
      .join(" ");
    shapeEl = `<polygon points="${ptAttr}" ${fillAttr}/>`;
  } else if (shape === "polygon") {
    shapeEl = `<ellipse cx="50" cy="50" rx="50" ry="50" ${fillAttr}/>`;
  }

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" preserveAspectRatio="none">${defs}${shapeEl}</svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
}

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  mediaSrc: string;
  playMode: "source" | "rendered";
  sourceWidth: number;
  sourceHeight: number;
  effectiveCrop: NormalizedCropRect | null;
  visualEditing: boolean;
  drawTool: "crop" | "blur";
  editPreviewCropped: boolean;
  hasCropDraft?: boolean;
  draftRect: NormalizedCropRect;
  previewCroppedOnly: boolean;
  onDraftChange: (rect: NormalizedCropRect) => void;
  onDrawToolChange?: (tool: "crop" | "blur") => void;
  effectiveBlurRegions?: BlurRegion[];
  hasBlurDraft?: boolean;
  blurDraftRegions?: BlurRegion[];
  selectedBlurId?: string | null;
  defaultBlurEffect?: BlurEffectStyle;
  defaultBlurStrength?: number;
  defaultBlurShape?: BlurShape;
  candidateTargets?: DetectedTargetBox[];
  onPickCandidateTarget?: (box: DetectedTargetBox) => void;
  onBlurTargetTouched?: (regionId: string) => void;
  onBlurDraftChange?: (regions: BlurRegion[]) => void;
  onSelectBlurId?: (id: string | null) => void;
  onTimeUpdate: () => void;
  onLoadedMetadata?: (e: SyntheticEvent<HTMLVideoElement>) => void;
}

interface NormBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

const FULL_BOUNDS: NormBounds = { minX: 0, minY: 0, maxX: 1, maxY: 1 };

type DragKind = "draw" | "lasso" | "move" | "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";

interface DragState {
  mode: "crop" | "blur";
  kind: DragKind;
  targetBlurId?: string;
  targetShape?: BlurShape;
  startClientX: number;
  startClientY: number;
  startNormX: number;
  startNormY: number;
  startRect: NormalizedCropRect;
  startPoints?: number[][];
  boxW: number;
  boxH: number;
  moved?: boolean;
}

const MIN_RATIO = 0.05;
const MIN_BLUR_RATIO = 0.02;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function isFullFrame(r: NormalizedCropRect): boolean {
  return r.x <= 0.001 && r.y <= 0.001 && r.w >= 0.999 && r.h >= 0.999;
}

export function sanitizeRect(
  r: NormalizedCropRect,
  minRatio = MIN_RATIO
): NormalizedCropRect {
  const x = clamp(r.x, 0, 1 - minRatio);
  const y = clamp(r.y, 0, 1 - minRatio);
  const w = clamp(r.w, minRatio, 1 - x);
  const h = clamp(r.h, minRatio, 1 - y);
  return { x: round4(x), y: round4(y), w: round4(w), h: round4(h) };
}

export function computeEvenOutputDims(
  rect: NormalizedCropRect,
  srcW: number,
  srcH: number
): { px: number; py: number; pw: number; ph: number } {
  const vw = Math.max(16, Math.floor(srcW) & ~1);
  const vh = Math.max(16, Math.floor(srcH) & ~1);
  const sr = sanitizeRect(rect);
  const px = Math.max(0, Math.min(vw - 16, Math.round(sr.x * vw) & ~1));
  const py = Math.max(0, Math.min(vh - 16, Math.round(sr.y * vh) & ~1));
  const pw = Math.max(16, Math.min(vw - px, (Math.round(sr.w * vw) + 1) & ~1));
  const ph = Math.max(16, Math.min(vh - py, (Math.round(sr.h * vh) + 1) & ~1));
  return { px, py, pw, ph };
}

function fmtScrubberTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

export default function VideoCropOverlay({
  videoRef,
  mediaSrc,
  playMode,
  sourceWidth,
  sourceHeight,
  effectiveCrop,
  visualEditing,
  drawTool,
  editPreviewCropped,
  hasCropDraft = false,
  draftRect,
  previewCroppedOnly,
  onDraftChange,
  onDrawToolChange,
  effectiveBlurRegions = [],
  hasBlurDraft = false,
  blurDraftRegions = [],
  selectedBlurId = null,
  defaultBlurEffect = "frosted_light",
  defaultBlurStrength = 60,
  defaultBlurShape = "rect",
  candidateTargets = [],
  onPickCandidateTarget,
  onBlurTargetTouched,
  onBlurDraftChange,
  onSelectBlurId,
  onTimeUpdate,
  onLoadedMetadata,
}: Props) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const lassoRef = useRef<number[][]>([]);

  const [lassoPreviewPts, setLassoPreviewPts] = useState<number[][]>([]);
  const [stageSize, setStageSize] = useState({ w: 640, h: 360 });
  const [natSize, setNatSize] = useState({
    w: sourceWidth > 0 ? sourceWidth : 1920,
    h: sourceHeight > 0 ? sourceHeight : 1080,
  });
  const [paused, setPaused] = useState(true);
  const [muted, setMuted] = useState(false);
  const [curTime, setCurTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    setNatSize({
      w: sourceWidth > 0 ? sourceWidth : 1920,
      h: sourceHeight > 0 ? sourceHeight : 1080,
    });
  }, [sourceWidth, sourceHeight]);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 16 && r.height > 16) {
        setStageSize({ w: r.width, h: r.height });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const isSource = playMode === "source";
  const activeCropRect = useMemo(() => {
    if (visualEditing || hasCropDraft) {
      const s = sanitizeRect(draftRect);
      return isFullFrame(s) ? null : s;
    }
    return effectiveCrop;
  }, [visualEditing, hasCropDraft, draftRect, effectiveCrop]);

  const activeBlurRegions = useMemo(
    () => (visualEditing || hasBlurDraft ? blurDraftRegions : effectiveBlurRegions),
    [visualEditing, hasBlurDraft, blurDraftRegions, effectiveBlurRegions]
  );

  const enabledPreviewBlurs = useMemo(
    () => activeBlurRegions.filter((r) => r.enabled),
    [activeBlurRegions]
  );

  const hasTrackedBlurs = useMemo(
    () =>
      activeBlurRegions.some(
        (r) => r.enabled && (r.track_keyframes?.length || 0) > 0 && r.track_mode !== "static"
      ),
    [activeBlurRegions]
  );

  useEffect(() => {
    if (!isSource || paused || !hasTrackedBlurs) return;
    let rafId = 0;
    const tick = () => {
      const v = videoRef.current;
      if (v) setCurTime(v.currentTime);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isSource, paused, hasTrackedBlurs, videoRef]);

  const showCroppedViewport =
    isSource &&
    activeCropRect !== null &&
    (visualEditing ? editPreviewCropped : previewCroppedOnly);
  const showUnifiedEditFull = isSource && visualEditing && !showCroppedViewport;
  const showReadonlyFull =
    isSource &&
    !visualEditing &&
    !showCroppedViewport &&
    (activeCropRect !== null || enabledPreviewBlurs.length > 0);
  const hideNativeControls = isSource && (visualEditing || showCroppedViewport);

  const blurDragBounds: NormBounds = useMemo(() => {
    if (showCroppedViewport && activeCropRect) {
      return {
        minX: activeCropRect.x,
        minY: activeCropRect.y,
        maxX: activeCropRect.x + activeCropRect.w,
        maxY: activeCropRect.y + activeCropRect.h,
      };
    }
    return FULL_BOUNDS;
  }, [showCroppedViewport, activeCropRect]);

  const fullFit = useMemo(() => {
    const nw = Math.max(16, natSize.w);
    const nh = Math.max(16, natSize.h);
    const scale = Math.min(stageSize.w / nw, stageSize.h / nh);
    return {
      w: Math.max(32, Math.floor(nw * scale)),
      h: Math.max(32, Math.floor(nh * scale)),
    };
  }, [stageSize.w, stageSize.h, natSize.w, natSize.h]);

  const croppedLayout = useMemo(() => {
    if (!activeCropRect) return null;
    const nw = Math.max(16, natSize.w);
    const nh = Math.max(16, natSize.h);
    const cw = Math.max(16, activeCropRect.w * nw);
    const ch = Math.max(16, activeCropRect.h * nh);
    const scale = Math.min(stageSize.w / cw, stageSize.h / ch);
    return {
      boxW: Math.max(32, Math.round(cw * scale)),
      boxH: Math.max(32, Math.round(ch * scale)),
      videoW: Math.round(nw * scale),
      videoH: Math.round(nh * scale),
      offsetX: -Math.round(activeCropRect.x * nw * scale),
      offsetY: -Math.round(activeCropRect.y * nh * scale),
    };
  }, [activeCropRect, stageSize.w, stageSize.h, natSize.w, natSize.h]);

  const liveOutputDims = useMemo(() => {
    if (!activeCropRect) return null;
    return computeEvenOutputDims(activeCropRect, natSize.w, natSize.h);
  }, [activeCropRect, natSize.w, natSize.h]);

  function startCropPointerDrag(kind: DragKind, e: React.PointerEvent<HTMLElement>) {
    if (!showUnifiedEditFull || !overlayRef.current) return;
    e.preventDefault();
    e.stopPropagation();
    const bounds = overlayRef.current.getBoundingClientRect();
    if (bounds.width < 10 || bounds.height < 10) return;
    const normX = clamp((e.clientX - bounds.left) / bounds.width, 0, 1);
    const normY = clamp((e.clientY - bounds.top) / bounds.height, 0, 1);
    onDrawToolChange?.("crop");
    dragRef.current = {
      mode: "crop",
      kind,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startNormX: normX,
      startNormY: normY,
      startRect: sanitizeRect(draftRect),
      boxW: bounds.width,
      boxH: bounds.height,
    };
    overlayRef.current.setPointerCapture(e.pointerId);
  }

  function startBlurPointerDrag(
    kind: DragKind,
    targetRegion: BlurRegion | null,
    e: React.PointerEvent<HTMLElement>
  ) {
    if (!visualEditing || !overlayRef.current || !onBlurDraftChange) return;
    e.preventDefault();
    e.stopPropagation();
    const bounds = overlayRef.current.getBoundingClientRect();
    if (bounds.width < 10 || bounds.height < 10) return;
    onDrawToolChange?.("blur");
    const minW = Math.min(MIN_BLUR_RATIO, blurDragBounds.maxX - blurDragBounds.minX);
    const minH = Math.min(MIN_BLUR_RATIO, blurDragBounds.maxY - blurDragBounds.minY);
    const normX = clamp(
      (e.clientX - bounds.left) / bounds.width,
      blurDragBounds.minX,
      blurDragBounds.maxX
    );
    const normY = clamp(
      (e.clientY - bounds.top) / bounds.height,
      blurDragBounds.minY,
      blurDragBounds.maxY
    );

    if (kind === "draw" && defaultBlurShape === "polygon") {
      lassoRef.current = [[round4(normX), round4(normY)]];
      setLassoPreviewPts(lassoRef.current);
      dragRef.current = {
        mode: "blur",
        kind: "lasso",
        targetShape: "polygon",
        startClientX: e.clientX,
        startClientY: e.clientY,
        startNormX: normX,
        startNormY: normY,
        startRect: { x: normX, y: normY, w: minW, h: minH },
        boxW: bounds.width,
        boxH: bounds.height,
      };
      overlayRef.current.setPointerCapture(e.pointerId);
      return;
    }

    let activeRegion = targetRegion;
    if (kind === "draw") {
      const newId = `blur_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
      const created: BlurRegion = {
        region_id: newId,
        enabled: true,
        x: round4(
          clamp(normX, blurDragBounds.minX, Math.max(blurDragBounds.minX, blurDragBounds.maxX - minW))
        ),
        y: round4(
          clamp(normY, blurDragBounds.minY, Math.max(blurDragBounds.minY, blurDragBounds.maxY - minH))
        ),
        w: round4(minW),
        h: round4(minH),
        effect: defaultBlurEffect,
        strength: defaultBlurStrength,
        shape: defaultBlurShape,
        points: [],
        track_mode: "static",
        track_keyframes: [],
      };
      onBlurDraftChange([...blurDraftRegions, created]);
      onSelectBlurId?.(newId);
      activeRegion = created;
    } else if (activeRegion) {
      onSelectBlurId?.(activeRegion.region_id);
    }

    if (!activeRegion) return;
    const resolvedStart = resolveBlurRegionAtTime(activeRegion, curTime);
    const baseRect = sanitizeRect(
      {
        x: resolvedStart.x,
        y: resolvedStart.y,
        w: resolvedStart.w,
        h: resolvedStart.h,
      },
      MIN_BLUR_RATIO
    );
    const startPts =
      activeRegion.shape === "polygon" && activeRegion.points?.length
        ? transformPolygonPoints(activeRegion.points, activeRegion, baseRect)
        : undefined;

    dragRef.current = {
      mode: "blur",
      kind,
      targetBlurId: activeRegion.region_id,
      targetShape: activeRegion.shape || "rect",
      startClientX: e.clientX,
      startClientY: e.clientY,
      startNormX: normX,
      startNormY: normY,
      startRect: baseRect,
      startPoints: startPts,
      boxW: bounds.width,
      boxH: bounds.height,
      moved: false,
    };
    overlayRef.current.setPointerCapture(e.pointerId);
  }

  function applyRectDelta(
    d: DragState,
    e: React.PointerEvent<HTMLDivElement>,
    minRatio: number,
    b: NormBounds = FULL_BOUNDS,
    forceCircle = false
  ): NormalizedCropRect | null {
    const dx = (e.clientX - d.startClientX) / d.boxW;
    const dy = (e.clientY - d.startClientY) / d.boxH;
    const sr = d.startRect;
    const minW = Math.min(minRatio, Math.max(0.005, b.maxX - b.minX));
    const minH = Math.min(minRatio, Math.max(0.005, b.maxY - b.minY));
    const aspect = d.boxW / Math.max(1, d.boxH);

    if (d.kind === "draw") {
      if (forceCircle) {
        const pxDx = e.clientX - d.startClientX;
        const pxDy = e.clientY - d.startClientY;
        if (Math.hypot(pxDx, pxDy) < 5) return null;
        const rawSidePx = Math.max(Math.abs(pxDx), Math.abs(pxDy));
        const cxPx = d.startNormX * d.boxW;
        const cyPx = d.startNormY * d.boxH;
        const minSidePx = Math.max(minW * d.boxW, minH * d.boxH);
        const maxAvailW =
          pxDx >= 0 ? b.maxX * d.boxW - cxPx : cxPx - b.minX * d.boxW;
        const maxAvailH =
          pxDy >= 0 ? b.maxY * d.boxH - cyPx : cyPx - b.minY * d.boxH;
        const clampedSide = Math.max(minSidePx, Math.min(rawSidePx, maxAvailW, maxAvailH));
        const fxPx = pxDx >= 0 ? cxPx : cxPx - clampedSide;
        const fyPx = pxDy >= 0 ? cyPx : cyPx - clampedSide;
        return {
          x: round4(clamp(fxPx / d.boxW, b.minX, b.maxX - minW)),
          y: round4(clamp(fyPx / d.boxH, b.minY, b.maxY - minH)),
          w: round4(clamp(clampedSide / d.boxW, minW, b.maxX - b.minX)),
          h: round4(clamp(clampedSide / d.boxH, minH, b.maxY - b.minY)),
        };
      }
      const curX = clamp(d.startNormX + dx, b.minX, b.maxX);
      const curY = clamp(d.startNormY + dy, b.minY, b.maxY);
      const x0 = Math.min(d.startNormX, curX);
      const y0 = Math.min(d.startNormY, curY);
      const x1 = Math.max(d.startNormX, curX);
      const y1 = Math.max(d.startNormY, curY);
      if (x1 - x0 < 0.01 && y1 - y0 < 0.01) return null;
      const w = Math.min(b.maxX - x0, Math.max(minW, x1 - x0));
      const h = Math.min(b.maxY - y0, Math.max(minH, y1 - y0));
      const fx = clamp(x0, b.minX, Math.max(b.minX, b.maxX - w));
      const fy = clamp(y0, b.minY, Math.max(b.minY, b.maxY - h));
      return { x: round4(fx), y: round4(fy), w: round4(w), h: round4(h) };
    }

    if (d.kind === "move") {
      const nx = clamp(sr.x + dx, b.minX, Math.max(b.minX, b.maxX - sr.w));
      const ny = clamp(sr.y + dy, b.minY, Math.max(b.minY, b.maxY - sr.h));
      return { x: round4(nx), y: round4(ny), w: sr.w, h: sr.h };
    }

    let left = sr.x;
    let top = sr.y;
    let right = sr.x + sr.w;
    let bottom = sr.y + sr.h;
    if (d.kind.includes("w")) left = clamp(sr.x + dx, b.minX, right - minW);
    if (d.kind.includes("e")) right = clamp(sr.x + sr.w + dx, left + minW, b.maxX);
    if (d.kind.includes("n")) top = clamp(sr.y + dy, b.minY, bottom - minH);
    if (d.kind.includes("s")) bottom = clamp(sr.y + sr.h + dy, top + minH, b.maxY);

    if (forceCircle) {
      let sidePx =
        d.kind === "n" || d.kind === "s"
          ? (bottom - top) * d.boxH
          : (right - left) * d.boxW;
      const minSidePx = Math.max(minW * d.boxW, minH * d.boxH);
      sidePx = Math.max(minSidePx, sidePx);
      const nw = sidePx / d.boxW;
      const nh = sidePx / d.boxH;
      if (d.kind.includes("w") && !d.kind.includes("e")) {
        left = clamp(right - nw, b.minX, right - minW);
      } else if (d.kind.includes("e") && !d.kind.includes("w")) {
        right = clamp(left + nw, left + minW, b.maxX);
      } else {
        const cx = (left + right) * 0.5;
        left = clamp(cx - nw * 0.5, b.minX, b.maxX - minW);
        right = clamp(left + nw, left + minW, b.maxX);
      }
      if (d.kind.includes("n") && !d.kind.includes("s")) {
        top = clamp(bottom - nh, b.minY, bottom - minH);
      } else if (d.kind.includes("s") && !d.kind.includes("n")) {
        bottom = clamp(top + nh, top + minH, b.maxY);
      } else {
        const cy = (top + bottom) * 0.5;
        top = clamp(cy - nh * 0.5, b.minY, b.maxY - minH);
        bottom = clamp(top + nh, top + minH, b.maxY);
      }
      // Reconcile pixel equality if clamped by edges
      const finalSidePx = Math.min((right - left) * d.boxW, (bottom - top) * d.boxH);
      const fw = Math.max(minW, finalSidePx / d.boxW);
      const fh = Math.max(minH, (finalSidePx / d.boxH) * (aspect > 0 ? 1 : 1));
      if (d.kind.includes("w") && !d.kind.includes("e")) left = right - fw;
      else right = left + fw;
      if (d.kind.includes("n") && !d.kind.includes("s")) top = bottom - fh;
      else bottom = top + fh;
    }

    return sanitizeRect(
      { x: left, y: top, w: right - left, h: bottom - top },
      Math.min(minW, minH)
    );
  }

  function handleOverlayPointerMove(e: React.PointerEvent<HTMLDivElement>) {
    const d = dragRef.current;
    if (!d) return;
    if (d.mode === "crop") {
      const next = applyRectDelta(d, e, MIN_RATIO, FULL_BOUNDS);
      if (next) onDraftChange(next);
      return;
    }
    if (!onBlurDraftChange) return;

    if (d.kind === "lasso" && overlayRef.current) {
      const normX = clamp(
        (e.clientX - overlayRef.current.getBoundingClientRect().left) / d.boxW,
        blurDragBounds.minX,
        blurDragBounds.maxX
      );
      const normY = clamp(
        (e.clientY - overlayRef.current.getBoundingClientRect().top) / d.boxH,
        blurDragBounds.minY,
        blurDragBounds.maxY
      );
      const prev = lassoRef.current[lassoRef.current.length - 1];
      if (!prev || Math.hypot(normX - prev[0], normY - prev[1]) >= 0.008) {
        lassoRef.current = [...lassoRef.current, [round4(normX), round4(normY)]];
        setLassoPreviewPts(lassoRef.current);
      }
      return;
    }

    if (!d.targetBlurId) return;
    if (Math.hypot(e.clientX - d.startClientX, e.clientY - d.startClientY) > 3) {
      d.moved = true;
    }
    const next = applyRectDelta(
      d,
      e,
      MIN_BLUR_RATIO,
      blurDragBounds,
      d.targetShape === "circle"
    );
    if (!next) return;
    onBlurDraftChange(
      blurDraftRegions.map((r) => {
        if (r.region_id !== d.targetBlurId) return r;
        const nextPts =
          r.shape === "polygon" && d.startPoints?.length
            ? transformPolygonPoints(d.startPoints, d.startRect, next)
            : r.points;
        return {
          ...r,
          ...next,
          points: nextPts,
          track_keyframes: [],
        };
      })
    );
  }

  function handleOverlayPointerUp(e: React.PointerEvent<HTMLDivElement>) {
    const d = dragRef.current;
    if (!d) return;
    dragRef.current = null;
    if (overlayRef.current?.hasPointerCapture(e.pointerId)) {
      overlayRef.current.releasePointerCapture(e.pointerId);
    }

    if (d.mode === "blur" && d.kind === "lasso" && onBlurDraftChange) {
      const raw = lassoRef.current;
      lassoRef.current = [];
      setLassoPreviewPts([]);
      if (raw.length >= 3) {
        const xs = raw.map((p) => p[0]);
        const ys = raw.map((p) => p[1]);
        const minX = Math.min(...xs);
        const minY = Math.min(...ys);
        const spanW = Math.max(...xs) - minX;
        const spanH = Math.max(...ys) - minY;
        if (spanW >= 0.02 || spanH >= 0.02) {
          const pts = simplifyPolygon(raw, 0.007, 48);
          if (pts.length >= 3) {
            const box = sanitizeRect(
              { x: minX, y: minY, w: Math.max(MIN_BLUR_RATIO, spanW), h: Math.max(MIN_BLUR_RATIO, spanH) },
              MIN_BLUR_RATIO
            );
            const newId = `blur_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
            const created: BlurRegion = {
              region_id: newId,
              enabled: true,
              ...box,
              effect: defaultBlurEffect,
              strength: defaultBlurStrength,
              shape: "polygon",
              points: pts,
              track_mode: "static",
              track_keyframes: [],
            };
            onBlurDraftChange([...blurDraftRegions, created]);
            onSelectBlurId?.(newId);
            onBlurTargetTouched?.(newId);
          }
        }
      }
      return;
    }

    if (d.mode === "blur" && d.kind === "draw" && onBlurDraftChange && d.targetBlurId) {
      const dx = Math.abs(e.clientX - d.startClientX) / d.boxW;
      const dy = Math.abs(e.clientY - d.startClientY) / d.boxH;
      if (dx < 0.015 && dy < 0.015) {
        const remaining = blurDraftRegions.filter((r) => r.region_id !== d.targetBlurId);
        onBlurDraftChange(remaining);
        onSelectBlurId?.(remaining[0]?.region_id || null);
      } else {
        onBlurTargetTouched?.(d.targetBlurId);
      }
      return;
    }

    if (d.mode === "blur" && d.moved && d.targetBlurId) {
      onBlurTargetTouched?.(d.targetBlurId);
    }
  }

  function togglePlayPause() {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play().catch(() => {});
    } else {
      v.pause();
    }
  }

  function toggleMute() {
    const v = videoRef.current;
    if (!v) return;
    v.muted = !v.muted;
    setMuted(v.muted);
  }

  function handleSeek(nextSec: number) {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = clamp(nextSec, 0, duration || 0);
    setCurTime(v.currentTime);
  }

  const useStageBox = showUnifiedEditFull || showReadonlyFull;

  const videoNode = (
    <video
      ref={videoRef}
      key={mediaSrc}
      className={showCroppedViewport || useStageBox ? "video-el video-el-fill" : "video-el"}
      src={mediaSrc}
      controls={!hideNativeControls}
      style={
        showCroppedViewport && croppedLayout
          ? {
              width: "100%",
              height: "100%",
              maxWidth: "none",
              maxHeight: "none",
              borderRadius: 0,
            }
          : undefined
      }
      onLoadedMetadata={(e) => {
        const v = e.currentTarget;
        if (v.videoWidth > 0 && v.videoHeight > 0) {
          setNatSize({ w: v.videoWidth, h: v.videoHeight });
        }
        setDuration(Number.isFinite(v.duration) ? v.duration : 0);
        setCurTime(v.currentTime || 0);
        setPaused(v.paused);
        setMuted(v.muted);
        onLoadedMetadata?.(e);
      }}
      onPlay={() => setPaused(false)}
      onPause={() => setPaused(true)}
      onVolumeChange={(e) => setMuted(e.currentTarget.muted)}
      onTimeUpdate={(e) => {
        setCurTime(e.currentTarget.currentTime);
        onTimeUpdate();
      }}
    />
  );

  const renderShapeOutlineSvg = (
    region: BlurRegion,
    dispBox: NormalizedCropRect,
    isSel: boolean
  ) => {
    const shape = region.shape || "rect";
    if (shape === "rect") return null;
    const stroke = isSel ? "#f59e0b" : "rgba(251, 191, 36, 0.85)";
    const strokeWidth = isSel ? 2.4 : 1.6;
    const strokeDasharray = isSel ? undefined : "4 2";

    if (shape === "polygon" && region.points && region.points.length >= 3) {
      const pts = transformPolygonPoints(region.points, region, dispBox);
      const bw = Math.max(1e-4, dispBox.w);
      const bh = Math.max(1e-4, dispBox.h);
      const ptAttr = pts
        .map(
          (p) =>
            `${(((p[0] - dispBox.x) / bw) * 100).toFixed(2)},${(((p[1] - dispBox.y) / bh) * 100).toFixed(2)}`
        )
        .join(" ");
      return (
        <svg className="blur-polygon-outline" viewBox="0 0 100 100" preserveAspectRatio="none">
          <polygon
            points={ptAttr}
            fill="none"
            stroke={stroke}
            strokeWidth={strokeWidth}
            strokeDasharray={strokeDasharray}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      );
    }

    const { rx, ry } =
      shape === "circle" ? computeCircleSvgRadii(dispBox, natSize) : { rx: 50, ry: 50 };
    return (
      <svg className="blur-polygon-outline" viewBox="0 0 100 100" preserveAspectRatio="none">
        <ellipse
          cx="50"
          cy="50"
          rx={rx}
          ry={ry}
          fill="none"
          stroke={stroke}
          strokeWidth={strokeWidth}
          strokeDasharray={strokeDasharray}
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    );
  };

  const renderBlurFillDiv = (region: BlurRegion, dispBox: NormalizedCropRect) => {
    const maskUrl = buildBlurMaskDataUrl(region, dispBox, natSize);
    if (maskUrl === "empty") return null;
    const fillStyle: CSSProperties = {
      ...blurEffectOnlyStyle(region),
      ...(maskUrl
        ? {
            maskImage: maskUrl,
            WebkitMaskImage: maskUrl,
            maskSize: "100% 100%",
            WebkitMaskSize: "100% 100%",
            maskRepeat: "no-repeat",
            WebkitMaskRepeat: "no-repeat",
          }
        : {}),
    };
    return <div className="blur-region-fill" style={fillStyle} />;
  };

  const renderLassoPreviewSvg = () => {
    if (lassoPreviewPts.length < 2) return null;
    const ptAttr = lassoPreviewPts
      .map((p) => `${(p[0] * 100).toFixed(2)},${(p[1] * 100).toFixed(2)}`)
      .join(" ");
    return (
      <svg className="blur-lasso-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
        <polyline
          points={ptAttr}
          fill="rgba(245, 158, 11, 0.14)"
          stroke="#f59e0b"
          strokeWidth="2.5"
          strokeDasharray="4 3"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    );
  };

  const renderReadonlyBlurLayer = (regions: BlurRegion[]) =>
    regions.length > 0 ? (
      <div className="blur-readonly-layer">
        {regions.map((r) => {
          const cur = resolveBlurRegionAtTime(r, curTime);
          if (!cur.visible) return null;
          const dispBox = { x: cur.x, y: cur.y, w: cur.w, h: cur.h };
          return (
            <div
              key={r.region_id}
              className="blur-region-preview"
              style={{
                left: `${cur.x * 100}%`,
                top: `${cur.y * 100}%`,
                width: `${cur.w * 100}%`,
                height: `${cur.h * 100}%`,
              }}
            >
              {renderBlurFillDiv(r, dispBox)}
            </div>
          );
        })}
      </div>
    ) : null;

  const handles: DragKind[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
  const edgeHits: ("n" | "e" | "s" | "w")[] = ["n", "e", "s", "w"];

  const renderBlurBoxes = () =>
    blurDraftRegions.map((r, idx) => {
      const isSel = r.region_id === selectedBlurId;
      const cur = resolveBlurRegionAtTime(r, curTime);
      if (!cur.visible && (!isSel || !paused)) return null;
      const dispBox = { x: cur.x, y: cur.y, w: cur.w, h: cur.h };
      const isShaped = (r.shape || "rect") !== "rect";
      const isTracked = (r.track_mode || "static") !== "static";
      return (
        <div
          key={r.region_id}
          className={`blur-region-box ${isSel ? "blur-region-selected" : ""} ${
            isShaped ? "blur-region-shaped" : ""
          }`}
          style={{
            left: `${cur.x * 100}%`,
            top: `${cur.y * 100}%`,
            width: `${cur.w * 100}%`,
            height: `${cur.h * 100}%`,
            opacity: !cur.visible ? 0.22 : r.enabled ? 1 : 0.4,
          }}
          onPointerDown={(e) => startBlurPointerDrag("move", r, e)}
        >
          {renderBlurFillDiv(r, dispBox)}
          {isShaped && renderShapeOutlineSvg(r, dispBox, isSel)}
          <div className="blur-region-label">
            #{idx + 1} {blurShapeLabel(r.shape)} · {blurEffectLabel(r.effect)}
            {isTracked ? ` · ${blurTrackLabel(r.track_mode)}` : ""}
            {!r.enabled ? " (已停用)" : !cur.visible ? " (此刻隐藏)" : ""}
          </div>
          {isSel &&
            handles.map((hk) => (
              <div
                key={hk}
                className={`crop-handle blur-handle crop-handle-${hk}`}
                onPointerDown={(e) => startBlurPointerDrag(hk, r, e)}
              />
            ))}
        </div>
      );
    });

  const selectedEditBlur = blurDraftRegions.find((r) => r.region_id === selectedBlurId) || null;
  const renderSubtitleGuide = () => {
    const ay = selectedEditBlur?.avoid_subtitle_y;
    if (!visualEditing || typeof ay !== "number" || ay <= 0 || ay >= 1) return null;
    return (
      <div className="blur-subtitle-guide" style={{ top: `${ay * 100}%` }}>
        <span className="blur-subtitle-guide-label">字幕保护线 {Math.round(ay * 100)}%</span>
      </div>
    );
  };

  const renderCandidateTargets = () =>
    visualEditing && candidateTargets && candidateTargets.length > 0 ? (
      <div className="blur-candidate-layer">
        {candidateTargets.map((box, idx) => (
          <div
            key={`${box.label}_${idx}`}
            className="blur-candidate-box"
            style={{
              left: `${box.x * 100}%`,
              top: `${box.y * 100}%`,
              width: `${box.w * 100}%`,
              height: `${box.h * 100}%`,
            }}
            onPointerDown={(e) => {
              e.preventDefault();
              e.stopPropagation();
              onPickCandidateTarget?.(box);
            }}
            title={`点击选中「${box.label}」作为追踪目标`}
          >
            <div className="blur-candidate-badge">点选 · {box.label}</div>
          </div>
        ))}
      </div>
    ) : null;

  return (
    <>
      <div ref={stageRef} className="video-stage">
        {showCroppedViewport && croppedLayout ? (
          <div
            className="crop-preview-viewport"
            style={{
              width: croppedLayout.boxW,
              height: croppedLayout.boxH,
              cursor: visualEditing ? "crosshair" : "pointer",
            }}
            onClick={visualEditing ? undefined : togglePlayPause}
            title={
              visualEditing
                ? "在裁剪后画面内拖拽绘制或调整遮蔽区域（点击上方「返回同画编辑」可同时调整裁剪框）"
                : "点击播放 / 暂停（当前显示裁剪 + 遮蔽叠加效果）"
            }
          >
            <div
              className="crop-preview-inner"
              style={{
                left: croppedLayout.offsetX,
                top: croppedLayout.offsetY,
                width: croppedLayout.videoW,
                height: croppedLayout.videoH,
              }}
            >
              {videoNode}
              {visualEditing ? (
                <div
                  ref={overlayRef}
                  className="blur-overlay blur-overlay-cropped"
                  onPointerDown={(e) => startBlurPointerDrag("draw", null, e)}
                  onPointerMove={handleOverlayPointerMove}
                  onPointerUp={handleOverlayPointerUp}
                  onPointerCancel={handleOverlayPointerUp}
                >
                  {renderBlurBoxes()}
                  {renderLassoPreviewSvg()}
                  {renderSubtitleGuide()}
                  {renderCandidateTargets()}
                </div>
              ) : (
                renderReadonlyBlurLayer(enabledPreviewBlurs)
              )}
            </div>
          </div>
        ) : useStageBox ? (
          <div className="crop-stage-box" style={{ width: fullFit.w, height: fullFit.h }}>
            {videoNode}
            {showReadonlyFull && (
              <>
                {activeCropRect && (
                  <div className="crop-outline-readonly">
                    <div
                      className="crop-outline-box"
                      style={{
                        left: `${activeCropRect.x * 100}%`,
                        top: `${activeCropRect.y * 100}%`,
                        width: `${activeCropRect.w * 100}%`,
                        height: `${activeCropRect.h * 100}%`,
                      }}
                    />
                  </div>
                )}
                {renderReadonlyBlurLayer(enabledPreviewBlurs)}
              </>
            )}
            {showUnifiedEditFull && (
              <div
                ref={overlayRef}
                className="visual-edit-overlay"
                onPointerDown={(e) => {
                  if (drawTool === "crop") {
                    startCropPointerDrag("draw", e);
                  } else {
                    startBlurPointerDrag("draw", null, e);
                  }
                }}
                onPointerMove={handleOverlayPointerMove}
                onPointerUp={handleOverlayPointerUp}
                onPointerCancel={handleOverlayPointerUp}
              >
                {activeCropRect && (
                  <>
                    <div
                      className="crop-mask-strip"
                      style={{ left: 0, top: 0, width: "100%", height: `${activeCropRect.y * 100}%` }}
                    />
                    <div
                      className="crop-mask-strip"
                      style={{
                        left: 0,
                        top: `${(activeCropRect.y + activeCropRect.h) * 100}%`,
                        width: "100%",
                        height: `${Math.max(0, 1 - activeCropRect.y - activeCropRect.h) * 100}%`,
                      }}
                    />
                    <div
                      className="crop-mask-strip"
                      style={{
                        left: 0,
                        top: `${activeCropRect.y * 100}%`,
                        width: `${activeCropRect.x * 100}%`,
                        height: `${activeCropRect.h * 100}%`,
                      }}
                    />
                    <div
                      className="crop-mask-strip"
                      style={{
                        left: `${(activeCropRect.x + activeCropRect.w) * 100}%`,
                        top: `${activeCropRect.y * 100}%`,
                        width: `${Math.max(0, 1 - activeCropRect.x - activeCropRect.w) * 100}%`,
                        height: `${activeCropRect.h * 100}%`,
                      }}
                    />
                    <div
                      className={`crop-selection ${drawTool === "blur" ? "crop-selection-passive" : ""}`}
                      style={{
                        left: `${activeCropRect.x * 100}%`,
                        top: `${activeCropRect.y * 100}%`,
                        width: `${activeCropRect.w * 100}%`,
                        height: `${activeCropRect.h * 100}%`,
                      }}
                      onPointerDown={
                        drawTool === "crop"
                          ? (e) => startCropPointerDrag("move", e)
                          : undefined
                      }
                    >
                      <div className="crop-grid-h" style={{ top: "33.33%" }} />
                      <div className="crop-grid-h" style={{ top: "66.66%" }} />
                      <div className="crop-grid-v" style={{ left: "33.33%" }} />
                      <div className="crop-grid-v" style={{ left: "66.66%" }} />
                      {liveOutputDims && (
                        <div className="crop-badge-dims">
                          {liveOutputDims.pw} × {liveOutputDims.ph} px
                        </div>
                      )}
                      {drawTool === "blur" &&
                        edgeHits.map((ek) => (
                          <div
                            key={ek}
                            className={`crop-edge-hit crop-edge-hit-${ek}`}
                            onPointerDown={(e) => startCropPointerDrag(ek, e)}
                          />
                        ))}
                      {handles.map((hk) => (
                        <div
                          key={hk}
                          className={`crop-handle crop-handle-${hk}`}
                          onPointerDown={(e) => startCropPointerDrag(hk, e)}
                        />
                      ))}
                    </div>
                  </>
                )}
                {renderBlurBoxes()}
                {renderLassoPreviewSvg()}
                {renderSubtitleGuide()}
                {renderCandidateTargets()}
              </div>
            )}
          </div>
        ) : (
          videoNode
        )}
      </div>
      {hideNativeControls && (
        <div className="crop-scrubber">
          <button type="button" className="sm" onClick={togglePlayPause}>
            {paused ? "播放" : "暂停"}
          </button>
          <input
            type="range"
            className="crop-scrubber-range"
            min={0}
            max={duration > 0 ? duration : 1}
            step={0.05}
            value={Math.min(curTime, duration || 1)}
            onChange={(e) => handleSeek(Number(e.target.value))}
          />
          <span className="mono crop-scrubber-time">
            {fmtScrubberTime(curTime)} / {fmtScrubberTime(duration)}
          </span>
          <button type="button" className="sm" onClick={toggleMute}>
            {muted ? "取消静音" : "静音"}
          </button>
        </div>
      )}
    </>
  );
}
