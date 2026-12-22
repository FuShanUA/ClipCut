import {
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { api } from "./api";
import SpliceTimelineEditor from "./components/SpliceTimelineEditor";
import VideoCropOverlay, {
  BLUR_EFFECT_OPTIONS,
  BLUR_SHAPE_OPTIONS,
  BLUR_TRACK_OPTIONS,
  blurEffectLabel,
  blurShapeLabel,
  blurTrackLabel,
  computeEvenOutputDims,
  sanitizeRect,
  type NormalizedCropRect,
} from "./components/VideoCropOverlay";
import type {
  BlurEffectStyle,
  BlurRegion,
  BlurShape,
  BlurTrackMode,
  CleanCutConfig,
  ClipBlurOverride,
  ClipCropOverride,
  ClipItem,
  ContentFilterConfig,
  CutSegment,
  DesensitizeScope,
  DetectedTargetBox,
  LLMProviders,
  NavigationConfig,
  PlatformStatus,
  PoliticalAction,
  PoliticalProfile,
  ProjectManifest,
  ProjectSummary,
  PublishDraft,
  PublishJobInfo,
  PublishRecord,
  Receipt,
  RemixItem,
  RenderedAssetsInfo,
  ScanResult,
  SpeakerInfo,
  SpliceSegment,
  TaskSelection,
  TermSubstitutionRule,
  VideoFileCandidate,
} from "./types";

const DEFAULT_SENS_TRIGGERS: Record<string, string[]> = {
  strict: ["high", "medium", "low"],
  balanced: ["high", "medium"],
  loose: ["high"],
};

const SENS_SHORT_LABELS: Record<"strict" | "balanced" | "loose", string> = {
  strict: "从严",
  balanced: "平衡",
  loose: "仅硬红线",
};

function isFullFrameRect(r: NormalizedCropRect): boolean {
  return r.x <= 0.001 && r.y <= 0.001 && r.w >= 0.999 && r.h >= 0.999;
}

function resolveEffectiveCropFrontend(
  manifest: ProjectManifest | null,
  clip: ClipItem | null
): NormalizedCropRect | null {
  if (!manifest) return null;
  if (clip?.crop_override) {
    if (clip.crop_override.mode === "none") return null;
    if (clip.crop_override.mode === "custom") {
      const s = sanitizeRect(clip.crop_override);
      return isFullFrameRect(s) ? null : s;
    }
  }
  if (manifest.crop?.enabled) {
    const s = sanitizeRect(manifest.crop);
    return isFullFrameRect(s) ? null : s;
  }
  return null;
}

function resolveEffectiveBlurFrontend(
  manifest: ProjectManifest | null,
  clip: ClipItem | null
): BlurRegion[] {
  if (!manifest) return [];
  if (clip?.blur_override) {
    if (clip.blur_override.mode === "none") return [];
    if (clip.blur_override.mode === "custom") {
      return (clip.blur_override.regions || []).filter((r) => r.enabled);
    }
  }
  if (manifest.blur_mask?.enabled) {
    return (manifest.blur_mask.regions || []).filter((r) => r.enabled);
  }
  return [];
}

interface ComplianceSegmentHit {
  seg: CutSegment;
  effAction: "delete" | "mask" | "precise_mask" | "substitute" | "passed" | "off";
  reasonLabel: string;
}

interface ComplianceSummary {
  adDelS: number;
  polDelS: number;
  maskCount: number;
  subCount: number;
  maskTermsCount: number;
  maskTermsPreview: string;
  passedBySensCount: number;
  unfilteredPolCount: number;
  unfilteredAdCount: number;
  isFullyCut: boolean;
  netDurS: number;
  rawDurS: number;
  overlappingSegs: ComplianceSegmentHit[];
}

function isVisualOcrSeg(seg: CutSegment): boolean {
  return seg.detector === "visual_ocr" || Boolean(seg.visual_boxes && seg.visual_boxes.length > 0);
}

function resolveCutSegmentQuote(
  seg: CutSegment,
  utterances: ProjectManifest["utterances"]
): string {
  if (isVisualOcrSeg(seg)) return (seg.quote || "").trim();
  if (utterances && utterances.length > 0) {
    let matched: ProjectManifest["utterances"] = [];
    if (typeof seg.start_utt === "number" && typeof seg.end_utt === "number") {
      const lo = Math.max(0, seg.start_utt);
      const hi = Math.min(utterances.length - 1, seg.end_utt);
      if (lo <= hi) {
        matched = utterances.slice(lo, hi + 1);
      }
    } else {
      matched = utterances.filter((u) => u.end_s > seg.start_s && u.start_s < seg.end_s);
    }
    const text = matched
      .map((u) => (u.zh || u.en || "").trim())
      .filter(Boolean)
      .join(" ");
    if (text) return text;
  }
  return (seg.quote || "").trim();
}

const DEFAULT_TERM_SUBSTITUTIONS_FALLBACK: TermSubstitutionRule[] = [
  { rule_id: "sub_china", source_zh: "中国", target_zh: "东大", source_en: "China", target_en: "", enabled: true },
  { rule_id: "sub_taiwan", source_zh: "台湾", target_zh: "台湾省", source_en: "Taiwan", target_en: "", enabled: true },
];

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function textMatchesSubRules(text: string, rules: TermSubstitutionRule[]): boolean {
  if (!text) return false;
  for (const r of rules) {
    if (!r.enabled) continue;
    if (r.source_zh && r.target_zh) {
      if (text.toLowerCase().includes(r.source_zh.toLowerCase())) return true;
    }
    if (r.source_en && r.target_en) {
      const re = new RegExp(`(?<![A-Za-z0-9])${escapeRegExp(r.source_en)}(?![A-Za-z0-9])`, "i");
      if (re.test(text)) return true;
    }
  }
  return false;
}

function segmentMatchesSubRulesFrontend(
  seg: CutSegment,
  utterances: ProjectManifest["utterances"],
  rules: TermSubstitutionRule[]
): boolean {
  const active = rules.filter((r) => r.enabled && ((r.source_zh && r.target_zh) || (r.source_en && r.target_en)));
  if (active.length === 0) return false;
  if (utterances && utterances.length > 0 && typeof seg.start_utt === "number" && typeof seg.end_utt === "number") {
    const lo = Math.max(0, seg.start_utt);
    const hi = Math.min(utterances.length - 1, seg.end_utt);
    for (let i = lo; i <= hi; i++) {
      const u = utterances[i];
      if (textMatchesSubRules(u.zh || "", active) || textMatchesSubRules(u.en || "", active)) return true;
    }
  }
  const pool = [
    seg.quote || "",
    ...(seg.sensitive_terms_zh || []),
    ...(seg.precise_terms_zh || []),
    ...(seg.sensitive_terms_en || []),
    ...(seg.precise_terms_en || []),
  ];
  return pool.some((t) => textMatchesSubRules(t, active));
}

function resolveSegActionFrontend(
  seg: CutSegment,
  cc: CleanCutConfig | undefined,
  canMask: boolean,
  blockReasons?: Record<string, string>,
  subRules?: TermSubstitutionRule[],
  utterances?: ProjectManifest["utterances"]
): "delete" | "mask" | "precise_mask" | "substitute" {
  if (seg.kind !== "political_sensitive") return "delete";
  if (isVisualOcrSeg(seg)) {
    if (seg.action === "delete") return "delete";
    if (seg.action === "mask" || seg.action === "precise_mask") return seg.action;
    return cc?.political_action === "precise_mask" ? "precise_mask" : "mask";
  }
  if (!canMask) return "delete";
  const segAct = seg.action || "inherit";
  const g = cc?.political_action || "delete";
  const chosen =
    segAct === "precise_mask" || segAct === "mask" || segAct === "delete" || segAct === "substitute"
      ? segAct
      : g;
  if (chosen === "substitute") {
    const blocked =
      Boolean(blockReasons?.[seg.cut_id]) ||
      seg.substitute_allowed === false ||
      (seg.severity || "high") === "high";
    const hasMatch =
      !subRules || !utterances ? true : segmentMatchesSubRulesFrontend(seg, utterances, subRules);
    if (!blocked && hasMatch) return "substitute";
    if ((seg.severity || "high") === "high" || seg.recommended_action === "delete") return "delete";
    return "precise_mask";
  }
  if (chosen === "precise_mask") return "precise_mask";
  if (chosen === "mask") return "mask";
  if (chosen === "auto") return seg.recommended_action === "mask" ? "mask" : "delete";
  return "delete";
}

function getEffectiveMaskTerms(
  seg: CutSegment,
  effAct: "delete" | "mask" | "precise_mask" | "substitute"
): { zh: string[]; en: string[] } {
  const pZh = seg.precise_terms_zh || [];
  const pEn = seg.precise_terms_en || [];
  const sZh = seg.sensitive_terms_zh || [];
  const sEn = seg.sensitive_terms_en || [];
  if (effAct === "precise_mask" || effAct === "substitute") {
    if (pZh.length > 0 || pEn.length > 0 || Boolean(seg.precise_terms_extracted)) {
      return { zh: pZh, en: pEn };
    }
    return { zh: sZh, en: sEn };
  }
  if (effAct === "mask") {
    return { zh: sZh, en: sEn };
  }
  return { zh: [], en: [] };
}

function mergeSpanPairs(spans: [number, number][], gap = 0.05): [number, number][] {
  if (spans.length === 0) return [];
  const sorted = [...spans].filter(([s, e]) => e > s).sort((a, b) => a[0] - b[0]);
  const out: [number, number][] = [];
  for (const [s, e] of sorted) {
    const last = out[out.length - 1];
    if (last && s <= last[1] + gap) {
      last[1] = Math.max(last[1], e);
    } else {
      out.push([s, e]);
    }
  }
  return out;
}

function overlapSeconds(intervals: [number, number][], cutSpans: [number, number][]): number {
  if (intervals.length === 0 || cutSpans.length === 0) return 0;
  let total = 0;
  for (const [is, ie] of intervals) {
    const hits: [number, number][] = [];
    for (const [cs, ce] of cutSpans) {
      const os = Math.max(is, cs);
      const oe = Math.min(ie, ce);
      if (oe - os > 0.05) hits.push([os, oe]);
    }
    for (const [hs, he] of mergeSpanPairs(hits, 0.05)) {
      total += he - hs;
    }
  }
  return total;
}

function summarizeIntervalsCompliance(
  intervals: [number, number][],
  segs: CutSegment[],
  cc: CleanCutConfig | undefined,
  matchesSeg: (s: CutSegment) => boolean,
  canMask: boolean,
  blockReasons?: Record<string, string>,
  subRules?: TermSubstitutionRule[],
  utterances?: ProjectManifest["utterances"],
  polActiveOverride?: boolean
): ComplianceSummary {
  const cleanIntervals = mergeSpanPairs(intervals, 0.01);
  const rawDurS = cleanIntervals.reduce((acc, [s, e]) => acc + (e - s), 0);
  const adSpans: [number, number][] = [];
  const polDelSpans: [number, number][] = [];
  const maskTerms = new Set<string>();
  const overlappingSegs: ComplianceSegmentHit[] = [];

  let maskCount = 0;
  let subCount = 0;
  let passedBySensCount = 0;
  let unfilteredPolCount = 0;
  let unfilteredAdCount = 0;

  for (const seg of segs) {
    if (!seg.enabled) continue;
    const touches = cleanIntervals.some(([is, ie]) => Math.min(ie, seg.end_s) - Math.max(is, seg.start_s) > 0.05);
    if (!touches) continue;

    if (seg.kind === "ad") {
      if (cc?.cut_ads) {
        adSpans.push([seg.start_s, seg.end_s]);
        overlappingSegs.push({ seg, effAction: "delete", reasonLabel: "去广·将删" });
      } else {
        unfilteredAdCount += 1;
        overlappingSegs.push({ seg, effAction: "off", reasonLabel: "广告·未勾选去广" });
      }
      continue;
    }

    if (!matchesSeg(seg)) {
      passedBySensCount += 1;
      overlappingSegs.push({ seg, effAction: "passed", reasonLabel: "当前标准已放行" });
      continue;
    }
    const polActive = polActiveOverride !== undefined ? polActiveOverride : Boolean(cc?.cut_political_sensitive);
    if (!polActive) {
      unfilteredPolCount += 1;
      overlappingSegs.push({ seg, effAction: "off", reasonLabel: "涉敏·未勾选脱敏" });
      continue;
    }

    const act = resolveSegActionFrontend(seg, cc, canMask, blockReasons, subRules, utterances);
    if (act === "mask" || act === "precise_mask" || act === "substitute") {
      if (act === "substitute") subCount += 1;
      else maskCount += 1;
      if (!isVisualOcrSeg(seg)) {
        const effTerms = getEffectiveMaskTerms(seg, act);
        for (const tz of effTerms.zh) if (tz.trim()) maskTerms.add(tz.trim());
        for (const te of effTerms.en) if (te.trim()) maskTerms.add(te.trim());
      }
      overlappingSegs.push({
        seg,
        effAction: act,
        reasonLabel: isVisualOcrSeg(seg)
          ? "脱敏·画面模糊"
          : act === "substitute"
            ? "脱敏·词级替代"
            : act === "precise_mask"
              ? "脱敏·精准遮蔽"
              : "脱敏·常规遮蔽",
      });
    } else {
      polDelSpans.push([seg.start_s, seg.end_s]);
      overlappingSegs.push({ seg, effAction: "delete", reasonLabel: "脱敏·将删段" });
    }
  }

  const mergedAd = mergeSpanPairs(adSpans, 0.05);
  const mergedPolDel = mergeSpanPairs(polDelSpans, 0.05);
  const allDel = mergeSpanPairs([...mergedAd, ...mergedPolDel], 0.05);
  const adDelS = overlapSeconds(cleanIntervals, mergedAd);
  const polDelS = overlapSeconds(cleanIntervals, mergedPolDel);
  const totalDelS = overlapSeconds(cleanIntervals, allDel);
  const netDurS = Math.max(0, rawDurS - totalDelS);
  const isFullyCut = rawDurS > 0.5 && (netDurS < 0.4 || (allDel.length > 0 && netDurS < Math.min(1.0, rawDurS * 0.1)));
  const previewArr = Array.from(maskTerms);

  return {
    adDelS,
    polDelS,
    maskCount,
    subCount,
    maskTermsCount: previewArr.length,
    maskTermsPreview: previewArr.slice(0, 6).join(" / "),
    passedBySensCount,
    unfilteredPolCount,
    unfilteredAdCount,
    isFullyCut,
    netDurS,
    rawDurS,
    overlappingSegs,
  };
}

function renderComplianceTags(comp: ComplianceSummary, isScanned: boolean) {
  if (!isScanned) return null;
  if (comp.isFullyCut) {
    return (
      <span
        className="tag"
        style={{ background: "rgba(239, 68, 68, 0.24)", color: "#fecaca", borderColor: "rgba(239, 68, 68, 0.55)" }}
        title="全部内容落入当前生效的广告或删段脱敏区间，渲染时将跳过"
      >
        整段命中·将跳过
      </span>
    );
  }
  const tags: ReactNode[] = [];
  if (comp.adDelS > 0.3) {
    tags.push(
      <span
        key="ad"
        className="tag"
        style={{ background: "rgba(245, 158, 11, 0.18)", color: "#fcd34d" }}
        title="渲染时将自动剪除重叠广告片段"
      >
        去广 -{Math.max(1, Math.round(comp.adDelS))}s
      </span>
    );
  }
  if (comp.polDelS > 0.3) {
    tags.push(
      <span
        key="pdel"
        className="tag"
        style={{ background: "rgba(239, 68, 68, 0.18)", color: "#fca5a5" }}
        title="渲染时将直接删除重叠的政治敏感片段"
      >
        脱敏·删 -{Math.max(1, Math.round(comp.polDelS))}s
      </span>
    );
  }
  if (comp.maskCount > 0) {
    tags.push(
      <span
        key="pmask"
        className="tag"
        style={{ background: "rgba(56, 189, 248, 0.18)", color: "#7dd3fc" }}
        title={
          comp.maskTermsPreview
            ? `将在干净原片重烧打码字幕并对敏感词哔音消音（${comp.maskTermsPreview}）`
            : "将在干净原片重烧脱敏字幕并消音"
        }
      >
        脱敏·遮蔽 {comp.maskCount}处
      </span>
    );
  }
  if (comp.subCount > 0) {
    tags.push(
      <span
        key="psub"
        className="tag"
        style={{ background: "rgba(16, 185, 129, 0.18)", color: "#6ee7b7" }}
        title="将在干净原片重烧词级替代字幕并保留原声"
      >
        脱敏·替代 {comp.subCount}处
      </span>
    );
  }
  if (comp.unfilteredPolCount > 0) {
    tags.push(
      <span
        key="unpol"
        className="tag"
        style={{ background: "rgba(251, 191, 36, 0.16)", color: "#fde68a" }}
        title="当前未勾选「去除政治敏感」，敏感内容将保留在成品中"
      >
        含敏·未脱敏
      </span>
    );
  }
  if (comp.unfilteredAdCount > 0) {
    tags.push(
      <span
        key="unad"
        className="tag"
        style={{ background: "rgba(251, 191, 36, 0.16)", color: "#fde68a" }}
        title="当前未勾选「去除广告」，广告片段将保留在成品中"
      >
        含广·未去广
      </span>
    );
  }
  if (tags.length === 0 && comp.passedBySensCount > 0) {
    tags.push(
      <span
        key="passed"
        className="tag"
        style={{ background: "rgba(148, 163, 184, 0.18)", color: "#cbd5e1" }}
        title="检测到低/中危敏感讨论，已按当前政审标准自动放行"
      >
        含敏·已放行{comp.passedBySensCount}段
      </span>
    );
  }
  if (tags.length === 0) {
    tags.push(
      <span key="clean" className="tag" title="经全片合规扫描，本条目不含广告或命中的敏感片段">
        无广/无敏
      </span>
    );
  }
  return tags;
}

function getRenderBadge(
  item: {
    output_file?: string | null;
    render_hash: string;
    last_rendered_hash: string;
    rendered_filter_tag?: string;
  },
  comp: ComplianceSummary,
  isScanned: boolean,
  emptyLabel: string
): { label: string; cls: "cached" | "dirty"; title: string } {
  if (item.output_file && item.render_hash === item.last_rendered_hash) {
    if (!isScanned) {
      return { label: "已渲染", cls: "cached", title: "已完成渲染" };
    }
    const hasAd = comp.adDelS > 0.3;
    const hasPol = comp.polDelS > 0.3 || comp.maskCount > 0;
    const suffix =
      hasAd && hasPol
        ? "·去广脱敏"
        : hasAd
          ? "·已去广"
          : hasPol
            ? "·已脱敏"
            : "";
    return {
      label: `已渲染${suffix}`,
      cls: "cached",
      title: item.rendered_filter_tag || "已按当前策略完成渲染",
    };
  }
  if (item.output_file) {
    return {
      label: "待重渲",
      cls: "dirty",
      title: item.rendered_filter_tag
        ? `当前去广/脱敏或参数与磁盘成品（${item.rendered_filter_tag}）不一致，需重渲生效`
        : "当前去广/脱敏策略或片段参数已变更，需重渲生效",
    };
  }
  return { label: emptyLabel, cls: "dirty", title: "尚未渲染" };
}

const STAGE_SHORT_LABELS: Record<string, string> = {
  ingest: "载入",
  signals: "信号",
  scan_cuts: "广敏扫描",
  analyze: "分析",
  verify_and_plan: "复核",
  render: "渲染",
};

const CAT_LABELS: Record<string, string> = {
  key_dialogue: "重点对话",
  exciting_dialogue: "精彩对话",
  hot_topic: "中国热点",
  speaker_turn: "按发言人",
  topic_focus: "按主题",
};

const BEAT_LABELS: Record<string, string> = {
  punchline: "论断",
  qa_argument: "问答论证",
  case_demo: "案例演示",
};

const PLAT_LABELS: Record<string, string> = {
  wechat: "视频号",
  bilibili: "B站",
  xiaohongshu: "小红书",
};
const LLM_PROVIDER_LABELS: Record<string, string> = {
  dashscope: "百炼（DashScope）",
  openai: "OpenAI",
  deepseek: "DeepSeek",
  moonshot: "Moonshot（Kimi）",
  zhipu: "智谱（GLM）",
  siliconflow: "硅基流动（SiliconFlow）",
  minimax: "MiniMax",
  custom: "自定义（OpenAI 兼容）",
  gemini: "Gemini API",
  vertex: "Vertex AI",
};
const LLM_PROVIDER_ORDER = [
  "dashscope",
  "openai",
  "deepseek",
  "moonshot",
  "zhipu",
  "siliconflow",
  "minimax",
  "custom",
  "gemini",
  "vertex",
];
const LLM_PROVIDER_FIELD_LABELS: Record<string, string> = {
  api_key: "API Key",
  base_url: "接口地址",
  project: "项目 ID",
  location: "区域",
  sa_key_path: "服务账号密钥路径",
};

function splitModelSpec(spec: string): { provider: string; model: string } {
  const idx = spec.indexOf(":");
  if (idx <= 0) return { provider: "dashscope", model: spec };
  return { provider: spec.slice(0, idx), model: spec.slice(idx + 1) };
}

const PUB_PLATFORMS = ["wechat", "bilibili", "xiaohongshu"] as const;
const DEFAULT_PUB_PLATFORMS_KEY = "clipcut:default_pub_platforms:v1";

function loadDefaultPubPlatforms(): Record<string, boolean> | null {
  try {
    const raw = window.localStorage.getItem(DEFAULT_PUB_PLATFORMS_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const out: Record<string, boolean> = {};
    PUB_PLATFORMS.forEach((p) => {
      out[p] = Boolean(parsed[p]);
    });
    return out;
  } catch {
    return null;
  }
}

function persistDefaultPubPlatforms(platforms: Record<string, boolean>) {
  const out: Record<string, boolean> = {};
  PUB_PLATFORMS.forEach((p) => {
    out[p] = Boolean(platforms[p]);
  });
  try {
    window.localStorage.setItem(DEFAULT_PUB_PLATFORMS_KEY, JSON.stringify(out));
  } catch {
    // ignore storage quota errors
  }
}

function resolvePubPlatforms(
  setting: Record<string, boolean> | null,
  status: Record<string, PlatformStatus>
): Record<string, boolean> {
  if (setting) return setting;
  const out: Record<string, boolean> = {};
  PUB_PLATFORMS.forEach((p) => {
    out[p] = Boolean(status[p]?.logged_in);
  });
  if (!Object.values(out).some(Boolean)) out.wechat = true;
  return out;
}

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(r)}` : `${pad(m)}:${pad(r)}`;
}

function fmtSize(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function hasCjkText(text: string): boolean {
  return /[\u4e00-\u9fff]/.test(text || "");
}

function formatProgramContext(manifest: ProjectManifest): string {
  const guest = (manifest.metadata.guest_zh || "").trim();
  const channel = (manifest.metadata.channel_zh || manifest.metadata.channel || "").trim();
  const theme = (manifest.metadata.original_theme_zh || "").trim();
  if (guest && channel) return `${guest}做客${channel}的访谈`;
  if (channel) return `${channel}本期节目`;
  if (guest) return `${guest}本期访谈`;
  if (theme) return `《${theme}》`;
  return "本期节目";
}

function pickSpreadItems<T>(items: T[], maxCount: number): T[] {
  if (maxCount <= 0 || items.length === 0) return [];
  if (items.length <= maxCount) return [...items];
  if (maxCount === 1) return [items[0]];
  const indices: number[] = [];
  for (let i = 0; i < maxCount; i += 1) {
    const idx = Math.round((i * (items.length - 1)) / (maxCount - 1));
    if (!indices.includes(idx)) indices.push(idx);
  }
  return indices.map((idx) => items[idx]);
}

function dedupeLabels(labels: string[], maxCount: number): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of labels) {
    const s = (raw || "").trim();
    if (!s) continue;
    const key = s.replace(/\s+/g, "").toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(s);
    if (out.length >= maxCount) break;
  }
  return out;
}

function buildDefaultCleanCutDesc(manifest: ProjectManifest): string {
  const cached = (manifest.clean_cut?.publish_desc || "").trim();
  if (cached) return cached;
  const fullSummary = (manifest.metadata.full_summary_zh || "").trim();
  if (fullSummary) return fullSummary;

  const lead = formatProgramContext(manifest);
  const theme = (manifest.metadata.original_theme_zh || "").trim();
  let opening = `本期为${lead}完整内容。`;
  if (theme && !lead.includes(theme)) {
    opening =
      lead.endsWith("访谈") || lead.endsWith("节目")
        ? `本期为${lead}完整版，核心围绕“${theme}”展开深入对话。`
        : `本期带来${lead}完整内容，核心围绕“${theme}”展开深入对话。`;
  }

  const topics = (manifest.topic_map || []).filter(
    (t) => !t.is_filler && ((t.title || "").trim() || (t.summary || "").trim())
  );
  let detailLine = "";
  if (topics.length > 0) {
    if (topics.length <= 3) {
      const parts: string[] = [];
      let totalLen = 0;
      for (const t of topics) {
        const frag = (t.summary || t.title || "").trim().replace(/[。；;]+$/, "");
        if (!frag) continue;
        if (totalLen + frag.length > 260 && parts.length > 0) break;
        parts.push(frag);
        totalLen += frag.length + 1;
      }
      if (parts.length > 0) detailLine = `全片重点探讨：${parts.join("；")}。`;
    } else {
      const picked = pickSpreadItems(topics, 6);
      const titles = dedupeLabels(
        picked.map((t) => (t.title || (t.summary || "").slice(0, 24) || "").trim().replace(/[。；;]+$/, "")),
        6
      );
      if (titles.length > 0) detailLine = `全片涵盖：${titles.join("；")}等核心议题。`;
    }
  } else if (manifest.clips.length > 0) {
    const pickedClips = pickSpreadItems(manifest.clips, 6);
    const titles = dedupeLabels(
      pickedClips.map((c) => (c.title || "").trim().replace(/[。；;]+$/, "")),
      6
    );
    if (titles.length > 0) detailLine = `全片涵盖：${titles.join("；")}等核心议题。`;
  } else {
    const rawDesc = (manifest.metadata.description || "").trim();
    if (rawDesc && hasCjkText(rawDesc)) {
      detailLine = rawDesc.slice(0, 220);
    }
  }
  return detailLine ? `${opening}\n${detailLine}`.trim() : opening;
}

function buildDefaultRemixDesc(manifest: ProjectManifest): string {
  const cached = (manifest.remix.publish_desc || "").trim();
  if (cached) return cached;

  const sortedItems = [...(manifest.remix.items || [])].sort((a, b) => a.order - b.order);
  const activeItems = sortedItems.filter((x) => x.enabled);
  const usedItems = activeItems.length > 0 ? activeItems : sortedItems;
  const clipById = new Map(manifest.clips.map((c) => [c.clip_id, c]));

  const rawLabels: string[] = [];
  for (const it of usedItems) {
    const srcTitle = it.source_clip_id ? (clipById.get(it.source_clip_id)?.title || "").trim() : "";
    const cand =
      (it.card_title || "").trim() ||
      (it.group_label || "").trim() ||
      srcTitle ||
      (it.quote || "").trim().slice(0, 36);
    if (cand) rawLabels.push(cand);
  }
  const uniqueLabels = dedupeLabels(rawLabels, 8);
  const lead = formatProgramContext(manifest);
  if (uniqueLabels.length > 0) {
    const opening = `本视频为${lead}的高光混剪，浓缩串联全片核心观点与高能片段：`;
    const bullets = uniqueLabels.map((lbl, idx) => `${idx + 1}. ${lbl}`).join("\n");
    return `${opening}\n${bullets}`;
  }
  return `本视频为${lead}的高光混剪，提炼全片最具看点的核心观点与精彩对话。`;
}

function buildDefaultCompilationDesc(manifest: ProjectManifest, compilationClips: ClipItem[]): string {
  const cached = (manifest.compilation?.publish_desc || "").trim();
  if (cached) return cached;

  const titles = dedupeLabels(
    compilationClips.map((c) => (c.title || c.cover_title || "").trim()),
    12
  );
  const lead = formatProgramContext(manifest);
  if (titles.length > 0) {
    const opening = `本视频为${lead}的精选片段合辑，完整收录以下核心内容：`;
    const bullets = titles.map((t, idx) => `${idx + 1}. ${t}`).join("\n");
    return `${opening}\n${bullets}`;
  }
  return `本视频为${lead}的精选片段合辑，收录全片核心精彩对话。`;
}

function bindOutsideClickDismiss(dialog: HTMLDialogElement | null, onClose: () => void) {
  if (!dialog || "closedBy" in HTMLDialogElement.prototype) return () => {};
  let pressedOutside = false;
  const isOutside = (e: PointerEvent) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  const onDown = (e: PointerEvent) => {
    pressedOutside = isOutside(e);
  };
  const onUp = (e: PointerEvent) => {
    if (pressedOutside && isOutside(e)) {
      dialog.close();
      onClose();
    }
  };
  dialog.addEventListener("pointerdown", onDown);
  dialog.addEventListener("pointerup", onUp);
  return () => {
    dialog.removeEventListener("pointerdown", onDown);
    dialog.removeEventListener("pointerup", onUp);
  };
}

const BILI_TITLE_MAX = 80;
const WECHAT_TITLE_MAX = 16;
const XHS_TITLE_MAX = 20;

const WECHAT_ALLOWED_RE = /[^0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff《》：:+?%℃ ]/g;
const EDITORIAL_SUFFIX_RE = /[（(]\s*(?:速览混剪|高光混剪|混剪|精选合辑|合辑|精选集|全片净版|净版|精编版)\s*[)）]\s*$/;
const WEAK_PREFIX_ROLE_RE = /(?:CEO|CTO|CFO|EVP|VP|创始人|联合创始人|总裁|欧洲总裁|副总裁|执行副总裁|负责人|高管|教授|学者|专家|博士|院士|部长|主席)$/i;

function cleanWechatTitleChars(text: string): string {
  return String(text || "")
    .replace(/,|，/g, " ")
    .replace(WECHAT_ALLOWED_RE, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function trimWechatBoundarySafe(text: string, maxChars = WECHAT_TITLE_MAX): string {
  const s = cleanWechatTitleChars(text);
  if (s.length <= maxChars) return s;
  let cut = s.slice(0, maxChars);
  const isAlnum = (ch: string) => /^[0-9A-Za-z]$/.test(ch);
  if (maxChars < s.length && isAlnum(cut[cut.length - 1]) && isAlnum(s[maxChars])) {
    let idx = maxChars - 1;
    while (idx > 0 && isAlnum(cut[idx])) idx -= 1;
    while (idx > 0 && cut[idx] === " ") idx -= 1;
    if (idx >= 4) cut = cut.slice(0, idx + 1);
  }
  return cut.replace(/^[\s：:+]+|[\s：:+]+$/g, "");
}

function smartShortenWechatTitleLocal(title: string, maxChars = WECHAT_TITLE_MAX): string {
  let raw = String(title || "").trim();
  if (!raw) return "";
  raw = raw.replace(EDITORIAL_SUFFIX_RE, "").trim();
  const cleaned = cleanWechatTitleChars(raw);
  if (!cleaned) return "";
  if (cleaned.length <= maxChars) return cleaned;

  let brandPrefix = "";
  let mainBody = raw;
  const colonMatch = raw.match(/^([^：:]{2,24})[：:]\s*(.+)$/);
  if (colonMatch) {
    const prefix = colonMatch[1].trim();
    const body = colonMatch[2].trim();
    if (body) {
      mainBody = body;
      const mBrand = prefix.match(/^([A-Za-z][A-Za-z0-9.+_-]{1,14}|[\u4e00-\u9fff]{2,6})/);
      if (mBrand) {
        const candBrand = cleanWechatTitleChars(mBrand[1]);
        if (candBrand && (!WEAK_PREFIX_ROLE_RE.test(prefix) || /^[A-Za-z]/.test(candBrand))) {
          brandPrefix = candBrand;
        }
      }
      const bodyClean = cleanWechatTitleChars(mainBody);
      if (brandPrefix && bodyClean && !bodyClean.toLowerCase().includes(brandPrefix.toLowerCase())) {
        const withSpace = cleanWechatTitleChars(`${brandPrefix} ${bodyClean}`);
        if (withSpace.length <= maxChars) return withSpace;
        const withColon = cleanWechatTitleChars(`${brandPrefix}：${bodyClean}`);
        if (withColon.length <= maxChars) return withColon;
      }
      if (bodyClean.length >= 6 && bodyClean.length <= maxChars) return bodyClean;
    }
  }

  const clauses = mainBody
    .split(/(?:[：:，,；;｜|—–\-]|(?<=[\u4e00-\u9fff0-9A-Za-z])(?:与|以及|及|和)(?=[\u4e00-\u9fffA-Za-z]))/)
    .map((seg) => cleanWechatTitleChars(seg))
    .filter(Boolean);
  if (clauses.length === 0) clauses.push(cleanWechatTitleChars(mainBody));

  const first = clauses[0];
  if (brandPrefix && !first.toLowerCase().includes(brandPrefix.toLowerCase())) {
    for (const sep of ["：", " "]) {
      const combined = cleanWechatTitleChars(`${brandPrefix}${sep}${first}`);
      if (combined.length >= 6 && combined.length <= maxChars) return combined;
    }
  }

  for (const seg of clauses) {
    if (seg.length >= 6 && seg.length <= maxChars) return seg;
  }

  let best = clauses.find((seg) => seg.length >= 6) || clauses[0];
  for (const suffix of ["的未来", "的真相", "的本质", "的底层逻辑", "的深度解析", "全解析"]) {
    if (best.endsWith(suffix) && best.length - suffix.length >= 6) {
      best = best.slice(0, best.length - suffix.length).trim();
      if (best.length <= maxChars) return best;
    }
  }
  if (best.endsWith("的") && best.length - 1 >= 6) {
    best = best.slice(0, -1).trim();
  }
  if (best.length <= maxChars) return best;
  return trimWechatBoundarySafe(best, maxChars) || cleaned.slice(0, maxChars);
}

function getPublishTitleErrors(
  platforms: Record<string, boolean>,
  title: string,
  wechatTitle: string
): Array<{ field: "title" | "wechat_title"; message: string }> {
  const t = title.trim();
  const wt = wechatTitle.trim();
  const errs: Array<{ field: "title" | "wechat_title"; message: string }> = [];
  if (platforms.bilibili) {
    if (!t) {
      errs.push({ field: "title", message: "B站标题不能为空" });
    } else if (t.length > BILI_TITLE_MAX) {
      errs.push({
        field: "title",
        message: `B站标题当前 ${t.length} 字，超过 ${BILI_TITLE_MAX} 字上限（超出 ${t.length - BILI_TITLE_MAX} 字）`,
      });
    }
  }
  if (platforms.wechat) {
    if (!wt) {
      errs.push({ field: "wechat_title", message: "视频号标题不能为空" });
    } else if (wt.length > WECHAT_TITLE_MAX) {
      errs.push({
        field: "wechat_title",
        message: `视频号标题当前 ${wt.length} 字，超过 ${WECHAT_TITLE_MAX} 字上限（超出 ${wt.length - WECHAT_TITLE_MAX} 字）`,
      });
    }
  }
  if (platforms.xiaohongshu) {
    if (!t) {
      errs.push({ field: "title", message: "小红书标题不能为空" });
    } else if (t.length > XHS_TITLE_MAX) {
      errs.push({
        field: "title",
        message: `小红书标题当前 ${t.length} 字，超过 ${XHS_TITLE_MAX} 字上限（超出 ${t.length - XHS_TITLE_MAX} 字）`,
      });
    }
  }
  return errs;
}

function formatPublishErrorView(rec: PublishRecord): { errorText: string; solutionText: string } {
  const platLabel = PLAT_LABELS[rec.platform] || rec.platform;
  const rawErr = (rec.error || "").trim();
  const isLegacyRawCmdTimeout = rawErr.startsWith("Command '[") && rawErr.includes("timed out");
  let errorText = rawErr || rec.message || `${platLabel}上传失败`;
  if (isLegacyRawCmdTimeout) {
    const secMatch = rawErr.match(/timed out after\s+([\d.]+)\s+seconds/i);
    const mins = secMatch ? Math.max(1, Math.round(Number(secMatch[1]) / 60)) : 30;
    errorText = `${platLabel}上传超过 ${mins} 分钟无响应已超时终止（上传进程在传输阶段卡死）。`;
  }
  let solutionText = (rec.solution || "").trim();
  if (!solutionText) {
    if (rec.platform === "bilibili") {
      solutionText =
        "1) 检查网络或临时关闭/分流 VPN 代理（B站 UPOS 走国内直连，代理易导致分块卡死）；2) 点击「复位状态」后单独重试 B站上传；3) 若多次失败，点击「重扫码」刷新 Cookie 或到 B站创作中心网页端手动投稿。";
    } else if (rec.platform === "wechat") {
      solutionText =
        "1) 先到视频号助手草稿箱确认是否已上传；2) 确认未开启代理拦截 channels.weixin.qq.com 并关闭其他微信登录窗口；3) 点击「重扫码」完成登录后再点「复位状态」并重试。";
    } else {
      solutionText = "1) 检查登录态与网络后点击「复位状态」；2) 重新发起上传。";
    }
  }
  return { errorText, solutionText };
}

function formatShortClock(iso?: string): string {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", hour12: false });
  } catch {
    return "";
  }
}

function renderPubBadges(records?: PublishRecord[]) {
  if (!records || records.length === 0) return null;
  return records.map((rec) => {
    const label = PLAT_LABELS[rec.platform] || rec.platform;
    const pct =
      rec.status === "running" && typeof rec.progress_pct === "number"
        ? Math.max(0, Math.min(100, Math.round(rec.progress_pct)))
        : null;
    const runningStage = (rec.progress_stage || "上传中").trim();
    const statusText =
      rec.status === "published"
        ? "已发"
        : rec.status === "draft"
          ? "草稿"
          : rec.status === "running"
            ? pct !== null
              ? `${runningStage} ${pct}%`
              : runningStage
            : "失败";
    const tooltip =
      rec.status === "error"
        ? (() => {
            const view = formatPublishErrorView(rec);
            return [rec.message, view.errorText, `解决方案：${view.solutionText}`]
              .filter(Boolean)
              .join("\n");
          })()
        : rec.message || rec.error || "";
    if (rec.url_or_id) {
      return (
        <a
          key={rec.platform}
          href={rec.url_or_id}
          target="_blank"
          rel="noreferrer"
          className={`pub-badge ${rec.status}`}
          onClick={(e) => e.stopPropagation()}
          title={tooltip}
        >
          {label}:{statusText}
        </a>
      );
    }
    const badgeStyle =
      rec.status === "running" && pct !== null
        ? ({ "--pub-pct": `${pct}%` } as CSSProperties)
        : undefined;
    return (
      <span
        key={rec.platform}
        className={`pub-badge ${rec.status}`}
        style={badgeStyle}
        title={tooltip}
      >
        {label}:{statusText}
      </span>
    );
  });
}

function hasRemixCardFor(m: ProjectManifest | null): boolean {
  // 按主题混剪的产物只有那支拼接片，Remix 卡片与精选集卡片都不该出现
  if (m?.clip_plan?.mode === "by_topic_remix") return false;
  return Boolean(
    m &&
      (m.remix.items.length > 0 ||
        m.clips.length > 0 ||
        (m.remix_only_pool?.length || 0) > 0 ||
        Boolean(m.remix.output_file))
  );
}

function getTasks(m: ProjectManifest | null): TaskSelection {
  return m?.tasks ?? { desensitize: true, remove_ads: true, clip: true };
}

function formatTaskLabel(t: TaskSelection): string {
  const parts: string[] = [];
  if (t.desensitize) parts.push("脱敏");
  if (t.remove_ads) parts.push("去广告");
  if (t.clip) parts.push("切片");
  return parts.length > 0 ? parts.join("+") : "未选任务";
}

function hasCompilationCardFor(m: ProjectManifest | null): boolean {
  if (m?.clip_plan?.mode === "by_topic_remix") return false;
  return Boolean(m && (m.clips.length > 0 || Boolean(m.compilation?.output_file)));
}

function clipEffectiveDurationS(c: ClipItem): number {
  const segs = c.splice_edit?.enabled ? c.splice_edit.segments.filter((s) => s.enabled) : [];
  if (segs.length > 0) return segs.reduce((a, s) => a + Math.max(0, s.end_s - s.start_s), 0);
  return Math.max(0, c.end_s - c.start_s);
}

function hasCleanCutCardFor(m: ProjectManifest | null): boolean {
  if (!m) return false;
  const t = getTasks(m);
  const cc = m.clean_cut;
  const legacyBoth = Boolean(cc?.scanned_at && !cc?.ads_scanned_at && !cc?.political_scanned_at);
  const anyScanned = Boolean(cc?.ads_scanned_at || cc?.political_scanned_at || legacyBoth);
  return Boolean(
    (m.cut_segments || []).length > 0 ||
      Boolean(cc?.output_file) ||
      Boolean(cc?.global_replace_enabled) ||
      (!t.clip && anyScanned) ||
      Boolean(m.crop?.enabled) ||
      Boolean(m.blur_mask?.enabled && m.blur_mask.regions?.some((r) => r.enabled)) ||
      Boolean(m.splice_edit?.enabled && m.splice_edit.segments?.some((s) => s.enabled))
  );
}

function pickDefaultSelectedId(m: ProjectManifest): string | null {
  if (m.remix.items.length > 0) return "REMIX";
  if (m.clips.length > 0) return m.clips[0].clip_id;
  if (hasRemixCardFor(m)) return "REMIX";
  if (hasCompilationCardFor(m)) return "COMPILATION";
  if (hasCleanCutCardFor(m)) return "CLEAN_CUT";
  return null;
}

function reconcileSelectedId(prev: string | null, m: ProjectManifest): string | null {
  if (prev === "REMIX" && hasRemixCardFor(m)) return prev;
  if (prev === "COMPILATION" && hasCompilationCardFor(m)) return prev;
  if (prev === "CLEAN_CUT" && hasCleanCutCardFor(m)) return prev;
  if (prev && m.clips.some((c) => c.clip_id === prev)) return prev;
  return pickDefaultSelectedId(m);
}

export default function App() {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [inputPath, setInputPath] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [manifest, setManifest] = useState<ProjectManifest | null>(null);
  const [jobRunning, setJobRunning] = useState(false);
  const [jobCancelling, setJobCancelling] = useState(false);
  const [jobStages, setJobStages] = useState<string[]>([]);
  const [publishJobs, setPublishJobs] = useState<PublishJobInfo[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [singleRendering, setSingleRendering] = useState(false);

  // Clean 2-column by default; right logs drawer hidden unless user opens it
  const [showLogs, setShowLogs] = useState(false);

  // Resizable panel dimensions (persisted to localStorage)
  const [leftPaneWidth, setLeftPaneWidth] = useState<number>(() => {
    try {
      const v = Number(window.localStorage.getItem("clipcut.leftPaneWidth"));
      return Number.isFinite(v) && v >= 220 && v <= 620 ? v : 285;
    } catch {
      return 285;
    }
  });
  const [bottomPaneHeight, setBottomPaneHeight] = useState<number>(() => {
    try {
      const v = Number(window.localStorage.getItem("clipcut.bottomPaneHeight"));
      return Number.isFinite(v) && v >= 160 && v <= 720 ? v : 380;
    } catch {
      return 380;
    }
  });
  const [resizingAxis, setResizingAxis] = useState<"col" | "row" | null>(null);
  const workbenchRef = useRef<HTMLElement | null>(null);
  const centerPaneRef = useRef<HTMLElement | null>(null);

  // Selection state: clip_id or "REMIX"
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [playMode, setPlayMode] = useState<"source" | "rendered">("source");
  const [loopClip, setLoopClip] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // Interactive visual edit session (crop + fixed-region blur compose seamlessly)
  const [visualEditing, setVisualEditing] = useState(false);
  const [drawTool, setDrawTool] = useState<"crop" | "blur">("crop");
  const [editPreviewCropped, setEditPreviewCropped] = useState(false);
  const [cropDraftDirty, setCropDraftDirty] = useState(false);
  const [blurDraftDirty, setBlurDraftDirty] = useState(false);

  // Interactive frame crop state
  const [cropEditScope, setCropEditScope] = useState<"project" | "clip">("project");
  const [cropDraft, setCropDraft] = useState<NormalizedCropRect>({ x: 0, y: 0, w: 1, h: 1 });
  const [cropPreviewOnly, setCropPreviewOnly] = useState(true);
  const [cropSaving, setCropSaving] = useState(false);

  // Interactive fixed-region blur mask state
  const [blurEditScope, setBlurEditScope] = useState<"project" | "clip">("project");
  const [blurDraftRegions, setBlurDraftRegions] = useState<BlurRegion[]>([]);
  const [selectedBlurId, setSelectedBlurId] = useState<string | null>(null);
  const [defaultBlurEffect, setDefaultBlurEffect] = useState<BlurEffectStyle>("frosted_light");
  const [defaultBlurStrength, setDefaultBlurStrength] = useState<number>(60);
  const [defaultBlurShape, setDefaultBlurShape] = useState<BlurShape>("rect");
  const [blurSaving, setBlurSaving] = useState(false);
  const [blurTracking, setBlurTracking] = useState(false);
  const [blurTrackMsg, setBlurTrackMsg] = useState<string | null>(null);
  const [candidateTargets, setCandidateTargets] = useState<DetectedTargetBox[]>([]);
  const [detectingTargets, setDetectingTargets] = useState(false);
  const [blurPickedIds, setBlurPickedIds] = useState<Record<string, boolean>>({});

  // Interactive direct splice-editing state (project / clip)
  const [spliceEditing, setSpliceEditing] = useState(false);
  const [spliceScope, setSpliceScope] = useState<"project" | "clip">("project");
  const [spliceDraftSegments, setSpliceDraftSegments] = useState<SpliceSegment[]>([]);
  const [spliceDraftDirty, setSpliceDraftDirty] = useState(false);
  const [spliceSaving, setSpliceSaving] = useState(false);
  const [spliceInstructBusy, setSpliceInstructBusy] = useState(false);
  const [spliceInstructMsg, setSpliceInstructMsg] = useState("");
  const [spliceFitNonce, setSpliceFitNonce] = useState(0);
  const pendingTopicRemixRef = useRef(false);
  const [previewSpliceOrder, setPreviewSpliceOrder] = useState(true);
  const [focusWideCanvas, setFocusWideCanvas] = useState(false);
  const activeSpliceSegIdxRef = useRef<number>(0);

  // Right pane logs state (loaded only when opened / job running)
  const [rightTab, setRightTab] = useState<"receipts" | "topics" | "logs">("receipts");
  const [stageFilter, setStageFilter] = useState<string>("");
  const [receipts, setReceipts] = useState<Receipt[]>([]);
  const [pipelineLog, setPipelineLog] = useState<string[]>([]);

  // Dialog refs
  const [scanCandidates, setScanCandidates] = useState<ScanResult | null>(null);
  const pickerDialogRef = useRef<HTMLDialogElement | null>(null);
  const settingsDialogRef = useRef<HTMLDialogElement | null>(null);
  const configDialogRef = useRef<HTMLDialogElement | null>(null);
  const publishDialogRef = useRef<HTMLDialogElement | null>(null);
  const batchPublishDialogRef = useRef<HTMLDialogElement | null>(null);
  const replanDialogRef = useRef<HTMLDialogElement | null>(null);
  const policyDialogRef = useRef<HTMLDialogElement | null>(null);
  const metadataDialogRef = useRef<HTMLDialogElement | null>(null);
  const clipDesensDialogRef = useRef<HTMLDialogElement | null>(null);
  const [clipDesensSelectedIds, setClipDesensSelectedIds] = useState<string[]>([]);
  const [clipDesensSens, setClipDesensSens] = useState<"strict" | "balanced" | "loose">("strict");
  const [clipDesensAction, setClipDesensAction] = useState<PoliticalAction>("delete");
  const [clipDesensNotice, setClipDesensNotice] = useState<string | null>(null);
  const [clipDesensSubmitting, setClipDesensSubmitting] = useState(false);
  const [metaChannelDraft, setMetaChannelDraft] = useState("");
  const [metaGuestDraft, setMetaGuestDraft] = useState("");
  const [metaDateDraft, setMetaDateDraft] = useState("");
  const [metaSaving, setMetaSaving] = useState(false);
  const [metaExtracting, setMetaExtracting] = useState(false);
  const [replanAssets, setReplanAssets] = useState<RenderedAssetsInfo | null>(null);
  const [projectAssets, setProjectAssets] = useState<RenderedAssetsInfo | null>(null);
  const [canMask, setCanMask] = useState(true);
  const [substituteBlockReasons, setSubstituteBlockReasons] = useState<Record<string, string>>({});
  const [effectiveTermSubs, setEffectiveTermSubs] = useState<TermSubstitutionRule[] | null>(null);
  const [newSubSrcZh, setNewSubSrcZh] = useState("");
  const [newSubDstZh, setNewSubDstZh] = useState("");
  const [newSubSrcEn, setNewSubSrcEn] = useState("");
  const [newSubDstEn, setNewSubDstEn] = useState("");
  const [newDefSubSrcZh, setNewDefSubSrcZh] = useState("");
  const [newDefSubDstZh, setNewDefSubDstZh] = useState("");
  const [newDefSubSrcEn, setNewDefSubSrcEn] = useState("");
  const [newDefSubDstEn, setNewDefSubDstEn] = useState("");
  const [speakerInput, setSpeakerInput] = useState("");
  const [speakerMinSec, setSpeakerMinSec] = useState(20);
  const [speakerApplying, setSpeakerApplying] = useState(false);
  const [topicQueryInput, setTopicQueryInput] = useState("");
  const [topicMinSec, setTopicMinSec] = useState(30);
  const [topicIncludeContext, setTopicIncludeContext] = useState(true);
  const [topicAutoSplice, setTopicAutoSplice] = useState(true);
  const [topicApplying, setTopicApplying] = useState(false);
  const [replanForceSignals, setReplanForceSignals] = useState(false);
  const [replanSubmitting, setReplanSubmitting] = useState(false);

  // Political sensitivity policy profiles & editing draft
  const [contentFilterCfg, setContentFilterCfg] = useState<ContentFilterConfig | null>(null);
  const [navCfg, setNavCfg] = useState<NavigationConfig>({
    style: "top_nav",
    remix_style: "top_nav",
    compilation_style: "top_nav",
    screen_layout: "portrait",
    color_scheme: "tiffany",
    custom_accent: "#0ABAB5",
    progress_bar: "global",
  });
  const [policyDraft, setPolicyDraft] = useState<ContentFilterConfig | null>(null);
  const [policyTab, setPolicyTab] = useState<"strict" | "balanced" | "loose">("strict");
  const [policySaving, setPolicySaving] = useState(false);
  const [extractingPreciseTerms, setExtractingPreciseTerms] = useState(false);

  // Settings & YAML state
  const [yamlText, setYamlText] = useState("");
  const [yamlSaving, setYamlSaving] = useState(false);
  const [modelCatalog, setModelCatalog] = useState<{
    text: { provider: string; model: string; label: string }[];
    multimodal: { provider: string; model: string; label: string }[];
  }>({ text: [], multimodal: [] });
  const [textModelSpec, setTextModelSpec] = useState("dashscope:qwen3.8-max");
  const [mmModelSpec, setMmModelSpec] = useState("dashscope:qwen3.5-omni-plus");

  // Inline drafts for selected item title + cover title
  const [titleDraft, setTitleDraft] = useState("");
  const [coverTitleDraft, setCoverTitleDraft] = useState("");
  const [remixPromptDraft, setRemixPromptDraft] = useState("");
  const [coverRefreshing, setCoverRefreshing] = useState(false);
  const [coverReuploading, setCoverReuploading] = useState(false);
  const [coverReuploadMsg, setCoverReuploadMsg] = useState<string | null>(null);
  const [coverNonce, setCoverNonce] = useState(0);
  const [clipTitleSuggesting, setClipTitleSuggesting] = useState(false);
  const [remixTitleSuggesting, setRemixTitleSuggesting] = useState(false);
  const [compTitleSuggesting, setCompTitleSuggesting] = useState(false);
  const [cleanCutTitleSuggesting, setCleanCutTitleSuggesting] = useState(false);
  const [subtitleDrafts, setSubtitleDrafts] = useState<Record<number, { zh: string; en: string }>>({});
  const [subtitleRepairSaving, setSubtitleRepairSaving] = useState(false);
  const [subtitleRepairFullBurn, setSubtitleRepairFullBurn] = useState(false);

  // Multi-platform publish dialog state
  const [platStatus, setPlatStatus] = useState<Record<string, PlatformStatus>>({});
  const [pubPlatforms, setPubPlatforms] = useState<Record<string, boolean>>({
    wechat: true,
    bilibili: false,
    xiaohongshu: false,
  });
  const [pubTitle, setPubTitle] = useState("");
  const [pubWechatTitle, setPubWechatTitle] = useState("");
  const [pubWechatShortening, setPubWechatShortening] = useState(false);
  const pubWechatDirtyRef = useRef(false);
  const pubWechatReqSeqRef = useRef(0);
  const [pubCoverTitle, setPubCoverTitle] = useState("");
  const [pubDesc, setPubDesc] = useState("");
  const [pubDescSuggesting, setPubDescSuggesting] = useState(false);
  const [pubTags, setPubTags] = useState("");
  const [pubPublic, setPubPublic] = useState(false);
  const [pubForceReupload, setPubForceReupload] = useState(true);
  const [pubCollection, setPubCollection] = useState("");
  const [pubCollectionNewMode, setPubCollectionNewMode] = useState(false);
  type LocalPublishDraft = PublishDraft & {
    source_sig?: string;
    base_title?: string;
    base_cover_title?: string;
  };
  const pubFormDraftsRef = useRef<Record<string, LocalPublishDraft>>({});
  const [wxCollections, setWxCollections] = useState<string[]>([]);
  const [wxCollectionsUpdatedAt, setWxCollectionsUpdatedAt] = useState<string | null>(null);
  const [wxCollectionsLoading, setWxCollectionsLoading] = useState(false);
  const [wxCollectionsError, setWxCollectionsError] = useState<string | null>(null);
  const [pubLoginNotice, setPubLoginNotice] = useState<string | null>(null);
  const [pubResettingKey, setPubResettingKey] = useState<string | null>(null);
  const [pubLoginWatchPlat, setPubLoginWatchPlat] = useState<string | null>(null);

  // Batch publish standalone clips dialog state
  const [batchPlatforms, setBatchPlatforms] = useState<Record<string, boolean>>({
    wechat: true,
    bilibili: false,
    xiaohongshu: false,
  });
  const [batchCollection, setBatchCollection] = useState("");
  const [batchCollectionNewMode, setBatchCollectionNewMode] = useState(false);
  const [batchPublic, setBatchPublic] = useState(false);
  const [batchSkipPublished, setBatchSkipPublished] = useState(true);
  const [batchClipPick, setBatchClipPick] = useState<Record<string, boolean>>({});
  const [batchSubmitting, setBatchSubmitting] = useState(false);
  const [defaultPubPlatforms, setDefaultPubPlatformsState] = useState<Record<string, boolean> | null>(() =>
    loadDefaultPubPlatforms()
  );
  const [settingsTab, setSettingsTab] = useState<"desensitize" | "publish" | "nav" | "models" | "render">("desensitize");
  const [seamMode, setSeamMode] = useState<"hard" | "fade" | "dip">("fade");
  const [seamFadeMs, setSeamFadeMs] = useState(200);
  const [seamSaving, setSeamSaving] = useState(false);
  const [llmProviders, setLlmProviders] = useState<LLMProviders | null>(null);
  const [llmProviderDraft, setLlmProviderDraft] = useState<Record<string, Record<string, string>>>({});
  const [llmSecretVisible, setLlmSecretVisible] = useState<Record<string, boolean>>({});
  const [llmProviderSaving, setLlmProviderSaving] = useState<string | null>(null);
  const [llmProviderExpanded, setLlmProviderExpanded] = useState<Record<string, boolean>>({});
  const [customModelEdit, setCustomModelEdit] = useState<Record<string, { provider: string; value: string }>>({});
  const [llmTesting, setLlmTesting] = useState<string | null>(null);
  const [llmTestResult, setLlmTestResult] = useState<Record<string, string>>({});
  const [providerModels, setProviderModels] = useState<Record<string, { models: string[]; source: string }>>({});

  function updateDefaultPubPlatforms(next: Record<string, boolean>) {
    setDefaultPubPlatformsState(next);
    persistDefaultPubPlatforms(next);
  }

  async function handleSaveLLMProvider(provider: string) {
    const draft = llmProviderDraft[provider] || {};
    const payload: Parameters<typeof api.saveLLMProvider>[0] = { provider };
    Object.entries(draft).forEach(([field, value]) => {
      if (value.trim()) (payload as Record<string, string>)[field] = value.trim();
    });
    setLlmProviderSaving(provider);
    setErrorMsg(null);
    try {
      const res = await api.saveLLMProvider(payload);
      setLlmProviders(res);
      setLlmProviderDraft((prev) => ({ ...prev, [provider]: {} }));
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setLlmProviderSaving(null);
    }
  }

  async function handleClearLLMProviderField(provider: string, field: string) {
    setLlmProviderSaving(provider);
    setErrorMsg(null);
    try {
      setLlmProviders(await api.saveLLMProvider({ provider, [field]: "" }));
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setLlmProviderSaving(null);
    }
  }

  async function handleTestLLMProvider(provider: string) {
    const model = [textModelSpec, mmModelSpec]
      .map((spec) => splitModelSpec(spec))
      .find((s) => s.provider === provider)?.model;
    setLlmTesting(provider);
    setLlmTestResult((prev) => ({ ...prev, [provider]: "" }));
    try {
      const res = await api.testLLMProvider({ provider, model: model || undefined });
      setLlmTestResult((prev) => ({
        ...prev,
        [provider]: `连接正常 · ${res.model} · ${res.elapsed_ms} ms`,
      }));
    } catch (err) {
      setLlmTestResult((prev) => ({ ...prev, [provider]: String(err) }));
    } finally {
      setLlmTesting(null);
    }
  }

  async function loadProviderModels(provider: string, force = false) {
    if (!force && providerModels[provider]) return;
    try {
      const res = await api.listLLMProviderModels(provider);
      setProviderModels((prev) => ({ ...prev, [provider]: { models: res.models || [], source: res.source } }));
    } catch {
      // keep preset list when the provider cannot be queried
    }
  }

  useEffect(() => {
    if (settingsTab !== "models") return;
    const wanted = new Set<string>();
    [textModelSpec, mmModelSpec].forEach((spec) => {
      const p = splitModelSpec(spec).provider;
      if (p) wanted.add(p);
    });
    Object.values(customModelEdit).forEach((e) => wanted.add(e.provider));
    wanted.forEach((p) => void loadProviderModels(p));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settingsTab, textModelSpec, mmModelSpec, llmProviders, customModelEdit]);

  useEffect(() => {
    api
      .getModels()
      .then((res) => {
        setModelCatalog(res.catalog);
        setTextModelSpec(`${res.selected.text_provider}:${res.selected.text_model}`);
        setMmModelSpec(`${res.selected.multimodal_provider}:${res.selected.multimodal_model}`);
      })
      .catch(() => {});
    api
      .listProjects()
      .then((res) => {
        setProjects(res.projects);
        if (res.projects.length > 0 && !manifest) {
          loadProject(res.projects[0].project_id);
        }
      })
      .catch(() => {});
    api
      .getPublishStatus()
      .then((res) => {
        setPlatStatus(res.platforms);
        setDefaultPubPlatformsState((prev) => prev ?? resolvePubPlatforms(null, res.platforms));
      })
      .catch(() => {});
    api
      .getLLMProviders()
      .then((res) => setLlmProviders(res))
      .catch(() => {});
    api
      .getContentFilterConfig()
      .then((res) => setContentFilterCfg(res))
      .catch(() => {});
    api
      .getNavigationConfig()
      .then((res) => setNavCfg(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const c1 = bindOutsideClickDismiss(pickerDialogRef.current, () => setScanCandidates(null));
    const c2 = bindOutsideClickDismiss(settingsDialogRef.current, () => {});
    const c3 = bindOutsideClickDismiss(configDialogRef.current, () => {});
    const c4 = bindOutsideClickDismiss(publishDialogRef.current, () => {});
    const c5 = bindOutsideClickDismiss(replanDialogRef.current, () => setReplanAssets(null));
    const c6 = bindOutsideClickDismiss(policyDialogRef.current, () => {});
    const c7 = bindOutsideClickDismiss(batchPublishDialogRef.current, () => {});
    return () => {
      c1();
      c2();
      c3();
      c4();
      c5();
      c6();
      c7();
    };
  }, []);

  async function loadProject(projectId: string) {
    try {
      const data = await api.getProject(projectId);
      setManifest(data.manifest);
      setProjectAssets(data.assets ?? null);
      setCanMask(data.can_mask ?? true);
      setSubstituteBlockReasons(data.substitute_block_reasons ?? {});
      setEffectiveTermSubs(data.effective_term_substitutions ?? null);
      setSpeakerInput((data.manifest.clip_plan?.target_speakers || []).join(", "));
      setSpeakerMinSec(data.manifest.clip_plan?.speaker_min_seconds ?? 20);
      setTopicQueryInput(data.manifest.clip_plan?.topic_query || "");
      setTopicMinSec(data.manifest.clip_plan?.topic_min_seconds ?? 30);
      setTopicIncludeContext(data.manifest.clip_plan?.topic_include_context ?? true);
      setTopicAutoSplice(data.manifest.clip_plan?.topic_auto_splice ?? true);
      const running = Boolean(data.job?.running);
      setJobRunning(running);
      setJobCancelling(running && Boolean(data.job?.cancelling));
      setJobStages(running ? data.job?.stages || [] : []);
      setPublishJobs((data.publish_jobs || []).filter((j) => j.running));
      setBatchCollection("");
      if (data.job?.error) setErrorMsg(data.job.error);
      setSelectedId((prev) => reconcileSelectedId(prev, data.manifest));
      maybeAutoOpenRemixEditor(data.manifest);
      if (showLogs) {
        refreshReceipts(projectId, stageFilter);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function refreshReceipts(projectId: string, stage = "") {
    try {
      const r = await api.getReceipts(projectId, stage || undefined);
      setReceipts(r.receipts);
      setPipelineLog(r.pipeline_log);
    } catch {
      // ignore
    }
  }

  // Poll while pipeline or publish background job is running
  useEffect(() => {
    if (!manifest || (!jobRunning && publishJobs.length === 0)) return;
    const pid = manifest.project_id;
    const timer = window.setInterval(async () => {
      try {
        const data = await api.getProject(pid);
        setManifest(data.manifest);
        if (data.assets) setProjectAssets(data.assets);
        if (typeof data.can_mask === "boolean") setCanMask(data.can_mask);
        if (data.substitute_block_reasons) setSubstituteBlockReasons(data.substitute_block_reasons);
        if (data.effective_term_substitutions) setEffectiveTermSubs(data.effective_term_substitutions);
        if (showLogs) refreshReceipts(pid, stageFilter);
        setJobCancelling(Boolean(data.job?.cancelling));
        if (data.job?.stages) setJobStages(data.job.stages);
        const nextPubJobs = (data.publish_jobs || []).filter((j) => j.running);
        setPublishJobs(nextPubJobs);
        if (!data.job?.running && jobRunning) {
          setJobRunning(false);
          setJobCancelling(false);
          setJobStages([]);
          if (data.job?.error) setErrorMsg(data.job.error);
          setCoverNonce((n) => n + 1);
          setSelectedId((prev) => reconcileSelectedId(prev, data.manifest));
          api.listProjects().then((r) => setProjects(r.projects)).catch(() => {});
          if (pendingTopicRemixRef.current) {
            pendingTopicRemixRef.current = false;
            const rc = (data.manifest.clips || [])[0];
            if (data.manifest.clip_plan?.mode === "by_topic_remix" && rc && !data.job?.error) {
              openClipSpliceFocused(rc.clip_id, data.manifest);
            }
          }
        }
      } catch {
        // ignore transient errors
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [manifest?.project_id, jobRunning, publishJobs.length, stageFilter, showLogs]);

  useEffect(() => {
    setRemixPromptDraft(manifest?.remix?.custom_prompt || "");
  }, [manifest?.project_id, manifest?.remix?.custom_prompt]);

  useEffect(() => {
    if (!manifest) return;
    setSelectedId((prev) => reconcileSelectedId(prev, manifest));
  }, [
    manifest?.project_id,
    manifest?.clips.length,
    manifest?.remix.items.length,
    manifest?.remix_only_pool?.length,
    manifest?.remix.output_file,
    manifest?.compilation?.output_file,
    manifest?.cut_segments?.length,
    manifest?.clean_cut?.output_file,
    manifest?.crop?.enabled,
    manifest?.blur_mask?.enabled,
    manifest?.splice_edit?.enabled,
    manifest?.clean_cut?.enabled,
    selectedId,
  ]);

  useEffect(() => {
    if (manifest && showLogs) {
      refreshReceipts(manifest.project_id, stageFilter);
    }
  }, [stageFilter, showLogs]);

  const activeClip: ClipItem | null = useMemo(() => {
    if (!manifest || !selectedId || selectedId === "REMIX" || selectedId === "COMPILATION" || selectedId === "CLEAN_CUT") {
      return null;
    }
    return manifest.clips.find((c) => c.clip_id === selectedId) || null;
  }, [manifest, selectedId]);

  const currentUploadedPlatforms = useMemo(() => {
    if (!manifest || !selectedId) return [];
    let recs = manifest.remix.publish_records || [];
    if (selectedId === "COMPILATION") {
      recs = manifest.compilation?.publish_records || [];
    } else if (selectedId === "CLEAN_CUT") {
      recs = manifest.clean_cut?.publish_records || [];
    } else if (activeClip) {
      recs = activeClip.publish_records || [];
    } else if (selectedId !== "REMIX") {
      recs = [];
    }
    const seen = new Set<string>();
    const out: string[] = [];
    for (const r of recs) {
      if ((r.status === "draft" || r.status === "published") && !seen.has(r.platform)) {
        seen.add(r.platform);
        out.push(r.platform);
      }
    }
    return out;
  }, [manifest, selectedId, activeClip]);

  useEffect(() => {
    setCoverReuploadMsg(null);
    if (selectedId === "REMIX" && manifest) {
      setTitleDraft(manifest.remix.title || "");
      setCoverTitleDraft(manifest.remix.cover_title || "");
    } else if (selectedId === "COMPILATION" && manifest) {
      setTitleDraft(manifest.compilation?.title || "切片精选集");
      setCoverTitleDraft(manifest.compilation?.cover_title || "");
    } else if (selectedId === "CLEAN_CUT" && manifest) {
      const defTitle =
        manifest.clean_cut?.title ||
        `${manifest.metadata.original_theme_zh || manifest.metadata.original_title || "全片"}（净版）`;
      setTitleDraft(defTitle);
      setCoverTitleDraft(manifest.clean_cut?.cover_title || "");
    } else if (activeClip) {
      setTitleDraft(activeClip.title || "");
      setCoverTitleDraft(activeClip.cover_title || "");
    }
  }, [
    selectedId,
    activeClip?.clip_id,
    activeClip?.title,
    activeClip?.cover_title,
    manifest?.remix.title,
    manifest?.remix.cover_title,
    manifest?.compilation?.title,
    manifest?.compilation?.cover_title,
    manifest?.clean_cut?.title,
    manifest?.clean_cut?.cover_title,
  ]);

  useEffect(() => {
    if (!manifest || !activeClip) {
      setSubtitleDrafts({});
      return;
    }
    const entries = manifest.utterances
      .slice(activeClip.start_utt, activeClip.end_utt + 1)
      .map((u) => [u.id, { zh: u.zh || "", en: u.en || "" }] as const);
    setSubtitleDrafts(Object.fromEntries(entries));
  }, [manifest?.utterances, activeClip?.clip_id, activeClip?.start_utt, activeClip?.end_utt]);

  useEffect(() => {
    setVisualEditing(false);
    setEditPreviewCropped(false);
    setCropDraftDirty(false);
    setBlurDraftDirty(false);
    setCandidateTargets([]);
    setBlurTrackMsg(null);
    setBlurPickedIds({});
    setSpliceEditing(false);
    setSpliceDraftDirty(false);
    setFocusWideCanvas(false);
    activeSpliceSegIdxRef.current = 0;
  }, [manifest?.project_id, selectedId]);

  useEffect(() => {
    if (activeClip && playMode === "source" && videoRef.current) {
      videoRef.current.currentTime = activeClip.start_s;
    }
  }, [selectedId, activeClip?.clip_id]);

  const effectiveCrop = useMemo(
    () => resolveEffectiveCropFrontend(manifest, activeClip),
    [manifest?.crop, activeClip]
  );

  const effectiveBlurRegions = useMemo(
    () => resolveEffectiveBlurFrontend(manifest, activeClip),
    [manifest?.blur_mask, activeClip]
  );

  const liveCropForPreview = useMemo(() => {
    if (visualEditing || cropDraftDirty) {
      const s = sanitizeRect(cropDraft);
      return isFullFrameRect(s) ? null : s;
    }
    return effectiveCrop;
  }, [visualEditing, cropDraftDirty, cropDraft, effectiveCrop]);

  const liveBlursForPreview = useMemo(
    () =>
      (visualEditing || blurDraftDirty ? blurDraftRegions : effectiveBlurRegions).filter(
        (r) => r.enabled
      ),
    [visualEditing, blurDraftDirty, blurDraftRegions, effectiveBlurRegions]
  );

  const selectedBlurRegion = useMemo(
    () => blurDraftRegions.find((r) => r.region_id === selectedBlurId) || null,
    [blurDraftRegions, selectedBlurId]
  );

  const effectiveCropDims = useMemo(() => {
    if (!liveCropForPreview || !manifest) return null;
    return computeEvenOutputDims(
      liveCropForPreview,
      manifest.source.width || 1920,
      manifest.source.height || 1080
    );
  }, [liveCropForPreview, manifest?.source.width, manifest?.source.height]);

  function handleCropDraftChange(next: NormalizedCropRect) {
    setCropDraft(next);
    setCropDraftDirty(true);
  }

  function handleBlurDraftChange(next: BlurRegion[]) {
    setBlurDraftRegions(next);
    setBlurDraftDirty(true);
  }

  function makeSmoothOvalPolygon(box: NormalizedCropRect, n = 24): number[][] {
    const cx = box.x + box.w * 0.5;
    const cy = box.y + box.h * 0.5;
    const rx = box.w * 0.5;
    const ry = box.h * 0.5;
    return Array.from({ length: n }, (_, k) => {
      const ang = (Math.PI * 2 * k) / n;
      return [
        Math.round((cx + Math.cos(ang) * rx) * 10000) / 10000,
        Math.round((cy + Math.sin(ang) * ry) * 10000) / 10000,
      ];
    });
  }

  function makeDefaultBlurRegion(
    preset: "bottom" | "top_right" | "center",
    cropBase?: NormalizedCropRect | null
  ): BlurRegion {
    const id = `blur_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
    const base = cropBase !== undefined ? cropBase || { x: 0, y: 0, w: 1, h: 1 } : liveCropForPreview || { x: 0, y: 0, w: 1, h: 1 };
    const r =
      preset === "top_right"
        ? sanitizeRect(
            {
              x: base.x + base.w * 0.78,
              y: base.y + base.h * 0.04,
              w: base.w * 0.18,
              h: base.h * 0.1,
            },
            0.02
          )
        : preset === "center"
        ? sanitizeRect(
            {
              x: base.x + base.w * 0.35,
              y: base.y + base.h * 0.2,
              w: base.w * 0.3,
              h: base.h * 0.5,
            },
            0.02
          )
        : sanitizeRect(
            {
              x: base.x + base.w * 0.05,
              y: base.y + base.h * 0.8,
              w: base.w * 0.9,
              h: base.h * 0.16,
            },
            0.02
          );
    const shape: BlurShape =
      preset === "center"
        ? "ellipse"
        : defaultBlurShape === "polygon"
        ? "ellipse"
        : defaultBlurShape;
    return {
      region_id: id,
      enabled: true,
      ...r,
      effect: defaultBlurEffect,
      strength: defaultBlurStrength,
      shape,
      points: [],
      track_mode: "static",
      track_keyframes: [],
    };
  }

  function openVisualEditor(initialTool: "crop" | "blur", scopeOverride?: "project" | "clip") {
    if (!manifest) return;
    if (visualEditing && drawTool === initialTool && !scopeOverride) {
      handleCancelVisualEdits();
      return;
    }
    setSpliceEditing(false);
    setPlayMode("source");
    setDrawTool(initialTool);
    if (initialTool === "crop") {
      setEditPreviewCropped(false);
    }

    if (visualEditing) {
      return;
    }

    if (!cropDraftDirty) {
      const nextCropScope: "project" | "clip" =
        scopeOverride ||
        (activeClip?.crop_override?.mode === "custom" ? "clip" : "project");
      let initCrop: NormalizedCropRect = { x: 0, y: 0, w: 1, h: 1 };
      let seededDefaultCrop = false;
      if (nextCropScope === "clip" && activeClip?.crop_override?.mode === "custom") {
        initCrop = sanitizeRect(activeClip.crop_override);
      } else if (nextCropScope === "clip" && activeClip?.crop_override?.mode === "none") {
        initCrop = { x: 0, y: 0, w: 1, h: 1 };
      } else if (manifest.crop?.enabled) {
        initCrop = sanitizeRect(manifest.crop);
      } else if (initialTool === "crop") {
        initCrop = { x: 0, y: 0, w: 1, h: 0.85 };
        seededDefaultCrop = true;
      }
      setCropEditScope(nextCropScope);
      setCropDraft(initCrop);
      if (seededDefaultCrop) setCropDraftDirty(true);
    }

    if (!blurDraftDirty) {
      const nextBlurScope: "project" | "clip" =
        scopeOverride ||
        (activeClip?.blur_override?.mode === "custom" ? "clip" : "project");
      let initRegions: BlurRegion[] = [];
      if (nextBlurScope === "clip" && activeClip?.blur_override?.mode === "custom") {
        initRegions = (activeClip.blur_override.regions || []).map((r) => ({ ...r }));
      } else if (nextBlurScope === "clip" && activeClip?.blur_override?.mode === "none") {
        initRegions = [];
      } else if (manifest.blur_mask?.enabled && manifest.blur_mask.regions?.length) {
        initRegions = manifest.blur_mask.regions.map((r) => ({ ...r }));
      }
      setBlurEditScope(nextBlurScope);
      setBlurDraftRegions(initRegions);
      setSelectedBlurId(initRegions[0]?.region_id || null);
    }

    setEditPreviewCropped(false);
    setVisualEditing(true);
  }

  function handleBlurScopeChange(nextScope: "project" | "clip") {
    setBlurEditScope(nextScope);
    let nextRegions: BlurRegion[] = [];
    if (nextScope === "clip" && activeClip?.blur_override?.mode === "custom") {
      nextRegions = (activeClip.blur_override.regions || []).map((r) => ({ ...r }));
    } else if (manifest?.blur_mask?.enabled && manifest.blur_mask.regions?.length) {
      nextRegions = manifest.blur_mask.regions.map((r) => ({ ...r }));
    }
    setBlurDraftRegions(nextRegions);
    setSelectedBlurId(nextRegions[0]?.region_id || null);
    setBlurDraftDirty(true);
  }

  function handleAddBlurPreset(preset: "bottom" | "top_right" | "center") {
    const r = makeDefaultBlurRegion(preset, liveCropForPreview);
    setBlurDraftRegions((prev) => [...prev, r]);
    setSelectedBlurId(r.region_id);
    setBlurDraftDirty(true);
    setDrawTool("blur");
  }

  function handleUpdateSelectedBlur(patch: Partial<BlurRegion>) {
    if (patch.effect) setDefaultBlurEffect(patch.effect);
    if (typeof patch.strength === "number") setDefaultBlurStrength(patch.strength);
    if (patch.shape) setDefaultBlurShape(patch.shape);
    if (!selectedBlurId) return;
    setBlurDraftRegions((prev) =>
      prev.map((r) => (r.region_id === selectedBlurId ? { ...r, ...patch } : r))
    );
    setBlurDraftDirty(true);
  }

  function handleSetBlurShape(nextShape: BlurShape) {
    setDefaultBlurShape(nextShape);
    setDrawTool("blur");
    if (!selectedBlurId) return;
    const srcW = Math.max(16, manifest?.source.width || 1920);
    const srcH = Math.max(16, manifest?.source.height || 1080);
    setBlurDraftRegions((prev) =>
      prev.map((r) => {
        if (r.region_id !== selectedBlurId) return r;
        let nextBox = { x: r.x, y: r.y, w: r.w, h: r.h };
        let nextPts = r.points || [];
        if (nextShape === "circle") {
          const sidePx = Math.max(
            24,
            Math.min(r.w * srcW, r.h * srcH, srcW, srcH)
          );
          const cw = Math.max(0.02, Math.min(1, sidePx / srcW));
          const ch = Math.max(0.02, Math.min(1, sidePx / srcH));
          const cx = r.x + r.w * 0.5;
          const cy = r.y + r.h * 0.5;
          nextBox = sanitizeRect({ x: cx - cw * 0.5, y: cy - ch * 0.5, w: cw, h: ch }, 0.02);
        } else if (nextShape === "polygon" && nextPts.length < 3) {
          nextPts = makeSmoothOvalPolygon(nextBox, 24);
        }
        return { ...r, ...nextBox, shape: nextShape, points: nextPts };
      })
    );
    setBlurDraftDirty(true);
  }

  async function handleDetectFrameTargets(mode: "face" | "person") {
    if (!manifest) return;
    const t = Math.max(0, videoRef.current?.currentTime ?? activeClip?.start_s ?? 0);
    setDetectingTargets(true);
    setCandidateTargets([]);
    try {
      const res = await api.detectBlurTargets(manifest.project_id, { t, mode });
      setCandidateTargets(res.boxes || []);
      if (!res.boxes || res.boxes.length === 0) {
        setBlurTrackMsg(
          `当前帧未检测到${mode === "face" ? "人脸" : "人物"}，请拖动进度条到目标清晰帧后再点「识别当前帧目标」，或直接在画面手动框选目标`
        );
      } else {
        setBlurTrackMsg(
          `已在当前帧识别出 ${res.boxes.length} 个${
            mode === "face" ? "人脸" : "人物"
          }，请先在画面点击绿框选中要遮蔽的对象（也可手动微调框体），再点击「开始追踪」`
        );
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setDetectingTargets(false);
    }
  }

  function handlePickCandidateTarget(box: DetectedTargetBox) {
    const srcW = Math.max(16, manifest?.source.width || 1920);
    const srcH = Math.max(16, manifest?.source.height || 1080);
    const targetRegion = selectedBlurRegion;
    const rawShape: BlurShape =
      targetRegion?.shape || (defaultBlurShape === "polygon" ? "ellipse" : defaultBlurShape);
    const curMode: BlurTrackMode =
      targetRegion?.track_mode && targetRegion.track_mode !== "static"
        ? targetRegion.track_mode
        : "face";
    const shape: BlurShape =
      rawShape === "rect" && (curMode === "face" || curMode === "person") ? "ellipse" : rawShape;
    const avoidSubY =
      curMode === "person"
        ? targetRegion?.avoid_subtitle_y ?? 0.8
        : targetRegion?.avoid_subtitle_y ?? null;
    const padFactor = curMode === "person" ? 1.08 : 1.3;
    const cx = box.x + box.w * 0.5;
    const cy = box.y + box.h * 0.5;
    let nextBox: NormalizedCropRect;
    if (shape === "circle") {
      const sidePx = Math.max(
        24,
        Math.min(Math.max(box.w * srcW, box.h * srcH) * padFactor, srcW, srcH)
      );
      const cw = Math.max(0.02, Math.min(1, sidePx / srcW));
      const ch = Math.max(0.02, Math.min(1, sidePx / srcH));
      nextBox = sanitizeRect({ x: cx - cw * 0.5, y: cy - ch * 0.5, w: cw, h: ch }, 0.02);
    } else {
      const bw = Math.max(0.02, Math.min(1, box.w * padFactor));
      const bh = Math.max(0.02, Math.min(1, box.h * padFactor));
      nextBox = sanitizeRect({ x: cx - bw * 0.5, y: cy - bh * 0.5, w: bw, h: bh }, 0.02);
    }
    const nextPts: number[][] = shape === "polygon" ? makeSmoothOvalPolygon(nextBox, 24) : [];

    let pickedId = targetRegion?.region_id || "";
    if (targetRegion) {
      setBlurDraftRegions((prev) =>
        prev.map((r) =>
          r.region_id === targetRegion.region_id
            ? {
                ...r,
                ...nextBox,
                shape,
                points: nextPts,
                track_mode: curMode,
                track_anchor_t: null,
                track_keyframes: [],
                avoid_subtitle_y: avoidSubY,
              }
            : r
        )
      );
    } else {
      pickedId = `blur_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;
      const created: BlurRegion = {
        region_id: pickedId,
        enabled: true,
        ...nextBox,
        effect: defaultBlurEffect,
        strength: defaultBlurStrength,
        shape,
        points: nextPts,
        track_mode: curMode,
        track_keyframes: [],
        avoid_subtitle_y: avoidSubY,
      };
      setBlurDraftRegions((prev) => [...prev, created]);
      setSelectedBlurId(pickedId);
    }
    setBlurPickedIds((prev) => ({ ...prev, [pickedId]: true }));
    setCandidateTargets([]);
    setBlurDraftDirty(true);
    setBlurTrackMsg(`已选中「${box.label}」，请点击「开始追踪」生成动态轨迹`);
  }

  function handleSetBlurTrackMode(nextMode: BlurTrackMode) {
    setBlurTrackMsg(null);
    setCandidateTargets([]);
    if (!selectedBlurId) return;
    setBlurDraftRegions((prev) =>
      prev.map((r) => {
        if (r.region_id !== selectedBlurId) return r;
        if (nextMode === "static") {
          return { ...r, track_mode: "static", track_anchor_t: null, track_keyframes: [] };
        }
        const sameMode = r.track_mode === nextMode;
        const nextAvoidY =
          nextMode === "person" ? r.avoid_subtitle_y ?? 0.8 : r.avoid_subtitle_y ?? null;
        return {
          ...r,
          track_mode: nextMode,
          track_keyframes: sameMode ? r.track_keyframes || [] : [],
          avoid_subtitle_y: nextAvoidY,
        };
      })
    );
    setBlurDraftDirty(true);
    if (nextMode === "face" || nextMode === "person") {
      setBlurPickedIds((prev) => ({ ...prev, [selectedBlurId]: false }));
      void handleDetectFrameTargets(nextMode);
    } else if (nextMode === "object") {
      if (selectedBlurRegion?.track_mode !== "object") {
        setBlurPickedIds((prev) => ({ ...prev, [selectedBlurId]: false }));
      }
      setBlurTrackMsg("请在画面中大致框选/圈选要追踪的运动物体，然后再点击「开始追踪」");
    }
  }

  async function handleTrackSelectedBlur(modeOverride?: BlurTrackMode) {
    if (!manifest || !selectedBlurRegion) return;
    const rawMode =
      modeOverride ||
      (selectedBlurRegion.track_mode && selectedBlurRegion.track_mode !== "static"
        ? selectedBlurRegion.track_mode
        : "face");
    const effMode: BlurTrackMode =
      rawMode === "auto" || rawMode === "animal" ? "object" : rawMode;
    const anchorT = Math.max(0, videoRef.current?.currentTime ?? activeClip?.start_s ?? 0);
    setBlurTracking(true);
    setBlurTrackMsg(null);
    setCandidateTargets([]);
    setErrorMsg(null);
    try {
      const reqRegion: BlurRegion = {
        ...selectedBlurRegion,
        track_mode: effMode,
        track_keyframes: [],
      };
      const res = await api.trackBlurRegion(manifest.project_id, {
        region: reqRegion,
        anchor_t: anchorT,
        scope: blurEditScope,
        clip_id: activeClip?.clip_id || null,
      });
      setBlurDraftRegions((prev) =>
        prev.map((r) => (r.region_id === selectedBlurRegion.region_id ? res.region : r))
      );
      setBlurPickedIds((prev) => ({ ...prev, [selectedBlurRegion.region_id]: true }));
      setBlurDraftDirty(true);
      setBlurTrackMsg(
        `已完成「${blurTrackLabel(effMode)}」追踪：${res.keyframe_count} 个关键帧（${(
          res.elapsed_ms / 1000
        ).toFixed(1)}s）${
          res.detected_initial || effMode === "object"
            ? ""
            : " · 当前帧未匹配到检测框，已按手选框位置视觉追踪"
        }`
      );
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBlurTracking(false);
    }
  }

  function handleRemoveSelectedBlur() {
    if (!selectedBlurId) return;
    const next = blurDraftRegions.filter((r) => r.region_id !== selectedBlurId);
    setBlurDraftRegions(next);
    setSelectedBlurId(next[0]?.region_id || null);
    setBlurTrackMsg(null);
    setBlurDraftDirty(true);
  }

  async function handleApplyVisualEdits() {
    if (!manifest) return;
    const saveCrop = cropDraftDirty;
    const saveBlur = blurDraftDirty;
    if (!saveCrop && !saveBlur) {
      setVisualEditing(false);
      setEditPreviewCropped(false);
      setFocusWideCanvas(false);
      return;
    }
    setCropSaving(saveCrop);
    setBlurSaving(saveBlur);
    setErrorMsg(null);
    try {
      const rect = sanitizeRect(cropDraft);
      const cleanedBlurs = blurDraftRegions.map((r) => ({
        ...r,
        ...sanitizeRect(r, 0.02),
      }));
      let latestManifest = manifest;

      if (saveCrop && saveBlur && activeClip && cropEditScope === "clip" && blurEditScope === "clip") {
        const cropOv: ClipCropOverride = isFullFrameRect(rect)
          ? { mode: "none", x: 0, y: 0, w: 1, h: 1 }
          : { mode: "custom", ...rect };
        const blurOv: ClipBlurOverride = cleanedBlurs.some((r) => r.enabled)
          ? { mode: "custom", regions: cleanedBlurs }
          : { mode: "none", regions: [] };
        const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
          crop_override: cropOv,
          blur_override: blurOv,
        });
        latestManifest = res.manifest;
      } else {
        if (saveCrop) {
          if (cropEditScope === "clip" && activeClip) {
            const cropOv: ClipCropOverride = isFullFrameRect(rect)
              ? { mode: "none", x: 0, y: 0, w: 1, h: 1 }
              : { mode: "custom", ...rect };
            const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
              crop_override: cropOv,
            });
            latestManifest = res.manifest;
          } else {
            const res = await api.patchCrop(manifest.project_id, {
              enabled: !isFullFrameRect(rect),
              ...rect,
            });
            latestManifest = res.manifest;
          }
        }
        if (saveBlur) {
          if (blurEditScope === "clip" && activeClip) {
            const blurOv: ClipBlurOverride = cleanedBlurs.some((r) => r.enabled)
              ? { mode: "custom", regions: cleanedBlurs }
              : { mode: "none", regions: [] };
            const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
              blur_override: blurOv,
            });
            latestManifest = res.manifest;
          } else {
            const res = await api.patchBlurMask(manifest.project_id, {
              enabled: cleanedBlurs.some((r) => r.enabled),
              regions: cleanedBlurs,
            });
            latestManifest = res.manifest;
          }
        }
      }

      setManifest(latestManifest);
      if (latestManifest.clips.length === 0 && (latestManifest.crop?.enabled || latestManifest.blur_mask?.enabled)) {
        setSelectedId("CLEAN_CUT");
      }
      setCropDraftDirty(false);
      setBlurDraftDirty(false);
      setVisualEditing(false);
      setEditPreviewCropped(false);
      setFocusWideCanvas(false);
      setCandidateTargets([]);
      setBlurTrackMsg(null);
      setCropPreviewOnly(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCropSaving(false);
      setBlurSaving(false);
    }
  }

  function handleCancelVisualEdits() {
    setCropDraftDirty(false);
    setBlurDraftDirty(false);
    setVisualEditing(false);
    setEditPreviewCropped(false);
    setFocusWideCanvas(false);
    setCandidateTargets([]);
    setBlurTrackMsg(null);
    setBlurPickedIds({});
  }

  async function handleDisableBlurForScope() {
    if (!manifest) return;
    setBlurSaving(true);
    setErrorMsg(null);
    try {
      if (blurEditScope === "clip" && activeClip) {
        const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
          blur_override: { mode: "none", regions: [] },
        });
        setManifest(res.manifest);
      } else {
        const res = await api.patchBlurMask(manifest.project_id, { enabled: false });
        setManifest(res.manifest);
      }
      setBlurDraftRegions([]);
      setSelectedBlurId(null);
      setCandidateTargets([]);
      setBlurTrackMsg(null);
      setBlurPickedIds({});
      setBlurDraftDirty(false);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBlurSaving(false);
    }
  }

  async function handleInheritClipBlur() {
    if (!manifest || !activeClip) return;
    setBlurSaving(true);
    setErrorMsg(null);
    try {
      const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
        blur_override: { mode: "inherit", regions: [] },
      });
      setManifest(res.manifest);
      const nextBlurs = resolveEffectiveBlurFrontend(res.manifest, activeClip);
      setBlurDraftRegions(nextBlurs);
      setSelectedBlurId(nextBlurs[0]?.region_id || null);
      setBlurDraftDirty(false);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBlurSaving(false);
    }
  }

  function handleCropScopeChange(nextScope: "project" | "clip") {
    setCropEditScope(nextScope);
    if (nextScope === "clip" && activeClip?.crop_override?.mode === "custom") {
      setCropDraft(sanitizeRect(activeClip.crop_override));
    } else if (manifest?.crop?.enabled) {
      setCropDraft(sanitizeRect(manifest.crop));
    } else {
      setCropDraft({ x: 0, y: 0, w: 1, h: 1 });
    }
    setCropDraftDirty(true);
  }

  async function handleDisableCropForScope() {
    if (!manifest) return;
    setCropSaving(true);
    setErrorMsg(null);
    try {
      if (cropEditScope === "clip" && activeClip) {
        const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
          crop_override: { mode: "none", x: 0, y: 0, w: 1, h: 1 },
        });
        setManifest(res.manifest);
      } else {
        const res = await api.patchCrop(manifest.project_id, { enabled: false });
        setManifest(res.manifest);
      }
      setCropDraft({ x: 0, y: 0, w: 1, h: 1 });
      setCropDraftDirty(false);
      setEditPreviewCropped(false);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCropSaving(false);
    }
  }

  async function handleInheritClipCrop() {
    if (!manifest || !activeClip) return;
    setCropSaving(true);
    setErrorMsg(null);
    try {
      const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
        crop_override: { mode: "inherit", x: 0, y: 0, w: 1, h: 1 },
      });
      setManifest(res.manifest);
      const nextCrop = resolveEffectiveCropFrontend(res.manifest, activeClip);
      setCropDraft(nextCrop || { x: 0, y: 0, w: 1, h: 1 });
      setCropDraftDirty(false);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCropSaving(false);
    }
  }

  function getSourceDurationForManifest(m: ProjectManifest): number {
    const dur = Number(m.source.duration_s || 0);
    if (dur > 0) return dur;
    if (m.utterances.length > 0) return Number(m.utterances[m.utterances.length - 1].end_s || 0);
    return 0;
  }

  function buildInitialSpliceSegments(
    m: ProjectManifest,
    scope: "project" | "clip",
    clip: ClipItem | null
  ): SpliceSegment[] {
    if (scope === "clip" && clip) {
      if (clip.splice_edit?.enabled && clip.splice_edit.segments.length > 0) {
        return clip.splice_edit.segments.map((s) => ({ ...s }));
      }
      return [
        {
          seg_id: "s_01",
          start_s: Math.max(0, clip.start_s),
          end_s: Math.max(clip.start_s + 0.4, clip.end_s),
          enabled: true,
        },
      ];
    }
    if (m.splice_edit?.enabled && m.splice_edit.segments.length > 0) {
      return m.splice_edit.segments.map((s) => ({ ...s }));
    }
    const dur = Math.max(1, getSourceDurationForManifest(m));
    return [
      {
        seg_id: "s_01",
        start_s: 0,
        end_s: dur,
        enabled: true,
      },
    ];
  }

  const activeSpliceEnabledSegs: SpliceSegment[] = useMemo(() => {
    if (!manifest) return [];
    if (spliceEditing) {
      return spliceDraftSegments.filter((s) => s.enabled && s.end_s > s.start_s);
    }
    if (activeClip) {
      if (activeClip.splice_edit?.enabled) {
        return activeClip.splice_edit.segments.filter((s) => s.enabled && s.end_s > s.start_s);
      }
      return [];
    }
    if (selectedId === "CLEAN_CUT" && manifest.splice_edit?.enabled) {
      return manifest.splice_edit.segments.filter((s) => s.enabled && s.end_s > s.start_s);
    }
    return [];
  }, [manifest, spliceEditing, spliceDraftSegments, activeClip, selectedId]);

  const hasSavedSpliceForScope = useMemo(() => {
    if (!manifest) return false;
    if (spliceScope === "clip" && activeClip) {
      return Boolean(activeClip.splice_edit?.enabled && activeClip.splice_edit.segments.length > 0);
    }
    return Boolean(manifest.splice_edit?.enabled && manifest.splice_edit.segments.length > 0);
  }, [manifest, spliceScope, activeClip]);

  useEffect(() => {
    setSpliceInstructMsg("");
  }, [activeClip?.clip_id]);

  async function loadSeamConfig() {
    try {
      const res = await api.getSeamConfig();
      setSeamMode(res.seam_mode);
      setSeamFadeMs(res.seam_fade_ms);
    } catch {
      /* 读取失败时保留界面当前值 */
    }
  }

  function openSettingsDialog() {
    void loadSeamConfig();
    settingsDialogRef.current?.showModal();
  }

  async function handleSaveSeamConfig() {
    setSeamSaving(true);
    setErrorMsg(null);
    try {
      const res = await api.patchSeamConfig({ seam_mode: seamMode, seam_fade_ms: seamFadeMs });
      setSeamMode(res.seam_mode);
      setSeamFadeMs(res.seam_fade_ms);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSeamSaving(false);
    }
  }

  function openClipSpliceFocused(clipId: string, m?: ProjectManifest | null) {
    const src = m || manifest;
    if (!src) return;
    const clip = src.clips.find((c) => c.clip_id === clipId);
    if (!clip) return;
    setSelectedId(clipId);
    setVisualEditing(false);
    setEditPreviewCropped(false);
    setPlayMode("source");
    setSpliceInstructMsg("");
    const segs =
      clip.splice_edit?.enabled && clip.splice_edit.segments.length > 0
        ? clip.splice_edit.segments.map((s) => ({ ...s }))
        : [
            {
              seg_id: "s_01",
              start_s: Math.max(0, clip.start_s),
              end_s: Math.max(clip.start_s + 0.4, clip.end_s),
              enabled: true,
              label: "整段连续",
            },
          ];
    setSpliceScope("clip");
    setSpliceDraftSegments(segs);
    setSpliceDraftDirty(false);
    setSpliceEditing(true);
    setFocusWideCanvas(false);
    setSpliceFitNonce((n) => n + 1);
    activeSpliceSegIdxRef.current = 0;
  }

  function maybeAutoOpenRemixEditor(m: ProjectManifest | null) {
    // 混剪模式打开工程时直接落到选择时间轴上（尚未渲染过才自动开，避免打扰渲染后的查看）
    if (!m || m.clip_plan?.mode !== "by_topic_remix") return;
    const clips = m.clips || [];
    const clip = clips[0];
    if (clips.length !== 1 || !clip?.splice_edit?.enabled || clip.output_file) return;
    window.setTimeout(() => openClipSpliceFocused(clip.clip_id, m), 0);
  }

  function openSpliceEditor(scopeOverride?: "project" | "clip") {
    if (!manifest) return;
    setVisualEditing(false);
    setEditPreviewCropped(false);
    setPlayMode("source");
    setSpliceInstructMsg("");
    if (spliceEditing && !scopeOverride) {
      setSpliceEditing(false);
      setSpliceDraftDirty(false);
      setFocusWideCanvas(false);
      return;
    }
    const targetScope: "project" | "clip" = scopeOverride || (activeClip ? "clip" : "project");
    const initSegs = buildInitialSpliceSegments(manifest, targetScope, activeClip);
    setSpliceScope(targetScope);
    setSpliceDraftSegments(initSegs);
    setSpliceDraftDirty(false);
    setSpliceInstructMsg("");
    setSpliceEditing(true);
    activeSpliceSegIdxRef.current = 0;
    if (videoRef.current) {
      const first = initSegs.find((s) => s.enabled);
      if (first && (videoRef.current.currentTime < first.start_s || videoRef.current.currentTime > first.end_s)) {
        videoRef.current.currentTime = first.start_s;
      }
    }
  }

  function handleSpliceScopeChange(nextScope: "project" | "clip") {
    if (!manifest || nextScope === spliceScope) return;
    const initSegs = buildInitialSpliceSegments(manifest, nextScope, activeClip);
    setSpliceScope(nextScope);
    setSpliceDraftSegments(initSegs);
    setSpliceDraftDirty(false);
    setSpliceInstructMsg("");
    activeSpliceSegIdxRef.current = 0;
    const first = initSegs.find((s) => s.enabled);
    if (first && videoRef.current) {
      videoRef.current.currentTime = first.start_s;
    }
  }

  function handleSpliceDraftChange(nextSegs: SpliceSegment[]) {
    setSpliceDraftSegments(nextSegs);
    setSpliceDraftDirty(true);
  }

  function handleResetSpliceDraft() {
    if (!manifest) return;
    if (spliceScope === "clip" && activeClip) {
      setSpliceDraftSegments([
        {
          seg_id: "s_01",
          start_s: Math.max(0, activeClip.start_s),
          end_s: Math.max(activeClip.start_s + 0.4, activeClip.end_s),
          enabled: true,
        },
      ]);
    } else {
      const dur = Math.max(1, getSourceDurationForManifest(manifest));
      setSpliceDraftSegments([{ seg_id: "s_01", start_s: 0, end_s: dur, enabled: true }]);
    }
    setSpliceDraftDirty(true);
    activeSpliceSegIdxRef.current = 0;
  }

  async function handleSaveSplice(renderAfter = false) {
    if (!manifest) return;
    const enabledCount = spliceDraftSegments.filter((s) => s.enabled && s.end_s > s.start_s).length;
    if (enabledCount === 0) {
      setErrorMsg("至少保留 1 个有效剪接片段");
      return;
    }
    setSpliceSaving(true);
    setErrorMsg(null);
    try {
      let updatedManifest: ProjectManifest;
      if (spliceScope === "clip" && activeClip) {
        const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
          splice_edit: { enabled: true, segments: spliceDraftSegments },
        });
        updatedManifest = res.manifest;
      } else {
        const res = await api.patchSplice(manifest.project_id, {
          enabled: true,
          segments: spliceDraftSegments,
        });
        updatedManifest = res.manifest;
        if (updatedManifest.clips.length === 0 && updatedManifest.splice_edit?.enabled) {
          setSelectedId("CLEAN_CUT");
        }
      }
      setManifest(updatedManifest);
      setSpliceDraftDirty(false);
      setSpliceEditing(false);
      setFocusWideCanvas(false);
      if (renderAfter) {
        if (spliceScope === "clip" && activeClip) {
          await handleRenderSingleClip(activeClip.clip_id);
        } else {
          await handleRenderCleanCut(true);
        }
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSpliceSaving(false);
    }
  }

  async function handleClearSavedSplice() {
    if (!manifest) return;
    setSpliceSaving(true);
    setErrorMsg(null);
    try {
      if (spliceScope === "clip" && activeClip) {
        const res = await api.patchClip(manifest.project_id, activeClip.clip_id, {
          clear_splice: true,
        });
        setManifest(res.manifest);
        setSpliceDraftSegments([
          {
            seg_id: "s_01",
            start_s: Math.max(0, activeClip.start_s),
            end_s: Math.max(activeClip.start_s + 0.4, activeClip.end_s),
            enabled: true,
          },
        ]);
      } else {
        const res = await api.patchSplice(manifest.project_id, {
          enabled: false,
          segments: [],
        });
        setManifest(res.manifest);
        const dur = Math.max(1, getSourceDurationForManifest(res.manifest));
        setSpliceDraftSegments([{ seg_id: "s_01", start_s: 0, end_s: dur, enabled: true }]);
      }
      setSpliceDraftDirty(false);
      activeSpliceSegIdxRef.current = 0;
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSpliceSaving(false);
    }
  }

  async function handleSaveAsNewClipFromSplice(title: string) {
    if (!manifest) return;
    const enabledCount = spliceDraftSegments.filter((s) => s.enabled && s.end_s > s.start_s).length;
    if (enabledCount === 0) {
      setErrorMsg("至少保留 1 个有效剪接片段");
      return;
    }
    setSpliceSaving(true);
    setErrorMsg(null);
    try {
      const res = await api.createClipFromSplice(manifest.project_id, {
        title: title.trim(),
        segments: spliceDraftSegments,
        source_clip_id: spliceScope === "clip" && activeClip ? activeClip.clip_id : null,
      });
      setManifest(res.manifest);
      setSpliceDraftDirty(false);
      setSpliceEditing(false);
      setFocusWideCanvas(false);
      setSelectedId(res.clip.clip_id);
      setPlayMode("source");
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSpliceSaving(false);
    }
  }

  async function handleSpliceInstruct(instruction: string) {
    const text = instruction.trim();
    if (!manifest || !activeClip || !text || spliceInstructBusy) return;
    setSpliceInstructBusy(true);
    setSpliceInstructMsg("");
    setErrorMsg(null);
    try {
      const res = await api.instructClipSplice(manifest.project_id, activeClip.clip_id, text);
      setManifest(res.manifest);
      const updated = res.manifest.clips.find((c) => c.clip_id === activeClip.clip_id);
      if (updated) {
        const segs = updated.splice_edit?.enabled ? updated.splice_edit.segments : null;
        setSpliceDraftSegments(
          segs && segs.length > 0
            ? segs.map((s) => ({ ...s }))
            : [
                {
                  seg_id: "s_01",
                  start_s: Math.max(0, updated.start_s),
                  end_s: Math.max(updated.start_s + 0.4, updated.end_s),
                  enabled: true,
                  label: "整段连续",
                },
              ]
        );
      }
      setSpliceDraftDirty(false);
      activeSpliceSegIdxRef.current = 0;
      const kept = Number(res.kept_seconds || 0);
      const parts = res.changes.length > 0 ? res.changes : ["已按指令重排剪接段"];
      setSpliceInstructMsg(
        `成片 ${kept.toFixed(1)}s｜${parts.join("；")}${res.unresolved ? `｜${res.unresolved}` : ""}`
      );
    } catch (err) {
      const msg = (err as Error).message;
      setSpliceInstructMsg(`指令未生效：${msg}`);
      setErrorMsg(msg);
    } finally {
      setSpliceInstructBusy(false);
    }
  }

  function handlePlaySpliceFromStart() {
    const first = activeSpliceEnabledSegs[0];
    const v = videoRef.current;
    if (!first || !v) return;
    setPreviewSpliceOrder(true);
    activeSpliceSegIdxRef.current = 0;
    v.currentTime = first.start_s;
    v.play().catch(() => {});
  }

  function syncSplicePlayback(v: HTMLVideoElement) {
    if (
      playMode !== "source" ||
      !previewSpliceOrder ||
      activeSpliceEnabledSegs.length === 0 ||
      v.seeking
    ) {
      return false;
    }
    const segs = activeSpliceEnabledSegs;
    let idx = activeSpliceSegIdxRef.current;
    if (idx < 0 || idx >= segs.length) {
      idx = 0;
      activeSpliceSegIdxRef.current = 0;
    }
    let curSeg = segs[idx];
    const t = v.currentTime;

    if (t < curSeg.start_s - 0.15 || t > curSeg.end_s + 0.35) {
      const hitIdx = segs.findIndex((s) => t >= s.start_s - 0.08 && t < s.end_s - 0.04);
      if (hitIdx >= 0) {
        activeSpliceSegIdxRef.current = hitIdx;
        curSeg = segs[hitIdx];
      } else if (!v.paused) {
        const nextAfter = segs.findIndex((s) => s.start_s > t);
        if (nextAfter >= 0) {
          activeSpliceSegIdxRef.current = nextAfter;
          v.currentTime = segs[nextAfter].start_s;
          return true;
        }
        if (loopClip) {
          activeSpliceSegIdxRef.current = 0;
          v.currentTime = segs[0].start_s;
          return true;
        }
        v.pause();
        return true;
      } else {
        return false;
      }
    }

    if (!v.paused && t >= curSeg.end_s - 0.04) {
      if (idx + 1 < segs.length) {
        activeSpliceSegIdxRef.current = idx + 1;
        v.currentTime = segs[idx + 1].start_s;
        return true;
      }
      if (loopClip) {
        activeSpliceSegIdxRef.current = 0;
        v.currentTime = segs[0].start_s;
        return true;
      }
      v.pause();
      v.currentTime = curSeg.end_s;
      return true;
    }
    return false;
  }

  useEffect(() => {
    if (playMode !== "source" || !previewSpliceOrder || activeSpliceEnabledSegs.length === 0) {
      return;
    }
    let rafId = 0;
    const tick = () => {
      const v = videoRef.current;
      if (v && !v.paused) {
        setCurrentTime(v.currentTime);
        syncSplicePlayback(v);
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [playMode, previewSpliceOrder, activeSpliceEnabledSegs, loopClip]);

  function handleTimeUpdate() {
    const v = videoRef.current;
    if (!v) return;
    setCurrentTime(v.currentTime);
    if (syncSplicePlayback(v)) return;
    if (
      playMode === "source" &&
      loopClip &&
      activeClip &&
      activeSpliceEnabledSegs.length === 0 &&
      v.currentTime >= activeClip.end_s
    ) {
      v.currentTime = activeClip.start_s;
    }
  }

  function seekTo(sec: number, autoPlay = true) {
    const v = videoRef.current;
    if (!v) return;
    const targetT = Math.max(0, sec);
    if (activeSpliceEnabledSegs.length > 0) {
      const hitIdx = activeSpliceEnabledSegs.findIndex(
        (s) => targetT >= s.start_s - 0.05 && targetT <= s.end_s + 0.05
      );
      if (hitIdx >= 0) {
        activeSpliceSegIdxRef.current = hitIdx;
      }
    }
    v.currentTime = targetT;
    setCurrentTime(targetT);
    if (autoPlay) {
      v.play().catch(() => {});
    }
  }

  function clampLeftWidth(w: number): number {
    const totalW = workbenchRef.current?.clientWidth || window.innerWidth;
    const reserve = showLogs ? 780 : 440;
    const maxW = Math.min(620, Math.max(240, totalW - reserve));
    return Math.round(Math.max(220, Math.min(maxW, w)));
  }

  function clampBottomHeight(h: number): number {
    const totalH = centerPaneRef.current?.clientHeight || window.innerHeight - 120;
    const maxH = Math.max(180, totalH - 168);
    return Math.round(Math.max(160, Math.min(maxH, h)));
  }

  function persistLeftWidth(w: number) {
    try {
      window.localStorage.setItem("clipcut.leftPaneWidth", String(w));
    } catch {
      // ignore storage errors
    }
  }

  function persistBottomHeight(h: number) {
    try {
      window.localStorage.setItem("clipcut.bottomPaneHeight", String(h));
    } catch {
      // ignore storage errors
    }
  }

  useEffect(() => {
    const wb = workbenchRef.current;
    const cp = centerPaneRef.current;
    if (!wb && !cp) return;
    const clampOnResize = () => {
      setLeftPaneWidth((prev) => clampLeftWidth(prev));
      setBottomPaneHeight((prev) => clampBottomHeight(prev));
    };
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(clampOnResize) : null;
    if (ro) {
      if (wb) ro.observe(wb);
      if (cp) ro.observe(cp);
    } else {
      window.addEventListener("resize", clampOnResize);
    }
    return () => {
      if (ro) ro.disconnect();
      else window.removeEventListener("resize", clampOnResize);
    };
  }, [manifest?.project_id, showLogs]);

  function startLeftResize(e: ReactPointerEvent<HTMLDivElement>) {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    e.preventDefault();
    const handle = e.currentTarget;
    try {
      handle.setPointerCapture(e.pointerId);
    } catch {
      // synthetic pointer fallback
    }
    const startX = e.clientX;
    const startW = leftPaneWidth;
    let latestW = startW;
    setResizingAxis("col");

    const onMove = (ev: PointerEvent) => {
      latestW = clampLeftWidth(startW + (ev.clientX - startX));
      setLeftPaneWidth(latestW);
    };
    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      try {
        if (handle.hasPointerCapture(e.pointerId)) handle.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      setResizingAxis(null);
      persistLeftWidth(latestW);
    };
    const onUp = () => cleanup();
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }

  function startBottomResize(e: ReactPointerEvent<HTMLDivElement>) {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    e.preventDefault();
    const handle = e.currentTarget;
    try {
      handle.setPointerCapture(e.pointerId);
    } catch {
      // synthetic pointer fallback
    }
    const startY = e.clientY;
    const startH = bottomPaneHeight;
    let latestH = startH;
    setResizingAxis("row");

    const onMove = (ev: PointerEvent) => {
      // Dragging handle up (clientY decreases) grows the bottom panel
      latestH = clampBottomHeight(startH - (ev.clientY - startY));
      setBottomPaneHeight(latestH);
    };
    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      try {
        if (handle.hasPointerCapture(e.pointerId)) handle.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      setResizingAxis(null);
      persistBottomHeight(latestH);
    };
    const onUp = () => cleanup();
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }

  function handleLeftHandleKeyDown(e: ReactKeyboardEvent<HTMLDivElement>) {
    const step = e.shiftKey ? 40 : 16;
    let next: number | null = null;
    if (e.key === "ArrowLeft") next = clampLeftWidth(leftPaneWidth - step);
    else if (e.key === "ArrowRight") next = clampLeftWidth(leftPaneWidth + step);
    else if (e.key === "Home" || e.key === "Enter") next = clampLeftWidth(285);
    if (next !== null) {
      e.preventDefault();
      setLeftPaneWidth(next);
      persistLeftWidth(next);
    }
  }

  function handleBottomHandleKeyDown(e: ReactKeyboardEvent<HTMLDivElement>) {
    const step = e.shiftKey ? 40 : 16;
    let next: number | null = null;
    if (e.key === "ArrowUp") next = clampBottomHeight(bottomPaneHeight + step);
    else if (e.key === "ArrowDown") next = clampBottomHeight(bottomPaneHeight - step);
    else if (e.key === "Home" || e.key === "Enter") next = clampBottomHeight(380);
    if (next !== null) {
      e.preventDefault();
      setBottomPaneHeight(next);
      persistBottomHeight(next);
    }
  }

  async function handlePickPath(kind: "file" | "folder") {
    try {
      const res = await api.pickPath(kind);
      if (!res.cancelled && res.path) {
        setInputPath(res.path);
        await handleScanAndOpen(res.path);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleScanAndOpen(pathOverride?: string) {
    const target = (pathOverride ?? inputPath).trim();
    if (!target) return;
    setErrorMsg(null);
    try {
      const scan = await api.scan(target);
      if (scan.videos.length === 0) {
        setErrorMsg("未找到支持的视频文件 (.mp4/.mov/.mkv/.webm)");
        return;
      }
      if (scan.videos.length === 1) {
        await openCandidate(scan.videos[0]);
      } else {
        setScanCandidates(scan);
        pickerDialogRef.current?.showModal();
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function openCandidate(cand: VideoFileCandidate) {
    pickerDialogRef.current?.close();
    settingsDialogRef.current?.close();
    setScanCandidates(null);
    setErrorMsg(null);
    try {
      const res = await api.openProject({
        video_path: cand.path,
        subtitle_path: cand.suggested_subtitle,
        info_json_path: cand.suggested_info_json,
        source_url: sourceUrl.trim() || null,
      });
      setManifest(res.manifest);
      setProjectAssets(null);
      setSelectedId(pickDefaultSelectedId(res.manifest));
      setPlayMode("source");
      api.listProjects().then((r) => setProjects(r.projects)).catch(() => {});
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleRun(stages: string[], forceRender = false, renderTargets?: string[]) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      await api.runStages(manifest.project_id, stages, forceRender, renderTargets);
      setJobCancelling(false);
      setJobStages(stages);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleCancelJob() {
    if (!manifest || !jobRunning || jobCancelling) return;
    setErrorMsg(null);
    setJobCancelling(true);
    try {
      const res = await api.cancelJob(manifest.project_id);
      if (!res.cancelled) {
        setJobCancelling(false);
        const data = await api.getProject(manifest.project_id);
        setManifest(data.manifest);
        setJobRunning(Boolean(data.job?.running));
        if (!data.job?.running) setJobStages([]);
      }
    } catch (err) {
      setJobCancelling(false);
      setErrorMsg((err as Error).message);
    }
  }

  async function openReplanDialog() {
    if (!manifest || jobRunning) return;
    setErrorMsg(null);
    setReplanForceSignals(false);
    try {
      const assets = await api.getRenderedAssets(manifest.project_id);
      setReplanAssets(assets);
      setProjectAssets(assets);
      replanDialogRef.current?.showModal();
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleConfirmReplan(deleteRenderedFiles: boolean) {
    if (!manifest) return;
    setErrorMsg(null);
    setReplanSubmitting(true);
    try {
      const tasks = getTasks(manifest);
      const res = await api.replanStrategy(manifest.project_id, {
        delete_rendered_files: deleteRenderedFiles,
        force_signals: replanForceSignals,
        tasks,
      });
      replanDialogRef.current?.close();
      setReplanAssets(null);
      setProjectAssets(null);
      setManifest(res.manifest);
      setSelectedId(null);
      setPlayMode("source");
      clearProjectPublishFormDrafts(manifest.project_id);
      setJobCancelling(false);
      setJobStages(res.stages || []);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setReplanSubmitting(false);
    }
  }

  async function handlePatchTasks(patch: Partial<TaskSelection>) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.patchTasks(manifest.project_id, patch);
      setManifest(res.manifest);
      setSelectedId((prev) => reconcileSelectedId(prev, res.manifest));
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleRunTasks(includeRender: boolean) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.runTasks(manifest.project_id, { include_render: includeRender });
      if (res.started) {
        setJobCancelling(false);
        setJobStages(res.stages || []);
        setJobRunning(true);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handlePatchClip(
    clipId: string,
    patch: {
      enabled?: boolean;
      title?: string;
      cover_title?: string;
      start_utt?: number;
      end_utt?: number;
      desensitize_enabled?: boolean;
    }
  ) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      // Materialize independent Compilation clip_ids on legacy manifests before changing standalone clip flags
      if (patch.enabled !== undefined && manifest.compilation?.clip_ids == null) {
        const legacyIds = manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id);
        await api.patchCompilation(manifest.project_id, { clip_ids: legacyIds });
      }
      const res = await api.patchClip(manifest.project_id, clipId, patch);
      setManifest(res.manifest);
      if (patch.title !== undefined || patch.cover_title !== undefined) {
        const updatedClip = res.manifest.clips.find((c) => c.clip_id === clipId);
        if (updatedClip) {
          syncLocalPublishDraftTitles(
            manifest.project_id,
            clipId,
            patch.title !== undefined ? updatedClip.title : undefined,
            patch.cover_title !== undefined ? (updatedClip.cover_title || updatedClip.title) : (!updatedClip.cover_title ? updatedClip.title : undefined),
            updatedClip.title,
            updatedClip.cover_title || updatedClip.title
          );
        }
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleBatchClips(action: "enable_all" | "disable_all" | "top_n", n = 5) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      // Materialize independent Compilation clip_ids on legacy manifests so standalone batch toggles don't wipe Compilation
      if (manifest.compilation?.clip_ids == null) {
        const legacyIds = manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id);
        await api.patchCompilation(manifest.project_id, { clip_ids: legacyIds });
      }
      const res = await api.batchClips(manifest.project_id, action, n);
      setManifest(res.manifest);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleMoveClip(fromIdx: number, direction: -1 | 1) {
    if (!manifest) return;
    const toIdx = fromIdx + direction;
    if (toIdx < 0 || toIdx >= manifest.clips.length) return;
    const reordered = [...manifest.clips];
    const [moved] = reordered.splice(fromIdx, 1);
    reordered.splice(toIdx, 0, moved);
    const clipIds = reordered.map((c) => c.clip_id);
    try {
      const res = await api.reorderClips(manifest.project_id, clipIds);
      clearProjectPublishFormDrafts(manifest.project_id);
      setManifest(res.manifest);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleResetClipOrder() {
    if (!manifest) return;
    try {
      const res = await api.resetClipOrder(manifest.project_id);
      clearProjectPublishFormDrafts(manifest.project_id);
      setManifest(res.manifest);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleRenderSingleClip(clipId: string) {
    if (!manifest) return;
    setErrorMsg(null);
    setSingleRendering(true);
    try {
      const res = await api.renderClip(manifest.project_id, clipId, true);
      setManifest(res.manifest);
      setPlayMode("rendered");
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSingleRendering(false);
    }
  }

  function openMetadataDialog() {
    if (!manifest) return;
    setMetaChannelDraft(manifest.metadata.channel_zh || manifest.metadata.channel || "");
    setMetaGuestDraft(manifest.metadata.guest_zh || "");
    setMetaDateDraft(manifest.metadata.published_date || "");
    metadataDialogRef.current?.showModal();
  }

  async function handleSaveMetadata() {
    if (!manifest) return;
    setMetaSaving(true);
    setErrorMsg(null);
    try {
      const res = await api.patchMetadata(manifest.project_id, {
        channel_zh: metaChannelDraft.trim(),
        guest_zh: metaGuestDraft.trim(),
        published_date: metaDateDraft.trim(),
      });
      setManifest(res.manifest);
      metadataDialogRef.current?.close();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setMetaSaving(false);
    }
  }

  async function handleExtractMetadata(force = true) {
    if (!manifest) return;
    setMetaExtracting(true);
    setErrorMsg(null);
    try {
      const res = await api.extractMetadata(manifest.project_id, force);
      setManifest(res.manifest);
      setMetaChannelDraft(res.manifest.metadata.channel_zh || res.manifest.metadata.channel || "");
      setMetaGuestDraft(res.manifest.metadata.guest_zh || "");
      setMetaDateDraft(res.manifest.metadata.published_date || "");
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setMetaExtracting(false);
    }
  }

  async function handlePatchRemix(patch: Record<string, unknown>) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.patchRemix(manifest.project_id, patch);
      setManifest(res.manifest);
      if ("title" in patch || "cover_title" in patch) {
        const r = res.manifest.remix;
        syncLocalPublishDraftTitles(
          manifest.project_id,
          "remix",
          "title" in patch ? r.title : undefined,
          "cover_title" in patch ? (r.cover_title || r.title) : (!r.cover_title ? r.title : undefined),
          r.title,
          r.cover_title || r.title
        );
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handlePatchCompilation(patch: Record<string, unknown>) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.patchCompilation(manifest.project_id, patch);
      setManifest(res.manifest);
      if ("title" in patch || "cover_title" in patch) {
        const cmp = res.manifest.compilation;
        if (cmp) {
          syncLocalPublishDraftTitles(
            manifest.project_id,
            "compilation",
            "title" in patch ? cmp.title : undefined,
            "cover_title" in patch ? (cmp.cover_title || cmp.title) : (!cmp.cover_title ? cmp.title : undefined),
            cmp.title,
            cmp.cover_title || cmp.title
          );
        }
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleRenderRemix(force = true) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      await api.renderRemix(manifest.project_id, force);
      setJobCancelling(false);
      setJobStages(["render"]);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleRenderCompilation(force = true) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      await api.renderCompilation(manifest.project_id, force);
      setJobCancelling(false);
      setJobStages(["render"]);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleScanCleanCut() {
    if (!manifest) return;
    setErrorMsg(null);
    const t = getTasks(manifest);
    const scanAds = t.remove_ads || !t.desensitize;
    const scanPol = t.desensitize || !t.remove_ads;
    try {
      await api.scanCleanCut(manifest.project_id, {
        cut_ads: scanAds,
        cut_political_sensitive: scanPol,
        sensitivity: manifest.clean_cut?.sensitivity ?? "strict",
      });
      setJobCancelling(false);
      setJobStages(["clean_cut_scan"]);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  function openClipDesensDialog(preselectIds?: string[]) {
    if (!manifest) return;
    const initial =
      preselectIds && preselectIds.length > 0
        ? preselectIds
        : manifest.clips.some((c) => c.enabled)
          ? manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id)
          : activeClip
            ? [activeClip.clip_id]
            : manifest.clips.map((c) => c.clip_id);
    setClipDesensSelectedIds(initial);
    setClipDesensSens(manifest.clean_cut?.sensitivity ?? "strict");
    setClipDesensAction((manifest.clean_cut?.political_action as PoliticalAction) || "delete");
    setClipDesensNotice(null);
    clipDesensDialogRef.current?.showModal();
  }

  async function handleDesensitizeClips(
    clipIds: string[],
    opts?: { sensitivity?: string; political_action?: string; closeDialog?: boolean }
  ) {
    if (!manifest) return;
    const cleaned = Array.from(new Set(clipIds.map((x) => x.trim()).filter(Boolean)));
    if (cleaned.length === 0) {
      setClipDesensNotice("请至少选择 1 个切片");
      return;
    }
    setErrorMsg(null);
    setClipDesensNotice(null);
    setClipDesensSubmitting(true);
    try {
      const res = await api.desensitizeClips(manifest.project_id, {
        clip_ids: cleaned,
        sensitivity: opts?.sensitivity || manifest.clean_cut?.sensitivity || "strict",
        political_action: opts?.political_action || manifest.clean_cut?.political_action || "delete",
      });
      if (res.already_desensitized) {
        if (res.manifest) setManifest(res.manifest);
        setClipDesensNotice(res.message || "全片已完成脱敏，所有切片均已自动脱敏，无需重复扫描");
        return;
      }
      if (opts?.closeDialog) {
        clipDesensDialogRef.current?.close();
      }
      setJobCancelling(false);
      setJobStages(["clean_cut_scan"]);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setClipDesensSubmitting(false);
    }
  }

  async function handlePatchCleanCut(patch: Record<string, unknown>) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.patchCleanCut(manifest.project_id, patch);
      setManifest(res.manifest);
      if (res.substitute_block_reasons) setSubstituteBlockReasons(res.substitute_block_reasons);
      if (res.effective_term_substitutions) setEffectiveTermSubs(res.effective_term_substitutions);
      if ("title" in patch || "cover_title" in patch) {
        setCoverNonce((n) => n + 1);
        const cc = res.manifest.clean_cut;
        if (cc) {
          syncLocalPublishDraftTitles(
            manifest.project_id,
            "clean_cut",
            "title" in patch ? cc.title : undefined,
            "cover_title" in patch ? (cc.cover_title || cc.title) : (!cc.cover_title ? cc.title : undefined),
            cc.title,
            cc.cover_title || cc.title
          );
        }
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handlePatchClipPlan(patch: {
    mode?: "ai_auto" | "by_speaker" | "by_topic" | "by_topic_remix";
    target_speakers?: string[];
    speaker_min_seconds?: number;
    merge_same_speaker_gap_s?: number;
    exclude_filler_turns?: boolean;
    topic_query?: string;
    topic_min_seconds?: number;
    topic_include_context?: boolean;
    topic_auto_splice?: boolean;
  }) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.patchClipPlan(manifest.project_id, patch);
      setManifest(res.manifest);
      if (res.manifest.clip_plan) {
        setSpeakerInput((res.manifest.clip_plan.target_speakers || []).join(", "));
        setSpeakerMinSec(res.manifest.clip_plan.speaker_min_seconds ?? 20);
        setTopicQueryInput(res.manifest.clip_plan.topic_query || "");
        setTopicMinSec(res.manifest.clip_plan.topic_min_seconds ?? 30);
        setTopicIncludeContext(res.manifest.clip_plan.topic_include_context ?? true);
        setTopicAutoSplice(res.manifest.clip_plan.topic_auto_splice ?? true);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleApplyTopicPlan() {
    if (!manifest) return;
    const q = topicQueryInput.trim();
    if (!q) {
      setErrorMsg("请先输入需要围绕切片的主题条件");
      return;
    }
    setErrorMsg(null);
    setTopicApplying(true);
    const remixMode = manifest.clip_plan?.mode === "by_topic_remix";
    if (remixMode) pendingTopicRemixRef.current = true;
    try {
      const res = await api.applyTopicPlan(manifest.project_id, {
        topic_query: q,
        topic_min_seconds: Math.max(10, Number(topicMinSec) || 30),
        topic_include_context: topicIncludeContext,
        topic_auto_splice: topicAutoSplice,
        topic_remix: remixMode,
        text_model: textModelSpec,
      });
      setManifest(res.manifest);
      clearProjectPublishFormDrafts(manifest.project_id);
      if (res.started) {
        setJobCancelling(false);
        setJobStages(res.stages || ["analyze", "verify_and_plan"]);
        setJobRunning(true);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setTopicApplying(false);
    }
  }

  async function handleDetectSpeakers(force = false) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      await api.detectSpeakers(manifest.project_id, { force, text_model: textModelSpec });
      setJobCancelling(false);
      setJobStages(["analyze"]);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleApplySpeakerPlan(overrideSpeakers?: string[], forceDetect = false) {
    if (!manifest) return;
    setErrorMsg(null);
    setSpeakerApplying(true);
    try {
      const targets =
        overrideSpeakers !== undefined
          ? overrideSpeakers
          : speakerInput
              .split(/[,，、]/)
              .map((s) => s.trim())
              .filter(Boolean);
      const res = await api.applySpeakerPlan(manifest.project_id, {
        target_speakers: targets,
        speaker_min_seconds: Math.max(5, Number(speakerMinSec) || 20),
        force_detect: forceDetect,
        text_model: textModelSpec,
      });
      setManifest(res.manifest);
      clearProjectPublishFormDrafts(manifest.project_id);
      setSpeakerInput((res.manifest.clip_plan?.target_speakers || []).join(", "));
      if (res.started) {
        setJobCancelling(false);
        setJobStages(["analyze", "verify_and_plan"]);
        setJobRunning(true);
      } else {
        setSelectedId((prev) => reconcileSelectedId(prev, res.manifest));
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSpeakerApplying(false);
    }
  }

  async function handleRenderCleanCut(force = true) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      await api.renderCleanCut(manifest.project_id, force);
      setJobCancelling(false);
      setJobStages(["render"]);
      setJobRunning(true);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleSuggestClipTitle(clipId: string) {
    if (!manifest) return;
    setErrorMsg(null);
    setClipTitleSuggesting(true);
    try {
      const res = await api.suggestClipTitle(manifest.project_id, clipId);
      setManifest(res.manifest);
      const updatedClip = res.manifest.clips.find((c) => c.clip_id === clipId);
      const nextT = res.title || updatedClip?.title || "";
      if (activeClip?.clip_id === clipId) {
        setTitleDraft(nextT);
      }
      if (updatedClip) {
        syncLocalPublishDraftTitles(
          manifest.project_id,
          clipId,
          updatedClip.title,
          updatedClip.cover_title || updatedClip.title,
          updatedClip.title,
          updatedClip.cover_title || updatedClip.title
        );
      }
      setCoverNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setClipTitleSuggesting(false);
    }
  }

  async function handleSuggestRemixTitle() {
    if (!manifest) return;
    setErrorMsg(null);
    setRemixTitleSuggesting(true);
    try {
      const res = await api.suggestRemixTitle(manifest.project_id);
      setManifest(res.manifest);
      const r = res.manifest.remix;
      const nextT = res.title || r.title || "高光混剪集锦";
      if (selectedId === "REMIX") {
        setTitleDraft(nextT);
      }
      syncLocalPublishDraftTitles(
        manifest.project_id,
        "remix",
        r.title,
        r.cover_title || r.title,
        r.title,
        r.cover_title || r.title
      );
      setCoverNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setRemixTitleSuggesting(false);
    }
  }

  async function handleSuggestCompilationTitle() {
    if (!manifest) return;
    setErrorMsg(null);
    setCompTitleSuggesting(true);
    try {
      const res = await api.suggestCompilationTitle(manifest.project_id);
      setManifest(res.manifest);
      const nextT = res.title || res.manifest.compilation?.title || "切片精选集";
      setTitleDraft(nextT);
      syncLocalPublishDraftTitles(
        manifest.project_id,
        "compilation",
        nextT,
        res.manifest.compilation?.cover_title || nextT,
        nextT,
        res.manifest.compilation?.cover_title || nextT
      );
      setCoverNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCompTitleSuggesting(false);
    }
  }

  async function handleSuggestCleanCutTitle() {
    if (!manifest) return;
    setErrorMsg(null);
    setCleanCutTitleSuggesting(true);
    try {
      const res = await api.suggestCleanCutTitle(manifest.project_id);
      setManifest(res.manifest);
      const nextT = res.title || res.manifest.clean_cut?.title || "全片（净版）";
      setTitleDraft(nextT);
      syncLocalPublishDraftTitles(
        manifest.project_id,
        "clean_cut",
        nextT,
        res.manifest.clean_cut?.cover_title || nextT,
        nextT,
        res.manifest.clean_cut?.cover_title || nextT
      );
      setCoverNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCleanCutTitleSuggesting(false);
    }
  }

  async function handleSaveCoverTitleAndRefresh() {
    if (!manifest || !selectedId) return;
    setErrorMsg(null);
    setCoverRefreshing(true);
    try {
      const nextText = coverTitleDraft.trim();
      if (selectedId === "REMIX") {
        const prevCt = (manifest.remix.cover_title || "").trim();
        const res = await api.patchRemix(manifest.project_id, { cover_title: nextText });
        if (!res.manifest.remix.cover_file || nextText === prevCt) {
          const r2 = await api.refreshCover(manifest.project_id, "remix");
          setManifest(r2.manifest);
        } else {
          setManifest(res.manifest);
        }
        syncLocalPublishDraftTitles(
          manifest.project_id,
          "remix",
          undefined,
          nextText || manifest.remix.title,
          undefined,
          nextText || manifest.remix.title
        );
      } else if (selectedId === "COMPILATION") {
        const prevCt = (manifest.compilation?.cover_title || "").trim();
        const res = await api.patchCompilation(manifest.project_id, { cover_title: nextText });
        if (!res.manifest.compilation?.cover_file || nextText === prevCt) {
          const r2 = await api.refreshCover(manifest.project_id, "compilation");
          setManifest(r2.manifest);
        } else {
          setManifest(res.manifest);
        }
        syncLocalPublishDraftTitles(
          manifest.project_id,
          "compilation",
          undefined,
          nextText || manifest.compilation?.title || "",
          undefined,
          nextText || manifest.compilation?.title || ""
        );
      } else if (selectedId === "CLEAN_CUT") {
        const prevCt = (manifest.clean_cut?.cover_title || "").trim();
        const res = await api.patchCleanCut(manifest.project_id, { cover_title: nextText });
        if (!res.manifest.clean_cut?.cover_file || nextText === prevCt) {
          const r2 = await api.refreshCover(manifest.project_id, "clean_cut");
          setManifest(r2.manifest);
        } else {
          setManifest(res.manifest);
        }
        syncLocalPublishDraftTitles(
          manifest.project_id,
          "clean_cut",
          undefined,
          nextText || manifest.clean_cut?.title || "",
          undefined,
          nextText || manifest.clean_cut?.title || ""
        );
      } else if (activeClip) {
        const prevCt = (activeClip.cover_title || "").trim();
        const res = await api.patchClip(manifest.project_id, activeClip.clip_id, { cover_title: nextText });
        if (!res.manifest.clips.find((c) => c.clip_id === activeClip.clip_id)?.cover_file || nextText === prevCt) {
          const r2 = await api.refreshCover(manifest.project_id, activeClip.clip_id);
          setManifest(r2.manifest);
        } else {
          setManifest(res.manifest);
        }
        syncLocalPublishDraftTitles(
          manifest.project_id,
          activeClip.clip_id,
          undefined,
          nextText || activeClip.title,
          undefined,
          nextText || activeClip.title
        );
      }
      setCoverNonce((n) => n + 1);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCoverRefreshing(false);
    }
  }

  async function handleReuploadCovers() {
    if (!manifest || !selectedId || currentUploadedPlatforms.length === 0) return;
    let target = "";
    if (selectedId === "REMIX") target = "remix";
    else if (selectedId === "COMPILATION") target = "compilation";
    else if (selectedId === "CLEAN_CUT") target = "clean_cut";
    else if (activeClip) target = activeClip.clip_id;
    if (!target) return;

    setErrorMsg(null);
    setCoverReuploadMsg(null);
    setCoverReuploading(true);
    try {
      const nextText = coverTitleDraft.trim();
      const res = await api.reuploadCovers(manifest.project_id, {
        target,
        cover_title: nextText || undefined,
      });
      setManifest(res.manifest);
      setCoverNonce((n) => n + 1);
      const summary = (res.results || []).map((r) => r.message).filter(Boolean).join("；");
      setCoverReuploadMsg(summary || "封面重传完成");
      if (showLogs) {
        refreshReceipts(manifest.project_id, stageFilter);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setCoverReuploading(false);
    }
  }

  function moveRemixItem(idx: number, delta: number) {
    if (!manifest) return;
    const sorted = [...manifest.remix.items].sort((a, b) => a.order - b.order);
    const targetIdx = idx + delta;
    if (targetIdx < 0 || targetIdx >= sorted.length) return;
    const tmp = sorted[idx];
    sorted[idx] = sorted[targetIdx];
    sorted[targetIdx] = tmp;
    const reordered = sorted.map((it, i) => ({ remix_id: it.remix_id, order: i + 1 }));
    handlePatchRemix({ items: reordered });
  }

  async function openEditorialConfig() {
    try {
      const res = await api.getEditorialYaml();
      setYamlText(res.raw_yaml);
      settingsDialogRef.current?.close();
      configDialogRef.current?.showModal();
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function openPolicyDialog() {
    setErrorMsg(null);
    try {
      const cfgData = await api.getContentFilterConfig();
      setContentFilterCfg(cfgData);
      setPolicyDraft(JSON.parse(JSON.stringify(cfgData)) as ContentFilterConfig);
      const activeKey = manifest?.clean_cut?.sensitivity;
      if (activeKey === "strict" || activeKey === "balanced" || activeKey === "loose") {
        setPolicyTab(activeKey);
      } else {
        setPolicyTab(cfgData.default_sensitivity || "strict");
      }
      settingsDialogRef.current?.close();
      policyDialogRef.current?.showModal();
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  function mutatePolicyProfile(
    key: "strict" | "balanced" | "loose",
    updater: (prev: PoliticalProfile) => PoliticalProfile
  ) {
    setPolicyDraft((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        political_profiles: {
          ...prev.political_profiles,
          [key]: updater(prev.political_profiles[key]),
        },
      };
    });
  }

  async function handleSavePolicyConfig() {
    if (!policyDraft) return;
    setPolicySaving(true);
    setErrorMsg(null);
    try {
      const saved = await api.saveContentFilterConfig(policyDraft);
      setContentFilterCfg({
        default_sensitivity: saved.default_sensitivity,
        default_political_action: saved.default_political_action,
        default_global_replace_enabled: saved.default_global_replace_enabled,
        term_substitutions: saved.term_substitutions,
        political_profiles: saved.political_profiles,
      });
      policyDialogRef.current?.close();
      if (manifest) {
        api
          .patchCleanCut(manifest.project_id, {})
          .then((r) => {
            setManifest(r.manifest);
            if (r.substitute_block_reasons) setSubstituteBlockReasons(r.substitute_block_reasons);
            if (r.effective_term_substitutions) setEffectiveTermSubs(r.effective_term_substitutions);
          })
          .catch(() => {});
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setPolicySaving(false);
    }
  }

  async function handleResetPolicyProfile(profileKey?: "strict" | "balanced" | "loose") {
    setPolicySaving(true);
    setErrorMsg(null);
    try {
      const res = await api.resetContentFilterConfig(profileKey);
      const nextCfg: ContentFilterConfig = {
        default_sensitivity: res.default_sensitivity,
        default_political_action: res.default_political_action,
        default_global_replace_enabled: res.default_global_replace_enabled,
        term_substitutions: res.term_substitutions,
        political_profiles: res.political_profiles,
      };
      setContentFilterCfg(nextCfg);
      setPolicyDraft(JSON.parse(JSON.stringify(nextCfg)) as ContentFilterConfig);
      if (manifest) {
        api
          .patchCleanCut(manifest.project_id, {})
          .then((r) => {
            setManifest(r.manifest);
            if (r.substitute_block_reasons) setSubstituteBlockReasons(r.substitute_block_reasons);
            if (r.effective_term_substitutions) setEffectiveTermSubs(r.effective_term_substitutions);
          })
          .catch(() => {});
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setPolicySaving(false);
    }
  }

  async function handleExtractPreciseTerms(force = false) {
    if (!manifest) return;
    setExtractingPreciseTerms(true);
    setErrorMsg(null);
    try {
      const res = await api.extractPreciseTerms(manifest.project_id, { force });
      setManifest(res.manifest);
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setExtractingPreciseTerms(false);
    }
  }

  async function handleChangeProjectPoliticalAction(nextAction: PoliticalAction) {
    if (!manifest) return;
    setErrorMsg(null);
    try {
      const res = await api.patchCleanCut(manifest.project_id, { political_action: nextAction });
      setManifest(res.manifest);
      if (res.substitute_block_reasons) setSubstituteBlockReasons(res.substitute_block_reasons);
      if (res.effective_term_substitutions) setEffectiveTermSubs(res.effective_term_substitutions);
      const missingCount = (res.manifest.cut_segments || []).filter(
        (s) =>
          s.kind === "political_sensitive" &&
          !s.precise_terms_extracted &&
          !(s.precise_terms_zh && s.precise_terms_zh.length > 0) &&
          !(s.precise_terms_en && s.precise_terms_en.length > 0)
      ).length;
      if (nextAction === "precise_mask" && missingCount > 0) {
        await handleExtractPreciseTerms(false);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleChangeDefaultPoliticalAction(nextAction: PoliticalAction) {
    setErrorMsg(null);
    try {
      const saved = await api.saveContentFilterConfig({ default_political_action: nextAction });
      setContentFilterCfg({
        default_sensitivity: saved.default_sensitivity,
        default_political_action: saved.default_political_action,
        default_global_replace_enabled: saved.default_global_replace_enabled,
        term_substitutions: saved.term_substitutions,
        political_profiles: saved.political_profiles,
      });
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleSaveDefaultTermSubs(nextRules: TermSubstitutionRule[]) {
    setErrorMsg(null);
    try {
      const saved = await api.saveContentFilterConfig({ term_substitutions: nextRules });
      setContentFilterCfg({
        default_sensitivity: saved.default_sensitivity,
        default_political_action: saved.default_political_action,
        default_global_replace_enabled: saved.default_global_replace_enabled,
        term_substitutions: saved.term_substitutions,
        political_profiles: saved.political_profiles,
      });
      if (manifest && manifest.clean_cut?.term_substitutions == null) {
        setEffectiveTermSubs(saved.term_substitutions ?? null);
      }
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleChangeDefaultSensitivity(nextSens: "strict" | "balanced" | "loose") {
    setErrorMsg(null);
    try {
      const saved = await api.saveContentFilterConfig({ default_sensitivity: nextSens });
      setContentFilterCfg({
        default_sensitivity: saved.default_sensitivity,
        default_political_action: saved.default_political_action,
        default_global_replace_enabled: saved.default_global_replace_enabled,
        term_substitutions: saved.term_substitutions,
        political_profiles: saved.political_profiles,
      });
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  async function handleModelChange(kind: "text" | "multimodal", spec: string) {
    setErrorMsg(null);
    if (kind === "text") {
      setTextModelSpec(spec);
      try {
        await api.saveModels({ text_model: spec });
      } catch (err) {
        setErrorMsg((err as Error).message);
      }
    } else {
      setMmModelSpec(spec);
      try {
        await api.saveModels({ multimodal_model: spec });
      } catch (err) {
        setErrorMsg((err as Error).message);
      }
    }
  }

  async function saveEditorialConfig() {
    setYamlSaving(true);
    try {
      await api.saveEditorialYaml(yamlText);
      configDialogRef.current?.close();
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setYamlSaving(false);
    }
  }

  function getPublishJobForTarget(target: string | null): PublishJobInfo | null {
    if (!target) return null;
    return publishJobs.find((j) => j.running && j.targets.includes(target)) || null;
  }

  const activeBatchPublishJob = useMemo(
    () => publishJobs.find((j) => j.running && j.kind === "batch") || null,
    [publishJobs]
  );

  async function handleCancelPublishJob(jobId: string) {
    if (!manifest || !jobId) return;
    setErrorMsg(null);
    setPublishJobs((prev) =>
      prev.map((j) => (j.job_id === jobId ? { ...j, cancelling: true } : j))
    );
    try {
      await api.cancelJob(manifest.project_id, { job_id: jobId });
      const data = await api.getProject(manifest.project_id);
      setManifest(data.manifest);
      setPublishJobs((data.publish_jobs || []).filter((j) => j.running));
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  function defaultCollectionName(m: ProjectManifest): string {
    const theme = (m.metadata.original_theme_zh || "").trim();
    const raw =
      theme ||
      (m.metadata.metadata_source !== "filename_fallback" ? (m.metadata.original_title || "").trim() : "");
    if (!raw) return "";
    const firstClause = raw.split(/[：:。；;，,]+/)[0].trim() || raw;
    return (firstClause.length > 10 ? firstClause.slice(0, 10) : firstClause).trim();
  }

  function getPublishTargetKey(selId: string | null): string | null {
    if (!selId) return null;
    if (selId === "REMIX") return "remix";
    if (selId === "COMPILATION") return "compilation";
    if (selId === "CLEAN_CUT") return "clean_cut";
    return selId;
  }

  function readAllLocalPubDrafts(): Record<string, LocalPublishDraft> {
    if (Object.keys(pubFormDraftsRef.current).length > 0) {
      return pubFormDraftsRef.current;
    }
    try {
      const raw = window.localStorage.getItem("clipcut:pub_drafts:v1");
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          pubFormDraftsRef.current = parsed as Record<string, LocalPublishDraft>;
        }
      }
    } catch {
      // ignore storage errors
    }
    return pubFormDraftsRef.current;
  }

  function writeAllLocalPubDrafts(nextMap: Record<string, LocalPublishDraft>) {
    const entries = Object.entries(nextMap);
    const trimmed =
      entries.length > 40
        ? Object.fromEntries(
            entries
              .sort((a, b) => String(b[1]?.updated_at || "").localeCompare(String(a[1]?.updated_at || "")))
              .slice(0, 40)
          )
        : nextMap;
    pubFormDraftsRef.current = trimmed;
    try {
      window.localStorage.setItem("clipcut:pub_drafts:v1", JSON.stringify(trimmed));
    } catch {
      // ignore storage quota errors
    }
  }

  function computePublishTargetSignature(m: ProjectManifest, selId: string): string {
    if (selId === "REMIX") {
      return `remix:${m.remix.items.map((x) => `${x.start_utt}-${x.end_utt}`).join(",")}`;
    }
    if (selId === "COMPILATION") {
      const ids = m.compilation?.clip_ids || m.clips.filter((c) => c.enabled).map((c) => c.clip_id);
      return `comp:${ids.join(",")}`;
    }
    if (selId === "CLEAN_CUT") {
      return `clean:${Math.round(m.source.duration_s || 0)}`;
    }
    const c = m.clips.find((x) => x.clip_id === selId);
    if (!c) return `clip:${selId}:none`;
    return `clip:${Math.round(c.start_s)}:${Math.round(c.end_s)}:${c.start_utt}:${c.end_utt}`;
  }

  function savePublishFormDraft(projectId: string, targetKey: string, draft: LocalPublishDraft) {
    const key = `${projectId}:${targetKey}`;
    const all = readAllLocalPubDrafts();
    writeAllLocalPubDrafts({
      ...all,
      [key]: { ...draft, updated_at: new Date().toISOString() },
    });
  }

  function loadPublishFormDraft(projectId: string, targetKey: string): LocalPublishDraft | null {
    const all = readAllLocalPubDrafts();
    return all[`${projectId}:${targetKey}`] || null;
  }

  function clearPublishFormDraft(projectId: string, targetKey: string) {
    const all = readAllLocalPubDrafts();
    const key = `${projectId}:${targetKey}`;
    if (key in all) {
      const next = { ...all };
      delete next[key];
      writeAllLocalPubDrafts(next);
    }
  }

  function clearProjectPublishFormDrafts(projectId: string) {
    const all = readAllLocalPubDrafts();
    const prefix = `${projectId}:`;
    let changed = false;
    const next: Record<string, LocalPublishDraft> = {};
    for (const [k, v] of Object.entries(all)) {
      if (k.startsWith(prefix)) {
        changed = true;
      } else {
        next[k] = v;
      }
    }
    if (changed) {
      writeAllLocalPubDrafts(next);
    }
  }

  function syncLocalPublishDraftTitles(
    projectId: string,
    targetKey: string,
    nextTitle?: string,
    nextCoverTitle?: string,
    nextBaseTitle?: string,
    nextBaseCoverTitle?: string
  ) {
    const existing = loadPublishFormDraft(projectId, targetKey);
    if (!existing) return;
    const updated: LocalPublishDraft = { ...existing };
    if (nextTitle !== undefined) {
      updated.title = nextTitle;
      updated.wechat_title = "";
    }
    if (nextCoverTitle !== undefined) {
      updated.cover_title = nextCoverTitle;
    }
    if (nextBaseTitle !== undefined) {
      updated.base_title = nextBaseTitle;
    }
    if (nextBaseCoverTitle !== undefined) {
      updated.base_cover_title = nextBaseCoverTitle;
    }
    savePublishFormDraft(projectId, targetKey, updated);
  }

  function getManifestPublishDraft(m: ProjectManifest, targetKey: string): PublishDraft | null {
    if (targetKey === "remix") return m.remix.publish_draft || null;
    if (targetKey === "compilation") return m.compilation?.publish_draft || null;
    if (targetKey === "clean_cut") return m.clean_cut?.publish_draft || null;
    return m.clips.find((c) => c.clip_id === targetKey)?.publish_draft || null;
  }

  function computeDefaultPublishForm(m: ProjectManifest, selId: string): {
    title: string;
    wechat_title: string;
    cover_title: string;
    desc: string;
    tags: string;
    collection: string;
    is_public: boolean;
  } {
    let title = "";
    let cover_title = "";
    let desc = "";
    let tags = "";
    if (selId === "REMIX") {
      const rmx = m.remix;
      title = (
        titleDraft.trim() ||
        rmx.title ||
        m.metadata.original_theme_zh ||
        rmx.cover_title ||
        "高光混剪"
      ).trim();
      cover_title = (coverTitleDraft.trim() || rmx.cover_title || title).trim();
      desc = buildDefaultRemixDesc(m);
      tags = [...(m.primary_topics || []), "AI", "深度访谈"].slice(0, 6).join(", ");
    } else if (selId === "COMPILATION") {
      const cmp = m.compilation;
      title = (titleDraft.trim() || cmp?.title || "切片精选集").trim();
      cover_title = (coverTitleDraft.trim() || cmp?.cover_title || title).trim();
      desc = buildDefaultCompilationDesc(m, compilationClips);
      tags = [...(m.primary_topics || []), "AI", "深度访谈", "合集"].slice(0, 6).join(", ");
    } else if (selId === "CLEAN_CUT") {
      const cc = m.clean_cut;
      const fallbackT = `${m.metadata.original_theme_zh || m.metadata.original_title || "全片"}（净版）`;
      title = (titleDraft.trim() || cc?.title || fallbackT).trim();
      cover_title = (coverTitleDraft.trim() || cc?.cover_title || title).trim();
      desc = buildDefaultCleanCutDesc(m);
      tags = [...(m.primary_topics || []), "AI", "深度访谈", "全片"].slice(0, 6).join(", ");
    } else {
      const clip = m.clips.find((c) => c.clip_id === selId) || activeClip;
      title = (titleDraft.trim() || clip?.title || clip?.cover_title || "").trim();
      cover_title = (coverTitleDraft.trim() || clip?.cover_title || title).trim();
      desc = (clip?.summary || clip?.reason || title).trim();
      tags = Array.from(
        new Set([...(m.primary_topics || []), ...(clip?.matched_hot_topics || []), "AI"])
      )
        .slice(0, 6)
        .join(", ");
    }
    return {
      title,
      wechat_title: smartShortenWechatTitleLocal(title),
      cover_title,
      desc,
      tags,
      collection: defaultCollectionName(m),
      is_public: false,
    };
  }

  function persistCurrentPubForm(patch: {
    title?: string;
    wechat_title?: string;
    cover_title?: string;
    desc?: string;
    tags?: string;
    collection?: string;
    is_public?: boolean;
  }) {
    if (!manifest || !selectedId) return;
    const tKey = getPublishTargetKey(selectedId);
    if (!tKey) return;
    const defaults = computeDefaultPublishForm(manifest, selectedId);
    const sourceSig = computePublishTargetSignature(manifest, selectedId);
    const rawTags = patch.tags !== undefined ? patch.tags : pubTags;
    const tagsArr = rawTags
      .split(/[,，、]/)
      .map((x) => x.trim())
      .filter(Boolean);
    savePublishFormDraft(manifest.project_id, tKey, {
      title: patch.title !== undefined ? patch.title : pubTitle,
      wechat_title: patch.wechat_title !== undefined ? patch.wechat_title : pubWechatTitle,
      cover_title: patch.cover_title !== undefined ? patch.cover_title : pubCoverTitle,
      desc: patch.desc !== undefined ? patch.desc : pubDesc,
      tags: tagsArr,
      collection: patch.collection !== undefined ? patch.collection : pubCollection,
      is_public: patch.is_public !== undefined ? patch.is_public : pubPublic,
      source_sig: sourceSig,
      base_title: defaults.title,
      base_cover_title: defaults.cover_title,
    });
  }

  const activePublishTarget = useMemo(() => {
    if (!selectedId) return null;
    if (selectedId === "REMIX") return "remix";
    if (selectedId === "COMPILATION") return "compilation";
    if (selectedId === "CLEAN_CUT") return "clean_cut";
    return activeClip?.clip_id || null;
  }, [selectedId, activeClip?.clip_id]);

  const activePublishJob = useMemo(
    () => getPublishJobForTarget(activePublishTarget),
    [publishJobs, activePublishTarget]
  );

  const activePublishRecords = useMemo(() => {
    if (!manifest || !activePublishTarget) return [] as PublishRecord[];
    if (activePublishTarget === "remix") return manifest.remix.publish_records || [];
    if (activePublishTarget === "compilation") return manifest.compilation?.publish_records || [];
    if (activePublishTarget === "clean_cut") return manifest.clean_cut?.publish_records || [];
    return activeClip?.publish_records || [];
  }, [manifest, activePublishTarget, activeClip]);

  async function handleRefreshPublishStatus() {
    try {
      const res = await api.getPublishStatus();
      setPlatStatus(res.platforms);
      return res.platforms;
    } catch {
      return null;
    }
  }

  async function loadWechatCollections(refresh = false, autoIfEmpty = false) {
    setWxCollectionsLoading(true);
    if (refresh) setWxCollectionsError(null);
    try {
      const res = await api.getWechatCollections(refresh);
      setWxCollections(res.collections || []);
      setWxCollectionsUpdatedAt(res.updated_at || null);
      setWxCollectionsError(res.error || null);
      if (autoIfEmpty && !refresh && (res.collections || []).length === 0 && res.logged_in && !res.busy) {
        const fresh = await api.getWechatCollections(true);
        setWxCollections(fresh.collections || []);
        setWxCollectionsUpdatedAt(fresh.updated_at || null);
        setWxCollectionsError(fresh.error || null);
      }
    } catch (err) {
      setWxCollectionsError((err as Error).message);
    } finally {
      setWxCollectionsLoading(false);
    }
  }

  function renderCollectionField(opts: {
    value: string;
    onChange: (next: string) => void;
    isNewMode: boolean;
    onNewModeChange: (next: boolean) => void;
    label: string;
    helperText: string;
    showCharCount?: boolean;
  }) {
    const trimmed = opts.value.trim();
    const matchedExisting = Boolean(trimmed) && wxCollections.includes(trimmed);
    const isNewActive = opts.isNewMode || (Boolean(trimmed) && !matchedExisting);
    const selectVal = isNewActive ? "__NEW__" : matchedExisting ? trimmed : "__NONE__";
    let syncHint = "";
    if (wxCollectionsLoading) {
      syncHint = "正在读取视频号合集…";
    } else if (wxCollectionsError) {
      syncHint = wxCollectionsError;
    } else if (wxCollections.length > 0) {
      const timePart = wxCollectionsUpdatedAt
        ? ` · ${new Date(wxCollectionsUpdatedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`
        : "";
      syncHint = `已同步 ${wxCollections.length} 个视频号合集${timePart}`;
    } else {
      syncHint = "暂无缓存合集，可点击右侧「刷新合集」从视频号读取，或选择「+ 新建合集」输入";
    }
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, color: "var(--text-1)", fontWeight: 600 }}>
            {opts.label}
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {opts.showCharCount && isNewActive && (
              <span style={{ fontSize: 11, color: trimmed.length > 10 ? "#fcd34d" : "var(--text-2)" }}>
                {trimmed.length} 字{trimmed.length > 10 ? "（视频号自动取前10字）" : ""}
              </span>
            )}
            <button
              type="button"
              className="sm"
              disabled={wxCollectionsLoading}
              onClick={() => void loadWechatCollections(true)}
              title="无头打开视频号创作者页读取当前已有合集列表"
            >
              {wxCollectionsLoading ? "读取中…" : "刷新视频号合集"}
            </button>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <select
            aria-label="选择视频号合集"
            style={{ flex: "0 0 auto", minWidth: 180 }}
            value={selectVal}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "__NONE__") {
                opts.onNewModeChange(false);
                opts.onChange("");
              } else if (v === "__NEW__") {
                opts.onNewModeChange(true);
                if (!trimmed || matchedExisting) {
                  opts.onChange("");
                }
              } else {
                opts.onNewModeChange(false);
                opts.onChange(v);
              }
            }}
          >
            <option value="__NONE__">不加入合集（留空）</option>
            {wxCollections.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
            <option value="__NEW__">+ 新建合集</option>
          </select>
          <input
            type="text"
            maxLength={30}
            disabled={!isNewActive}
            style={{
              flex: 1,
              minWidth: 0,
              opacity: isNewActive ? 1 : 0.55,
              cursor: isNewActive ? "text" : "not-allowed",
            }}
            placeholder={isNewActive ? "输入新合集名称（视频号限10字）" : "选择「+ 新建合集」后可输入"}
            value={isNewActive ? opts.value : ""}
            onChange={(e) => opts.onChange(e.target.value)}
          />
        </div>
        <span style={{ fontSize: 11, color: wxCollectionsError ? "#fca5a5" : "var(--text-2)" }}>
          {syncHint}
        </span>
        <span style={{ fontSize: 11, color: "var(--text-2)" }}>
          {opts.helperText}
        </span>
      </div>
    );
  }

  async function handleResetPublish(target: string, platform?: string, silent = false) {
    if (!manifest) return;
    const key = platform ? `${target}:${platform}` : `${target}:all`;
    setPubResettingKey(key);
    if (!silent) setErrorMsg(null);
    try {
      const res = await api.resetPublishRecords(manifest.project_id, {
        target,
        platform: platform ?? null,
        only_errors: !platform,
      });
      setManifest(res.manifest);
      if (res.removed.length > 0) {
        const names = res.removed.map((p) => PLAT_LABELS[p] || p).join("、");
        setPubLoginNotice(`已复位 ${names} 发布状态`);
      } else if (!silent) {
        setPubLoginNotice("当前无可复位的失败记录");
      }
    } catch (err) {
      if (!silent) {
        setErrorMsg((err as Error).message);
      }
    } finally {
      setPubResettingKey(null);
    }
  }

  useEffect(() => {
    if (!pubLoginWatchPlat) return;
    const watchPlat = pubLoginWatchPlat;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const res = await api.getPublishStatus();
        if (cancelled) return;
        setPlatStatus(res.platforms);
        const st = res.platforms[watchPlat];
        if (!st || st.login_running) return;
        setPubLoginWatchPlat(null);
        const platLabel = PLAT_LABELS[watchPlat] || watchPlat;
        if (st.login_returncode === 0) {
          setPubLoginNotice(`${platLabel} 扫码登录已完成`);
          if (
            manifest &&
            activePublishTarget &&
            !jobRunning &&
            !activePublishJob &&
            activePublishRecords.some((r) => r.platform === watchPlat && r.status === "error")
          ) {
            await handleResetPublish(activePublishTarget, watchPlat, true);
            setPubLoginNotice(`${platLabel} 扫码登录已完成，失败状态已自动复位`);
          }
        } else if (st.login_message) {
          setPubLoginNotice(st.login_message);
        }
      } catch {
        // ignore transient polling error
      }
    }, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [pubLoginWatchPlat, manifest?.project_id, activePublishTarget, jobRunning, activePublishJob, activePublishRecords]);

  async function triggerSmartShortenWechatTitle(
    sourceTitle: string,
    targetKey?: string,
    opts?: { onlyIfNotDirty?: boolean }
  ) {
    if (!manifest) return;
    const raw = sourceTitle.trim();
    if (!raw) {
      if (!opts?.onlyIfNotDirty) {
        setPubWechatTitle("");
        persistCurrentPubForm({ wechat_title: "" });
      }
      return;
    }
    const seq = ++pubWechatReqSeqRef.current;
    setPubWechatShortening(true);
    try {
      const res = await api.shortenWechatTitle(manifest.project_id, {
        title: raw,
        target: targetKey,
      });
      if (seq !== pubWechatReqSeqRef.current) return;
      if (opts?.onlyIfNotDirty && pubWechatDirtyRef.current) return;
      const nextWx = (res.wechat_title || smartShortenWechatTitleLocal(raw)).trim();
      if (!opts?.onlyIfNotDirty) {
        pubWechatDirtyRef.current = true;
      }
      setPubWechatTitle(nextWx);
      persistCurrentPubForm({ wechat_title: nextWx });
    } catch {
      if (seq !== pubWechatReqSeqRef.current) return;
      if (opts?.onlyIfNotDirty && pubWechatDirtyRef.current) return;
      const fallbackWx = smartShortenWechatTitleLocal(raw);
      setPubWechatTitle(fallbackWx);
      persistCurrentPubForm({ wechat_title: fallbackWx });
    } finally {
      if (seq === pubWechatReqSeqRef.current) {
        setPubWechatShortening(false);
      }
    }
  }

  async function openPublishModal(preselectPlatform?: string) {
    if (!manifest || !selectedId) return;
    const targetKey = getPublishTargetKey(selectedId);
    if (!targetKey) return;
    setErrorMsg(null);
    if (!pubLoginWatchPlat) setPubLoginNotice(null);
    if (preselectPlatform) {
      void handleRefreshPublishStatus();
      setPubPlatforms({
        wechat: preselectPlatform === "wechat",
        bilibili: preselectPlatform === "bilibili",
        xiaohongshu: preselectPlatform === "xiaohongshu",
      });
    } else {
      const fresh = await handleRefreshPublishStatus();
      setPubPlatforms(resolvePubPlatforms(defaultPubPlatforms, fresh || platStatus));
    }

    const defaults = computeDefaultPublishForm(manifest, selectedId);
    const currentSig = computePublishTargetSignature(manifest, selectedId);
    const rawLocal = loadPublishFormDraft(manifest.project_id, targetKey);
    let validLocal: LocalPublishDraft | null = null;
    if (rawLocal) {
      if (!rawLocal.source_sig || rawLocal.source_sig !== currentSig) {
        clearPublishFormDraft(manifest.project_id, targetKey);
      } else {
        validLocal = rawLocal;
      }
    }
    const manifestDraft = getManifestPublishDraft(manifest, targetKey);
    const saved = validLocal || manifestDraft;

    const titleChangedInMain = Boolean(
      validLocal && validLocal.base_title !== undefined && validLocal.base_title !== defaults.title
    );
    const coverChangedInMain = Boolean(
      (validLocal &&
        validLocal.base_cover_title !== undefined &&
        validLocal.base_cover_title !== defaults.cover_title) ||
        (coverTitleDraft.trim() && coverTitleDraft.trim() !== (saved?.cover_title || "").trim())
    );

    const initTitle = (titleChangedInMain ? defaults.title : saved?.title || defaults.title).trim();
    const savedWx = titleChangedInMain ? "" : (saved?.wechat_title || "").trim();
    setPubTitle(initTitle);
    if (savedWx) {
      pubWechatDirtyRef.current = true;
      setPubWechatTitle(savedWx);
    } else {
      pubWechatDirtyRef.current = false;
      setPubWechatTitle(smartShortenWechatTitleLocal(initTitle));
      if (initTitle.length > WECHAT_TITLE_MAX) {
        void triggerSmartShortenWechatTitle(initTitle, targetKey, { onlyIfNotDirty: true });
      }
    }
    const initCoverTitle = (
      coverChangedInMain || titleChangedInMain
        ? defaults.cover_title
        : saved?.cover_title || defaults.cover_title
    ).trim();
    setPubCoverTitle(initCoverTitle);
    setPubDesc(saved && typeof saved.desc === "string" && saved.desc.trim() ? saved.desc : defaults.desc);
    setPubTags(
      saved && Array.isArray(saved.tags)
        ? saved.tags.join(", ")
        : defaults.tags
    );
    setPubCollection(
      saved && typeof saved.collection === "string" ? saved.collection : defaults.collection
    );
    setPubCollectionNewMode(false);
    setPubPublic(saved ? Boolean(saved.is_public) : defaults.is_public);
    setPubForceReupload(true);
    void loadWechatCollections(false, true);
    publishDialogRef.current?.showModal();
  }

  function handleResetPublishFormToDefault() {
    if (!manifest || !selectedId) return;
    const targetKey = getPublishTargetKey(selectedId);
    if (!targetKey) return;
    clearPublishFormDraft(manifest.project_id, targetKey);
    const defaults = computeDefaultPublishForm(manifest, selectedId);
    pubWechatDirtyRef.current = false;
    setPubTitle(defaults.title);
    setPubWechatTitle(defaults.wechat_title);
    setPubCoverTitle(defaults.cover_title);
    setPubDesc(defaults.desc);
    setPubTags(defaults.tags);
    setPubCollection(defaults.collection);
    setPubCollectionNewMode(false);
    setPubPublic(defaults.is_public);
    if (defaults.title.length > WECHAT_TITLE_MAX) {
      void triggerSmartShortenWechatTitle(defaults.title, targetKey, { onlyIfNotDirty: true });
    }
  }

  async function handleSuggestPublishDesc() {
    if (!manifest || !activePublishTarget) return;
    setErrorMsg(null);
    setPubDescSuggesting(true);
    try {
      const res = await api.suggestPublishDesc(manifest.project_id, activePublishTarget);
      setManifest(res.manifest);
      const nextDesc = res.desc || "";
      setPubDesc(nextDesc);
      persistCurrentPubForm({ desc: nextDesc });
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setPubDescSuggesting(false);
    }
  }

  async function openBatchPublishModal() {
    if (!manifest) return;
    setErrorMsg(null);
    if (!pubLoginWatchPlat) setPubLoginNotice(null);
    const fresh = await handleRefreshPublishStatus();
    setBatchPlatforms(resolvePubPlatforms(defaultPubPlatforms, fresh || platStatus));
    const initPick: Record<string, boolean> = {};
    selectedBatchPublishTargets.forEach((t) => {
      initPick[t.id] = t.ready;
    });
    setBatchClipPick(initPick);
    setBatchCollection((prev) => prev || defaultCollectionName(manifest));
    setBatchCollectionNewMode(false);
    setBatchPublic(false);
    setBatchSkipPublished(true);
    void loadWechatCollections(false, true);
    batchPublishDialogRef.current?.showModal();
  }

  const pubTitleErrors = useMemo(
    () => getPublishTitleErrors(pubPlatforms, pubTitle, pubWechatTitle),
    [pubPlatforms, pubTitle, pubWechatTitle]
  );

  async function handleConfirmBatchPublish() {
    if (!manifest) return;
    const chosenPlatforms = Object.entries(batchPlatforms)
      .filter(([, on]) => on)
      .map(([k]) => k);
    if (chosenPlatforms.length === 0) {
      setErrorMsg("请至少选择一个发布平台");
      return;
    }
    const chosenTargets = selectedBatchPublishTargets
      .filter((t) => t.ready && batchClipPick[t.id])
      .map((t) => t.id);
    if (chosenTargets.length === 0) {
      setErrorMsg("请至少选择 1 个已渲染的发布目标");
      return;
    }
    if (batchTitleErrors.length > 0) {
      setErrorMsg(`标题字数未达要求：${batchTitleErrors.join("；")}`);
      return;
    }
    setErrorMsg(null);
    setBatchSubmitting(true);
    try {
      const colName = batchCollection.trim();
      const res = await api.publishBatch(manifest.project_id, {
        targets: chosenTargets,
        platforms: chosenPlatforms,
        is_public: batchPublic,
        collection: colName,
        skip_already_published: batchSkipPublished,
        force_reupload: !batchSkipPublished,
      });
      batchPublishDialogRef.current?.close();
      setPublishJobs((prev) => [
        ...prev.filter((j) => j.job_id !== res.job_id),
        {
          job_id: res.job_id,
          kind: "batch",
          running: true,
          cancelling: false,
          targets: res.targets,
          current_target: res.targets[0] || null,
          completed_targets: [],
          failed_targets: [],
          skipped_targets: [],
          platforms: res.platforms,
          collection: res.collection,
        },
      ]);
      api
        .getProject(manifest.project_id)
        .then((d) => {
          setManifest(d.manifest);
          setPublishJobs((d.publish_jobs || []).filter((j) => j.running));
        })
        .catch(() => {});
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setBatchSubmitting(false);
    }
  }

  async function handleLaunchLogin(plat: string) {
    setErrorMsg(null);
    try {
      const res = await api.launchPublishLogin(plat);
      setPubLoginNotice(res.message);
      setPubLoginWatchPlat(plat);
      await handleRefreshPublishStatus();
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  function renderPublishDiagnostics(target: string, records?: PublishRecord[]) {
    const failed = (records || []).filter((r) => r.status === "error");
    if (failed.length === 0) return null;
    const targetBusy = Boolean(getPublishJobForTarget(target));
    return (
      <div className="pub-error-box">
        {failed.map((rec) => {
          const platLabel = PLAT_LABELS[rec.platform] || rec.platform;
          const { errorText, solutionText } = formatPublishErrorView(rec);
          const resetKey = `${target}:${rec.platform}`;
          const loginSt = platStatus[rec.platform];
          return (
            <div key={rec.platform} className="pub-error-item">
              <div className="pub-error-head">
                <span className="pub-error-title">
                  {rec.message || `${platLabel} 发布失败`}
                </span>
                <div className="pub-error-actions">
                  <button
                    type="button"
                    className="sm"
                    disabled={jobRunning || targetBusy || pubResettingKey !== null}
                    onClick={() => handleLaunchLogin(rec.platform)}
                  >
                    {loginSt?.login_running ? "扫码中..." : "重扫码"}
                  </button>
                  <button
                    type="button"
                    className="sm"
                    disabled={jobRunning || targetBusy || pubResettingKey !== null}
                    onClick={() => handleResetPublish(target, rec.platform)}
                  >
                    {pubResettingKey === resetKey ? "复位中..." : "复位状态"}
                  </button>
                  <button
                    type="button"
                    className="sm primary"
                    disabled={jobRunning || targetBusy || pubResettingKey !== null}
                    onClick={() => openPublishModal(rec.platform)}
                  >
                    重试{platLabel}
                  </button>
                </div>
              </div>
              <div className="pub-error-msg">原因：{errorText}</div>
              <div className="pub-error-solution">解决方案：{solutionText}</div>
            </div>
          );
        })}
      </div>
    );
  }

  async function handleConfirmPublish() {
    if (!manifest || !selectedId) return;
    const chosen = Object.entries(pubPlatforms)
      .filter(([, on]) => on)
      .map(([k]) => k);
    if (chosen.length === 0) {
      setErrorMsg("请至少选择一个发布平台");
      return;
    }
    const titleErrs = getPublishTitleErrors(pubPlatforms, pubTitle, pubWechatTitle);
    if (titleErrs.length > 0) {
      setErrorMsg(`标题字数未达要求：${titleErrs.map((e) => e.message).join("；")}`);
      return;
    }
    setErrorMsg(null);
    const targetKey =
      selectedId === "REMIX"
        ? "remix"
        : selectedId === "COMPILATION"
        ? "compilation"
        : selectedId === "CLEAN_CUT"
        ? "clean_cut"
        : selectedId;
    try {
      const tagsList = pubTags
        .split(/[,，、]/)
        .map((x) => x.trim())
        .filter(Boolean);
      savePublishFormDraft(manifest.project_id, targetKey, {
        title: pubTitle.trim(),
        wechat_title: pubWechatTitle.trim(),
        cover_title: pubCoverTitle.trim(),
        desc: pubDesc.trim(),
        tags: tagsList,
        collection: pubCollection.trim(),
        is_public: pubPublic,
      });
      const selectedUploadedCount = chosen.filter((plat) => {
        const rec = activePublishRecords.find((r) => r.platform === plat);
        if (!rec) return false;
        if (rec.status === "published" || rec.status === "draft") return true;
        return plat === "bilibili" && /BV[0-9A-Za-z]{10}/.test(`${rec.url_or_id || ""} ${rec.message || ""}`);
      }).length;
      const res = await api.publishTarget(manifest.project_id, {
        target: targetKey,
        platforms: chosen,
        title: pubTitle.trim(),
        wechat_title: pubWechatTitle.trim(),
        cover_title: pubCoverTitle.trim(),
        desc: pubDesc.trim(),
        tags: tagsList,
        is_public: pubPublic,
        collection: pubCollection.trim(),
        ui_schema: 2,
        force_reupload: pubForceReupload && selectedUploadedCount > 0,
      });
      publishDialogRef.current?.close();
      setPublishJobs((prev) => [
        ...prev.filter((j) => j.job_id !== res.job_id),
        {
          job_id: res.job_id,
          kind: "single",
          running: true,
          cancelling: false,
          targets: [targetKey],
          current_target: targetKey,
          completed_targets: [],
          failed_targets: [],
          platforms: chosen,
          collection: pubCollection.trim(),
        },
      ]);
      api
        .getProject(manifest.project_id)
        .then((d) => {
          setManifest(d.manifest);
          setPublishJobs((d.publish_jobs || []).filter((j) => j.running));
        })
        .catch(() => {});
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
  }

  const contextUtterances = useMemo(() => {
    if (!manifest || !activeClip) return [];
    const pad = 6;
    const lo = Math.max(0, activeClip.start_utt - pad);
    const hi = Math.min(manifest.utterances.length - 1, activeClip.end_utt + pad);
    return manifest.utterances.slice(lo, hi + 1);
  }, [manifest, activeClip]);

  const repairUtterances = useMemo(() => {
    if (!manifest || !activeClip) return [];
    return manifest.utterances.slice(activeClip.start_utt, activeClip.end_utt + 1);
  }, [manifest, activeClip]);

  async function handleRepairSubtitles() {
    if (!manifest || !activeClip) return;
    const repairs = repairUtterances
      .map((u) => {
        const draft = subtitleDrafts[u.id] || { zh: u.zh || "", en: u.en || "" };
        return {
          utterance_id: u.id,
          zh: draft.zh,
          en: draft.en,
        };
      })
      .filter((item) => {
        const u = manifest.utterances[item.utterance_id];
        return item.zh !== (u.zh || "") || item.en !== (u.en || "");
      });
    if (repairs.length === 0) {
      setErrorMsg("没有需要保存的字幕修改");
      return;
    }
    setSubtitleRepairSaving(true);
    try {
      const res = await api.repairClipSubtitles(manifest.project_id, activeClip.clip_id, {
        repairs,
        rebuild_full_subtitle: true,
        render_clip: true,
        render_full_video: subtitleRepairFullBurn,
      });
      setManifest(res.manifest);
      setPlayMode("rendered");
    } catch (err) {
      setErrorMsg((err as Error).message);
    } finally {
      setSubtitleRepairSaving(false);
    }
  }

  const mediaSrc = useMemo(() => {
    if (!manifest) return "";
    if (selectedId === "REMIX") {
      if (playMode === "rendered" && manifest.remix.output_file) {
        return `/api/projects/${manifest.project_id}/media/remix?v=${manifest.remix.last_rendered_hash}`;
      }
      return `/api/projects/${manifest.project_id}/media/source`;
    }
    if (selectedId === "COMPILATION") {
      if (playMode === "rendered" && manifest.compilation?.output_file) {
        return `/api/projects/${manifest.project_id}/media/compilation?v=${manifest.compilation.last_rendered_hash}`;
      }
      return `/api/projects/${manifest.project_id}/media/source`;
    }
    if (selectedId === "CLEAN_CUT") {
      if (playMode === "rendered" && manifest.clean_cut?.output_file) {
        return `/api/projects/${manifest.project_id}/media/clean_cut?v=${manifest.clean_cut.last_rendered_hash}`;
      }
      return `/api/projects/${manifest.project_id}/media/source`;
    }
    if (playMode === "rendered" && activeClip?.output_file) {
      return `/api/projects/${manifest.project_id}/media/clip?clip_id=${activeClip.clip_id}&v=${activeClip.last_rendered_hash}`;
    }
    return `/api/projects/${manifest.project_id}/media/source`;
  }, [manifest, selectedId, playMode, activeClip]);

  const downloadHref = useMemo(() => {
    if (!manifest) return "";
    const base = `/api/projects/${manifest.project_id}/media`;
    if (selectedId === "REMIX" && manifest.remix.output_file) {
      return `${base}/remix?download=1&v=${manifest.remix.last_rendered_hash}`;
    }
    if (selectedId === "COMPILATION" && manifest.compilation?.output_file) {
      return `${base}/compilation?download=1&v=${manifest.compilation.last_rendered_hash}`;
    }
    if (selectedId === "CLEAN_CUT" && manifest.clean_cut?.output_file) {
      return `${base}/clean_cut?download=1&v=${manifest.clean_cut.last_rendered_hash}`;
    }
    if (activeClip?.output_file) {
      return `${base}/clip?clip_id=${activeClip.clip_id}&download=1&v=${activeClip.last_rendered_hash}`;
    }
    return "";
  }, [manifest, selectedId, activeClip]);

  const downloadLabel =
    selectedId === "REMIX"
      ? "下载混剪"
      : selectedId === "COMPILATION"
      ? "下载精选集"
      : selectedId === "CLEAN_CUT"
      ? "下载净版"
      : "下载片段";

  const dirtyCount = useMemo(() => {
    if (!manifest) return 0;
    let n = manifest.clips.filter((c) => c.enabled && c.render_hash !== c.last_rendered_hash).length;
    if (
      manifest.remix.enabled &&
      manifest.remix.items.some((x) => x.enabled) &&
      manifest.remix.render_hash !== manifest.remix.last_rendered_hash
    ) {
      n += 1;
    }
    if (
      manifest.compilation?.enabled &&
      manifest.clips.some((c) => c.enabled) &&
      manifest.compilation.render_hash !== manifest.compilation.last_rendered_hash
    ) {
      n += 1;
    }
    if (
      manifest.clean_cut?.enabled &&
      manifest.clean_cut.render_hash !== manifest.clean_cut.last_rendered_hash
    ) {
      n += 1;
    }
    return n;
  }, [manifest]);

  const activeTermSubs: TermSubstitutionRule[] = useMemo(() => {
    if (manifest?.clean_cut?.term_substitutions != null) {
      return manifest.clean_cut.term_substitutions;
    }
    if (effectiveTermSubs != null) {
      return effectiveTermSubs;
    }
    if (contentFilterCfg?.term_substitutions != null) {
      return contentFilterCfg.term_substitutions;
    }
    return DEFAULT_TERM_SUBSTITUTIONS_FALLBACK;
  }, [manifest?.clean_cut?.term_substitutions, effectiveTermSubs, contentFilterCfg?.term_substitutions]);

  const globalSubHitCount = useMemo(() => {
    const utts = manifest?.utterances || [];
    const active = activeTermSubs.filter((r) => r.enabled && ((r.source_zh && r.target_zh) || (r.source_en && r.target_en)));
    if (utts.length === 0 || active.length === 0) return 0;
    let cnt = 0;
    for (const u of utts) {
      if (textMatchesSubRules(u.zh || "", active) || textMatchesSubRules(u.en || "", active)) {
        cnt += 1;
      }
    }
    return cnt;
  }, [manifest?.utterances, activeTermSubs]);

  const cleanCutStats = useMemo(() => {
    const segs = manifest?.cut_segments || [];
    const cc = manifest?.clean_cut;
    const utts = manifest?.utterances || [];
    const sens = (cc?.sensitivity || contentFilterCfg?.default_sensitivity || "balanced") as
      | "strict"
      | "balanced"
      | "loose";
    const trigList =
      contentFilterCfg?.political_profiles?.[sens]?.trigger_severities ||
      DEFAULT_SENS_TRIGGERS[sens] ||
      DEFAULT_SENS_TRIGGERS.strict;
    const triggerSet = new Set(trigList);
    const matchesSeg = (s: CutSegment) =>
      s.kind !== "political_sensitive" ||
      s.detector === "manual" ||
      triggerSet.has((s.severity || "high").toLowerCase());

    const adTotal = segs.filter((s) => s.kind === "ad").length;
    const allPolSegs = segs.filter((s) => s.kind === "political_sensitive");
    const polAllTotal = allPolSegs.length;
    const matchedPolSegs = allPolSegs.filter((s) => matchesSeg(s));
    const polTotal = matchedPolSegs.length;
    const hasAds = adTotal > 0;
    const hasPol = polTotal > 0;
    const legacyBoth = Boolean(cc?.scanned_at && !cc?.ads_scanned_at && !cc?.political_scanned_at);
    const adsScanned = Boolean(cc?.ads_scanned_at || legacyBoth);
    const polScanned = Boolean(cc?.political_scanned_at || legacyBoth);
    const desensitizeScope = (cc?.desensitize_scope || "full_video") as DesensitizeScope;
    const desensitizedClipCount = (manifest?.clips || []).filter((c) => Boolean(c.desensitize_enabled)).length;
    const fullVideoDesensitized = Boolean(
      polScanned &&
        desensitizeScope === "full_video" &&
        ((manifest?.tasks?.desensitize ?? true) || Boolean(cc?.cut_political_sensitive))
    );
    const isScanned = adsScanned || polScanned || manifest?.stages?.scan_cuts?.status === "completed";
    const active = segs.filter(
      (s) =>
        s.enabled &&
        matchesSeg(s) &&
        ((s.kind === "ad" && Boolean(cc?.cut_ads)) ||
          (s.kind === "political_sensitive" && Boolean(cc?.cut_political_sensitive) && desensitizeScope === "full_video"))
    );
    const adCount = active.filter((s) => s.kind === "ad").length;
    const polActive = active.filter((s) => s.kind === "political_sensitive");
    const polCount = polActive.length;
    const delActive = active.filter(
      (s) => resolveSegActionFrontend(s, cc, canMask, substituteBlockReasons, activeTermSubs, utts) === "delete"
    );
    const normalMaskActive = active.filter(
      (s) => resolveSegActionFrontend(s, cc, canMask, substituteBlockReasons, activeTermSubs, utts) === "mask"
    );
    const preciseMaskActive = active.filter(
      (s) => resolveSegActionFrontend(s, cc, canMask, substituteBlockReasons, activeTermSubs, utts) === "precise_mask"
    );
    const subActive = active.filter(
      (s) => resolveSegActionFrontend(s, cc, canMask, substituteBlockReasons, activeTermSubs, utts) === "substitute"
    );
    const maskActive = [...normalMaskActive, ...preciseMaskActive];
    const missingPreciseCount = allPolSegs.filter(
      (s) =>
        !isVisualOcrSeg(s) &&
        !s.precise_terms_extracted &&
        !(s.precise_terms_zh && s.precise_terms_zh.length > 0) &&
        !(s.precise_terms_en && s.precise_terms_en.length > 0)
    ).length;
    const delPolCount = Math.max(0, polCount - maskActive.length - subActive.length);
    const spans = delActive
      .map((s) => [Math.max(0, s.start_s), Math.max(0, s.end_s)] as [number, number])
      .filter(([s, e]) => e > s);
    const merged = mergeSpanPairs(spans, 0.15);
    const totalS = manifest?.source.duration_s || (manifest?.utterances.length ? manifest.utterances[manifest.utterances.length - 1].end_s : 0) || 0;
    const projSpliceSegs =
      manifest?.splice_edit?.enabled && (manifest.splice_edit.segments || []).some((s) => s.enabled)
        ? manifest.splice_edit.segments.filter((s) => s.enabled && s.end_s > s.start_s)
        : null;
    const baseKeptS = projSpliceSegs
      ? projSpliceSegs.reduce((acc, s) => acc + Math.max(0, s.end_s - s.start_s), 0)
      : totalS;
    const cutS = projSpliceSegs
      ? Math.max(0, totalS - baseKeptS)
      : merged.reduce((acc, [s, e]) => acc + (e - s), 0);
    const keptS = projSpliceSegs
      ? Math.max(0, baseKeptS - merged.reduce((acc, [ms, me]) => {
          let ov = 0;
          for (const ps of projSpliceSegs) {
            const x = Math.min(me, ps.end_s) - Math.max(ms, ps.start_s);
            if (x > 0) ov += x;
          }
          return acc + ov;
        }, 0))
      : Math.max(0, totalS - cutS);
    const politicalAction = (cc?.political_action || contentFilterCfg?.default_political_action || "auto") as PoliticalAction;
    const globalReplaceActive = Boolean(cc?.global_replace_enabled) && canMask && globalSubHitCount > 0;
    const globalTag = globalReplaceActive ? " · 统一替换" : "";
    const hasGlobalCrop = Boolean(manifest?.crop?.enabled);
    const hasGlobalBlur = Boolean(manifest?.blur_mask?.enabled && manifest.blur_mask.regions?.some((r) => r.enabled));
    const hasProjectSplice = Boolean(projSpliceSegs && projSpliceSegs.length > 0);
    const spliceTag = hasProjectSplice ? ` · 剪接${projSpliceSegs!.length}段` : "";
    const subTag = subActive.length > 0 ? ` · 替代${subActive.length}` : "";
    const summaryLabel =
      active.length > 0
        ? `广告${adCount}/${adTotal} · 删敏${delPolCount} · ${preciseMaskActive.length > 0 && normalMaskActive.length === 0 ? "精准" : "遮蔽"}${maskActive.length}${subTag}${globalTag}${spliceTag}`
        : globalReplaceActive
          ? `全局统一替换（命中${globalSubHitCount}句）${spliceTag}`
          : !isScanned && segs.length === 0
            ? hasProjectSplice
              ? `直接剪接${projSpliceSegs!.length}段`
              : hasGlobalCrop
                ? "仅画面裁剪"
                : hasGlobalBlur
                  ? "仅画面遮蔽"
                  : "待分析"
            : polAllTotal > 0
              ? `广告${adCount}/${adTotal} · 当前标准放行${polAllTotal}段${spliceTag}`
              : hasProjectSplice
                ? `直接剪接${projSpliceSegs!.length}段`
                : hasGlobalCrop
                  ? "画面裁剪"
                  : hasGlobalBlur
                    ? "画面遮蔽"
                    : adsScanned && !polScanned
                      ? "无广告"
                      : polScanned && !adsScanned
                        ? "无敏感内容"
                        : "无广告/敏感";
    return {
      total: segs.length,
      adTotal,
      polTotal,
      polAllTotal,
      hasAds,
      hasPol,
      adsScanned,
      polScanned,
      isScanned,
      activeCount: active.length,
      adCount,
      polCount,
      delPolCount,
      maskCount: maskActive.length,
      subCount: subActive.length,
      normalMaskCount: normalMaskActive.length,
      preciseCount: preciseMaskActive.length,
      missingPreciseCount,
      globalReplaceActive,
      hasProjectSplice,
      spliceCount: projSpliceSegs?.length || 0,
      cutS: Math.max(0, totalS - keptS),
      keptS,
      merged,
      summaryLabel,
      matchesSeg,
      sensitivity: sens,
      politicalAction,
      desensitizeScope,
      desensitizedClipCount,
      fullVideoDesensitized,
    };
  }, [manifest, contentFilterCfg, canMask, substituteBlockReasons, activeTermSubs, globalSubHitCount]);

  const remixCompliance = useMemo(() => {
    const empty = summarizeIntervalsCompliance([], [], manifest?.clean_cut, cleanCutStats.matchesSeg, canMask);
    if (!manifest) return empty;
    const intervals = manifest.remix.items
      .filter((it) => it.enabled)
      .map((it) => [it.start_s, it.end_s] as [number, number]);
    const rmxPolActive =
      cleanCutStats.desensitizeScope === "full_video"
        ? Boolean(manifest.clean_cut?.apply_to_clips && manifest.clean_cut?.cut_political_sensitive)
        : (manifest.clips || []).some((c) => Boolean(c.desensitize_enabled));
    return summarizeIntervalsCompliance(
      intervals,
      manifest.cut_segments || [],
      manifest.clean_cut,
      cleanCutStats.matchesSeg,
      canMask,
      substituteBlockReasons,
      activeTermSubs,
      manifest.utterances,
      rmxPolActive
    );
  }, [manifest, cleanCutStats.matchesSeg, cleanCutStats.desensitizeScope, canMask, substituteBlockReasons, activeTermSubs]);

  const compilationClips: ClipItem[] = useMemo(() => {
    if (!manifest) return [];
    const rawIds = manifest.compilation?.clip_ids;
    if (Array.isArray(rawIds)) {
      const byId = new Map(manifest.clips.map((c) => [c.clip_id, c]));
      return rawIds.map((cid) => byId.get(cid)).filter((c): c is ClipItem => Boolean(c));
    }
    return manifest.clips.filter((c) => c.enabled);
  }, [manifest]);

  const compilationCompliance = useMemo(() => {
    const empty = summarizeIntervalsCompliance([], [], manifest?.clean_cut, cleanCutStats.matchesSeg, canMask);
    if (!manifest) return empty;
    const intervals = compilationClips.map((c) => [c.start_s, c.end_s] as [number, number]);
    const compPolActive =
      cleanCutStats.desensitizeScope === "full_video"
        ? Boolean(manifest.clean_cut?.apply_to_clips && manifest.clean_cut?.cut_political_sensitive)
        : compilationClips.some((c) => Boolean(c.desensitize_enabled));
    return summarizeIntervalsCompliance(
      intervals,
      manifest.cut_segments || [],
      manifest.clean_cut,
      cleanCutStats.matchesSeg,
      canMask,
      substituteBlockReasons,
      activeTermSubs,
      manifest.utterances,
      compPolActive
    );
  }, [manifest, compilationClips, cleanCutStats.matchesSeg, cleanCutStats.desensitizeScope, canMask, substituteBlockReasons, activeTermSubs]);

  const activeClipCompliance = useMemo(() => {
    const empty = summarizeIntervalsCompliance([], [], manifest?.clean_cut, cleanCutStats.matchesSeg, canMask);
    if (!manifest || !activeClip) return empty;
    const clipPolActive =
      cleanCutStats.desensitizeScope === "full_video"
        ? Boolean(manifest.clean_cut?.apply_to_clips && manifest.clean_cut?.cut_political_sensitive)
        : Boolean(activeClip.desensitize_enabled);
    return summarizeIntervalsCompliance(
      [[activeClip.start_s, activeClip.end_s]],
      manifest.cut_segments || [],
      manifest.clean_cut,
      cleanCutStats.matchesSeg,
      canMask,
      substituteBlockReasons,
      activeTermSubs,
      manifest.utterances,
      clipPolActive
    );
  }, [manifest, activeClip, cleanCutStats.matchesSeg, cleanCutStats.desensitizeScope, canMask, substituteBlockReasons, activeTermSubs]);

  const enabledClipCount = useMemo(() => {
    return manifest ? manifest.clips.filter((c) => c.enabled).length : 0;
  }, [manifest]);

  const selectedStandaloneClips = useMemo(() => {
    return manifest ? manifest.clips.filter((c) => c.enabled) : [];
  }, [manifest]);

  const readySelectedClips = useMemo(() => {
    return selectedStandaloneClips.filter((c) => Boolean(c.output_file));
  }, [selectedStandaloneClips]);

  const compilationTotalS = useMemo(() => {
    if (!manifest) return 0;
    const clipEffectiveDur = (c: ClipItem) =>
      c.splice_edit?.enabled && c.splice_edit.segments.some((s) => s.enabled)
        ? c.splice_edit.segments.reduce((a, s) => (s.enabled ? a + Math.max(0, s.end_s - s.start_s) : a), 0)
        : Math.max(0, c.end_s - c.start_s);
    const hasAnySpliced = compilationClips.some((c) => c.splice_edit?.enabled);
    const baseSpeechS =
      cleanCutStats.isScanned && !hasAnySpliced
        ? compilationCompliance.netDurS
        : compilationClips.reduce((acc, c) => acc + clipEffectiveDur(c), 0);
    const compStyle = navCfg.compilation_style || navCfg.style;
    if (compStyle === "title_card" || compStyle === "both") {
      const cardDur = manifest.compilation?.card_duration_s ?? 1.8;
      return baseSpeechS + compilationClips.length * cardDur;
    }
    return baseSpeechS;
  }, [manifest, compilationClips, cleanCutStats.isScanned, compilationCompliance.netDurS, navCfg.compilation_style, navCfg.style]);

  const enabledRemixItemCount = useMemo(() => {
    return manifest ? manifest.remix.items.filter((x) => x.enabled).length : 0;
  }, [manifest]);

  const hasSubtitles = Boolean(manifest && manifest.utterances.length > 0);
  const hasGlobalCrop = Boolean(manifest?.crop?.enabled);
  const hasGlobalBlur = Boolean(manifest?.blur_mask?.enabled && manifest.blur_mask.regions?.some((r) => r.enabled));
  const hasProjectSplice = cleanCutStats.hasProjectSplice;
  const showRemixCard = hasRemixCardFor(manifest);
  const showCompilationCard = hasCompilationCardFor(manifest);
  const hasActiveRemixTarget = Boolean(
    manifest?.remix.enabled &&
      (enabledRemixItemCount > 0 || (manifest.remix.items.length === 0 && (manifest.clips.length > 0 || (manifest.remix_only_pool?.length || 0) > 0)))
  );
  const hasActiveCompilationTarget = Boolean(manifest?.compilation?.enabled && compilationClips.length > 0);
  const hasActiveCleanCutTarget = Boolean(
    manifest?.clean_cut?.enabled && (cleanCutStats.activeCount > 0 || hasGlobalCrop || hasGlobalBlur || hasProjectSplice)
  );

  const tasks = useMemo(() => getTasks(manifest), [manifest]);
  const tasksEmpty = !tasks.desensitize && !tasks.remove_ads && !tasks.clip;
  const taskLabel = useMemo(() => formatTaskLabel(tasks), [tasks]);
  const clipPlanDone = Boolean(
    manifest?.stages?.analyze?.status === "completed" &&
      manifest?.stages?.verify_and_plan?.status === "completed"
  );
  const pendingTaskPlan = useMemo(() => {
    if (!manifest) {
      return { needAdsScan: false, needPolScan: false, needClipPlan: false, hasPendingPlan: false, pendingParts: [] as string[] };
    }
    const needPolScan = Boolean(
      tasks.desensitize &&
        cleanCutStats.desensitizeScope === "full_video" &&
        hasSubtitles &&
        !cleanCutStats.polScanned
    );
    const needAdsScan = Boolean(tasks.remove_ads && hasSubtitles && !cleanCutStats.adsScanned);
    const needClipPlan = Boolean(tasks.clip && hasSubtitles && !clipPlanDone);
    const pendingParts: string[] = [];
    if (needPolScan) pendingParts.push("脱敏");
    if (needAdsScan) pendingParts.push("去广告");
    if (needClipPlan) pendingParts.push("切片");
    return {
      needAdsScan,
      needPolScan,
      needClipPlan,
      hasPendingPlan: needPolScan || needAdsScan || needClipPlan,
      pendingParts,
    };
  }, [manifest, tasks, hasSubtitles, cleanCutStats.adsScanned, cleanCutStats.polScanned, cleanCutStats.desensitizeScope, clipPlanDone]);

  const cleanCutBadgeLabel = useMemo(() => {
    if (cleanCutStats.activeCount === 0 && hasProjectSplice) return "直接剪接";
    if (cleanCutStats.activeCount === 0 && hasGlobalCrop) return "画面裁剪";
    if (cleanCutStats.adCount > 0 && cleanCutStats.polCount === 0) return "全片去广告";
    if (cleanCutStats.polCount > 0 && cleanCutStats.adCount === 0) return "全片脱敏";
    if (!tasks.remove_ads && tasks.desensitize) return "全片脱敏";
    if (tasks.remove_ads && !tasks.desensitize) return "全片去广告";
    return "全片净版";
  }, [cleanCutStats.activeCount, cleanCutStats.adCount, cleanCutStats.polCount, hasProjectSplice, hasGlobalCrop, tasks.remove_ads, tasks.desensitize]);

  const selectedBatchPublishTargets = useMemo(() => {
    if (!manifest) {
      return [] as Array<{
        id: string;
        badge: string;
        longTitle: string;
        wechatTitle: string;
        ready: boolean;
        publishRecords: PublishRecord[];
      }>;
    }
    const items: Array<{
      id: string;
      badge: string;
      longTitle: string;
      wechatTitle: string;
      ready: boolean;
      publishRecords: PublishRecord[];
    }> = [];
    if (hasActiveRemixTarget || (manifest.remix.enabled && Boolean(manifest.remix.output_file))) {
      const rmx = manifest.remix;
      const longT = (
        rmx.publish_draft?.title ||
        rmx.title ||
        manifest.metadata.original_theme_zh ||
        rmx.cover_title ||
        "高光混剪"
      ).trim();
      const wxT = (rmx.publish_draft?.wechat_title || "").trim() || smartShortenWechatTitleLocal(longT);
      items.push({
        id: "remix",
        badge: "AI混剪",
        longTitle: longT,
        wechatTitle: wxT,
        ready: Boolean(rmx.output_file),
        publishRecords: rmx.publish_records || [],
      });
    }
    if (hasActiveCompilationTarget || (manifest.compilation?.enabled && Boolean(manifest.compilation?.output_file))) {
      const cmp = manifest.compilation;
      const longT = (
        cmp?.publish_draft?.title ||
        cmp?.title ||
        manifest.metadata.original_theme_zh ||
        cmp?.cover_title ||
        "切片精选集"
      ).trim();
      const wxT = (cmp?.publish_draft?.wechat_title || "").trim() || smartShortenWechatTitleLocal(longT);
      items.push({
        id: "compilation",
        badge: "精选集",
        longTitle: longT,
        wechatTitle: wxT,
        ready: Boolean(cmp?.output_file),
        publishRecords: cmp?.publish_records || [],
      });
    }
    if (hasActiveCleanCutTarget || (manifest.clean_cut?.enabled && Boolean(manifest.clean_cut?.output_file))) {
      const cc = manifest.clean_cut;
      const fallbackT = `${manifest.metadata.original_theme_zh || manifest.metadata.original_title || "全片"}（净版）`;
      const longT = (cc?.publish_draft?.title || cc?.title || cc?.cover_title || fallbackT).trim();
      const wxT = (cc?.publish_draft?.wechat_title || "").trim() || smartShortenWechatTitleLocal(longT);
      items.push({
        id: "clean_cut",
        badge: cleanCutBadgeLabel,
        longTitle: longT,
        wechatTitle: wxT,
        ready: Boolean(cc?.output_file),
        publishRecords: cc?.publish_records || [],
      });
    }
    for (const c of selectedStandaloneClips) {
      const longT = (c.publish_draft?.title || c.title || c.cover_title || "").trim();
      const wxT = (c.publish_draft?.wechat_title || "").trim() || smartShortenWechatTitleLocal(longT);
      items.push({
        id: c.clip_id,
        badge: `#${String(c.index).padStart(2, "0")}`,
        longTitle: longT,
        wechatTitle: wxT,
        ready: Boolean(c.output_file),
        publishRecords: c.publish_records || [],
      });
    }
    return items;
  }, [
    manifest,
    hasActiveRemixTarget,
    hasActiveCompilationTarget,
    hasActiveCleanCutTarget,
    cleanCutBadgeLabel,
    selectedStandaloneClips,
  ]);

  const readyBatchPublishTargets = useMemo(
    () => selectedBatchPublishTargets.filter((t) => t.ready),
    [selectedBatchPublishTargets]
  );

  const batchTitleErrors = useMemo(() => {
    if (!manifest) return [] as string[];
    const errs: string[] = [];
    const chosenTargets = selectedBatchPublishTargets.filter((t) => t.ready && batchClipPick[t.id]);
    for (const t of chosenTargets) {
      const longT = t.longTitle;
      const wxT = t.wechatTitle;
      if (batchPlatforms.bilibili) {
        if (!longT) errs.push(`${t.badge} B站标题不能为空`);
        else if (longT.length > BILI_TITLE_MAX) {
          errs.push(`${t.badge} B站标题 ${longT.length} 字（限${BILI_TITLE_MAX}字）`);
        }
      }
      if (batchPlatforms.wechat) {
        if (!wxT) errs.push(`${t.badge} 视频号标题不能为空`);
        else if (wxT.length > WECHAT_TITLE_MAX) {
          errs.push(`${t.badge} 视频号标题 ${wxT.length} 字（限${WECHAT_TITLE_MAX}字）`);
        }
      }
      if (batchPlatforms.xiaohongshu) {
        if (!longT) errs.push(`${t.badge} 小红书标题不能为空`);
        else if (longT.length > XHS_TITLE_MAX) {
          errs.push(`${t.badge} 小红书标题 ${longT.length} 字（限${XHS_TITLE_MAX}字）`);
        }
      }
    }
    return errs;
  }, [manifest, selectedBatchPublishTargets, batchClipPick, batchPlatforms]);

  const renderTargetSummary = useMemo(() => {
    if (!manifest) return "0 项";
    const parts: string[] = [];
    if (enabledClipCount > 0) parts.push(`${enabledClipCount}切片`);
    if (hasActiveRemixTarget) parts.push("AI混剪");
    if (hasActiveCompilationTarget) parts.push("精选集");
    if (hasActiveCleanCutTarget) {
      parts.push(
        cleanCutStats.activeCount === 0 && hasProjectSplice
          ? "原片剪接"
          : cleanCutStats.activeCount === 0 && hasGlobalCrop
            ? "画面裁剪"
            : cleanCutStats.adCount > 0 && cleanCutStats.polCount === 0
              ? "全片去广告"
              : cleanCutStats.polCount > 0 && cleanCutStats.adCount === 0
                ? "全片脱敏"
                : "全片净版"
      );
    }
    return parts.join(" + ") || "0 项";
  }, [manifest, enabledClipCount, hasActiveRemixTarget, hasActiveCompilationTarget, hasActiveCleanCutTarget, cleanCutStats.activeCount, cleanCutStats.adCount, cleanCutStats.polCount, hasGlobalCrop, hasProjectSplice]);

  const isRendering = Boolean(jobRunning && (jobStages.includes("render") || manifest?.stages?.render?.status === "running"));
  const isPlanningRunning = Boolean(manifest && jobRunning && !isRendering);
  const cleanCutPubJob = useMemo(() => getPublishJobForTarget("clean_cut"), [publishJobs]);
  const remixPubJob = useMemo(() => getPublishJobForTarget("remix"), [publishJobs]);
  const compPubJob = useMemo(() => getPublishJobForTarget("compilation"), [publishJobs]);
  const clipPubJob = useMemo(
    () => getPublishJobForTarget(activeClip?.clip_id || null),
    [publishJobs, activeClip?.clip_id]
  );
  const hasStrategy = useMemo(() => {
    if (!manifest) return false;
    if (
      manifest.clips.length > 0 ||
      manifest.topic_map.length > 0 ||
      manifest.remix.items.length > 0 ||
      (manifest.cut_segments || []).length > 0 ||
      Boolean(manifest.clean_cut?.scanned_at) ||
      Boolean(manifest.remix.output_file) ||
      Boolean(manifest.compilation?.output_file) ||
      Boolean(manifest.clean_cut?.output_file) ||
      Boolean(projectAssets?.has_strategy || projectAssets?.has_rendered)
    ) {
      return true;
    }
    return ["scan_cuts", "analyze", "verify_and_plan", "render"].some((k) => {
      const st = manifest.stages?.[k];
      return Boolean(st && st.status === "completed");
    });
  }, [manifest, projectAssets]);

  const remixStats = useMemo(() => {
    if (!manifest) {
      return { themeCount: 0, segmentCount: 0, estTotalS: 0, ratioPct: "0.0" };
    }
    const enabled = [...manifest.remix.items].filter((x) => x.enabled).sort((a, b) => a.order - b.order);
    const groups = new Set<string>();
    let cardCount = 0;
    let lastGroup: string | null = null;
    let speechS = 0;
    enabled.forEach((it, idx) => {
      const gk = (it.group_label || "").trim() || it.theme_id || it.remix_id;
      groups.add(gk);
      speechS += Math.max(0, it.end_s - it.start_s);
      if (manifest.remix.card_mode === "every") {
        cardCount += 1;
      } else if (manifest.remix.card_mode === "group" && (idx === 0 || gk !== lastGroup)) {
        cardCount += 1;
      }
      lastGroup = gk;
    });
    const remixStyle = navCfg.remix_style || navCfg.style;
    const cardDur =
      (remixStyle === "title_card" || remixStyle === "both") && manifest.remix.card_mode !== "none"
        ? manifest.remix.card_duration_s || 1.4
        : 0;
    const estTotalS = speechS + cardCount * cardDur;
    const srcDur = manifest.source.duration_s || 0;
    const ratioPct = srcDur > 0 ? ((estTotalS / srcDur) * 100).toFixed(1) : "0.0";
    return { themeCount: groups.size, segmentCount: enabled.length, estTotalS, ratioPct };
  }, [manifest, navCfg.remix_style, navCfg.style]);

  const currentCoverUrl = useMemo(() => {
    if (!manifest) return null;
    if (selectedId === "REMIX" && manifest.remix.cover_file) {
      return `/api/projects/${manifest.project_id}/media/remix_cover?v=${encodeURIComponent(
        manifest.remix.cover_hash || manifest.remix.last_rendered_hash || "1"
      )}&n=${coverNonce}`;
    }
    if (selectedId === "COMPILATION" && manifest.compilation?.cover_file) {
      return `/api/projects/${manifest.project_id}/media/compilation_cover?v=${encodeURIComponent(
        manifest.compilation.cover_hash || manifest.compilation.last_rendered_hash || "1"
      )}&n=${coverNonce}`;
    }
    if (selectedId === "CLEAN_CUT" && manifest.clean_cut?.cover_file) {
      return `/api/projects/${manifest.project_id}/media/clean_cut_cover?v=${encodeURIComponent(
        manifest.clean_cut.cover_hash || manifest.clean_cut.last_rendered_hash || "1"
      )}&n=${coverNonce}`;
    }
    if (activeClip?.cover_file) {
      return `/api/projects/${manifest.project_id}/media/cover?clip_id=${encodeURIComponent(
        activeClip.clip_id
      )}&v=${encodeURIComponent(activeClip.cover_hash || activeClip.last_rendered_hash || "1")}&n=${coverNonce}`;
    }
    return null;
  }, [manifest, selectedId, activeClip, coverNonce]);

  const isFocusEditing = playMode === "source" && (visualEditing || spliceEditing);
  const isWideCanvas = isFocusEditing && focusWideCanvas;

  return (
    <div className="app-shell">
      {/* Compact Top Bar */}
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">CC</span>
          <span>ClipCut</span>
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center", flex: 1 }}>
          <button type="button" onClick={() => handlePickPath("file")}>
            选视频
          </button>
          <button type="button" onClick={() => handlePickPath("folder")}>
            选文件夹
          </button>
          {projects.length > 0 && (
            <select
              aria-label="切换项目"
              value={manifest?.project_id || ""}
              onChange={(e) => e.target.value && loadProject(e.target.value)}
              style={{ maxWidth: 260 }}
            >
              {projects.map((p) => (
                <option key={p.project_id} value={p.project_id}>
                  {p.title.slice(0, 30)} ({p.clip_count})
                </option>
              ))}
            </select>
          )}
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            type="button"
            className={isPlanningRunning ? "danger" : "primary"}
            disabled={isPlanningRunning ? jobCancelling : (!manifest || jobRunning || !hasSubtitles || tasksEmpty)}
            onClick={() =>
              isPlanningRunning
                ? handleCancelJob()
                : pendingTaskPlan.hasPendingPlan
                  ? handleRunTasks(false)
                  : openReplanDialog()
            }
            title={
              isPlanningRunning
                ? "点击立即中止当前执行任务"
                : manifest && !hasSubtitles
                  ? "当前视频未载入字幕文件，无法执行 AI 扫描与切片分析；请直接点击播放器下方「裁剪画面」框选并导出成片"
                  : tasksEmpty
                    ? "请先在下方勾选至少一项任务（脱敏 / 去广告 / 切片）"
                    : pendingTaskPlan.hasPendingPlan
                      ? `执行当前勾选任务：${pendingTaskPlan.pendingParts.join("+")}（不执行重型渲染）`
                      : `重新执行「${taskLabel}」分析，并检查是否删除已有成片彻底重做`
            }
          >
            {isPlanningRunning
              ? (jobCancelling ? "正在中止..." : "执行中 · 中止")
              : !hasStrategy
                ? (tasksEmpty ? "请选择任务" : `开始${taskLabel}`)
                : pendingTaskPlan.hasPendingPlan
                  ? `补充${pendingTaskPlan.pendingParts.join("+")}`
                  : (tasksEmpty ? "请选择任务" : `重跑${taskLabel}`)}
          </button>
          <button
            type="button"
            className={isRendering ? "danger" : undefined}
            disabled={isRendering ? jobCancelling : (!manifest || jobRunning || (enabledClipCount === 0 && !hasActiveRemixTarget && !hasActiveCompilationTarget && !hasActiveCleanCutTarget))}
            onClick={() => (isRendering ? handleCancelJob() : handleRun(["render"]))}
            title={isRendering ? "点击立即中止当前渲染任务" : "第二步：仅对当前勾选的独立切片、AI混剪、切片精选集与全片净版执行渲染"}
          >
            {isRendering ? (jobCancelling ? "正在中止..." : "渲染中 · 中止") : `渲染选中 (${renderTargetSummary})`}
          </button>
          <button
            type="button"
            className="sm"
            disabled={!manifest || jobRunning || !hasSubtitles || tasksEmpty}
            onClick={() => handleRunTasks(true)}
            title={
              manifest && !hasSubtitles
                ? "当前视频未载入字幕文件，仅支持手动「裁剪画面」并导出"
                : tasksEmpty
                  ? "请先在下方勾选至少一项任务（脱敏 / 去广告 / 切片）"
                  : `全自动无人值守：执行「${taskLabel}」并直接渲染输出对应成片`
            }
          >
            全自动跑完
          </button>
          <button type="button" onClick={() => openSettingsDialog()}>
            设置
          </button>
          <button
            type="button"
            className={showLogs ? "primary" : ""}
            onClick={() => setShowLogs((v) => !v)}
          >
            日志
          </button>
        </div>
      </header>

      {/* Compact Status Strip */}
      <div>
        {errorMsg && (
          <div className="error-banner" role="alert">
            <span>{errorMsg}</span>
            <button type="button" className="sm" onClick={() => setErrorMsg(null)}>
              关闭
            </button>
          </div>
        )}
        <div className="stage-bar">
          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <div className="stage-pills">
              {Object.entries(STAGE_SHORT_LABELS).map(([k, label]) => {
                const st = manifest?.stages?.[k];
                const status = st?.status || "idle";
                const excludedByTask =
                  Boolean(manifest) &&
                  ((k === "scan_cuts" && !tasks.desensitize && !tasks.remove_ads) ||
                    ((k === "analyze" || k === "verify_and_plan") && !tasks.clip));
                return (
                  <span
                    key={k}
                    className={`stage-pill ${status}`}
                    style={excludedByTask ? { opacity: 0.4 } : undefined}
                    title={excludedByTask ? `${label}：当前任务组合未勾选此阶段` : st?.message || ""}
                  >
                    <span>{label}</span>
                  </span>
                );
              })}
            </div>
            <div style={{ display: "inline-flex", alignItems: "center", gap: 8, paddingLeft: 8, borderLeft: "1px solid var(--border)", flexWrap: "wrap" }}>
              <span style={{ fontSize: 11, color: "var(--text-2)", fontWeight: 600 }}>任务:</span>
              <label
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  opacity: manifest ? 1 : 0.45,
                  cursor: manifest && !jobRunning ? "pointer" : "not-allowed",
                }}
                title={
                  !manifest
                    ? "请先打开视频"
                    : cleanCutStats.hasPol
                      ? `政治敏感脱敏：当前标准命中 ${cleanCutStats.polTotal} 段（总扫出 ${cleanCutStats.polAllTotal} 段），可单独执行或与去广告/切片组合`
                      : cleanCutStats.polAllTotal > 0
                        ? `已扫出 ${cleanCutStats.polAllTotal} 段边缘内容，当前政审标准下已全部放行`
                        : cleanCutStats.polScanned
                          ? "已完成脱敏扫描：本片未检测到政治敏感内容"
                          : "勾选后执行政治敏感内容识别与脱敏（可单独运行或与去广告/切片组合）"
                }
              >
                <input
                  type="checkbox"
                  disabled={!manifest || jobRunning}
                  checked={Boolean(manifest && tasks.desensitize)}
                  onChange={(e) => handlePatchTasks({ desensitize: e.target.checked })}
                />
                <span>脱敏</span>
                <span style={{ fontSize: 11, color: "var(--text-2)" }}>
                  (
                  {!manifest
                    ? "未载入"
                    : cleanCutStats.desensitizeScope === "clips"
                      ? cleanCutStats.fullVideoDesensitized
                        ? "全片已脱敏"
                        : cleanCutStats.desensitizedClipCount > 0
                          ? `已脱${cleanCutStats.desensitizedClipCount}支`
                          : "按切片"
                      : cleanCutStats.hasPol
                        ? `${cleanCutStats.polTotal}段`
                        : cleanCutStats.polAllTotal > 0
                          ? `放行${cleanCutStats.polAllTotal}段`
                          : cleanCutStats.polScanned
                            ? "无"
                            : tasks.desensitize
                              ? "待扫"
                              : "未选"}
                  )
                </span>
              </label>
              <select
                aria-label="脱敏模式"
                disabled={!manifest || jobRunning}
                value={cleanCutStats.desensitizeScope}
                onChange={(e) => handlePatchCleanCut({ desensitize_scope: e.target.value as DesensitizeScope })}
                title={
                  cleanCutStats.fullVideoDesensitized
                    ? "全片已完成脱敏，所有切片自动继承脱敏；可切换回「按切片」单独管理单个切片"
                    : "选择脱敏范围：全片脱敏（自动涵盖全部切片）或按切片脱敏（单独选择1个或多个切片脱敏）"
                }
                style={{ padding: "2px 6px", fontSize: 11, opacity: manifest && (tasks.desensitize || cleanCutStats.hasPol || cleanCutStats.desensitizedClipCount > 0) ? 1 : 0.6 }}
              >
                <option value="full_video">脱敏:全片</option>
                <option value="clips">脱敏:按切片</option>
              </select>
              <label
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  opacity: manifest ? 1 : 0.45,
                  cursor: manifest && !jobRunning ? "pointer" : "not-allowed",
                }}
                title={
                  !manifest
                    ? "请先打开视频"
                    : cleanCutStats.hasAds
                      ? `去除广告：已识别 ${cleanCutStats.adTotal} 段广告，可单独输出去广告全片或与脱敏/切片组合`
                      : cleanCutStats.adsScanned
                        ? "已完成去广告扫描：本片未检测到广告片段"
                        : "勾选后识别赞助口播/中插广告并删去（可单独运行或与脱敏/切片组合）"
                }
              >
                <input
                  type="checkbox"
                  disabled={!manifest || jobRunning}
                  checked={Boolean(manifest && tasks.remove_ads)}
                  onChange={(e) => handlePatchTasks({ remove_ads: e.target.checked })}
                />
                <span>去广告</span>
                <span style={{ fontSize: 11, color: "var(--text-2)" }}>
                  (
                  {!manifest
                    ? "未载入"
                    : cleanCutStats.hasAds
                      ? `${cleanCutStats.adTotal}段`
                      : cleanCutStats.adsScanned
                        ? "无"
                        : tasks.remove_ads
                          ? "待扫"
                          : "未选"}
                  )
                </span>
              </label>
              <label
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  opacity: manifest ? 1 : 0.45,
                  cursor: manifest && !jobRunning ? "pointer" : "not-allowed",
                }}
                title={
                  !manifest
                    ? "请先打开视频"
                    : clipPlanDone
                      ? `切片策划已完成：共 ${manifest.clips.length} 支独立切片；取消勾选可仅执行脱敏或去广告，跳过切片分析`
                      : "勾选后执行声画测绘、AI 选片、混剪与精选集策划（可与脱敏/去广告自由组合）"
                }
              >
                <input
                  type="checkbox"
                  disabled={!manifest || jobRunning}
                  checked={Boolean(manifest && tasks.clip)}
                  onChange={(e) => handlePatchTasks({ clip: e.target.checked })}
                />
                <span>切片</span>
                <span style={{ fontSize: 11, color: "var(--text-2)" }}>
                  (
                  {!manifest
                    ? "未载入"
                    : clipPlanDone
                      ? `${manifest.clips.length}支`
                      : tasks.clip
                        ? "待析"
                        : "未选"}
                  )
                </span>
              </label>
              <select
                aria-label="切片方式"
                disabled={!manifest || jobRunning || !tasks.clip}
                value={manifest?.clip_plan?.mode || "ai_auto"}
                onChange={(e) =>
                  handlePatchClipPlan({
                    mode: e.target.value as "ai_auto" | "by_speaker" | "by_topic" | "by_topic_remix",
                  })
                }
                title="选择切片方式：AI 自动按话题切分、按发言人轮次切分或围绕指定主题语义切分"
                style={{ padding: "2px 6px", fontSize: 11, opacity: manifest && tasks.clip ? 1 : 0.55 }}
              >
                <option value="ai_auto">切片:AI自动切</option>
                <option value="by_speaker">切片:按发言人切</option>
                <option value="by_topic">切片:按主题切</option>
                <option value="by_topic_remix">混剪:按主题挑句拼一支</option>
              </select>
              <select
                aria-label="顶部政审标准"
                disabled={!manifest || jobRunning}
                value={cleanCutStats.sensitivity}
                onChange={(e) => handlePatchCleanCut({ sensitivity: e.target.value })}
                title="调整政审 Level，联动改变受影响切片与命中状态"
                style={{ padding: "2px 6px", fontSize: 11, opacity: tasks.desensitize || cleanCutStats.hasPol ? 1 : 0.55 }}
              >
                {(["strict", "balanced", "loose"] as const).map((k) => (
                  <option key={k} value={k}>
                    政审:{SENS_SHORT_LABELS[k]}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="sm"
                onClick={() => openSettingsDialog()}
                title="当前脱敏策略（点击前往右上角「设置」调整脱敏策略、词级替代规则与政审规则）"
                style={tasks.desensitize || cleanCutStats.hasPol || cleanCutStats.globalReplaceActive ? undefined : { opacity: 0.55 }}
              >
                策略:
                {cleanCutStats.politicalAction === "substitute"
                  ? "词级替代"
                  : cleanCutStats.politicalAction === "precise_mask"
                    ? "精准遮蔽"
                    : cleanCutStats.politicalAction === "mask"
                      ? "常规遮蔽"
                      : cleanCutStats.politicalAction === "delete"
                        ? "删段"
                        : "智能"}
                {manifest?.clean_cut?.global_replace_enabled ? " · 统一替换" : ""}
              </button>
              {manifest && cleanCutStats.total > 0 && (
                <button
                  type="button"
                  className="sm"
                  onClick={() => {
                    setSelectedId("CLEAN_CUT");
                    setPlayMode(manifest.clean_cut?.output_file ? "rendered" : "source");
                  }}
                >
                  屏蔽明细 ({cleanCutStats.total})
                </button>
              )}
            </div>
          </div>
          {manifest && (
            <div style={{ display: "flex", gap: 10, alignItems: "center", color: "var(--text-2)", flexWrap: "wrap" }}>
              <span
                style={{ cursor: "pointer", display: "inline-flex", gap: "2px 8px", alignItems: "center", flexWrap: "wrap" }}
                onClick={openMetadataDialog}
                title="点击编辑原视频元数据（频道 / 嘉宾 / 发布时间）"
              >
                <span style={{ color: "var(--text-1)" }}>
                  {manifest.metadata.channel_zh || manifest.metadata.channel || "未设频道"}
                </span>
                {manifest.metadata.guest_zh && <span>· {manifest.metadata.guest_zh}</span>}
                {manifest.metadata.published_date && <span className="mono">· {manifest.metadata.published_date}</span>}
              </span>
              <span className="mono">{fmtTime(manifest.source.duration_s)}</span>
              <button
                type="button"
                className="sm"
                onClick={openMetadataDialog}
                title="调整发布频道、被访谈人及发布时间（将同步至竖版画面元数据）"
              >
                编辑元数据
              </button>
              <button
                type="button"
                className="sm"
                disabled={metaExtracting || jobRunning}
                onClick={() => void handleExtractMetadata(true)}
                title="调用 AI 根据原片字幕与介绍自动识别/补全中文频道、嘉宾、中文主题与全片梗概"
              >
                {metaExtracting ? "识别中..." : "AI识别元数据"}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Main 2-Column (or 3-Column with Logs Drawer) Workbench */}
      {!manifest ? (
        <div className="empty-state">
          <h3>选择视频文件或文件夹开始切片与分发</h3>
          <p>点击左上角「选视频」或「选文件夹」载入项目。</p>
        </div>
      ) : (
        <main
          ref={workbenchRef}
          className={`workbench ${showLogs ? "" : "no-right"} ${resizingAxis ? "is-resizing" : ""} ${
            isWideCanvas ? "focus-wide" : ""
          }`}
          style={{ "--left-pane-w": `${leftPaneWidth}px` } as CSSProperties}
        >
          {/* LEFT PANE: Compact Clips & Remix List */}
          <section className="pane left-pane">
            <div className="pane-header" style={{ display: "flex", flexDirection: "column", gap: 6, alignItems: "stretch" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span title="左侧勾选仅控制是否单独导出各独立切片，不会清空精选集或锁定后的混剪脚本">
                  独立切片 ({enabledClipCount}/{manifest.clips.length})
                </span>
                <button
                  type="button"
                  className="sm"
                  onClick={() => api.openOutputFolder(manifest.project_id).catch((e) => setErrorMsg(e.message))}
                >
                  打开目录
                </button>
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="sm"
                  disabled={manifest.clips.length === 0 || jobRunning}
                  onClick={() => handleBatchClips("top_n", 5)}
                  title="按【核心主题、行业争议、精彩交锋、硬核实操、综合王牌】5大策展维度精准精选"
                >
                  策划Top5
                </button>
                <button
                  type="button"
                  className="sm"
                  disabled={manifest.clips.length === 0 || jobRunning}
                  onClick={() => handleBatchClips("enable_all")}
                  title="全部启用"
                >
                  全选
                </button>
                <button
                  type="button"
                  className="sm"
                  disabled={manifest.clips.length === 0 || jobRunning}
                  onClick={() => handleBatchClips("disable_all")}
                  title="全部停用"
                >
                  全不选
                </button>
                <button
                  type="button"
                  className="sm"
                  disabled={manifest.clips.length === 0 || jobRunning}
                  onClick={handleResetClipOrder}
                  title="按原片时间轴顺序一键复原切片排序"
                >
                  复原时间轴
                </button>
                <button
                  type="button"
                  className="sm"
                  disabled={manifest.clips.length === 0 || jobRunning || !hasSubtitles}
                  onClick={() => openClipDesensDialog()}
                  title={
                    cleanCutStats.fullVideoDesensitized
                      ? "全片已完成脱敏，所有切片均已自动脱敏"
                      : "选择 1 个或多个独立切片单独执行脱敏（全片未脱敏时按切片扫描）"
                  }
                >
                  {cleanCutStats.fullVideoDesensitized
                    ? "切片已随全片脱敏"
                    : cleanCutStats.desensitizedClipCount > 0
                      ? `切片脱敏 (${cleanCutStats.desensitizedClipCount})`
                      : "切片脱敏"}
                </button>
                {activeBatchPublishJob ? (
                  <button
                    type="button"
                    className="sm danger"
                    disabled={Boolean(activeBatchPublishJob.cancelling)}
                    onClick={() => handleCancelPublishJob(activeBatchPublishJob.job_id)}
                    title="点击中止当前选中切片批量发布"
                  >
                    {activeBatchPublishJob.cancelling
                      ? "正在中止..."
                      : `批量发布中 (${
                          activeBatchPublishJob.completed_targets.length +
                          activeBatchPublishJob.failed_targets.length +
                          (activeBatchPublishJob.skipped_targets?.length || 0)
                        }/${activeBatchPublishJob.targets.length}) · 中止`}
                  </button>
                ) : (
                  <button
                    type="button"
                    className={readyBatchPublishTargets.length > 0 ? "sm primary" : "sm"}
                    disabled={readyBatchPublishTargets.length === 0 || jobRunning}
                    onClick={openBatchPublishModal}
                    title={
                      readyBatchPublishTargets.length > 0
                        ? `将当前选中的 ${readyBatchPublishTargets.length} 支已渲染内容（含混剪/精选集/切片）批量发布到同一合集`
                        : selectedBatchPublishTargets.length > 0
                          ? "请先点击「渲染选中」生成所选内容的成片后再批量发布"
                          : "请先勾选至少 1 项内容并完成渲染"
                    }
                  >
                    批量发布选中 ({readyBatchPublishTargets.length})
                  </button>
                )}
              </div>
              {activeBatchPublishJob && (
                <div
                  style={{
                    fontSize: 11,
                    color: "var(--text-1)",
                    background: "var(--bg-2)",
                    border: "1px solid var(--border)",
                    borderRadius: 6,
                    padding: "4px 8px",
                    display: "flex",
                    justifyContent: "space-between",
                    gap: 6,
                    flexWrap: "wrap",
                  }}
                >
                  <span>
                    队列：
                    {activeBatchPublishJob.current_target === "remix"
                      ? "AI混剪"
                      : activeBatchPublishJob.current_target === "compilation"
                        ? "精选集"
                        : activeBatchPublishJob.current_target === "clean_cut"
                          ? cleanCutBadgeLabel
                          : activeBatchPublishJob.current_target || "收尾中"}
                    {activeBatchPublishJob.collection ? ` · 合集「${activeBatchPublishJob.collection}」` : ""}
                  </span>
                  <span className="mono">
                    完 {activeBatchPublishJob.completed_targets.length}
                    {activeBatchPublishJob.failed_targets.length > 0
                      ? ` · 败 ${activeBatchPublishJob.failed_targets.length}`
                      : ""}
                  </span>
                </div>
              )}
              {manifest.clip_plan?.mode === "by_speaker" && (
                <div
                  style={{
                    marginTop: 4,
                    padding: "8px 10px",
                    borderRadius: 6,
                    border: "1px solid var(--border)",
                    background: "var(--bg-2)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    fontSize: 11,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span style={{ fontWeight: 600, color: "var(--text-0)" }}>
                      按发言人切片 ({(manifest.speakers || []).length} 位已识别)
                    </span>
                    <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                      <label style={{ display: "inline-flex", alignItems: "center", gap: 3, color: "var(--text-2)" }}>
                        最短
                        <input
                          type="number"
                          aria-label="发言人切片最短秒数"
                          min={5}
                          max={600}
                          value={speakerMinSec}
                          disabled={jobRunning || speakerApplying}
                          onChange={(e) => setSpeakerMinSec(Math.max(5, Number(e.target.value) || 20))}
                          style={{ width: 46, padding: "1px 4px", fontSize: 11 }}
                        />
                        秒
                      </label>
                      <button
                        type="button"
                        className="sm"
                        disabled={jobRunning || speakerApplying || !hasSubtitles}
                        onClick={() => handleDetectSpeakers((manifest.speakers || []).length > 0)}
                      >
                        {(manifest.speakers || []).length > 0 ? "重新识别" : "识别发言人"}
                      </button>
                      <button
                        type="button"
                        className="sm primary"
                        disabled={jobRunning || speakerApplying || !hasSubtitles}
                        onClick={() => handleApplySpeakerPlan()}
                      >
                        {speakerApplying ? "切分中..." : "按所选发言人切"}
                      </button>
                    </div>
                  </div>
                  {(manifest.speakers || []).length > 0 && (
                    <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className={`sm ${(manifest.clip_plan?.target_speakers || []).length === 0 ? "primary" : ""}`}
                        disabled={jobRunning || speakerApplying}
                        onClick={() => {
                          setSpeakerInput("");
                          handleApplySpeakerPlan([]);
                        }}
                      >
                        全部发言人
                      </button>
                      {(manifest.speakers || []).map((sp: SpeakerInfo) => {
                        const selectedList = manifest.clip_plan?.target_speakers || [];
                        const isPicked = selectedList.some((q) => {
                          const ql = q.trim().toLowerCase();
                          return ql === sp.name.toLowerCase() || ql === sp.speaker_id.toLowerCase();
                        });
                        const roleMap: Record<string, string> = {
                          host: "主持",
                          guest: "嘉宾",
                          panelist: "圆桌",
                          narrator: "旁白",
                          audience: "观众",
                          other: "其他",
                        };
                        return (
                          <button
                            key={sp.speaker_id}
                            type="button"
                            className={`sm ${isPicked ? "primary" : ""}`}
                            disabled={jobRunning || speakerApplying}
                            title={`${sp.name}（${roleMap[sp.role] || sp.role} · ${sp.turn_count}轮 · ${fmtTime(sp.total_duration_s)}）\n代表语录：${sp.sample_quote || "无"}`}
                            onClick={() => {
                              const next = isPicked
                                ? selectedList.filter((q) => q.trim().toLowerCase() !== sp.name.toLowerCase() && q.trim().toLowerCase() !== sp.speaker_id.toLowerCase())
                                : [...selectedList, sp.name];
                              setSpeakerInput(next.join(", "));
                              handleApplySpeakerPlan(next);
                            }}
                          >
                            {sp.name} · {fmtTime(sp.total_duration_s)}
                          </button>
                        );
                      })}
                    </div>
                  )}
                  <input
                    type="text"
                    aria-label="自定义指定发言人"
                    value={speakerInput}
                    disabled={jobRunning || speakerApplying}
                    placeholder="自定义指定发言人（逗号分隔，留空=全部发言人）"
                    onChange={(e) => setSpeakerInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        handleApplySpeakerPlan();
                      }
                    }}
                    style={{ width: "100%", padding: "3px 6px", fontSize: 11 }}
                  />
                </div>
              )}
              {(manifest.clip_plan?.mode === "by_topic" || manifest.clip_plan?.mode === "by_topic_remix") && (
                <div
                  style={{
                    marginTop: 4,
                    padding: "8px 10px",
                    borderRadius: 6,
                    border: "1px solid var(--border)",
                    background: "var(--bg-2)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    fontSize: 11,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span style={{ fontWeight: 600, color: "var(--text-0)" }}>
                      {manifest.clip_plan?.mode === "by_topic_remix" ? "按主题混剪（单支成品）" : "按主题语义切片"}
                    </span>
                    <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                      <label style={{ display: "inline-flex", alignItems: "center", gap: 3, color: "var(--text-2)" }}>
                        最短
                        <input
                          type="number"
                          aria-label="主题切片最短秒数"
                          min={10}
                          max={600}
                          value={topicMinSec}
                          disabled={jobRunning || topicApplying}
                          onChange={(e) => setTopicMinSec(Math.max(10, Number(e.target.value) || 30))}
                          style={{ width: 46, padding: "1px 4px", fontSize: 11 }}
                        />
                        秒
                      </label>
                      <label
                        style={{ display: "inline-flex", alignItems: "center", gap: 3, color: "var(--text-2)", cursor: "pointer" }}
                        title="切片开头包含引出该主题的主持人提问或前提，结尾包含完整回答收尾"
                      >
                        <input
                          type="checkbox"
                          checked={topicIncludeContext}
                          disabled={jobRunning || topicApplying}
                          onChange={(e) => setTopicIncludeContext(e.target.checked)}
                        />
                        含提问/收尾上下文
                      </label>
                      <label
                        style={{ display: "inline-flex", alignItems: "center", gap: 3, color: "var(--text-2)", cursor: "pointer" }}
                        title="只保留问答主线上承重的句段，跑题与重复段落自动挖除后无缝拼接；成片仍可在剪接时间轴逐段恢复"
                      >
                        <input
                          type="checkbox"
                          checked={topicAutoSplice}
                          disabled={jobRunning || topicApplying}
                          onChange={(e) => setTopicAutoSplice(e.target.checked)}
                        />
                        自动拼接
                      </label>
                      {manifest.clip_plan?.mode === "by_topic_remix" && (
                        <span
                          className="tag"
                          style={{ background: "rgba(34, 211, 238, 0.14)", color: "#67e8f9" }}
                          title="混剪模式固定开启自动拼接：产物就是一支按句拼起来的成品"
                        >
                          单支混剪 · 无集锦
                        </span>
                      )}
                      <button
                        type="button"
                        className="sm primary"
                        disabled={jobRunning || topicApplying || !hasSubtitles || !topicQueryInput.trim()}
                        onClick={handleApplyTopicPlan}
                      >
                        {topicApplying
                          ? "提交中..."
                          : manifest.clip_plan?.mode === "by_topic_remix"
                            ? "按主题混剪"
                            : "按主题切片"}
                      </button>
                    </div>
                  </div>
                  <input
                    type="text"
                    aria-label="切片主题条件"
                    value={topicQueryInput}
                    disabled={jobRunning || topicApplying}
                    placeholder="输入主题条件，如：Palantir股票相关、Palantir或数据治理技术相关"
                    onChange={(e) => setTopicQueryInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        handleApplyTopicPlan();
                      }
                    }}
                    style={{ width: "100%", padding: "4px 6px", fontSize: 11 }}
                  />
                  <div style={{ color: "var(--text-2)", lineHeight: 1.4 }}>
                    {manifest.clip_plan?.mode === "by_topic_remix"
                      ? "整片只围绕这一个话题挑句，拼成一支混剪成品：不产独立切片、不产集锦与 Remix 卡片。完成后自动打开剪接时间轴，可局部放大逐句增删。"
                      : "语义匹配隐含关联（如本体→Palantir、结构化数据→数据治理），自动排除仅顺带提及的片段，支持联合与限定条件。开启自动拼接后，提问与正面回答之间的跑题、重复段落会被挖除并无缝接起来，剪接时间轴里可逐段恢复。"}
                  </div>
                </div>
              )}
            </div>
            <div className="pane-body scroller">
              {/* 1. Remix Card (Hidden when project has no planned clips/remix yet) */}
              {showRemixCard && (() => {
                const rb = getRenderBadge(manifest.remix, remixCompliance, cleanCutStats.isScanned, "待渲染");
                const rmxNetS = Math.max(
                  0,
                  remixStats.estTotalS -
                    (cleanCutStats.isScanned ? remixCompliance.adDelS + remixCompliance.polDelS : 0)
                );
                return (
                  <div
                    className={`clip-card ${selectedId === "REMIX" ? "active" : ""} ${!manifest.remix.enabled ? "disabled" : ""}`}
                    onClick={() => {
                      setSelectedId("REMIX");
                      setPlayMode(manifest.remix.output_file ? "rendered" : "source");
                    }}
                  >
                    <div className="clip-card-head">
                      <input
                        type="checkbox"
                        checked={Boolean(manifest.remix.enabled)}
                        aria-label="启用AI混剪"
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => handlePatchRemix({ enabled: e.target.checked })}
                      />
                      <span className="tag hot_topic">AI 混剪</span>
                      <div className="clip-title">{manifest.remix.title || "高光混剪集锦"}</div>
                    </div>
                    <div className="clip-meta">
                      <span>
                        {remixStats.segmentCount === 0 && manifest.clips.length > 0
                          ? enabledClipCount > 0
                            ? `待AI按已选${enabledClipCount}切片策展`
                            : "待AI全片自主策展"
                          : `${remixStats.themeCount}板块 · ${remixStats.segmentCount}段`}
                      </span>
                      <span className="mono">{fmtTime(rmxNetS)}</span>
                      {renderComplianceTags(remixCompliance, cleanCutStats.isScanned)}
                      <span className={`tag ${rb.cls}`} title={rb.title}>
                        {rb.label}
                      </span>
                      {renderPubBadges(manifest.remix.publish_records)}
                    </div>
                  </div>
                );
              })()}

              {/* 2. Compilation Card (Selected Clips Sequential with Title Cards; Hidden when empty) */}
              {showCompilationCard && (() => {
                const compStub = manifest.compilation || {
                  render_hash: "",
                  last_rendered_hash: "",
                  output_file: null,
                };
                const cb = getRenderBadge(compStub, compilationCompliance, cleanCutStats.isScanned, "待渲染");
                return (
                  <div
                    className={`clip-card ${selectedId === "COMPILATION" ? "active" : ""} ${!manifest.compilation?.enabled ? "disabled" : ""}`}
                    onClick={() => {
                      setSelectedId("COMPILATION");
                      setPlayMode(manifest.compilation?.output_file ? "rendered" : "source");
                    }}
                  >
                    <div className="clip-card-head">
                      <input
                        type="checkbox"
                        checked={Boolean(manifest.compilation?.enabled)}
                        aria-label="启用切片精选集"
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => handlePatchCompilation({ enabled: e.target.checked })}
                      />
                      <span className="tag highlight" style={{ background: "rgba(59, 130, 246, 0.18)", color: "#60a5fa", borderColor: "rgba(59, 130, 246, 0.45)" }}>
                        精选集
                      </span>
                      <div className="clip-title">{manifest.compilation?.title || "切片精选集"}</div>
                    </div>
                    <div className="clip-meta">
                      <span>顺序串联 {compilationClips.length} 个切片</span>
                      <span className="mono">{fmtTime(compilationTotalS)}</span>
                      {renderComplianceTags(compilationCompliance, cleanCutStats.isScanned)}
                      <span className={`tag ${cb.cls}`} title={cb.title}>
                        {cb.label}
                      </span>
                      {renderPubBadges(manifest.compilation?.publish_records)}
                    </div>
                  </div>
                );
              })()}

              {/* 3. Clean Cut Card (Ad & Political-Sensitive Removal, Global Crop/Blur, or Direct Splice; Hidden when nothing active) */}
              {hasCleanCutCardFor(manifest) && (
              <div
                className={`clip-card ${selectedId === "CLEAN_CUT" ? "active" : ""} ${!manifest.clean_cut?.enabled ? "disabled" : ""}`}
                onClick={() => {
                  setSelectedId("CLEAN_CUT");
                  setPlayMode(manifest.clean_cut?.output_file ? "rendered" : "source");
                }}
              >
                <div className="clip-card-head">
                  <input
                    type="checkbox"
                    checked={Boolean(manifest.clean_cut?.enabled)}
                    aria-label="启用全片净版"
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => handlePatchCleanCut({ enabled: e.target.checked })}
                  />
                  <span
                    className="tag highlight"
                    style={{
                      background: "rgba(220, 38, 38, 0.22)",
                      color: "#f87171",
                      borderColor: "rgba(239, 68, 68, 0.55)",
                    }}
                  >
                    {cleanCutBadgeLabel}
                  </span>
                  <div className="clip-title" style={{ color: "#fecaca" }}>
                    {manifest.clean_cut?.title ||
                      (cleanCutStats.activeCount === 0 && hasProjectSplice
                        ? `${manifest.metadata.original_theme_zh || manifest.metadata.original_title || "全片"}（剪接版）`
                        : cleanCutStats.activeCount === 0 && hasGlobalCrop
                          ? `${manifest.metadata.original_theme_zh || manifest.metadata.original_title || "全片"}（裁剪版）`
                          : `${manifest.metadata.original_theme_zh || manifest.metadata.original_title || "全片"}（净版）`)}
                  </div>
                </div>
                <div className="clip-meta">
                  <span>{cleanCutStats.summaryLabel}</span>
                  {cleanCutStats.cutS > 0.5 && (
                    <span className="mono" style={{ color: "#fca5a5" }}>
                      -{fmtTime(cleanCutStats.cutS)}
                    </span>
                  )}
                  {cleanCutStats.maskCount > 0 && (
                    <span className="tag" style={{ background: "rgba(56, 189, 248, 0.18)", color: "#7dd3fc" }}>
                      遮蔽 {cleanCutStats.maskCount}处
                    </span>
                  )}
                  <span className="mono">{fmtTime(cleanCutStats.keptS)}</span>
                  <span
                    className={`tag ${
                      manifest.clean_cut?.output_file &&
                      manifest.clean_cut.render_hash === manifest.clean_cut.last_rendered_hash
                        ? "cached"
                        : "dirty"
                    }`}
                  >
                    {manifest.clean_cut?.output_file
                      ? manifest.clean_cut.render_hash === manifest.clean_cut.last_rendered_hash
                        ? "已渲染"
                        : "待重渲"
                      : "待渲染"}
                  </span>
                  {renderPubBadges(manifest.clean_cut?.publish_records)}
                </div>
              </div>
              )}

              {/* Standalone Clips */}
              {manifest.clips.length === 0 ? (
                <div className="empty-state" style={{ padding: 20 }}>
                  {!hasSubtitles
                    ? hasGlobalCrop
                      ? "当前为无字幕裁剪模式：已启用全局画面裁剪，点击右侧「渲染裁剪成片」或上方「渲染选中」即可导出裁剪视频。"
                      : "当前视频未附带 .srt/.vtt 字幕，已自动进入纯画面裁剪模式：请点击播放器下方「裁剪画面」框选保留区域并「应用裁剪」后直接导出。"
                    : !tasks.clip
                      ? cleanCutStats.isScanned
                        ? `当前任务为「${taskLabel}」（未勾选切片）。可点击上方「${cleanCutBadgeLabel}」查看/微调区间并导出，或在上方「任务」中补充勾选「切片」。`
                        : `当前任务为「${taskLabel}」（已跳过切片）。点击上方「开始${taskLabel}」或「全自动跑完」即可直接处理。`
                      : hasStrategy
                        ? `当前暂无独立切片。点击上方「重跑${taskLabel}」重新分析，或点击「全自动跑完」一次完成分析与渲染。`
                        : `点击上方「开始${taskLabel}」完成所选任务分析，再点「渲染选中」输出成片与封面（或直接点「全自动跑完」）。`}
                </div>
              ) : (
                manifest.clips.map((c, idx) => {
                  const clipPolActive =
                    cleanCutStats.desensitizeScope === "full_video"
                      ? Boolean(manifest.clean_cut?.apply_to_clips && manifest.clean_cut?.cut_political_sensitive)
                      : Boolean(c.desensitize_enabled);
                  const clipIsScanned =
                    cleanCutStats.fullVideoDesensitized ||
                    Boolean(c.desensitize_scanned_at) ||
                    cleanCutStats.adsScanned ||
                    (cleanCutStats.desensitizeScope === "full_video" && cleanCutStats.isScanned);
                  const clipComp = summarizeIntervalsCompliance(
                    [[c.start_s, c.end_s]],
                    manifest.cut_segments || [],
                    manifest.clean_cut,
                    cleanCutStats.matchesSeg,
                    canMask,
                    substituteBlockReasons,
                    activeTermSubs,
                    manifest.utterances,
                    clipPolActive
                  );
                  const rb = getRenderBadge(c, clipComp, clipIsScanned, "待切");
                  return (
                    <div
                      key={c.clip_id}
                      className={`clip-card ${selectedId === c.clip_id ? "active" : ""} ${!c.enabled ? "disabled" : ""}`}
                      onClick={() => {
                        setSelectedId(c.clip_id);
                        setPlayMode("source");
                      }}
                    >
                      <div className="clip-card-head">
                        <input
                          type="checkbox"
                          checked={c.enabled}
                          aria-label={`启用切片 ${c.title}`}
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) => handlePatchClip(c.clip_id, { enabled: e.target.checked })}
                        />
                        <div className="clip-title">
                          {String(c.index).padStart(2, "0")}. {c.title}
                        </div>
                        <div style={{ display: "inline-flex", gap: 2, marginLeft: "auto" }}>
                          <button
                            type="button"
                            className="sm"
                            style={{ padding: "0 5px", fontSize: 11, minWidth: 20, height: 20, lineHeight: "20px" }}
                            title="上移"
                            disabled={idx === 0}
                            onClick={(e) => {
                              e.stopPropagation();
                              handleMoveClip(idx, -1);
                            }}
                          >
                            ↑
                          </button>
                          <button
                            type="button"
                            className="sm"
                            style={{ padding: "0 5px", fontSize: 11, minWidth: 20, height: 20, lineHeight: "20px" }}
                            title="下移"
                            disabled={idx === manifest.clips.length - 1}
                            onClick={(e) => {
                              e.stopPropagation();
                              handleMoveClip(idx, 1);
                            }}
                          >
                            ↓
                          </button>
                        </div>
                      </div>
                      <div className="clip-meta">
                        <span className="mono">
                          {fmtTime(c.start_s)}–{fmtTime(c.end_s)}
                          {" · "}
                          {fmtTime(clipEffectiveDurationS(c))}
                        </span>
                        {renderComplianceTags(clipComp, clipIsScanned)}
                        {cleanCutStats.fullVideoDesensitized &&
                          manifest.clean_cut?.apply_to_clips &&
                          clipComp.polDelS <= 0.3 &&
                          clipComp.maskCount === 0 &&
                          clipComp.subCount === 0 &&
                          !clipComp.isFullyCut && (
                            <span
                              className="tag"
                              style={{ background: "rgba(16, 185, 129, 0.14)", color: "#6ee7b7" }}
                              title="全片已完成脱敏，本切片已自动脱敏"
                            >
                              全片已脱敏
                            </span>
                          )}
                        {cleanCutStats.desensitizeScope === "clips" && c.desensitize_enabled && (
                          <span
                            className="tag"
                            style={{ background: "rgba(56, 189, 248, 0.16)", color: "#7dd3fc" }}
                            title="已针对此切片独立启用脱敏"
                          >
                            切片脱敏
                          </span>
                        )}
                        {c.curation_tag && (
                          <span
                            className="tag highlight"
                            style={{
                              background: "rgba(245, 158, 11, 0.18)",
                              color: "#f59e0b",
                              borderColor: "rgba(245, 158, 11, 0.45)",
                              fontWeight: 600,
                            }}
                          >
                            {c.curation_tag}
                          </span>
                        )}
                        {typeof c.score === "number" && (
                          <span className="tag" title="AI推荐评分">
                            ⭐ {c.score.toFixed(1)}
                          </span>
                        )}
                        {c.speaker && (
                          <span
                            className="tag"
                            style={{ background: "rgba(168, 85, 247, 0.16)", color: "#d8b4fe", borderColor: "rgba(168, 85, 247, 0.4)" }}
                          >
                            发言人: {c.speaker}
                          </span>
                        )}
                        {(c.matched_topics || []).map((mt) => (
                          <span
                            key={mt}
                            className="tag"
                            style={{ background: "rgba(20, 184, 166, 0.16)", color: "#5eead4", borderColor: "rgba(20, 184, 166, 0.4)" }}
                          >
                            主题: {mt}
                          </span>
                        ))}
                        {c.categories.map((cat) => (
                          <span key={cat} className={`tag ${cat}`}>
                            {CAT_LABELS[cat] || cat}
                          </span>
                        ))}
                        <span className={`tag ${rb.cls}`} title={rb.title}>
                          {rb.label}
                        </span>
                        {c.crop_override?.mode === "custom" && (
                          <span className="tag" style={{ color: "#22d3ee", borderColor: "rgba(34,211,238,0.45)" }}>
                            单独裁剪
                          </span>
                        )}
                        {c.crop_override?.mode === "none" && (
                          <span className="tag" style={{ color: "#94a3b8" }}>
                            不裁剪
                          </span>
                        )}
                        {c.blur_override?.mode === "custom" && (
                          <span className="tag" style={{ color: "#fbbf24", borderColor: "rgba(251,191,36,0.45)" }}>
                            单独遮蔽
                          </span>
                        )}
                        {c.blur_override?.mode === "none" && (
                          <span className="tag" style={{ color: "#94a3b8" }}>
                            不遮蔽
                          </span>
                        )}
                        {c.splice_edit?.enabled && c.splice_edit.segments.some((s) => s.enabled) && (
                          <span
                            className="tag"
                            style={{ color: "#67e8f9", borderColor: "rgba(34,211,238,0.45)", background: "rgba(34,211,238,0.12)" }}
                          >
                            已剪接 · {c.splice_edit.segments.filter((s) => s.enabled).length}段
                          </span>
                        )}
                        {renderPubBadges(c.publish_records)}
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </section>

          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="调节左侧栏宽度"
            tabIndex={0}
            className={`split-handle split-handle-v ${resizingAxis === "col" ? "dragging" : ""}`}
            onPointerDown={startLeftResize}
            onDoubleClick={() => {
              const defW = clampLeftWidth(285);
              setLeftPaneWidth(defW);
              persistLeftWidth(defW);
            }}
            onKeyDown={handleLeftHandleKeyDown}
            title="左右拖拽调节侧栏宽度，双击恢复默认"
          />

          {/* CENTER PANE: Player + Cover Title & Publish Card + Collapsible Controls */}
          <section
            ref={centerPaneRef}
            className={`pane center-pane ${isFocusEditing ? "focus-editing" : ""}`}
            style={{ "--bottom-pane-h": `${bottomPaneHeight}px` } as CSSProperties}
          >
            <div className="player-toolbar">
              <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                <button
                  type="button"
                  className={`sm ${playMode === "source" && !isFocusEditing ? "primary" : ""}`}
                  onClick={() => {
                    if (visualEditing) handleCancelVisualEdits();
                    if (spliceEditing) {
                      setSpliceEditing(false);
                      setSpliceDraftDirty(false);
                      setFocusWideCanvas(false);
                    }
                    setPlayMode("source");
                  }}
                >
                  原片
                </button>
                <button
                  type="button"
                  className={`sm ${playMode === "rendered" ? "primary" : ""}`}
                  disabled={
                    selectedId === "REMIX"
                      ? !manifest.remix.output_file
                      : selectedId === "COMPILATION"
                      ? !manifest.compilation?.output_file
                      : selectedId === "CLEAN_CUT"
                      ? !manifest.clean_cut?.output_file
                      : !activeClip?.output_file
                  }
                  onClick={() => {
                    setVisualEditing(false);
                    setEditPreviewCropped(false);
                    setSpliceEditing(false);
                    setFocusWideCanvas(false);
                    setPlayMode("rendered");
                  }}
                >
                  播成品
                </button>
                <span className="toolbar-sep" />
                <button
                  type="button"
                  aria-pressed={playMode === "source" && visualEditing && drawTool === "crop"}
                  className={`sm mode-btn ${playMode === "source" && visualEditing && drawTool === "crop" ? "primary" : ""} ${
                    liveCropForPreview ? "has-dot-cyan" : ""
                  }`}
                  disabled={jobRunning}
                  onClick={() => openVisualEditor("crop")}
                  title={
                    liveCropForPreview
                      ? "调整裁剪框（再次点击退出编辑）"
                      : "在同画面中框选保留区域，去除原视频硬字幕（再次点击退出编辑）"
                  }
                >
                  裁剪画面
                </button>
                <button
                  type="button"
                  aria-pressed={playMode === "source" && visualEditing && drawTool === "blur"}
                  className={`sm mode-btn ${playMode === "source" && visualEditing && drawTool === "blur" ? "primary" : ""} ${
                    liveBlursForPreview.length > 0 ? "has-dot-amber" : ""
                  }`}
                  disabled={jobRunning}
                  onClick={() => openVisualEditor("blur")}
                  title={
                    liveBlursForPreview.length > 0
                      ? `调整遮蔽（当前 ${liveBlursForPreview.length} 处，再次点击退出编辑）`
                      : "在同画面中添加或调整磨砂/模糊/马赛克遮蔽区（再次点击退出编辑）"
                  }
                >
                  模糊遮蔽
                </button>
                <button
                  type="button"
                  aria-pressed={playMode === "source" && spliceEditing}
                  className={`sm mode-btn ${playMode === "source" && spliceEditing ? "primary" : ""} ${
                    activeClip?.splice_edit?.enabled || (selectedId === "CLEAN_CUT" && manifest.splice_edit?.enabled)
                      ? "has-dot-cyan"
                      : ""
                  }`}
                  disabled={jobRunning}
                  onClick={() => openSpliceEditor()}
                  title="在原片或当前切片时间轴上直接删段、切分与拖拽重排拼接（再次点击退出编辑）"
                >
                  剪接片段
                </button>
                <span className="toolbar-sep" />
                <span className="mono">{fmtTime(currentTime)}</span>
                {!isFocusEditing && liveCropForPreview && !visualEditing && playMode === "source" && (
                  <>
                    <button
                      type="button"
                      className="sm"
                      onClick={() => setCropPreviewOnly((v) => !v)}
                      title="切换仅看裁剪框内合成画面，或对照原画查看裁剪与遮蔽位置"
                    >
                      {cropPreviewOnly ? "仅看框内" : "原画对照"}
                    </button>
                    {effectiveCropDims && (
                      <span className="mono" style={{ color: "#22d3ee", fontSize: 11 }}>
                        {effectiveCropDims.pw}×{effectiveCropDims.ph}
                      </span>
                    )}
                  </>
                )}
              </div>
              <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
                {isFocusEditing ? (
                  <button
                    type="button"
                    className={`sm ${focusWideCanvas ? "primary" : ""}`}
                    onClick={() => setFocusWideCanvas((v) => !v)}
                    title="收起或恢复左右侧栏，最大化视频编辑画布"
                  >
                    {focusWideCanvas ? "显示侧栏" : "宽屏画布"}
                  </button>
                ) : (
                  !spliceEditing &&
                  activeSpliceEnabledSegs.length > 0 &&
                  playMode === "source" && (
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={previewSpliceOrder}
                        onChange={(e) => setPreviewSpliceOrder(e.target.checked)}
                      />
                      <span>按剪接顺序预览</span>
                    </label>
                  )
                )}
                {activeClip && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                    <input type="checkbox" checked={loopClip} onChange={(e) => setLoopClip(e.target.checked)} />
                    <span>区间循环</span>
                  </label>
                )}
              </div>
            </div>
            <div className="player-wrap">
              <VideoCropOverlay
                videoRef={videoRef}
                mediaSrc={mediaSrc}
                playMode={playMode}
                sourceWidth={manifest.source.width || 1920}
                sourceHeight={manifest.source.height || 1080}
                effectiveCrop={liveCropForPreview}
                visualEditing={visualEditing}
                drawTool={drawTool}
                editPreviewCropped={editPreviewCropped}
                hasCropDraft={cropDraftDirty}
                draftRect={cropDraft}
                previewCroppedOnly={cropPreviewOnly}
                onDraftChange={handleCropDraftChange}
                onDrawToolChange={setDrawTool}
                effectiveBlurRegions={liveBlursForPreview}
                hasBlurDraft={blurDraftDirty}
                blurDraftRegions={blurDraftRegions}
                selectedBlurId={selectedBlurId}
                defaultBlurEffect={defaultBlurEffect}
                defaultBlurStrength={defaultBlurStrength}
                defaultBlurShape={defaultBlurShape}
                candidateTargets={candidateTargets}
                onPickCandidateTarget={handlePickCandidateTarget}
                onBlurTargetTouched={(rid) => {
                  setBlurPickedIds((prev) => ({ ...prev, [rid]: true }));
                  setCandidateTargets([]);
                }}
                onBlurDraftChange={handleBlurDraftChange}
                onSelectBlurId={setSelectedBlurId}
                onTimeUpdate={handleTimeUpdate}
                onLoadedMetadata={(e) => {
                  if (activeClip && playMode === "source" && e.currentTarget.currentTime < 0.2) {
                    e.currentTarget.currentTime = activeClip.start_s;
                  }
                }}
              />
              {spliceEditing && playMode === "source" && (
                <SpliceTimelineEditor
                  scope={spliceScope}
                  canSwitchScope={Boolean(activeClip)}
                  onScopeChange={handleSpliceScopeChange}
                  activeClip={activeClip}
                  durationS={getSourceDurationForManifest(manifest)}
                  currentTime={currentTime}
                  utterances={manifest.utterances || []}
                  cutSegments={manifest.cut_segments || []}
                  segments={spliceDraftSegments}
                  dirty={spliceDraftDirty}
                  hasSavedSplice={hasSavedSpliceForScope}
                  saving={spliceSaving}
                  previewSpliceOrder={previewSpliceOrder}
                  onPreviewSpliceOrderChange={setPreviewSpliceOrder}
                  instructBusy={spliceInstructBusy}
                  instructMessage={spliceInstructMsg}
                  onInstruct={handleSpliceInstruct}
                  fitNonce={spliceFitNonce}
                  onSegmentsChange={handleSpliceDraftChange}
                  onSeek={seekTo}
                  onPlayFromStart={handlePlaySpliceFromStart}
                  onSave={() => void handleSaveSplice(false)}
                  onSaveAndRender={() => void handleSaveSplice(true)}
                  onSaveAsNewClip={(t) => void handleSaveAsNewClipFromSplice(t)}
                  onResetToOriginal={handleResetSpliceDraft}
                  onClearSaved={() => void handleClearSavedSplice()}
                  onClose={() => {
                    setSpliceEditing(false);
                    setSpliceDraftDirty(false);
                    setFocusWideCanvas(false);
                  }}
                />
              )}
              {visualEditing && playMode === "source" && (
                <div className="visual-edit-panel visual-edit-compact">
                  {drawTool === "crop" ? (
                    <div className="visual-edit-row">
                      <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
                        <span className="visual-edit-tag visual-edit-tag-crop">裁剪</span>
                        {effectiveCropDims ? (
                          <span className="mono" style={{ color: "#22d3ee", fontSize: 11 }}>
                            {effectiveCropDims.pw}×{effectiveCropDims.ph} px
                          </span>
                        ) : (
                          <span style={{ color: "var(--text-2)", fontSize: 11 }}>全画幅</span>
                        )}
                        {activeClip && (
                          <>
                            <select
                              aria-label="裁剪作用域"
                              className="compact-select"
                              value={cropEditScope}
                              onChange={(e) => handleCropScopeChange(e.target.value as "project" | "clip")}
                              disabled={cropSaving}
                            >
                              <option value="project">全局</option>
                              <option value="clip">当前切片</option>
                            </select>
                            {activeClip.crop_override && (
                              <button
                                type="button"
                                className="sm"
                                disabled={cropSaving}
                                onClick={handleInheritClipCrop}
                              >
                                跟随全局
                              </button>
                            )}
                          </>
                        )}
                        <span className="toolbar-sep" />
                        <button
                          type="button"
                          className="sm"
                          onClick={() => {
                            handleCropDraftChange({ x: 0, y: 0, w: 1, h: 0.85 });
                            setEditPreviewCropped(false);
                          }}
                        >
                          去底15%
                        </button>
                        <button
                          type="button"
                          className="sm"
                          onClick={() => {
                            handleCropDraftChange({ x: 0, y: 0, w: 1, h: 0.8 });
                            setEditPreviewCropped(false);
                          }}
                        >
                          去底20%
                        </button>
                        <button
                          type="button"
                          className="sm"
                          onClick={() => {
                            handleCropDraftChange({ x: 0, y: 0, w: 1, h: 1 });
                            setEditPreviewCropped(false);
                          }}
                        >
                          全画幅
                        </button>
                        {liveCropForPreview && (
                          <button
                            type="button"
                            className={`sm ${editPreviewCropped ? "primary" : ""}`}
                            onClick={() => {
                              const next = !editPreviewCropped;
                              setEditPreviewCropped(next);
                              if (next) setDrawTool("blur");
                            }}
                            title="切换同画全景编辑，或直接查看裁剪+遮蔽最终合帧效果"
                          >
                            {editPreviewCropped ? "原画编辑" : "预览框内"}
                          </button>
                        )}
                        {(cropEditScope === "clip" ? activeClip?.crop_override?.mode !== "none" : manifest.crop?.enabled) && (
                          <button
                            type="button"
                            className="sm danger"
                            disabled={cropSaving || blurSaving}
                            onClick={handleDisableCropForScope}
                          >
                            {cropEditScope === "clip" ? "此切片不裁剪" : "关闭裁剪"}
                          </button>
                        )}
                      </div>
                      <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
                        {blurDraftDirty && (
                          <span className="tag" style={{ color: "#fbbf24" }}>
                            含遮蔽改动
                          </span>
                        )}
                        <button
                          type="button"
                          className="sm primary"
                          disabled={cropSaving || blurSaving}
                          onClick={handleApplyVisualEdits}
                        >
                          {cropSaving || blurSaving
                            ? "保存中..."
                            : blurDraftDirty
                            ? "应用裁剪与遮蔽"
                            : "应用裁剪"}
                        </button>
                        <button
                          type="button"
                          className="sm"
                          disabled={cropSaving || blurSaving}
                          onClick={handleCancelVisualEdits}
                        >
                          取消
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="visual-edit-row">
                        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
                          <span className="visual-edit-tag visual-edit-tag-blur">遮蔽</span>
                          {activeClip && (
                            <>
                              <select
                                aria-label="遮蔽作用域"
                                className="compact-select"
                                value={blurEditScope}
                                onChange={(e) => handleBlurScopeChange(e.target.value as "project" | "clip")}
                                disabled={blurSaving}
                              >
                                <option value="project">全局</option>
                                <option value="clip">当前切片</option>
                              </select>
                              {activeClip.blur_override && (
                                <button
                                  type="button"
                                  className="sm"
                                  disabled={blurSaving}
                                  onClick={handleInheritClipBlur}
                                >
                                  跟随全局
                                </button>
                              )}
                            </>
                          )}
                          <span className="toolbar-sep" />
                          {blurDraftRegions.map((r, i) => (
                            <button
                              key={r.region_id}
                              type="button"
                              className={`sm ${r.region_id === selectedBlurId ? "primary" : ""}`}
                              title={`#${i + 1} · ${blurShapeLabel(r.shape)} · ${blurEffectLabel(r.effect)}${
                                r.track_mode && r.track_mode !== "static" ? ` · ${blurTrackLabel(r.track_mode)}` : ""
                              }`}
                              onClick={() => {
                                setSelectedBlurId(r.region_id);
                                setDrawTool("blur");
                              }}
                            >
                              #{i + 1} {blurShapeLabel(r.shape)}
                            </button>
                          ))}
                          <button type="button" className="sm" onClick={() => handleAddBlurPreset("center")}>
                            + 区域
                          </button>
                          <button type="button" className="sm" onClick={() => handleAddBlurPreset("bottom")}>
                            + 底部字幕
                          </button>
                          <button type="button" className="sm" onClick={() => handleAddBlurPreset("top_right")}>
                            + 右上角标
                          </button>
                          {selectedBlurRegion && (
                            <button type="button" className="sm danger" onClick={handleRemoveSelectedBlur}>
                              删除此区
                            </button>
                          )}
                          {(blurEditScope === "clip"
                            ? activeClip?.blur_override?.mode !== "none"
                            : manifest.blur_mask?.enabled) && (
                            <button
                              type="button"
                              className="sm danger"
                              disabled={blurSaving || cropSaving}
                              onClick={handleDisableBlurForScope}
                            >
                              {blurEditScope === "clip" ? "此切片不遮蔽" : "关闭遮蔽"}
                            </button>
                          )}
                        </div>
                        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap" }}>
                          {liveCropForPreview && (
                            <button
                              type="button"
                              className={`sm ${editPreviewCropped ? "primary" : ""}`}
                              onClick={() => {
                                const next = !editPreviewCropped;
                                setEditPreviewCropped(next);
                                if (next) setDrawTool("blur");
                              }}
                              title="切换同画全景编辑，或直接查看裁剪+遮蔽最终合帧效果"
                            >
                              {editPreviewCropped ? "原画编辑" : "预览框内"}
                            </button>
                          )}
                          {cropDraftDirty && (
                            <span className="tag" style={{ color: "#22d3ee" }}>
                              含裁剪改动
                            </span>
                          )}
                          <button
                            type="button"
                            className="sm primary"
                            disabled={cropSaving || blurSaving}
                            onClick={handleApplyVisualEdits}
                          >
                            {cropSaving || blurSaving
                              ? "保存中..."
                              : cropDraftDirty
                              ? "应用裁剪与遮蔽"
                              : "应用遮蔽"}
                          </button>
                          <button
                            type="button"
                            className="sm"
                            disabled={cropSaving || blurSaving}
                            onClick={handleCancelVisualEdits}
                          >
                            取消
                          </button>
                        </div>
                      </div>

                      <div className="visual-edit-row visual-edit-row-sub">
                        <div className="blur-effect-pills">
                          <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                            <span style={{ color: "var(--text-2)" }}>形状</span>
                            <select
                              aria-label="遮蔽形状"
                              className="compact-select"
                              value={selectedBlurRegion?.shape ?? defaultBlurShape}
                              onChange={(e) => handleSetBlurShape(e.target.value as BlurShape)}
                            >
                              {BLUR_SHAPE_OPTIONS.map((opt) => (
                                <option key={opt.id} value={opt.id} title={opt.desc}>
                                  {opt.label}
                                </option>
                              ))}
                            </select>
                          </label>
                          <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                            <span style={{ color: "var(--text-2)" }}>效果</span>
                            <select
                              aria-label="遮蔽效果"
                              className="compact-select"
                              value={selectedBlurRegion?.effect ?? defaultBlurEffect}
                              onChange={(e) =>
                                handleUpdateSelectedBlur({ effect: e.target.value as BlurEffectStyle })
                              }
                            >
                              {BLUR_EFFECT_OPTIONS.map((opt) => (
                                <option key={opt.id} value={opt.id} title={opt.desc}>
                                  {opt.label}
                                </option>
                              ))}
                            </select>
                          </label>
                          {blurDraftRegions.length === 0 ? (
                            <span style={{ color: "var(--text-2)", fontSize: 11 }}>
                              在画面拖拽绘制遮蔽区，或点上方快捷添加
                            </span>
                          ) : (
                            <>
                              {(selectedBlurRegion?.effect ?? defaultBlurEffect) !== "solid_dark" && (
                                <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                                  <span style={{ color: "var(--text-2)" }}>强度</span>
                                  <input
                                    type="range"
                                    min={10}
                                    max={100}
                                    step={5}
                                    value={selectedBlurRegion?.strength ?? defaultBlurStrength}
                                    onChange={(e) =>
                                      handleUpdateSelectedBlur({ strength: Number(e.target.value) })
                                    }
                                    style={{ width: 68, accentColor: "#f59e0b" }}
                                  />
                                  <span className="mono" style={{ minWidth: 22, fontSize: 11 }}>
                                    {selectedBlurRegion?.strength ?? defaultBlurStrength}
                                  </span>
                                </label>
                              )}
                              {selectedBlurRegion && (
                                <label
                                  style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                                  title="开启后将遮蔽限制在字幕保护线以上，避免遮挡底部字幕"
                                >
                                  <input
                                    type="checkbox"
                                    checked={selectedBlurRegion.avoid_subtitle_y != null}
                                    onChange={(e) =>
                                      handleUpdateSelectedBlur({
                                        avoid_subtitle_y: e.target.checked ? 0.8 : null,
                                      })
                                    }
                                    style={{ accentColor: "#38bdf8" }}
                                  />
                                  <span style={{ color: "var(--text-1)" }}>避字幕</span>
                                  {typeof selectedBlurRegion.avoid_subtitle_y === "number" && (
                                    <>
                                      <input
                                        type="range"
                                        min={65}
                                        max={95}
                                        step={1}
                                        value={Math.round(selectedBlurRegion.avoid_subtitle_y * 100)}
                                        onChange={(e) =>
                                          handleUpdateSelectedBlur({
                                            avoid_subtitle_y: Number(e.target.value) / 100,
                                          })
                                        }
                                        style={{ width: 62, accentColor: "#38bdf8" }}
                                      />
                                      <span className="mono" style={{ color: "#bae6fd", minWidth: 28, fontSize: 11 }}>
                                        {Math.round(selectedBlurRegion.avoid_subtitle_y * 100)}%
                                      </span>
                                    </>
                                  )}
                                </label>
                              )}
                              {selectedBlurRegion && (() => {
                                const rawMode = selectedBlurRegion.track_mode ?? "static";
                                const curMode: BlurTrackMode =
                                  rawMode === "auto" || rawMode === "animal" ? "object" : rawMode;
                                const isFaceOrPerson = curMode === "face" || curMode === "person";
                                const hasKeyframes = (selectedBlurRegion.track_keyframes?.length || 0) > 0;
                                const targetPicked = Boolean(
                                  blurPickedIds[selectedBlurRegion.region_id] || hasKeyframes
                                );
                                return (
                                  <>
                                    <span className="toolbar-sep" />
                                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                                      <span style={{ color: "var(--text-2)" }}>追踪</span>
                                      <select
                                        aria-label="动态追踪模式"
                                        className="compact-select"
                                        value={curMode}
                                        disabled={blurTracking || detectingTargets}
                                        onChange={(e) => handleSetBlurTrackMode(e.target.value as BlurTrackMode)}
                                      >
                                        {BLUR_TRACK_OPTIONS.map((opt) => (
                                          <option key={opt.id} value={opt.id} title={opt.desc}>
                                            {opt.label}
                                          </option>
                                        ))}
                                      </select>
                                    </label>
                                    {curMode !== "static" && (
                                      <>
                                        {isFaceOrPerson && (
                                          <button
                                            type="button"
                                            className="sm"
                                            disabled={detectingTargets || blurTracking}
                                            onClick={() => void handleDetectFrameTargets(curMode)}
                                            title="识别当前播放帧上出现的所有人脸或人物，点击绿框锁定目标"
                                          >
                                            {detectingTargets
                                              ? "识别中..."
                                              : candidateTargets.length > 0
                                              ? `重识当前帧 (${candidateTargets.length})`
                                              : "识别当前帧"}
                                          </button>
                                        )}
                                        <button
                                          type="button"
                                          className="sm primary"
                                          disabled={
                                            blurTracking ||
                                            detectingTargets ||
                                            blurSaving ||
                                            cropSaving ||
                                            !targetPicked
                                          }
                                          onClick={() => void handleTrackSelectedBlur()}
                                          title={
                                            targetPicked
                                              ? "以当前已选中目标为起点，前后双向追踪移动轨迹"
                                              : "请先在画面中点选识别框或大致框选目标"
                                          }
                                        >
                                          {blurTracking
                                            ? "追踪中..."
                                            : hasKeyframes
                                            ? `重追 (${selectedBlurRegion.track_keyframes?.length}帧)`
                                            : "开始追踪"}
                                        </button>
                                        {blurTrackMsg && (
                                          <span style={{ color: "#86efac", fontSize: 11 }}>{blurTrackMsg}</span>
                                        )}
                                        {!blurTrackMsg && !targetPicked && (
                                          <span style={{ color: "#fcd34d", fontSize: 11 }}>
                                            {isFaceOrPerson ? "先点绿框或拖帧识别" : "先框选目标再追踪"}
                                          </span>
                                        )}
                                      </>
                                    )}
                                  </>
                                );
                              })()}
                            </>
                          )}
                          {(selectedBlurRegion?.shape ?? defaultBlurShape) === "polygon" && (
                            <span style={{ color: "var(--text-2)", fontSize: 11 }}>
                              按住画面自由画圈闭合
                            </span>
                          )}
                        </div>
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>

            <div
              role="separator"
              aria-orientation="horizontal"
              aria-label="调节右下面板高度"
              tabIndex={0}
              className={`split-handle split-handle-h ${resizingAxis === "row" ? "dragging" : ""}`}
              onPointerDown={startBottomResize}
              onDoubleClick={() => {
                const defH = clampBottomHeight(380);
                setBottomPaneHeight(defH);
                persistBottomHeight(defH);
              }}
              onKeyDown={handleBottomHandleKeyDown}
              title="上下拖拽调节右下面板高度，双击恢复默认"
            />

            <div className="center-bottom-pane">
            {selectedId === "CLEAN_CUT" ? (
              <>
                {/* Unified Clean Cut Inspector & Publish Card */}
                <div className="clip-inspector-bar" style={{ flexDirection: "row", gap: 14, alignItems: "center" }}>
                  <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 7 }}>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <span style={{ color: "#fca5a5", fontSize: 12, width: 56, fontWeight: 600 }}>净版标题</span>
                      <input
                        type="text"
                        style={{
                          flex: 1,
                          fontWeight: 600,
                          color: "#fee2e2",
                          border: titleDraft.trim().length > BILI_TITLE_MAX ? "1px solid #ef4444" : undefined,
                        }}
                        value={titleDraft}
                        onChange={(e) => setTitleDraft(e.target.value)}
                        onBlur={() =>
                          titleDraft.trim() &&
                          titleDraft !== (manifest.clean_cut?.title || "") &&
                          handlePatchCleanCut({ title: titleDraft.trim() })
                        }
                      />
                      <span
                        style={{
                          fontSize: 11,
                          flexShrink: 0,
                          fontWeight: titleDraft.trim().length > BILI_TITLE_MAX ? 700 : 400,
                          color: titleDraft.trim().length > BILI_TITLE_MAX ? "#f87171" : "var(--text-2)",
                        }}
                      >
                        {titleDraft.trim().length}/{BILI_TITLE_MAX}
                      </span>
                      <button
                        type="button"
                        className="sm"
                        disabled={cleanCutTitleSuggesting || jobRunning}
                        onClick={handleSuggestCleanCutTitle}
                        title="由 AI 根据全片中文主题与节目内容重新生成全片净版中文标题"
                      >
                        {cleanCutTitleSuggesting ? "生成中..." : "AI重新生成标题"}
                      </button>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56, paddingTop: 5 }}>封面标题</span>
                      <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 3 }}>
                        <input
                          type="text"
                          style={{ width: "100%" }}
                          placeholder={`留空则跟随净版标题（${titleDraft || manifest.clean_cut?.title || "全片净版"}）`}
                          value={coverTitleDraft}
                          onChange={(e) => setCoverTitleDraft(e.target.value)}
                          onKeyDown={(e) => e.key === "Enter" && handleSaveCoverTitleAndRefresh()}
                        />
                        {coverReuploadMsg && (
                          <span style={{ fontSize: 11, color: "var(--text-2)" }}>{coverReuploadMsg}</span>
                        )}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 4, flexShrink: 0 }}>
                        <button
                          type="button"
                          className="sm"
                          disabled={coverRefreshing || coverReuploading || jobRunning}
                          onClick={handleSaveCoverTitleAndRefresh}
                        >
                          {coverRefreshing ? "生成中..." : "更新封面"}
                        </button>
                        <button
                          type="button"
                          className="sm"
                          disabled={
                            coverReuploading ||
                            coverRefreshing ||
                            jobRunning ||
                            currentUploadedPlatforms.length === 0
                          }
                          onClick={handleReuploadCovers}
                          title={
                            currentUploadedPlatforms.length === 0
                              ? "仅在视频号 / B站 / 小红书任一平台有上传记录时可用"
                              : `将最新封面重新上传到已上传平台 (${currentUploadedPlatforms.join(", ")})`
                          }
                        >
                          {coverReuploading ? "重传中..." : "重传封面"}
                        </button>
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="sm primary"
                        disabled={jobRunning || !hasSubtitles}
                        onClick={handleScanCleanCut}
                        title={
                          hasSubtitles
                            ? "AI 结合视频关键帧与全片字幕扫描广告与政治敏感内容"
                            : "无字幕文件时不可执行基于字幕的广敏扫描，仍可直接渲染画面裁剪成片"
                        }
                      >
                        {jobRunning
                          ? "处理中..."
                          : tasks.desensitize && !tasks.remove_ads
                            ? "AI 仅扫描脱敏"
                            : tasks.remove_ads && !tasks.desensitize
                              ? "AI 仅扫描广告"
                              : "AI 扫描广告与敏感段"}
                      </button>
                      <button
                        type="button"
                        className="sm"
                        disabled={
                          jobRunning ||
                          (cleanCutStats.activeCount === 0 &&
                            !cleanCutStats.globalReplaceActive &&
                            !manifest.crop?.enabled &&
                            !(manifest.blur_mask?.enabled && manifest.blur_mask.regions?.some((r) => r.enabled)) &&
                            !hasProjectSplice)
                        }
                        onClick={() => handleRenderCleanCut(true)}
                        title={
                          cleanCutStats.activeCount === 0 &&
                          !cleanCutStats.globalReplaceActive &&
                          !manifest.crop?.enabled &&
                          !(manifest.blur_mask?.enabled && manifest.blur_mask.regions?.some((r) => r.enabled)) &&
                          !hasProjectSplice
                            ? "当前标准/开关下无生效剪切、脱敏、统一替换、裁剪、遮蔽或直接剪接项，无需输出全片净版"
                            : "对勾选的广告/政治敏感片段执行删段、遮蔽或词级替代（及全局统一替换/裁剪/固定遮蔽/直接剪接），输出全片净版 MP4 与封面"
                        }
                      >
                        {cleanCutStats.activeCount === 0 && hasProjectSplice
                          ? (manifest.clean_cut?.output_file ? "重渲剪接成片" : "渲染剪接成片")
                          : cleanCutStats.activeCount === 0 && hasGlobalCrop
                            ? (manifest.clean_cut?.output_file ? "重渲裁剪成片" : "渲染裁剪成片")
                            : cleanCutBadgeLabel === "全片脱敏"
                              ? (manifest.clean_cut?.output_file ? "重渲脱敏全片" : "渲染脱敏全片")
                              : cleanCutBadgeLabel === "全片去广告"
                                ? (manifest.clean_cut?.output_file ? "重渲去广告全片" : "渲染去广告全片")
                                : (manifest.clean_cut?.output_file ? "重渲全片净版" : "渲染全片净版")}
                      </button>
                      <button
                        type="button"
                        className={cleanCutPubJob ? "sm danger" : "sm primary"}
                        disabled={
                          cleanCutPubJob
                            ? Boolean(cleanCutPubJob.cancelling)
                            : (!manifest.clean_cut?.output_file || jobRunning)
                        }
                        onClick={() =>
                          cleanCutPubJob ? handleCancelPublishJob(cleanCutPubJob.job_id) : openPublishModal()
                        }
                      >
                        {cleanCutPubJob
                          ? cleanCutPubJob.cancelling
                            ? "正在中止发布..."
                            : "发布中 · 中止"
                          : "发布到 视频号 / B站 / 小红书…"}
                      </button>
                      {downloadHref && (
                        <button
                          type="button"
                          className="sm"
                          onClick={() => window.location.assign(downloadHref)}
                          title="将当前已渲染的成片保存到本地"
                        >
                          {downloadLabel}
                        </button>
                      )}
                      {renderPubBadges(manifest.clean_cut?.publish_records)}
                    </div>
                    {renderPublishDiagnostics("clean_cut", manifest.clean_cut?.publish_records)}
                  </div>
                  {currentCoverUrl && (
                    <a
                      href={currentCoverUrl}
                      target="_blank"
                      rel="noreferrer"
                      title="点击查看高清封面"
                      style={{ flexShrink: 0, display: "block" }}
                    >
                      <img
                        src={currentCoverUrl}
                        alt="全片净版封面"
                        style={{
                          width: 160,
                          height: 90,
                          objectFit: "contain",
                          background: "#05070b",
                          borderRadius: 6,
                          border: "1px solid var(--border)",
                          display: "block",
                        }}
                      />
                    </a>
                  )}
                </div>

                {/* Global Uniform Term Replacement Bar */}
                <div
                  style={{
                    padding: "7px 10px",
                    marginBottom: 8,
                    borderRadius: 6,
                    border: "1px solid var(--border)",
                    background: "var(--bg-2)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    fontSize: 11,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <label
                      style={{
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 6,
                        fontWeight: 600,
                        cursor: canMask && !jobRunning ? "pointer" : "not-allowed",
                        opacity: canMask ? 1 : 0.55,
                      }}
                      title={
                        canMask
                          ? "开启后将对全片及切片字幕统一执行下述词级替换（保留原声，不触发严格政治删段判定）"
                          : "缺少无字幕干净原片，无法重烧替换字幕"
                      }
                    >
                      <input
                        type="checkbox"
                        disabled={!canMask || jobRunning}
                        checked={Boolean(manifest.clean_cut?.global_replace_enabled)}
                        onChange={(e) => handlePatchCleanCut({ global_replace_enabled: e.target.checked })}
                      />
                      <span>全局统一替换（全片字幕生效）</span>
                      <span style={{ color: "var(--text-2)", fontWeight: 400 }}>
                        {!canMask
                          ? "（无干净原片不可用）"
                          : manifest.clean_cut?.global_replace_enabled
                            ? `已启用 · 命中 ${globalSubHitCount} 句`
                            : `未启用 · 预计命中 ${globalSubHitCount} 句`}
                      </span>
                    </label>
                    {manifest.clean_cut?.term_substitutions != null && (
                      <button
                        type="button"
                        className="sm"
                        disabled={jobRunning}
                        onClick={() => handlePatchCleanCut({ reset_term_substitutions: true })}
                      >
                        恢复默认词表
                      </button>
                    )}
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                    {activeTermSubs.map((rule) => (
                      <span
                        key={rule.rule_id || `${rule.source_zh}-${rule.source_en}`}
                        className="tag"
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          gap: 4,
                          opacity: rule.enabled ? 1 : 0.5,
                          background: rule.enabled ? "rgba(16, 185, 129, 0.14)" : "var(--bg-1)",
                          borderColor: rule.enabled ? "rgba(16, 185, 129, 0.4)" : "var(--border)",
                        }}
                      >
                        <input
                          type="checkbox"
                          checked={rule.enabled}
                          disabled={jobRunning}
                          onChange={(e) => {
                            const next = activeTermSubs.map((r) =>
                              r.rule_id === rule.rule_id ? { ...r, enabled: e.target.checked } : r
                            );
                            handlePatchCleanCut({ term_substitutions: next });
                          }}
                        />
                        <span>
                          {rule.source_zh ? `${rule.source_zh}→${rule.target_zh || "(不替换)"}` : ""}
                          {rule.source_zh && rule.source_en ? " | " : ""}
                          {rule.source_en ? `${rule.source_en}→${rule.target_en || "(保留原词)"}` : ""}
                        </span>
                        <button
                          type="button"
                          className="sm"
                          style={{ padding: "0 4px", minWidth: 16, height: 16, lineHeight: "14px" }}
                          disabled={jobRunning}
                          title="删除此替换规则"
                          onClick={() => {
                            const next = activeTermSubs.filter((r) => r.rule_id !== rule.rule_id);
                            handlePatchCleanCut({ term_substitutions: next });
                          }}
                        >
                          ×
                        </button>
                      </span>
                    ))}
                    <div style={{ display: "inline-flex", gap: 4, alignItems: "center", flexWrap: "wrap" }}>
                      <input
                        type="text"
                        placeholder="中文原词"
                        value={newSubSrcZh}
                        onChange={(e) => setNewSubSrcZh(e.target.value)}
                        style={{ width: 68, padding: "2px 5px", fontSize: 11 }}
                      />
                      <span>→</span>
                      <input
                        type="text"
                        placeholder="替换为"
                        value={newSubDstZh}
                        onChange={(e) => setNewSubDstZh(e.target.value)}
                        style={{ width: 68, padding: "2px 5px", fontSize: 11 }}
                      />
                      <input
                        type="text"
                        placeholder="EN原词(可选)"
                        value={newSubSrcEn}
                        onChange={(e) => setNewSubSrcEn(e.target.value)}
                        style={{ width: 82, padding: "2px 5px", fontSize: 11 }}
                      />
                      <input
                        type="text"
                        placeholder="EN替换(可选)"
                        value={newSubDstEn}
                        onChange={(e) => setNewSubDstEn(e.target.value)}
                        style={{ width: 82, padding: "2px 5px", fontSize: 11 }}
                      />
                      <button
                        type="button"
                        className="sm"
                        disabled={jobRunning || (!newSubSrcZh.trim() && !newSubSrcEn.trim())}
                        onClick={() => {
                          const next: TermSubstitutionRule[] = [
                            ...activeTermSubs,
                            {
                              rule_id: `sub_${Date.now().toString(36)}`,
                              source_zh: newSubSrcZh.trim(),
                              target_zh: newSubDstZh.trim(),
                              source_en: newSubSrcEn.trim(),
                              target_en: newSubDstEn.trim(),
                              enabled: true,
                            },
                          ];
                          handlePatchCleanCut({ term_substitutions: next });
                          setNewSubSrcZh("");
                          setNewSubDstZh("");
                          setNewSubSrcEn("");
                          setNewSubDstEn("");
                        }}
                      >
                        + 添加
                      </button>
                    </div>
                  </div>
                </div>

                {/* Compact Clean Cut Segment Summary & Manual Marker */}
                {cleanCutStats.desensitizeScope === "clips" && (
                  <div
                    style={{
                      padding: "6px 10px",
                      marginBottom: 8,
                      borderRadius: 6,
                      border: "1px solid rgba(56, 189, 248, 0.35)",
                      background: "rgba(56, 189, 248, 0.08)",
                      color: "#bae6fd",
                      fontSize: 11,
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <span>
                      当前为「按切片脱敏」模式：涉政屏蔽段仅对已单独脱敏的切片生效，不会自动用于全片导出。
                    </span>
                    <button
                      type="button"
                      className="sm"
                      disabled={jobRunning}
                      onClick={() => handlePatchCleanCut({ desensitize_scope: "full_video" })}
                    >
                      切回全片脱敏
                    </button>
                  </div>
                )}
                <div className="clean-cut-toolbar">
                  <span>
                    共 {cleanCutStats.total} 段 · 生效 {cleanCutStats.activeCount} 段（去广 {cleanCutStats.adCount} / 删敏 {cleanCutStats.delPolCount} / 常规遮蔽 {cleanCutStats.normalMaskCount} / 精准遮蔽 {cleanCutStats.preciseCount}
                    {cleanCutStats.subCount > 0 ? ` / 替代 ${cleanCutStats.subCount}` : ""}
                    {cleanCutStats.polAllTotal > cleanCutStats.polTotal
                      ? ` · 已按当前标准放行 ${cleanCutStats.polAllTotal - cleanCutStats.polTotal} 段`
                      : ""}
                    {" · "}净删 {fmtTime(cleanCutStats.cutS)} · 净版约 {fmtTime(cleanCutStats.keptS)}）
                  </span>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                    {cleanCutStats.polAllTotal > 0 && canMask && (
                      <button
                        type="button"
                        className="sm"
                        disabled={extractingPreciseTerms || jobRunning}
                        onClick={() => handleExtractPreciseTerms(cleanCutStats.missingPreciseCount === 0)}
                        title="用 AI 仅提取不妥当政治人物/政体/中港台不规范称谓与定性判断词，用于「精准遮蔽+消音」模式"
                      >
                        {extractingPreciseTerms
                          ? "提取精准词中..."
                          : cleanCutStats.missingPreciseCount > 0
                            ? `AI提取精准词 (${cleanCutStats.missingPreciseCount})`
                            : "重提精准词"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="sm"
                      onClick={() => {
                        const s = Math.max(0, Math.round(currentTime * 10) / 10);
                        const e = Math.min(manifest.source.duration_s || s + 15, s + 15);
                        handlePatchCleanCut({
                          add_segment: {
                            kind: (manifest.clean_cut?.cut_political_sensitive ?? true) ? "political_sensitive" : "ad",
                            start_s: s,
                            end_s: e,
                            reason: "人工从播放指针添加屏蔽段",
                          },
                        });
                      }}
                      title="以当前播放器时间为起点添加 15 秒人工屏蔽段（添加后可微调）"
                    >
                      + 在当前指针({fmtTime(currentTime)})添加屏蔽段
                    </button>
                  </div>
                </div>

                {/* Cut Segments Review List */}
                <div className="subtitle-list scroller">
                  {(manifest.cut_segments || []).length === 0 ? (
                    <div className="empty-state" style={{ padding: 28 }}>
                      {!hasSubtitles
                        ? hasGlobalCrop
                          ? "无字幕纯画幅裁剪模式：已设置全局裁剪区域，点击上方「渲染裁剪成片」即可导出（也可点击下方「+ 在当前指针添加屏蔽段」手动剪切不需要的时间段）。"
                          : "无字幕模式：请点击播放器下方「裁剪画面」框选保留画幅区域并应用，即可直接渲染导出。"
                        : cleanCutStats.isScanned
                          ? `已完成「${cleanCutStats.adsScanned && cleanCutStats.polScanned ? "脱敏+去广告" : cleanCutStats.polScanned ? "脱敏" : "去广告"}」扫描，本片未检出需要处理的片段（无需额外剪除；如有需要可点击上方「+ 在当前指针添加屏蔽段」手动添加）。`
                          : "尚未扫描广告与敏感片段。点击上方「AI 扫描」自动标记，或点击「在当前指针添加屏蔽段」手动标记。"}
                    </div>
                  ) : (
                    (manifest.cut_segments || []).map((seg: CutSegment) => {
                      const categoryActive =
                        seg.kind === "ad"
                          ? (manifest.clean_cut?.cut_ads ?? true)
                          : (manifest.clean_cut?.cut_political_sensitive ?? true);
                      const matchesProfile = cleanCutStats.matchesSeg(seg);
                      const isEffective = seg.enabled && categoryActive && matchesProfile;
                      const segEffAction = resolveSegActionFrontend(
                        seg,
                        manifest.clean_cut,
                        canMask,
                        substituteBlockReasons,
                        activeTermSubs,
                        manifest.utterances
                      );
                      const subBlockReason =
                        substituteBlockReasons[seg.cut_id] ||
                        (seg.substitute_allowed === false ? seg.substitute_forbidden_reason || "严格涉政场景禁用替代" : "") ||
                        ((seg.severity || "high") === "high" ? "高危法定红线段禁用词级替代" : "");
                      const isPreciseSeg = segEffAction === "precise_mask";
                      const segFullQuote = resolveCutSegmentQuote(seg, manifest?.utterances || []);
                      const segActionLabel =
                        segEffAction === "substitute"
                          ? "词级替代"
                          : segEffAction === "precise_mask"
                            ? "精准遮蔽"
                            : segEffAction === "mask"
                              ? "常规遮蔽"
                              : "删段";
                      return (
                        <div
                          key={seg.cut_id}
                          className="remix-row"
                          style={{ opacity: isEffective ? 1 : 0.45 }}
                        >
                          <input
                            type="checkbox"
                            checked={seg.enabled}
                            onChange={(e) =>
                              handlePatchCleanCut({
                                segments: [{ cut_id: seg.cut_id, enabled: e.target.checked }],
                              })
                            }
                          />
                          <div>
                            <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                              <select
                                aria-label="广敏类别"
                                value={seg.kind}
                                onChange={(e) =>
                                  handlePatchCleanCut({
                                    segments: [{ cut_id: seg.cut_id, kind: e.target.value }],
                                  })
                                }
                                style={{
                                  padding: "2px 6px",
                                  fontSize: 11,
                                  fontWeight: 600,
                                  background:
                                    seg.kind === "political_sensitive"
                                      ? "rgba(239, 68, 68, 0.2)"
                                      : "rgba(245, 158, 11, 0.2)",
                                  color: seg.kind === "political_sensitive" ? "#fca5a5" : "#fcd34d",
                                }}
                              >
                                <option value="ad">广告</option>
                                <option value="political_sensitive">政治敏感</option>
                              </select>
                              {seg.kind === "political_sensitive" && (
                                <select
                                  aria-label="风险级别"
                                  value={seg.severity || "high"}
                                  onChange={(e) =>
                                    handlePatchCleanCut({
                                      segments: [{ cut_id: seg.cut_id, severity: e.target.value }],
                                    })
                                  }
                                  style={{ padding: "2px 5px", fontSize: 11 }}
                                  title="内容本身的风险等级（高中低危），是否处理取决于顶部政审标准"
                                >
                                  <option value="high">高危</option>
                                  <option value="medium">中危</option>
                                  <option value="low">低危</option>
                                </select>
                              )}
                              {seg.kind === "political_sensitive" ? (
                                !matchesProfile ? (
                                  <span
                                    className="tag"
                                    style={{ background: "rgba(148, 163, 184, 0.16)", color: "#cbd5e1" }}
                                    title="当前政审标准不拦截该风险级别，本段将保留不处理"
                                  >
                                    已放行
                                  </span>
                                ) : !categoryActive ? (
                                  <span
                                    className="tag"
                                    style={{ background: "rgba(148, 163, 184, 0.16)", color: "#cbd5e1" }}
                                    title="顶部未勾选「去除政治敏感」"
                                  >
                                    未启用
                                  </span>
                                ) : isVisualOcrSeg(seg) ? (
                                  <select
                                    aria-label="画面文字处理方式"
                                    value={segEffAction === "delete" ? "delete" : "mask"}
                                    onChange={(e) =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, action: e.target.value }],
                                      })
                                    }
                                    style={{ padding: "2px 5px", fontSize: 11 }}
                                    title="画面文字默认仅对识别坐标框做局部马赛克模糊，不影响原声与翻译字幕"
                                  >
                                    <option value="mask">画面模糊</option>
                                    <option value="delete">删段</option>
                                  </select>
                                ) : (
                                  <select
                                    aria-label="单段脱敏方式"
                                    value={seg.action || "inherit"}
                                    onChange={async (e) => {
                                      const v = e.target.value;
                                      await handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, action: v }],
                                      });
                                      if (
                                        v === "precise_mask" &&
                                        !seg.precise_terms_extracted &&
                                        !(seg.precise_terms_zh && seg.precise_terms_zh.length > 0) &&
                                        !(seg.precise_terms_en && seg.precise_terms_en.length > 0)
                                      ) {
                                        await handleExtractPreciseTerms(false);
                                      }
                                    }}
                                    style={{ padding: "2px 5px", fontSize: 11 }}
                                    title={`覆盖本段处理方式（AI建议：${seg.recommended_action === "mask" ? "遮蔽" : "删段"}）`}
                                  >
                                    <option value="inherit">
                                      跟随全局（{segActionLabel}）
                                    </option>
                                    <option value="delete">删段</option>
                                    <option value="mask" disabled={!canMask}>
                                      常规遮蔽{!canMask ? "（无干净原片）" : ""}
                                    </option>
                                    <option value="precise_mask" disabled={!canMask}>
                                      精准遮蔽{!canMask ? "（无干净原片）" : ""}
                                    </option>
                                    <option value="substitute" disabled={!canMask || Boolean(subBlockReason)}>
                                      词级替代{subBlockReason ? "（严格场景禁用）" : !canMask ? "（无干净原片）" : ""}
                                    </option>
                                  </select>
                                )
                              ) : !categoryActive ? (
                                <span
                                  className="tag"
                                  style={{ background: "rgba(148, 163, 184, 0.16)", color: "#cbd5e1" }}
                                  title="顶部未勾选「去除广告」"
                                >
                                  未启用
                                </span>
                              ) : (
                                <span
                                  className="tag"
                                  style={{ background: "rgba(245, 158, 11, 0.16)", color: "#fcd34d" }}
                                >
                                  删段
                                </span>
                              )}
                              {seg.detector !== "llm" && (
                                <span className="tag">
                                  {seg.detector === "visual_ocr" ? "画面文字" : seg.detector === "visual" ? "画面" : "手动"}
                                </span>
                              )}
                              <span
                                className="utt-time"
                                onClick={() => {
                                  setPlayMode("source");
                                  seekTo(seg.start_s);
                                }}
                                title="点击在原片播放器跳转试看"
                              >
                                {fmtTime(seg.start_s)}–{fmtTime(seg.end_s)} ({(seg.end_s - seg.start_s).toFixed(1)}s)
                              </span>
                              {seg.chapter_title && (
                                <span style={{ color: "var(--text-2)", fontSize: 11 }}>
                                  [{seg.chapter_title}]
                                </span>
                              )}
                              {seg.kind === "political_sensitive" &&
                                subBlockReason &&
                                (seg.action === "substitute" ||
                                  ((seg.action || "inherit") === "inherit" &&
                                    cleanCutStats.politicalAction === "substitute")) && (
                                  <span
                                    className="tag"
                                    style={{ background: "rgba(239, 68, 68, 0.16)", color: "#fca5a5" }}
                                    title={subBlockReason}
                                  >
                                    严格场景禁用替代 → 自动回退{segActionLabel}
                                  </span>
                                )}
                            </div>
                            <div style={{ marginTop: 4, color: "var(--text-0)", fontSize: 12 }}>
                              说明：{seg.reason || "命中合规/广告规则"}
                            </div>
                            {segFullQuote && (
                              <div
                                style={{
                                  marginTop: 3,
                                  color: "var(--text-2)",
                                  fontSize: 12,
                                  lineHeight: 1.5,
                                  whiteSpace: "pre-wrap",
                                  wordBreak: "break-word",
                                }}
                              >
                                原文：{segFullQuote}
                              </div>
                            )}
                            {seg.kind === "political_sensitive" && (
                              <div style={{ marginTop: 5, display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center", fontSize: 11 }}>
                                {isVisualOcrSeg(seg) ? (
                                  <span style={{ color: "#7dd3fc" }}>
                                    局部模糊画面文字 ({seg.visual_boxes?.length || 0} 处区域 · 保留原声与字幕)
                                  </span>
                                ) : isPreciseSeg ? (
                                  <>
                                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)" }}>
                                      精准中文词:
                                      <input
                                        key={`pzh-${seg.cut_id}-${(seg.precise_terms_zh || []).join(",")}`}
                                        type="text"
                                        defaultValue={(seg.precise_terms_zh || []).join(", ")}
                                        placeholder="仅屏蔽政治体/不规范称谓/定性词（留空不整段消音）"
                                        style={{ width: 200, padding: "2px 6px", fontSize: 11 }}
                                        onBlur={(e) => {
                                          const parsed = e.target.value
                                            .split(/[,，、]/)
                                            .map((x) => x.trim())
                                            .filter(Boolean);
                                          if (parsed.join(",") !== (seg.precise_terms_zh || []).join(",")) {
                                            handlePatchCleanCut({
                                              segments: [{ cut_id: seg.cut_id, precise_terms_zh: parsed }],
                                            });
                                          }
                                        }}
                                      />
                                    </label>
                                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)" }}>
                                      精准英文消音词:
                                      <input
                                        key={`pen-${seg.cut_id}-${(seg.precise_terms_en || []).join(",")}`}
                                        type="text"
                                        defaultValue={(seg.precise_terms_en || []).join(", ")}
                                        placeholder="例: Xi Jinping, aggressor, purges"
                                        style={{ width: 200, padding: "2px 6px", fontSize: 11 }}
                                        onBlur={(e) => {
                                          const parsed = e.target.value
                                            .split(/[,，、]/)
                                            .map((x) => x.trim())
                                            .filter(Boolean);
                                          if (parsed.join(",") !== (seg.precise_terms_en || []).join(",")) {
                                            handlePatchCleanCut({
                                              segments: [{ cut_id: seg.cut_id, precise_terms_en: parsed }],
                                            });
                                          }
                                        }}
                                      />
                                    </label>
                                  </>
                                ) : (
                                  <>
                                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)" }}>
                                      中文屏蔽词:
                                      <input
                                        key={`tzh-${seg.cut_id}-${(seg.sensitive_terms_zh || []).join(",")}`}
                                        type="text"
                                        defaultValue={(seg.sensitive_terms_zh || []).join(", ")}
                                        placeholder="留空则整句替换[已脱敏]"
                                        style={{ width: 170, padding: "2px 6px", fontSize: 11 }}
                                        onBlur={(e) => {
                                          const parsed = e.target.value
                                            .split(/[,，、]/)
                                            .map((x) => x.trim())
                                            .filter(Boolean);
                                          if (parsed.join(",") !== (seg.sensitive_terms_zh || []).join(",")) {
                                            handlePatchCleanCut({
                                              segments: [{ cut_id: seg.cut_id, sensitive_terms_zh: parsed }],
                                            });
                                          }
                                        }}
                                      />
                                    </label>
                                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--text-2)" }}>
                                      英文屏蔽/消音词:
                                      <input
                                        key={`ten-${seg.cut_id}-${(seg.sensitive_terms_en || []).join(",")}`}
                                        type="text"
                                        defaultValue={(seg.sensitive_terms_en || []).join(", ")}
                                        placeholder="例: Xi Jinping, China"
                                        style={{ width: 190, padding: "2px 6px", fontSize: 11 }}
                                        onBlur={(e) => {
                                          const parsed = e.target.value
                                            .split(/[,，、]/)
                                            .map((x) => x.trim())
                                            .filter(Boolean);
                                          if (parsed.join(",") !== (seg.sensitive_terms_en || []).join(",")) {
                                            handlePatchCleanCut({
                                              segments: [{ cut_id: seg.cut_id, sensitive_terms_en: parsed }],
                                            });
                                          }
                                        }}
                                      />
                                    </label>
                                  </>
                                )}
                              </div>
                            )}
                          </div>
                          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                            {typeof seg.start_utt === "number" && typeof seg.end_utt === "number" ? (
                              <>
                                <div style={{ display: "flex", gap: 3 }}>
                                  <button
                                    type="button"
                                    className="sm"
                                    title="起点提前1句字幕"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, start_utt: Math.max(0, (seg.start_utt || 0) - 1) }],
                                      })
                                    }
                                  >
                                    起-1句
                                  </button>
                                  <button
                                    type="button"
                                    className="sm"
                                    title="起点延后1句字幕"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [
                                          {
                                            cut_id: seg.cut_id,
                                            start_utt: Math.min(seg.end_utt || 0, (seg.start_utt || 0) + 1),
                                          },
                                        ],
                                      })
                                    }
                                  >
                                    起+1句
                                  </button>
                                </div>
                                <div style={{ display: "flex", gap: 3 }}>
                                  <button
                                    type="button"
                                    className="sm"
                                    title="终点提前1句字幕"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [
                                          {
                                            cut_id: seg.cut_id,
                                            end_utt: Math.max(seg.start_utt || 0, (seg.end_utt || 0) - 1),
                                          },
                                        ],
                                      })
                                    }
                                  >
                                    止-1句
                                  </button>
                                  <button
                                    type="button"
                                    className="sm"
                                    title="终点延后1句字幕"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, end_utt: (seg.end_utt || 0) + 1 }],
                                      })
                                    }
                                  >
                                    止+1句
                                  </button>
                                </div>
                              </>
                            ) : (
                              <>
                                <div style={{ display: "flex", gap: 3 }}>
                                  <button
                                    type="button"
                                    className="sm"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, start_s: Math.max(0, seg.start_s - 2) }],
                                      })
                                    }
                                  >
                                    起-2s
                                  </button>
                                  <button
                                    type="button"
                                    className="sm"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, start_s: Math.min(seg.end_s - 0.5, seg.start_s + 2) }],
                                      })
                                    }
                                  >
                                    起+2s
                                  </button>
                                </div>
                                <div style={{ display: "flex", gap: 3 }}>
                                  <button
                                    type="button"
                                    className="sm"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, end_s: Math.max(seg.start_s + 0.5, seg.end_s - 2) }],
                                      })
                                    }
                                  >
                                    止-2s
                                  </button>
                                  <button
                                    type="button"
                                    className="sm"
                                    onClick={() =>
                                      handlePatchCleanCut({
                                        segments: [{ cut_id: seg.cut_id, end_s: seg.end_s + 2 }],
                                      })
                                    }
                                  >
                                    止+2s
                                  </button>
                                </div>
                              </>
                            )}
                            <button
                              type="button"
                              className="sm"
                              style={{ color: "#fca5a5" }}
                              onClick={() => handlePatchCleanCut({ delete_ids: [seg.cut_id] })}
                            >
                              删除此段
                            </button>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              </>
            ) : selectedId === "REMIX" ? (
              <>
                {/* Compact Remix Mode & One-Click Generate/Render Bar */}
                {(() => {
                  const explicitSrc = Array.isArray(manifest.remix.source_clip_ids)
                    ? manifest.remix.source_clip_ids
                    : null;
                  const srcMode: "compilation" | "manual_clips" | "prompt" | "ai_auto" =
                    manifest.remix.source_mode &&
                    ["compilation", "manual_clips", "prompt", "ai_auto"].includes(manifest.remix.source_mode)
                      ? manifest.remix.source_mode
                      : explicitSrc !== null
                        ? explicitSrc.length > 0
                          ? "manual_clips"
                          : "ai_auto"
                        : "compilation";
                  const activeSrcSet = new Set(
                    explicitSrc !== null
                      ? explicitSrc
                      : manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id)
                  );
                  const remainingToAdd = manifest.clips.filter(
                    (c) => !manifest.remix.items.some((it) => it.source_clip_id === c.clip_id)
                  );
                  const canGenerate =
                    !jobRunning &&
                    (srcMode === "compilation"
                      ? compilationClips.length > 0
                      : srcMode === "manual_clips"
                        ? activeSrcSet.size > 0 || (Boolean(manifest.remix.manual_script_locked) && enabledRemixItemCount > 0)
                        : srcMode === "prompt"
                          ? Boolean(remixPromptDraft.trim()) && manifest.clips.length > 0
                          : manifest.clips.length > 0 || (manifest.remix_only_pool?.length || 0) > 0);

                  const handleGenerateRemix = async () => {
                    if (srcMode === "prompt") {
                      await handlePatchRemix({
                        source_mode: "prompt",
                        custom_prompt: remixPromptDraft.trim(),
                      });
                      handleRun(["replan_remix", "render"], true, ["remix"]);
                    } else if (srcMode === "manual_clips" && manifest.remix.manual_script_locked && enabledRemixItemCount > 0) {
                      handleRenderRemix(true);
                    } else {
                      handleRun(["replan_remix", "render"], true, ["remix"]);
                    }
                  };

                  return (
                    <div
                      className="clean-cut-toolbar"
                      style={{ flexDirection: "column", alignItems: "stretch", gap: 6 }}
                    >
                      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                        <span style={{ fontWeight: 600, color: "var(--text-1)", whiteSpace: "nowrap" }}>混剪模式：</span>
                        <select
                          aria-label="混剪模式"
                          disabled={jobRunning}
                          value={srcMode}
                          onChange={(e) => {
                            const nextMode = e.target.value as
                              | "compilation"
                              | "manual_clips"
                              | "prompt"
                              | "ai_auto";
                            if (nextMode === "manual_clips") {
                              const fallback = manifest.clips
                                .filter((c) => c.enabled)
                                .map((c) => c.clip_id);
                              const nextIds =
                                fallback.length > 0
                                  ? fallback
                                  : manifest.clips.slice(0, 1).map((c) => c.clip_id);
                              handlePatchRemix({ source_mode: nextMode, source_clip_ids: nextIds });
                            } else {
                              handlePatchRemix({ source_mode: nextMode, clear_source_clip_ids: true });
                            }
                          }}
                          style={{ padding: "3px 6px", fontSize: 12 }}
                        >
                          <option value="compilation">基于集锦片段（默认）</option>
                          <option value="manual_clips">手动勾选片段</option>
                          <option value="prompt">按 Prompt 定向提取</option>
                          <option value="ai_auto">完全由 AI 自主精选</option>
                        </select>

                        {srcMode === "prompt" ? (
                          <input
                            type="text"
                            aria-label="混剪定向提取 Prompt"
                            disabled={jobRunning}
                            value={remixPromptDraft}
                            onChange={(e) => setRemixPromptDraft(e.target.value)}
                            onBlur={() => {
                              if (remixPromptDraft.trim() !== (manifest.remix.custom_prompt || "").trim()) {
                                handlePatchRemix({
                                  source_mode: "prompt",
                                  custom_prompt: remixPromptDraft.trim(),
                                });
                              }
                            }}
                            onKeyDown={(e) => e.key === "Enter" && canGenerate && handleGenerateRemix()}
                            placeholder="输入提取要求，如：只提取个人成长经历与商业思维"
                            style={{ flex: 1, minWidth: 200, padding: "3px 8px", fontSize: 12 }}
                          />
                        ) : (
                          <span style={{ fontSize: 11, color: "var(--text-2)", flex: 1, minWidth: 120 }}>
                            {srcMode === "compilation"
                              ? `同步集锦 ${compilationClips.length} 支切片 · 当前 ${enabledRemixItemCount} 段`
                              : srcMode === "manual_clips"
                                ? manifest.remix.manual_script_locked
                                  ? `已锁定人工段落 (${enabledRemixItemCount}/${manifest.remix.items.length})`
                                  : `已选 ${activeSrcSet.size} 支切片 · 当前 ${enabledRemixItemCount} 段`
                                : `全片 ${manifest.clips.length} 支候选 · 当前 ${enabledRemixItemCount} 段`}
                          </span>
                        )}

                        <button
                          type="button"
                          className="sm primary"
                          style={{ marginLeft: "auto", whiteSpace: "nowrap" }}
                          disabled={!canGenerate}
                          onClick={handleGenerateRemix}
                          title="按当前混剪模式重排脚本并自动渲染混剪成片与封面"
                        >
                          {jobRunning ? "生成中..." : "生成混剪"}
                        </button>
                      </div>

                      {srcMode === "manual_clips" && manifest.clips.length > 0 && (
                        <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap", fontSize: 11 }}>
                          <span style={{ color: "var(--text-2)" }}>切片：</span>
                          {manifest.clips.map((c) => {
                            const on = activeSrcSet.has(c.clip_id);
                            return (
                              <button
                                key={c.clip_id}
                                type="button"
                                className={`sm ${on ? "primary" : ""}`}
                                style={{ padding: "1px 6px", fontSize: 11 }}
                                title={c.title}
                                disabled={jobRunning}
                                onClick={() => {
                                  const nextSet = new Set(activeSrcSet);
                                  if (on) nextSet.delete(c.clip_id);
                                  else nextSet.add(c.clip_id);
                                  handlePatchRemix({
                                    source_mode: "manual_clips",
                                    source_clip_ids: manifest.clips
                                      .filter((x) => nextSet.has(x.clip_id))
                                      .map((x) => x.clip_id),
                                  });
                                }}
                              >
                                #{String(c.index).padStart(2, "0")}
                              </button>
                            );
                          })}
                          <button
                            type="button"
                            className="sm"
                            style={{ padding: "1px 6px", fontSize: 11 }}
                            disabled={jobRunning}
                            onClick={() =>
                              handlePatchRemix({
                                source_mode: "manual_clips",
                                source_clip_ids: manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id),
                              })
                            }
                          >
                            同步左侧
                          </button>
                          <div style={{ display: "flex", gap: 4, marginLeft: "auto", flexWrap: "wrap" }}>
                            <button
                              type="button"
                              className="sm"
                              style={{ padding: "1px 6px", fontSize: 11 }}
                              disabled={jobRunning || manifest.remix.items.length === 0}
                              onClick={() =>
                                handlePatchRemix({
                                  items: manifest.remix.items.map((it) => ({ remix_id: it.remix_id, enabled: true })),
                                })
                              }
                            >
                              全选段落
                            </button>
                            <button
                              type="button"
                              className="sm"
                              style={{ padding: "1px 6px", fontSize: 11 }}
                              disabled={jobRunning || manifest.remix.items.length === 0}
                              onClick={() =>
                                handlePatchRemix({
                                  items: manifest.remix.items.map((it) => ({ remix_id: it.remix_id, enabled: false })),
                                })
                              }
                            >
                              全不选
                            </button>
                            <select
                              aria-label="手动加入切片到混剪"
                              disabled={jobRunning || manifest.clips.length === 0}
                              value=""
                              onChange={(e) => {
                                if (e.target.value) {
                                  handlePatchRemix({ add_clip_id: e.target.value });
                                }
                              }}
                              style={{ padding: "1px 5px", fontSize: 11, maxWidth: 145 }}
                            >
                              <option value="">+ 加入切片…</option>
                              {(remainingToAdd.length > 0 ? remainingToAdd : manifest.clips).map((c) => (
                                <option key={c.clip_id} value={c.clip_id}>
                                  #{String(c.index).padStart(2, "0")} {c.title}
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })()}

                {/* Unified Remix Cover Title & Publish Card */}
                <div className="clip-inspector-bar" style={{ flexDirection: "row", gap: 14, alignItems: "center" }}>
                  <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 7 }}>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56 }}>混剪标题</span>
                      <input
                        type="text"
                        style={{
                          flex: 1,
                          fontWeight: 600,
                          border: titleDraft.trim().length > BILI_TITLE_MAX ? "1px solid #ef4444" : undefined,
                        }}
                        value={titleDraft}
                        onChange={(e) => setTitleDraft(e.target.value)}
                        onBlur={() =>
                          titleDraft.trim() &&
                          titleDraft !== manifest.remix.title &&
                          handlePatchRemix({ title: titleDraft.trim() })
                        }
                      />
                      <span
                        style={{
                          fontSize: 11,
                          flexShrink: 0,
                          fontWeight: titleDraft.trim().length > BILI_TITLE_MAX ? 700 : 400,
                          color: titleDraft.trim().length > BILI_TITLE_MAX ? "#f87171" : "var(--text-2)",
                        }}
                      >
                        {titleDraft.trim().length}/{BILI_TITLE_MAX}
                      </span>
                      <button
                        type="button"
                        className="sm"
                        disabled={remixTitleSuggesting || jobRunning}
                        onClick={handleSuggestRemixTitle}
                        title="由 AI 根据当前混剪段落重新生成中文标题"
                      >
                        {remixTitleSuggesting ? "生成中..." : "AI重新生成标题"}
                      </button>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56, paddingTop: 5 }}>封面标题</span>
                      <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 3 }}>
                        <input
                          type="text"
                          style={{ width: "100%" }}
                          placeholder={`留空则跟随混剪标题（${titleDraft || manifest.remix.title || "高光混剪"}）`}
                          value={coverTitleDraft}
                          onChange={(e) => setCoverTitleDraft(e.target.value)}
                          onKeyDown={(e) => e.key === "Enter" && handleSaveCoverTitleAndRefresh()}
                        />
                        {coverReuploadMsg && (
                          <span style={{ fontSize: 11, color: "var(--text-2)" }}>{coverReuploadMsg}</span>
                        )}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 4, flexShrink: 0 }}>
                        <button
                          type="button"
                          className="sm"
                          disabled={coverRefreshing || coverReuploading || jobRunning}
                          onClick={handleSaveCoverTitleAndRefresh}
                        >
                          {coverRefreshing ? "生成中..." : "更新封面"}
                        </button>
                        <button
                          type="button"
                          className="sm"
                          disabled={
                            coverReuploading ||
                            coverRefreshing ||
                            jobRunning ||
                            currentUploadedPlatforms.length === 0
                          }
                          onClick={handleReuploadCovers}
                          title={
                            currentUploadedPlatforms.length === 0
                              ? "仅在视频号 / B站 / 小红书任一平台有上传记录时可用"
                              : `将最新封面重新上传到已上传平台 (${currentUploadedPlatforms.join(", ")})`
                          }
                        >
                          {coverReuploading ? "重传中..." : "重传封面"}
                        </button>
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className={remixPubJob ? "sm danger" : "sm primary"}
                        disabled={
                          remixPubJob
                            ? Boolean(remixPubJob.cancelling)
                            : (!manifest.remix.output_file || jobRunning)
                        }
                        onClick={() => (remixPubJob ? handleCancelPublishJob(remixPubJob.job_id) : openPublishModal())}
                      >
                        {remixPubJob
                          ? remixPubJob.cancelling
                            ? "正在中止发布..."
                            : "发布中 · 中止"
                          : "发布到 视频号 / B站 / 小红书…"}
                      </button>
                      {downloadHref && (
                        <button
                          type="button"
                          className="sm"
                          onClick={() => window.location.assign(downloadHref)}
                          title="将当前已渲染的成片保存到本地"
                        >
                          {downloadLabel}
                        </button>
                      )}
                      {renderPubBadges(manifest.remix.publish_records)}
                    </div>
                    {renderPublishDiagnostics("remix", manifest.remix.publish_records)}
                  </div>
                  {currentCoverUrl && (
                    <a
                      href={currentCoverUrl}
                      target="_blank"
                      rel="noreferrer"
                      title="点击查看高清封面"
                      style={{ flexShrink: 0, display: "block" }}
                    >
                      <img
                        src={currentCoverUrl}
                        alt="混剪封面"
                        style={{
                          width: 160,
                          height: 90,
                          objectFit: "contain",
                          background: "#05070b",
                          borderRadius: 6,
                          border: "1px solid var(--border)",
                          display: "block",
                        }}
                      />
                    </a>
                  )}
                </div>

                {/* Collapsed Remix Advanced Options */}
                <details className="fold">
                  <summary>
                    ▸ 顶部导航条与音频选项（{remixStats.themeCount} 板块 / {remixStats.segmentCount} 段 · 预估 {fmtTime(remixStats.estTotalS)}）
                  </summary>
                  <div className="fold-body" style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center" }}>
                    <label>
                      {(navCfg.remix_style || navCfg.style) === "title_card" ? "段前卡片：" : "顶部导航条："}
                      <select
                        value={manifest.remix.card_mode}
                        onChange={(e) => handlePatchRemix({ card_mode: e.target.value })}
                        style={{ marginLeft: 4 }}
                      >
                        <option value="group">按主题组</option>
                        <option value="every">每段</option>
                        <option value="none">
                          {(navCfg.remix_style || navCfg.style) === "title_card" ? "不插卡" : "隐藏导航条"}
                        </option>
                      </select>
                    </label>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <input
                        type="checkbox"
                        checked={manifest.remix.enable_sfx}
                        onChange={(e) => handlePatchRemix({ enable_sfx: e.target.checked })}
                      />
                      <span>转场音效</span>
                    </label>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <input
                        type="checkbox"
                        checked={manifest.remix.enable_bgm}
                        onChange={(e) => handlePatchRemix({ enable_bgm: e.target.checked })}
                      />
                      <span>BGM 闪避</span>
                    </label>
                  </div>
                </details>

                {cleanCutStats.isScanned && (
                  <div
                    style={{
                      display: "flex",
                      gap: 8,
                      alignItems: "center",
                      flexWrap: "wrap",
                      fontSize: 12,
                      padding: "6px 10px",
                      borderRadius: 6,
                      background: "rgba(30, 41, 59, 0.55)",
                      border: "1px solid var(--border)",
                      marginBottom: 8,
                    }}
                  >
                    <span style={{ color: "var(--text-2)" }}>全局合规联动：</span>
                    {renderComplianceTags(remixCompliance, cleanCutStats.isScanned)}
                    {(() => {
                      const rb = getRenderBadge(manifest.remix, remixCompliance, cleanCutStats.isScanned, "待渲染");
                      return (
                        <span className={`tag ${rb.cls}`} title={rb.title}>
                          {rb.label}
                        </span>
                      );
                    })()}
                    {remixCompliance.overlappingSegs.length > 0 && (
                      <button
                        type="button"
                        className="sm"
                        style={{ marginLeft: "auto" }}
                        onClick={() => {
                          setSelectedId("CLEAN_CUT");
                          setPlayMode(manifest.clean_cut?.output_file ? "rendered" : "source");
                        }}
                      >
                        查看/微调明细
                      </button>
                    )}
                  </div>
                )}

                <div className="subtitle-list scroller">
                  {[...manifest.remix.items]
                    .sort((a, b) => a.order - b.order)
                    .map((it: RemixItem, idx) => {
                      const itComp = summarizeIntervalsCompliance(
                        [[it.start_s, it.end_s]],
                        manifest.cut_segments || [],
                        manifest.clean_cut,
                        cleanCutStats.matchesSeg,
                        canMask
                      );
                      return (
                      <div key={it.remix_id} className="remix-row" style={{ opacity: it.enabled && !itComp.isFullyCut ? 1 : 0.45 }}>
                        <input
                          type="checkbox"
                          checked={it.enabled}
                          onChange={(e) =>
                            handlePatchRemix({
                              items: [{ remix_id: it.remix_id, enabled: e.target.checked }],
                            })
                          }
                        />
                        <div>
                          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                            <span className="tag hot_topic">
                              #{it.order} {BEAT_LABELS[it.beat_type || ""] || it.role}
                            </span>
                            <input
                              key={`grp-${it.remix_id}-${it.group_label}`}
                              type="text"
                              defaultValue={it.group_label}
                              style={{ width: 105, padding: "2px 6px", fontSize: 12 }}
                              onBlur={(e) =>
                                e.target.value !== it.group_label &&
                                handlePatchRemix({
                                  items: [{ remix_id: it.remix_id, group_label: e.target.value }],
                                })
                              }
                            />
                            <input
                              key={`card-${it.remix_id}-${it.card_title}`}
                              type="text"
                              defaultValue={it.card_title}
                              style={{ width: 230, padding: "2px 6px", fontSize: 12 }}
                              onBlur={(e) =>
                                e.target.value !== it.card_title &&
                                handlePatchRemix({
                                  items: [{ remix_id: it.remix_id, card_title: e.target.value }],
                                })
                              }
                            />
                            <span
                              className="utt-time"
                              onClick={() => {
                                setPlayMode("source");
                                seekTo(it.start_s);
                              }}
                            >
                              {fmtTime(it.start_s)}–{fmtTime(it.end_s)} ({(it.end_s - it.start_s).toFixed(1)}s)
                            </span>
                            {itComp.overlappingSegs.length > 0 && renderComplianceTags(itComp, cleanCutStats.isScanned)}
                          </div>
                          <div style={{ marginTop: 4, color: "var(--text-1)" }}>{it.quote}</div>
                        </div>
                        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                          <button type="button" className="sm" onClick={() => moveRemixItem(idx, -1)}>
                            上移
                          </button>
                          <button type="button" className="sm" onClick={() => moveRemixItem(idx, 1)}>
                            下移
                          </button>
                          <button
                            type="button"
                            className="sm danger"
                            onClick={() => handlePatchRemix({ remove_remix_id: it.remix_id })}
                          >
                            移除
                          </button>
                        </div>
                      </div>
                      );
                    })}
                </div>
              </>
            ) : selectedId === "COMPILATION" ? (
              <>
                {/* Unified Compilation Cover Title & Publish Card */}
                <div className="clip-inspector-bar" style={{ flexDirection: "row", gap: 14, alignItems: "center" }}>
                  <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 7 }}>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56 }}>精选集名</span>
                      <input
                        type="text"
                        style={{
                          flex: 1,
                          fontWeight: 600,
                          border: titleDraft.trim().length > BILI_TITLE_MAX ? "1px solid #ef4444" : undefined,
                        }}
                        value={titleDraft}
                        onChange={(e) => setTitleDraft(e.target.value)}
                        onBlur={() =>
                          titleDraft.trim() &&
                          titleDraft !== (manifest.compilation?.title || "切片精选集") &&
                          handlePatchCompilation({ title: titleDraft.trim() })
                        }
                      />
                      <span
                        style={{
                          fontSize: 11,
                          flexShrink: 0,
                          fontWeight: titleDraft.trim().length > BILI_TITLE_MAX ? 700 : 400,
                          color: titleDraft.trim().length > BILI_TITLE_MAX ? "#f87171" : "var(--text-2)",
                        }}
                      >
                        {titleDraft.trim().length}/{BILI_TITLE_MAX}
                      </span>
                      <button
                        type="button"
                        className="sm"
                        disabled={compTitleSuggesting || jobRunning || manifest.clips.length === 0}
                        onClick={handleSuggestCompilationTitle}
                        title="由 AI 根据入选切片内容重新提炼精选集主题标题"
                      >
                        {compTitleSuggesting ? "提炼中..." : "AI提炼标题"}
                      </button>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56, paddingTop: 5 }}>封面标题</span>
                      <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 3 }}>
                        <input
                          type="text"
                          style={{ width: "100%" }}
                          placeholder={`留空则跟随精选集名（${titleDraft || manifest.compilation?.title || "切片精选集"}）`}
                          value={coverTitleDraft}
                          onChange={(e) => setCoverTitleDraft(e.target.value)}
                          onKeyDown={(e) => e.key === "Enter" && handleSaveCoverTitleAndRefresh()}
                        />
                        {coverReuploadMsg && (
                          <span style={{ fontSize: 11, color: "var(--text-2)" }}>{coverReuploadMsg}</span>
                        )}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 4, flexShrink: 0 }}>
                        <button
                          type="button"
                          className="sm"
                          disabled={coverRefreshing || coverReuploading || jobRunning || compilationClips.length === 0}
                          onClick={handleSaveCoverTitleAndRefresh}
                        >
                          {coverRefreshing ? "生成中..." : "更新封面"}
                        </button>
                        <button
                          type="button"
                          className="sm"
                          disabled={
                            coverReuploading ||
                            coverRefreshing ||
                            jobRunning ||
                            compilationClips.length === 0 ||
                            currentUploadedPlatforms.length === 0
                          }
                          onClick={handleReuploadCovers}
                          title={
                            currentUploadedPlatforms.length === 0
                              ? "仅在视频号 / B站 / 小红书任一平台有上传记录时可用"
                              : `将最新封面重新上传到已上传平台 (${currentUploadedPlatforms.join(", ")})`
                          }
                        >
                          {coverReuploading ? "重传中..." : "重传封面"}
                        </button>
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="sm"
                        disabled={jobRunning || compilationClips.length === 0}
                        onClick={() => handleRenderCompilation(true)}
                        title="仅单独渲染当前精选集（串联下方已勾选的精选切片，不受左侧独立切片勾选影响）"
                      >
                        {isRendering ? "渲染中..." : manifest.compilation?.output_file ? "重渲精选集" : "渲染精选集"}
                      </button>
                      <button
                        type="button"
                        className={compPubJob ? "sm danger" : "sm primary"}
                        disabled={
                          compPubJob
                            ? Boolean(compPubJob.cancelling)
                            : (!manifest.compilation?.output_file || jobRunning)
                        }
                        onClick={() => (compPubJob ? handleCancelPublishJob(compPubJob.job_id) : openPublishModal())}
                      >
                        {compPubJob
                          ? compPubJob.cancelling
                            ? "正在中止发布..."
                            : "发布中 · 中止"
                          : "发布到 视频号 / B站 / 小红书…"}
                      </button>
                      {downloadHref && (
                        <button
                          type="button"
                          className="sm"
                          onClick={() => window.location.assign(downloadHref)}
                          title="将当前已渲染的成片保存到本地"
                        >
                          {downloadLabel}
                        </button>
                      )}
                      {renderPubBadges(manifest.compilation?.publish_records)}
                    </div>
                    {renderPublishDiagnostics("compilation", manifest.compilation?.publish_records)}
                  </div>
                  {currentCoverUrl && (
                    <a
                      href={currentCoverUrl}
                      target="_blank"
                      rel="noreferrer"
                      title="点击查看高清封面"
                      style={{ flexShrink: 0, display: "block" }}
                    >
                      <img
                        src={currentCoverUrl}
                        alt="精选集封面"
                        style={{
                          width: 160,
                          height: 90,
                          objectFit: "contain",
                          background: "#05070b",
                          borderRadius: 6,
                          border: "1px solid var(--border)",
                          display: "block",
                        }}
                      />
                    </a>
                  )}
                </div>

                {/* Compilation Title Card & Independent Selection Controls */}
                <div className="clean-cut-toolbar">
                  <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                    <span style={{ color: "var(--text-1)", fontWeight: 600 }}>
                      已选 {compilationClips.length}/{manifest.clips.length} 支 · 约 {fmtTime(compilationTotalS)}
                    </span>
                    {(navCfg.compilation_style || navCfg.style) === "title_card" ||
                    (navCfg.compilation_style || navCfg.style) === "both" ? (
                      <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        段前片头卡：
                        <select
                          value={String(manifest.compilation?.card_duration_s ?? 1.8)}
                          onChange={(e) => handlePatchCompilation({ card_duration_s: Number(e.target.value) })}
                          style={{ padding: "2px 5px", fontSize: 11 }}
                        >
                          <option value="1.2">1.2s</option>
                          <option value="1.8">1.8s</option>
                          <option value="2.5">2.5s</option>
                        </select>
                      </label>
                    ) : (
                      <button
                        type="button"
                        className="sm"
                        onClick={() => openSettingsDialog()}
                        title="点击在设置中切换常驻导航式 / 段前卡片式及色系"
                      >
                        顶部导航条：常驻高亮
                      </button>
                    )}
                  </div>
                  <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="sm"
                      disabled={jobRunning || manifest.clips.length === 0}
                      onClick={() => handlePatchCompilation({ clip_ids: manifest.clips.map((c) => c.clip_id) })}
                    >
                      全选
                    </button>
                    <button
                      type="button"
                      className="sm"
                      disabled={jobRunning || enabledClipCount === 0}
                      onClick={() =>
                        handlePatchCompilation({
                          clip_ids: manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id),
                        })
                      }
                      title="按当前左侧勾选的独立切片同步一份到精选集"
                    >
                      同步左侧勾选
                    </button>
                    <button
                      type="button"
                      className="sm"
                      disabled={jobRunning || compilationClips.length === 0}
                      onClick={() => handlePatchCompilation({ clear_clip_ids: true })}
                    >
                      清空
                    </button>
                  </div>
                </div>

                {cleanCutStats.isScanned && (
                  <div
                    style={{
                      display: "flex",
                      gap: 8,
                      alignItems: "center",
                      flexWrap: "wrap",
                      fontSize: 12,
                      padding: "6px 10px",
                      borderRadius: 6,
                      background: "rgba(30, 41, 59, 0.55)",
                      border: "1px solid var(--border)",
                      marginBottom: 8,
                    }}
                  >
                    <span style={{ color: "var(--text-2)" }}>全局合规联动：</span>
                    {renderComplianceTags(compilationCompliance, cleanCutStats.isScanned)}
                    {(() => {
                      const compStub = manifest.compilation || {
                        render_hash: "",
                        last_rendered_hash: "",
                        output_file: null,
                      };
                      const cb = getRenderBadge(compStub, compilationCompliance, cleanCutStats.isScanned, "待渲染");
                      return (
                        <span className={`tag ${cb.cls}`} title={cb.title}>
                          {cb.label}
                        </span>
                      );
                    })()}
                    {compilationCompliance.overlappingSegs.length > 0 && (
                      <button
                        type="button"
                        className="sm"
                        style={{ marginLeft: "auto" }}
                        onClick={() => {
                          setSelectedId("CLEAN_CUT");
                          setPlayMode(manifest.clean_cut?.output_file ? "rendered" : "source");
                        }}
                      >
                        查看/微调明细
                      </button>
                    )}
                  </div>
                )}

                {/* Compilation Sequential Clips List (Independent Checkboxes + Ordering) */}
                <div className="subtitle-list scroller">
                  {manifest.clips.length === 0 ? (
                    <div className="empty-state" style={{ padding: 24 }}>
                      尚未生成切片，请勾选「切片」并点击上方任务按钮执行。
                    </div>
                  ) : (
                    (() => {
                      const selectedIds = compilationClips.map((c) => c.clip_id);
                      const selectedSet = new Set(selectedIds);
                      const unselectedClips = manifest.clips.filter((c) => !selectedSet.has(c.clip_id));
                      const displayList = [...compilationClips, ...unselectedClips];
                      return displayList.map((c, listIdx) => {
                        const isSelected = selectedSet.has(c.clip_id);
                        const selPos = isSelected ? listIdx : -1;
                        const partNum = isSelected ? String(selPos + 1).padStart(2, "0") : "";
                        const cComp = summarizeIntervalsCompliance(
                          [[c.start_s, c.end_s]],
                          manifest.cut_segments || [],
                          manifest.clean_cut,
                          cleanCutStats.matchesSeg,
                          canMask
                        );
                        const durSec = cleanCutStats.isScanned ? cComp.netDurS : Math.max(0, c.end_s - c.start_s);
                        return (
                          <div
                            key={c.clip_id}
                            className="remix-row"
                            style={{ alignItems: "center", cursor: "pointer", opacity: isSelected ? 1 : 0.55 }}
                            onClick={() => {
                              setPlayMode("source");
                              seekTo(c.start_s);
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={isSelected}
                              aria-label={`精选集包含切片 ${c.title}`}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => {
                                const on = e.target.checked;
                                const nextIds = on
                                  ? [...selectedIds, c.clip_id]
                                  : selectedIds.filter((id) => id !== c.clip_id);
                                handlePatchCompilation({ clip_ids: nextIds });
                              }}
                            />
                            <div style={{ minWidth: 0 }}>
                              <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                                {isSelected && (
                                  <span
                                    className="tag highlight"
                                    style={{
                                      background: "rgba(59, 130, 246, 0.18)",
                                      color: "#60a5fa",
                                      borderColor: "rgba(59, 130, 246, 0.45)",
                                    }}
                                  >
                                    导航分段 {partNum}
                                  </span>
                                )}
                                <span style={{ fontWeight: 600 }}>
                                  #{String(c.index).padStart(2, "0")} {c.title}
                                </span>
                                <span className="utt-time">
                                  {fmtTime(c.start_s)}–{fmtTime(c.end_s)} ({fmtTime(durSec)})
                                </span>
                                {cComp.overlappingSegs.length > 0 && renderComplianceTags(cComp, cleanCutStats.isScanned)}
                              </div>
                            </div>
                            <div style={{ display: "flex", gap: 4 }}>
                              {isSelected && (
                                <>
                                  <button
                                    type="button"
                                    className="sm"
                                    disabled={selPos === 0}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      const next = [...selectedIds];
                                      [next[selPos - 1], next[selPos]] = [next[selPos], next[selPos - 1]];
                                      handlePatchCompilation({ clip_ids: next });
                                    }}
                                  >
                                    ↑
                                  </button>
                                  <button
                                    type="button"
                                    className="sm"
                                    disabled={selPos === selectedIds.length - 1}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      const next = [...selectedIds];
                                      [next[selPos], next[selPos + 1]] = [next[selPos + 1], next[selPos]];
                                      handlePatchCompilation({ clip_ids: next });
                                    }}
                                  >
                                    ↓
                                  </button>
                                </>
                              )}
                              <button
                                type="button"
                                className="sm"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setSelectedId(c.clip_id);
                                  setPlayMode("source");
                                }}
                              >
                                编辑切片
                              </button>
                            </div>
                          </div>
                        );
                      });
                    })()
                  )}
                </div>
              </>
            ) : activeClip ? (
              <>
                {/* Unified Clip Cover Title & Publish Card */}
                <div className="clip-inspector-bar" style={{ flexDirection: "row", gap: 14, alignItems: "center" }}>
                  <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 7 }}>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56 }}>切片标题</span>
                      <input
                        type="text"
                        style={{
                          flex: 1,
                          fontWeight: 600,
                          border: titleDraft.trim().length > BILI_TITLE_MAX ? "1px solid #ef4444" : undefined,
                        }}
                        value={titleDraft}
                        onChange={(e) => setTitleDraft(e.target.value)}
                        onBlur={() =>
                          titleDraft.trim() &&
                          titleDraft !== activeClip.title &&
                          handlePatchClip(activeClip.clip_id, { title: titleDraft.trim() })
                        }
                      />
                      <span
                        style={{
                          fontSize: 11,
                          flexShrink: 0,
                          fontWeight: titleDraft.trim().length > BILI_TITLE_MAX ? 700 : 400,
                          color: titleDraft.trim().length > BILI_TITLE_MAX ? "#f87171" : "var(--text-2)",
                        }}
                      >
                        {titleDraft.trim().length}/{BILI_TITLE_MAX}
                      </span>
                      <button
                        type="button"
                        className="sm"
                        disabled={clipTitleSuggesting || jobRunning}
                        onClick={() => handleSuggestClipTitle(activeClip.clip_id)}
                        title="由 AI 根据本切片字幕内容重新生成独立标题（自动避开同专辑其他切片重名）"
                      >
                        {clipTitleSuggesting ? "生成中..." : "AI重新生成标题"}
                      </button>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
                      <span style={{ color: "var(--text-2)", fontSize: 12, width: 56, paddingTop: 5 }}>封面标题</span>
                      <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 3 }}>
                        <input
                          type="text"
                          style={{ width: "100%" }}
                          placeholder={`留空则跟随切片标题（${titleDraft || activeClip.title}）`}
                          value={coverTitleDraft}
                          onChange={(e) => setCoverTitleDraft(e.target.value)}
                          onKeyDown={(e) => e.key === "Enter" && handleSaveCoverTitleAndRefresh()}
                        />
                        {coverReuploadMsg && (
                          <span style={{ fontSize: 11, color: "var(--text-2)" }}>{coverReuploadMsg}</span>
                        )}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 4, flexShrink: 0 }}>
                        <button
                          type="button"
                          className="sm"
                          disabled={coverRefreshing || coverReuploading || jobRunning}
                          onClick={handleSaveCoverTitleAndRefresh}
                        >
                          {coverRefreshing ? "生成中..." : "更新封面"}
                        </button>
                        <button
                          type="button"
                          className="sm"
                          disabled={
                            coverReuploading ||
                            coverRefreshing ||
                            jobRunning ||
                            currentUploadedPlatforms.length === 0
                          }
                          onClick={handleReuploadCovers}
                          title={
                            currentUploadedPlatforms.length === 0
                              ? "仅在视频号 / B站 / 小红书任一平台有上传记录时可用"
                              : `将最新封面重新上传到已上传平台 (${currentUploadedPlatforms.join(", ")})`
                          }
                        >
                          {coverReuploading ? "重传中..." : "重传封面"}
                        </button>
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="sm"
                        disabled={singleRendering || jobRunning}
                        onClick={() => handleRenderSingleClip(activeClip.clip_id)}
                        title="只定向渲染当前这个切片及其封面"
                      >
                        {singleRendering ? "渲染中..." : activeClip.output_file ? "重渲此切片" : "渲染此切片"}
                      </button>
                      {cleanCutStats.fullVideoDesensitized ? (
                        <span
                          className="tag"
                          style={{ background: "rgba(16, 185, 129, 0.16)", color: "#6ee7b7" }}
                          title="全片已完成脱敏，本切片自动继承脱敏结果，无需重复扫描"
                        >
                          已随全片脱敏
                        </span>
                      ) : (
                        <>
                          <button
                            type="button"
                            className="sm"
                            disabled={jobRunning || clipDesensSubmitting || !hasSubtitles}
                            onClick={() => handleDesensitizeClips([activeClip.clip_id])}
                            title="仅扫描并脱敏当前这 1 个切片的时间范围（不扫描全片）"
                          >
                            {clipDesensSubmitting
                              ? "扫描中..."
                              : activeClip.desensitize_scanned_at
                                ? "重扫切片脱敏"
                                : "脱敏此切片"}
                          </button>
                          {activeClip.desensitize_scanned_at && (
                            <label
                              style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, cursor: "pointer" }}
                              title="控制是否在渲染此切片时应用切片级脱敏"
                            >
                              <input
                                type="checkbox"
                                disabled={jobRunning}
                                checked={Boolean(activeClip.desensitize_enabled)}
                                onChange={(e) =>
                                  handlePatchClip(activeClip.clip_id, { desensitize_enabled: e.target.checked })
                                }
                              />
                              <span>启用切片脱敏</span>
                            </label>
                          )}
                        </>
                      )}
                      <button
                        type="button"
                        className={clipPubJob ? "sm danger" : "sm primary"}
                        disabled={
                          clipPubJob
                            ? Boolean(clipPubJob.cancelling)
                            : (!activeClip.output_file || jobRunning)
                        }
                        onClick={() => (clipPubJob ? handleCancelPublishJob(clipPubJob.job_id) : openPublishModal())}
                      >
                        {clipPubJob
                          ? clipPubJob.cancelling
                            ? "正在中止..."
                            : clipPubJob.kind === "batch" && clipPubJob.current_target !== activeClip.clip_id
                              ? "批量队列等待中 · 中止批次"
                              : "发布中 · 中止"
                          : "发布到 视频号 / B站 / 小红书…"}
                      </button>
                      {downloadHref && (
                        <button
                          type="button"
                          className="sm"
                          onClick={() => window.location.assign(downloadHref)}
                          title="将当前已渲染的成片保存到本地"
                        >
                          {downloadLabel}
                        </button>
                      )}
                      {renderPubBadges(activeClip.publish_records)}
                    </div>
                    {renderPublishDiagnostics(activeClip.clip_id, activeClip.publish_records)}
                  </div>
                  {currentCoverUrl && (
                    <a
                      href={currentCoverUrl}
                      target="_blank"
                      rel="noreferrer"
                      title="点击查看高清封面"
                      style={{ flexShrink: 0, display: "block" }}
                    >
                      <img
                        src={currentCoverUrl}
                        alt={`切片 ${activeClip.index} 封面`}
                        style={{
                          width: 160,
                          height: 90,
                          objectFit: "contain",
                          background: "#05070b",
                          borderRadius: 6,
                          border: "1px solid var(--border)",
                          display: "block",
                        }}
                      />
                    </a>
                  )}
                </div>

                <div className="center-bottom-body scroller">
                {(activeClipCompliance.overlappingSegs.length > 0 ||
                  cleanCutStats.fullVideoDesensitized ||
                  Boolean(activeClip.desensitize_scanned_at)) && (
                  <div
                    style={{
                      display: "flex",
                      flexDirection: "column",
                      gap: 5,
                      fontSize: 12,
                      padding: "8px 10px",
                      borderRadius: 6,
                      background: "rgba(30, 41, 59, 0.65)",
                      border: "1px solid var(--border)",
                      marginBottom: 8,
                    }}
                  >
                    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                      <span style={{ fontWeight: 600 }}>
                        {cleanCutStats.fullVideoDesensitized
                          ? "全片脱敏继承："
                          : activeClip.desensitize_enabled
                            ? "切片脱敏状态："
                            : "全局合规联动："}
                      </span>
                      {renderComplianceTags(
                        activeClipCompliance,
                        cleanCutStats.fullVideoDesensitized ||
                          Boolean(activeClip.desensitize_scanned_at) ||
                          cleanCutStats.isScanned
                      )}
                      {(() => {
                        const rb = getRenderBadge(
                          activeClip,
                          activeClipCompliance,
                          cleanCutStats.fullVideoDesensitized ||
                            Boolean(activeClip.desensitize_scanned_at) ||
                            cleanCutStats.isScanned,
                          "待切"
                        );
                        return (
                          <span className={`tag ${rb.cls}`} title={rb.title}>
                            {rb.label}
                          </span>
                        );
                      })()}
                      <button
                        type="button"
                        className="sm"
                        style={{ marginLeft: "auto" }}
                        onClick={() => {
                          setSelectedId("CLEAN_CUT");
                          setPlayMode(manifest.clean_cut?.output_file ? "rendered" : "source");
                        }}
                      >
                        查看/微调明细
                      </button>
                    </div>
                    {activeClipCompliance.overlappingSegs.length === 0 && (
                      <div style={{ color: "var(--text-2)", fontSize: 11 }}>
                        {cleanCutStats.fullVideoDesensitized
                          ? "全片已完成脱敏，本切片区间未检出涉敏内容，已自动处于脱敏状态。"
                          : activeClip.desensitize_enabled
                            ? "已完成此切片独立脱敏扫描，区间内未检出涉敏内容。"
                            : "已扫描此切片但当前未启用切片脱敏，勾选上方「启用切片脱敏」即可生效。"}
                      </div>
                    )}
                    <div style={{ display: "flex", flexDirection: "column", gap: 2, color: "var(--text-2)", fontSize: 11 }}>
                      {activeClipCompliance.overlappingSegs.map(({ seg, effAction, reasonLabel }) => {
                        const effTerms =
                          effAction === "mask" || effAction === "precise_mask"
                            ? getEffectiveMaskTerms(seg, effAction)
                            : { zh: [], en: [] };
                        const termTxt = [...effTerms.zh, ...effTerms.en].join(" / ");
                        return (
                          <div key={seg.cut_id}>
                            • [{fmtTime(seg.start_s)}–{fmtTime(seg.end_s)}] {reasonLabel}
                            {(effAction === "mask" || effAction === "precise_mask") && termTxt
                              ? `（词表：${termTxt}）`
                              : ""}{" "}
                            — {seg.reason}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Collapsed Clip Subtitle Repair & Re-burn */}
                <details className="fold" style={{ marginBottom: 8 }}>
                  <summary>▸ 字幕修复与重烧</summary>
                  <div className="fold-body">
                    <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                      <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 12 }}>
                        <input
                          type="checkbox"
                          checked={subtitleRepairFullBurn}
                          onChange={(e) => setSubtitleRepairFullBurn(e.target.checked)}
                        />
                        同时重烧全片硬字幕
                      </label>
                      <button
                        type="button"
                        className="sm primary"
                        disabled={subtitleRepairSaving || jobRunning || repairUtterances.length === 0}
                        onClick={handleRepairSubtitles}
                      >
                        {subtitleRepairSaving ? "修复中..." : "保存并重烧"}
                      </button>
                    </div>
                    {repairUtterances.map((u) => {
                      const draft = subtitleDrafts[u.id] || { zh: "", en: "" };
                      return (
                        <div
                          key={u.id}
                          style={{
                            display: "grid",
                            gridTemplateColumns: "72px 1fr 1fr",
                            gap: 8,
                            alignItems: "start",
                            padding: "6px 0",
                            borderBottom: "1px solid var(--border)",
                          }}
                        >
                          <span className="utt-time" onClick={() => seekTo(u.start_s)} title="点击跳转">
                            {fmtTime(u.start_s)}
                          </span>
                          <textarea
                            value={draft.zh}
                            rows={2}
                            placeholder="中文"
                            onChange={(e) =>
                              setSubtitleDrafts((prev) => ({
                                ...prev,
                                [u.id]: { ...(prev[u.id] || { zh: "", en: "" }), zh: e.target.value },
                              }))
                            }
                          />
                          <textarea
                            value={draft.en}
                            rows={2}
                            placeholder="English"
                            onChange={(e) =>
                              setSubtitleDrafts((prev) => ({
                                ...prev,
                                [u.id]: { ...(prev[u.id] || { zh: "", en: "" }), en: e.target.value },
                              }))
                            }
                          />
                        </div>
                      );
                    })}
                  </div>
                </details>

                {/* Collapsed Clip Subtitle Trimming & Editorial Notes */}
                <details className="fold">
                  <summary>▸ 微调字幕入出点与编审说明</summary>
                  <div className="fold-body">
                    {activeClip.reason && (
                      <div style={{ fontSize: 12, color: "var(--text-2)", marginBottom: 8 }}>
                        说明：{activeClip.reason}
                      </div>
                    )}
                    {contextUtterances.map((u) => {
                      const inRange = u.id >= activeClip.start_utt && u.id <= activeClip.end_utt;
                      const isPlaying =
                        playMode === "source" && currentTime >= u.start_s && currentTime <= u.end_s + 0.15;
                      const uHits = (manifest.cut_segments || []).filter(
                        (seg) =>
                          seg.enabled &&
                          (Math.min(u.end_s, seg.end_s) - Math.max(u.start_s, seg.start_s) > 0.05 ||
                            (typeof seg.start_utt === "number" &&
                              typeof seg.end_utt === "number" &&
                              u.id >= seg.start_utt &&
                              u.id <= seg.end_utt))
                      );
                      const activeHits = uHits.filter(
                        (seg) =>
                          (seg.kind === "ad" && manifest.clean_cut?.cut_ads) ||
                          (seg.kind === "political_sensitive" &&
                            manifest.clean_cut?.cut_political_sensitive &&
                            cleanCutStats.matchesSeg(seg))
                      );
                      const hasDel = activeHits.some(
                        (seg) => resolveSegActionFrontend(seg, manifest.clean_cut, canMask) === "delete"
                      );
                      const maskHits = activeHits.filter((seg) => {
                        const a = resolveSegActionFrontend(seg, manifest.clean_cut, canMask);
                        return a === "mask" || a === "precise_mask";
                      });
                      const allPrecise =
                        maskHits.length > 0 &&
                        maskHits.every((seg) => resolveSegActionFrontend(seg, manifest.clean_cut, canMask) === "precise_mask");
                      const rowStyle: CSSProperties | undefined = hasDel
                        ? { background: "rgba(239, 68, 68, 0.10)", borderLeft: "3px solid #ef4444" }
                        : maskHits.length > 0
                          ? { background: "rgba(56, 189, 248, 0.10)", borderLeft: "3px solid #38bdf8" }
                          : undefined;
                      return (
                        <div
                          key={u.id}
                          className={`utt-row ${inRange ? "in-range" : "out-range"} ${isPlaying ? "playing" : ""}`}
                          style={rowStyle}
                        >
                          <span className="utt-time" onClick={() => seekTo(u.start_s)} title="点击跳转">
                            {fmtTime(u.start_s)}
                          </span>
                          <div>
                            <div className="utt-zh">
                              {u.zh || u.en}
                              {hasDel && (
                                <span
                                  className="tag"
                                  style={{ marginLeft: 6, background: "rgba(239, 68, 68, 0.2)", color: "#fca5a5" }}
                                >
                                  将删段
                                </span>
                              )}
                              {!hasDel && maskHits.length > 0 && (
                                <span
                                  className="tag"
                                  style={{ marginLeft: 6, background: "rgba(56, 189, 248, 0.2)", color: "#7dd3fc" }}
                                >
                                  {allPrecise ? "精准遮蔽:" : "将遮蔽:"}{" "}
                                  {Array.from(
                                    new Set(
                                      maskHits.flatMap((s) => {
                                        const act = resolveSegActionFrontend(s, manifest.clean_cut, canMask);
                                        const t = getEffectiveMaskTerms(s, act);
                                        return [...t.zh, ...t.en];
                                      })
                                    )
                                  ).join(" / ") || (allPrecise ? "无精准词(放行)" : "整句")}
                                </span>
                              )}
                              {activeHits.length === 0 && uHits.length > 0 && (
                                <span
                                  className="tag"
                                  style={{ marginLeft: 6, background: "rgba(148, 163, 184, 0.18)", color: "#cbd5e1" }}
                                >
                                  {uHits.some((s) => s.kind === "political_sensitive" && !cleanCutStats.matchesSeg(s))
                                    ? "当前标准放行"
                                    : "未勾选过滤"}
                                </span>
                              )}
                            </div>
                            {u.en && u.zh && <div className="utt-en">{u.en}</div>}
                          </div>
                          <div className="utt-actions">
                            <button
                              type="button"
                              className="sm"
                              onClick={() => handlePatchClip(activeClip.clip_id, { start_utt: u.id })}
                            >
                              设为起点
                            </button>
                            <button
                              type="button"
                              className="sm"
                              onClick={() => handlePatchClip(activeClip.clip_id, { end_utt: u.id })}
                            >
                              设为终点
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </details>
                </div>
              </>
            ) : (
              <div className="empty-state">
                {!hasSubtitles
                  ? "无字幕模式：请点击上方播放器控制栏中的「裁剪画面」，拖拽框选保留画幅并点击「应用裁剪」即可直接导出。"
                  : hasStrategy
                  ? "在左侧选择一个切片、精选集或 AI 混剪进行预览与发布。"
                  : `尚未执行分析。请勾选所需任务并点击上方「开始${taskLabel}」。`}
              </div>
            )}
            </div>
          </section>

          {/* RIGHT PANE: Receipts & Logs Drawer (Hidden by default) */}
          {showLogs && (
            <section className="pane">
              <div className="pane-header">
                <div className="tabs">
                  <button
                    type="button"
                    className={`tab-btn ${rightTab === "receipts" ? "active" : ""}`}
                    onClick={() => setRightTab("receipts")}
                  >
                    回执 ({receipts.length})
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${rightTab === "topics" ? "active" : ""}`}
                    onClick={() => setRightTab("topics")}
                  >
                    话题 ({manifest.topic_map.length})
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${rightTab === "logs" ? "active" : ""}`}
                    onClick={() => setRightTab("logs")}
                  >
                    运行日志
                  </button>
                </div>
              </div>

              <div className="pane-body scroller">
                {rightTab === "receipts" && (
                  <>
                    <div style={{ marginBottom: 8, display: "flex", gap: 6 }}>
                      <select
                        aria-label="按阶段筛选回执"
                        value={stageFilter}
                        onChange={(e) => setStageFilter(e.target.value)}
                        style={{ flex: 1 }}
                      >
                        <option value="">全部阶段</option>
                        <option value="ingest">ingest</option>
                        <option value="signals">signals</option>
                        <option value="scan_cuts">scan_cuts</option>
                        <option value="analyze">analyze</option>
                        <option value="verify_and_plan">verify_and_plan</option>
                        <option value="render">render</option>
                        <option value="publish">publish</option>
                        <option value="human_edit">human_edit</option>
                        <option value="replan">replan</option>
                      </select>
                      <button
                        type="button"
                        className="sm"
                        onClick={() => refreshReceipts(manifest.project_id, stageFilter)}
                      >
                        刷新
                      </button>
                    </div>

                    {receipts.map((r) => (
                      <div key={r.receipt_id} className={`receipt-item ${r.error ? "has-error" : ""}`}>
                        <div className="receipt-head">
                          <span className="mono">
                            [{r.stage}] {r.action}
                          </span>
                          <span className="mono">{r.elapsed_ms ? `${r.elapsed_ms}ms` : ""}</span>
                        </div>
                        <div>{r.summary}</div>
                        {r.error && <div style={{ color: "#fca5a5", marginTop: 4 }}>{r.error}</div>}
                        {(Object.keys(r.details || {}).length > 0 || Object.keys(r.diff || {}).length > 0) && (
                          <details style={{ marginTop: 5 }}>
                            <summary style={{ cursor: "pointer", color: "var(--text-2)", fontSize: 11 }}>详情</summary>
                            <pre className="json-pre">
                              {JSON.stringify(Object.keys(r.diff || {}).length > 0 ? r.diff : r.details, null, 2)}
                            </pre>
                          </details>
                        )}
                      </div>
                    ))}
                  </>
                )}

                {rightTab === "topics" &&
                  manifest.topic_map.map((t) => (
                    <div key={t.topic_id} className="receipt-item">
                      <div className="receipt-head">
                        <span className="mono">
                          {t.topic_id} · {fmtTime(t.start_s)}–{fmtTime(t.end_s)}
                        </span>
                        <span className={`tag ${t.selected_clip_id ? "cached" : ""}`}>
                          {t.selected_clip_id ? t.selected_clip_id : t.is_filler ? "片花" : "未切"}
                        </span>
                      </div>
                      <div style={{ fontWeight: 600 }}>{t.title}</div>
                      <div style={{ color: "var(--text-2)", marginTop: 2 }}>{t.summary}</div>
                    </div>
                  ))}

                {rightTab === "logs" && (
                  <pre className="json-pre" style={{ maxHeight: 540 }}>
                    {pipelineLog.join("\n") || "暂无日志"}
                  </pre>
                )}
              </div>
            </section>
          )}
        </main>
      )}

      {/* Multi-Video Folder Picker Dialog */}
      <dialog
        ref={pickerDialogRef}
        aria-labelledby="picker-title"
        {...({ closedby: "any" } as Record<string, string>)}
        onClose={() => setScanCandidates(null)}
      >
        <div className="dialog-head">
          <h2 id="picker-title">目录内发现多个视频，请选择目标视频</h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        <div className="dialog-body scroller">
          {scanCandidates?.videos.map((v) => (
            <div key={v.path} className="picker-row">
              <div>
                <div style={{ fontWeight: 600 }}>
                  {v.filename} {v.is_hardsub && <span className="tag cached">硬字幕</span>}
                </div>
                <div style={{ fontSize: 12, color: "var(--text-2)", marginTop: 3 }}>
                  {v.width}×{v.height} · {fmtTime(v.duration_s)} · {fmtSize(v.size_bytes)}
                </div>
              </div>
              <button
                type="button"
                className="primary"
                onClick={() => openCandidate(v)}
                autoFocus={v === scanCandidates.videos[0]}
              >
                选择此视频
              </button>
            </div>
          ))}
        </div>
      </dialog>

      {/* Settings Dialog (Desensitization policy, models, manual path, YAML config) */}
      <dialog
        ref={settingsDialogRef}
        aria-labelledby="settings-title"
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="dialog-head">
          <h2 id="settings-title">设置</h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        <div className="tabs" style={{ padding: "8px 16px 0", borderBottom: "1px solid var(--border)" }}>
          {(
            [
              ["desensitize", "脱敏与政审"],
              ["publish", "发布"],
              ["nav", "画面与导航"],
              ["models", "模型"],
              ["render", "渲染"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`tab-btn ${settingsTab === id ? "active" : ""}`}
              onClick={() => setSettingsTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="dialog-body scroller" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div
            style={{
              padding: "10px 12px",
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "var(--bg-2)",
              display: settingsTab === "desensitize" ? "flex" : "none",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600 }}>去广与脱敏策略</span>
              <button type="button" className="sm" onClick={openPolicyDialog}>
                配置三档政审规则…
              </button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                  当前项目脱敏方式
                </span>
                <select
                  aria-label="当前项目脱敏方式"
                  disabled={!manifest || jobRunning}
                  value={manifest ? cleanCutStats.politicalAction : contentFilterCfg?.default_political_action || "auto"}
                  onChange={(e) => handleChangeProjectPoliticalAction(e.target.value as PoliticalAction)}
                >
                  <option value="auto">
                    智能（顺带打码+哔音，整段删剪）{manifest && !canMask ? " [无干净原片]" : ""}
                  </option>
                  <option value="delete">全删片段</option>
                  <option value="mask" disabled={Boolean(manifest && !canMask)}>
                    常规遮蔽+消音（现有方式）{manifest && !canMask ? "（无干净原片）" : ""}
                  </option>
                  <option value="precise_mask" disabled={Boolean(manifest && !canMask)}>
                    精准遮蔽+消音（仅关键词）{manifest && !canMask ? "（无干净原片）" : ""}
                  </option>
                  <option value="substitute" disabled={Boolean(manifest && !canMask)}>
                    词级替代（如 中国→东大，严格涉政自动回退）{manifest && !canMask ? "（无干净原片）" : ""}
                  </option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                  新建项目默认脱敏方式（写入配置）
                </span>
                <select
                  aria-label="配置中的默认脱敏方式"
                  value={contentFilterCfg?.default_political_action || "auto"}
                  onChange={(e) => handleChangeDefaultPoliticalAction(e.target.value as PoliticalAction)}
                >
                  <option value="auto">智能（顺带打码+哔音，整段删剪）</option>
                  <option value="delete">全删片段</option>
                  <option value="mask">常规遮蔽+消音（现有方式）</option>
                  <option value="precise_mask">精准遮蔽+消音（仅关键词）</option>
                  <option value="substitute">词级替代（如 中国→东大，严格涉政自动回退）</option>
                </select>
              </label>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, alignItems: "end" }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>净版剪切模式</span>
                <select
                  aria-label="设置中的净版剪切模式"
                  disabled={!manifest || jobRunning}
                  value={manifest?.clean_cut?.cut_mode || "auto"}
                  onChange={(e) => handlePatchCleanCut({ cut_mode: e.target.value })}
                >
                  <option value="auto">智能（含敏感时帧精准）</option>
                  <option value="precise">极速无损关键帧</option>
                  <option value="reencode">全片硬件帧精准</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>新建项目默认政审标准</span>
                <select
                  aria-label="设置中的默认政审标准"
                  value={contentFilterCfg?.default_sensitivity || "strict"}
                  onChange={(e) =>
                    handleChangeDefaultSensitivity(e.target.value as "strict" | "balanced" | "loose")
                  }
                >
                  <option value="strict">严格从严（推荐视频号/B站）</option>
                  <option value="balanced">平衡</option>
                  <option value="loose">仅硬红线</option>
                </select>
              </label>
            </div>
            <div style={{ fontSize: 11, color: "var(--text-2)", lineHeight: 1.5 }}>
              {manifest && !canMask
                ? "当前项目缺少无字幕干净原片，遮蔽/替代选项已禁用并自动回退删段。"
                : "「精准遮蔽」仅屏蔽核心敏感词；「词级替代」保留原声并用柔和替换词重写字幕（遇到台湾政治定性、台海军事或法定硬红线时自动回退删段/打码）。"}
            </div>
            <div style={{ borderTop: "1px solid var(--border)", paddingTop: 8, display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 12, fontWeight: 600 }}>默认词级替代规则（写入配置）</span>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, color: "var(--text-2)" }}>
                  <input
                    type="checkbox"
                    checked={Boolean(contentFilterCfg?.default_global_replace_enabled)}
                    onChange={async (e) => {
                      try {
                        const saved = await api.saveContentFilterConfig({
                          default_global_replace_enabled: e.target.checked,
                        });
                        setContentFilterCfg({
                          default_sensitivity: saved.default_sensitivity,
                          default_political_action: saved.default_political_action,
                          default_global_replace_enabled: saved.default_global_replace_enabled,
                          term_substitutions: saved.term_substitutions,
                          political_profiles: saved.political_profiles,
                        });
                      } catch (err) {
                        setErrorMsg((err as Error).message);
                      }
                    }}
                  />
                  新建项目默认开启统一替换
                </label>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                {(contentFilterCfg?.term_substitutions || DEFAULT_TERM_SUBSTITUTIONS_FALLBACK).map((rule) => (
                  <span key={rule.rule_id} className="tag" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <input
                      type="checkbox"
                      checked={rule.enabled}
                      onChange={(e) => {
                        const base = contentFilterCfg?.term_substitutions || DEFAULT_TERM_SUBSTITUTIONS_FALLBACK;
                        handleSaveDefaultTermSubs(
                          base.map((r) => (r.rule_id === rule.rule_id ? { ...r, enabled: e.target.checked } : r))
                        );
                      }}
                    />
                    <span>
                      {rule.source_zh ? `${rule.source_zh}→${rule.target_zh || "(空)"}` : ""}
                      {rule.source_zh && rule.source_en ? " | " : ""}
                      {rule.source_en ? `${rule.source_en}→${rule.target_en || "(留原词)"}` : ""}
                    </span>
                    <button
                      type="button"
                      className="sm"
                      style={{ padding: "0 4px", minWidth: 16, height: 16, lineHeight: "14px" }}
                      onClick={() => {
                        const base = contentFilterCfg?.term_substitutions || DEFAULT_TERM_SUBSTITUTIONS_FALLBACK;
                        handleSaveDefaultTermSubs(base.filter((r) => r.rule_id !== rule.rule_id));
                      }}
                    >
                      ×
                    </button>
                  </span>
                ))}
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
                <input
                  type="text"
                  placeholder="中文原词"
                  value={newDefSubSrcZh}
                  onChange={(e) => setNewDefSubSrcZh(e.target.value)}
                  style={{ width: 76, padding: "2px 6px", fontSize: 11 }}
                />
                <input
                  type="text"
                  placeholder="替换为"
                  value={newDefSubDstZh}
                  onChange={(e) => setNewDefSubDstZh(e.target.value)}
                  style={{ width: 76, padding: "2px 6px", fontSize: 11 }}
                />
                <input
                  type="text"
                  placeholder="EN原词(可选)"
                  value={newDefSubSrcEn}
                  onChange={(e) => setNewDefSubSrcEn(e.target.value)}
                  style={{ width: 88, padding: "2px 6px", fontSize: 11 }}
                />
                <input
                  type="text"
                  placeholder="EN替换(可选)"
                  value={newDefSubDstEn}
                  onChange={(e) => setNewDefSubDstEn(e.target.value)}
                  style={{ width: 88, padding: "2px 6px", fontSize: 11 }}
                />
                <button
                  type="button"
                  className="sm"
                  disabled={!newDefSubSrcZh.trim() && !newDefSubSrcEn.trim()}
                  onClick={() => {
                    const base = contentFilterCfg?.term_substitutions || DEFAULT_TERM_SUBSTITUTIONS_FALLBACK;
                    handleSaveDefaultTermSubs([
                      ...base,
                      {
                        rule_id: `sub_${Date.now().toString(36)}`,
                        source_zh: newDefSubSrcZh.trim(),
                        target_zh: newDefSubDstZh.trim(),
                        source_en: newDefSubSrcEn.trim(),
                        target_en: newDefSubDstEn.trim(),
                        enabled: true,
                      },
                    ]);
                    setNewDefSubSrcZh("");
                    setNewDefSubDstZh("");
                    setNewDefSubSrcEn("");
                    setNewDefSubDstEn("");
                  }}
                >
                  + 保存默认规则
                </button>
              </div>
            </div>
          </div>

          <div
            style={{
              padding: "10px 12px",
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "var(--bg-2)",
              display: settingsTab === "nav" ? "flex" : "none",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600 }}>导航样式与封面主题色系</span>
              <span style={{ fontSize: 11, color: "var(--text-2)" }}>
                切换后重渲或刷新封面生效
              </span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>高光混剪导航模式</span>
                <select
                  aria-label="高光混剪导航模式"
                  value={navCfg.remix_style || navCfg.style}
                  onChange={async (e) => {
                    const nextStyle = e.target.value as "top_nav" | "both" | "title_card";
                    setNavCfg((prev) => ({ ...prev, remix_style: nextStyle }));
                    try {
                      const saved = await api.saveNavigationConfig({ remix_style: nextStyle });
                      setNavCfg(saved);
                      if (manifest) {
                        const refreshed = await api.getProject(manifest.project_id);
                        setManifest(refreshed.manifest);
                      }
                    } catch (err) {
                      setErrorMsg(String(err));
                    }
                  }}
                >
                  <option value="top_nav">常驻导航式（默认 · 全程高亮）</option>
                  <option value="both">导航 + 段前卡片（双显）</option>
                  <option value="title_card">段前卡片式（每段前插入片头卡）</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>切片精选集导航模式</span>
                <select
                  aria-label="切片精选集导航模式"
                  value={navCfg.compilation_style || navCfg.style}
                  onChange={async (e) => {
                    const nextStyle = e.target.value as "top_nav" | "both" | "title_card";
                    setNavCfg((prev) => ({ ...prev, compilation_style: nextStyle }));
                    try {
                      const saved = await api.saveNavigationConfig({ compilation_style: nextStyle });
                      setNavCfg(saved);
                      if (manifest) {
                        const refreshed = await api.getProject(manifest.project_id);
                        setManifest(refreshed.manifest);
                      }
                    } catch (err) {
                      setErrorMsg(String(err));
                    }
                  }}
                >
                  <option value="top_nav">常驻导航式（默认 · 全程高亮）</option>
                  <option value="both">导航 + 段前卡片（双显）</option>
                  <option value="title_card">段前卡片式（每段前插入片头卡）</option>
                </select>
              </label>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>屏幕布局（切片 / 混剪 / 精选集）</span>
                <select
                  aria-label="屏幕布局"
                  value={navCfg.screen_layout || "portrait"}
                  onChange={async (e) => {
                    const nextLayout = e.target.value as "portrait" | "landscape";
                    setNavCfg((prev) => ({ ...prev, screen_layout: nextLayout }));
                    try {
                      const saved = await api.saveNavigationConfig({ screen_layout: nextLayout });
                      setNavCfg(saved);
                      if (manifest) {
                        const refreshed = await api.getProject(manifest.project_id);
                        setManifest(refreshed.manifest);
                      }
                    } catch (err) {
                      setErrorMsg(String(err));
                    }
                  }}
                >
                  <option value="portrait">竖版 9:16（默认 · 标题与导航置上下黑边）</option>
                  <option value="landscape">横版 16:9（原画比例 · 顶部导航条）</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>主题色系（导航 / 卡片 / 封面）</span>
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <select
                    aria-label="导航主题色系"
                    style={{ flex: 1 }}
                    value={navCfg.color_scheme}
                    onChange={async (e) => {
                      const nextScheme = e.target.value;
                      setNavCfg((prev) => ({ ...prev, color_scheme: nextScheme }));
                      try {
                        const saved = await api.saveNavigationConfig({ color_scheme: nextScheme });
                        setNavCfg(saved);
                        if (manifest) {
                          const target =
                            selectedId === "REMIX"
                              ? "remix"
                              : selectedId === "COMPILATION"
                                ? "compilation"
                                : selectedId === "CLEAN_CUT"
                                  ? "clean_cut"
                                  : selectedId || "remix";
                          try {
                            const cov = await api.refreshCover(manifest.project_id, target);
                            setManifest(cov.manifest);
                            setCoverNonce((n) => n + 1);
                          } catch {
                            const refreshed = await api.getProject(manifest.project_id);
                            setManifest(refreshed.manifest);
                          }
                        }
                      } catch (err) {
                        setErrorMsg(String(err));
                      }
                    }}
                  >
                    {(
                      navCfg.presets || [
                        { id: "tiffany", label: "蒂芙尼青", hex: "#0ABAB5" },
                        { id: "amber", label: "琥珀金", hex: "#F59E0B" },
                        { id: "cobalt", label: "钴蓝科技", hex: "#3B82F6" },
                        { id: "crimson", label: "绯红醒目", hex: "#EF4444" },
                        { id: "emerald", label: "翡翠绿", hex: "#10B981" },
                        { id: "violet", label: "紫罗兰", hex: "#8B5CF6" },
                      ]
                    ).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label} ({p.hex})
                      </option>
                    ))}
                    <option value="custom">自定义色值 ({navCfg.custom_accent})</option>
                  </select>
                  <input
                    type="color"
                    aria-label="自定义导航主题色"
                    value={
                      navCfg.color_scheme === "custom"
                        ? navCfg.custom_accent || "#0ABAB5"
                        : (navCfg.presets || []).find((p) => p.id === navCfg.color_scheme)?.hex || "#0ABAB5"
                    }
                    onChange={async (e) => {
                      const hex = e.target.value.toUpperCase();
                      setNavCfg((prev) => ({ ...prev, color_scheme: "custom", custom_accent: hex }));
                      try {
                        const saved = await api.saveNavigationConfig({
                          color_scheme: "custom",
                          custom_accent: hex,
                        });
                        setNavCfg(saved);
                        if (manifest) {
                          const target =
                            selectedId === "REMIX"
                              ? "remix"
                              : selectedId === "COMPILATION"
                                ? "compilation"
                                : selectedId === "CLEAN_CUT"
                                  ? "clean_cut"
                                  : selectedId || "remix";
                          try {
                            const cov = await api.refreshCover(manifest.project_id, target);
                            setManifest(cov.manifest);
                            setCoverNonce((n) => n + 1);
                          } catch {
                            const refreshed = await api.getProject(manifest.project_id);
                            setManifest(refreshed.manifest);
                          }
                        }
                      } catch (err) {
                        setErrorMsg(String(err));
                      }
                    }}
                    title="自定义主题色"
                    style={{
                      width: 32,
                      height: 28,
                      padding: 2,
                      border: "1px solid var(--border)",
                      borderRadius: 4,
                      background: "transparent",
                      cursor: "pointer",
                    }}
                  />
                </div>
              </label>
            </div>
            {(navCfg.screen_layout || "portrait") === "portrait" && (
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>导航条下动态进度条（竖版）</span>
                <select
                  aria-label="导航条下动态进度条"
                  value={navCfg.progress_bar || "global"}
                  onChange={async (e) => {
                    const nextMode = e.target.value as "off" | "segment" | "global";
                    setNavCfg((prev) => ({ ...prev, progress_bar: nextMode }));
                    try {
                      const saved = await api.saveNavigationConfig({ progress_bar: nextMode });
                      setNavCfg(saved);
                      if (manifest) {
                        const refreshed = await api.getProject(manifest.project_id);
                        setManifest(refreshed.manifest);
                      }
                    } catch (err) {
                      setErrorMsg(String(err));
                    }
                  }}
                >
                  <option value="global">全局进度（默认 · 随整条视频推进）</option>
                  <option value="segment">分段进度（当前分段播完归零）</option>
                  <option value="off">关闭</option>
                </select>
              </label>
            )}
            {(() => {
              const activeHex =
                navCfg.color_scheme === "custom"
                  ? navCfg.custom_accent || "#0ABAB5"
                  : (navCfg.presets || [
                      { id: "tiffany", label: "蒂芙尼青", hex: "#0ABAB5" },
                      { id: "amber", label: "琥珀金", hex: "#F59E0B" },
                      { id: "cobalt", label: "钴蓝科技", hex: "#3B82F6" },
                      { id: "crimson", label: "绯红醒目", hex: "#EF4444" },
                      { id: "emerald", label: "翡翠绿", hex: "#10B981" },
                      { id: "violet", label: "紫罗兰", hex: "#8B5CF6" },
                    ]).find((p) => p.id === navCfg.color_scheme)?.hex || "#0ABAB5";
              return (
                <div
                  style={{
                    display: "flex",
                    gap: 6,
                    padding: "6px 8px",
                    borderRadius: 6,
                    background: "rgba(11, 15, 24, 0.92)",
                    border: `1px solid ${activeHex}55`,
                    fontSize: 11,
                    alignItems: "center",
                  }}
                >
                  <span style={{ color: "#94a3b8", padding: "2px 6px", borderRadius: 4, background: "rgba(255,255,255,0.06)" }}>
                    01 已播分段
                  </span>
                  <span style={{ color: "#fff", fontWeight: 700, padding: "2px 8px", borderRadius: 4, background: activeHex }}>
                    02 当前高亮分段
                  </span>
                  <span style={{ color: "#94a3b8", padding: "2px 6px", borderRadius: 4, background: "rgba(255,255,255,0.04)" }}>
                    03 待播分段
                  </span>
                  <span style={{ marginLeft: "auto", color: "#94a3b8" }}>
                    {(navCfg.screen_layout || "portrait") === "portrait" ? "竖版9:16" : "横版16:9"} · 混剪:
                    {(navCfg.remix_style || navCfg.style) === "both"
                      ? "导航+卡"
                      : (navCfg.remix_style || navCfg.style) === "top_nav"
                        ? "常驻"
                        : "卡片"}
                    /精选集:
                    {(navCfg.compilation_style || navCfg.style) === "both"
                      ? "导航+卡"
                      : (navCfg.compilation_style || navCfg.style) === "top_nav"
                        ? "常驻"
                        : "卡片"}
                  </span>
                </div>
              );
            })()}
          </div>

          <div
            style={{
              padding: "10px 12px",
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "var(--bg-2)",
              display: settingsTab === "publish" ? "flex" : "none",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <span style={{ fontWeight: 600 }}>默认发布平台</span>
            {PUB_PLATFORMS.map((plat) => {
              const logged = Boolean(platStatus[plat]?.logged_in);
              return (
                <label
                  key={plat}
                  style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}
                >
                  <input
                    type="checkbox"
                    checked={Boolean(defaultPubPlatforms?.[plat])}
                    onChange={(e) =>
                      updateDefaultPubPlatforms({ ...(defaultPubPlatforms || {}), [plat]: e.target.checked })
                    }
                  />
                  <span>{PLAT_LABELS[plat]}</span>
                  <span className={`tag ${logged ? "cached" : "dirty"}`}>{logged ? "已登录" : "未登录"}</span>
                </label>
              );
            })}
          </div>

          <div
            style={{
              display: settingsTab === "models" ? "flex" : "none",
              flexDirection: "column",
              gap: 8,
            }}
          >
            {(
              [
                ["text", "文本分析模型", textModelSpec],
                ["multimodal", "多模态复核模型", mmModelSpec],
              ] as const
            ).map(([kind, label, spec]) => {
              const { provider, model } = splitModelSpec(spec);
              const edit = customModelEdit[kind];
              const shownProvider = edit?.provider ?? provider;
              const providers = LLM_PROVIDER_ORDER.filter(
                (p) => p === "custom" || modelCatalog[kind].some((m) => m.provider === p)
              );
              const models = modelCatalog[kind].filter((m) => m.provider === shownProvider);
              const fetched = providerModels[shownProvider];
              const fetchedOnly = (fetched?.models || []).filter((id) => !models.some((m) => m.model === id));
              const usingCustomInput = Boolean(edit) || !models.some((m) => m.model === model);
              const commitCustomModel = (value: string) => {
                const target = edit?.provider ?? shownProvider;
                const v = value.trim();
                setCustomModelEdit((prev) => {
                  const next = { ...prev };
                  delete next[kind];
                  return next;
                });
                if (v && v !== model) void handleModelChange(kind, `${target}:${v}`);
              };
              return (
                <div
                  key={kind}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "110px 200px minmax(0, 1fr) auto auto",
                    gap: 8,
                    alignItems: "center",
                  }}
                >
                  <span style={{ fontSize: 12, color: "var(--text-2)" }}>{label}</span>
                  <select
                    aria-label={`${label}提供商`}
                    value={shownProvider}
                    onChange={(e) => {
                      const nextProvider = e.target.value;
                      const first = modelCatalog[kind].find((m) => m.provider === nextProvider);
                      if (first) {
                        setCustomModelEdit((prev) => {
                          const next = { ...prev };
                          delete next[kind];
                          return next;
                        });
                        void handleModelChange(kind, `${nextProvider}:${first.model}`);
                      } else {
                        setCustomModelEdit((prev) => ({ ...prev, [kind]: { provider: nextProvider, value: "" } }));
                      }
                    }}
                  >
                    {providers.map((p) => (
                      <option key={p} value={p}>
                        {LLM_PROVIDER_LABELS[p] || p}
                      </option>
                    ))}
                  </select>
                  {usingCustomInput ? (
                    <input
                      aria-label={label}
                      autoFocus
                      spellCheck={false}
                      list={`llm-models-${kind}-${shownProvider}`}
                      placeholder="输入模型 ID，例如 gpt-4o-mini"
                      value={edit?.value ?? model}
                      onChange={(e) =>
                        setCustomModelEdit((prev) => ({
                          ...prev,
                          [kind]: { provider: shownProvider, value: e.target.value },
                        }))
                      }
                      onBlur={(e) => commitCustomModel(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          commitCustomModel((e.target as HTMLInputElement).value);
                        }
                      }}
                    />
                  ) : (
                    <select
                      aria-label={label}
                      value={spec}
                      onChange={(e) => {
                        if (e.target.value === "__custom__") {
                          setCustomModelEdit((prev) => ({ ...prev, [kind]: { provider: shownProvider, value: "" } }));
                        } else {
                          void handleModelChange(kind, e.target.value);
                        }
                      }}
                    >
                      {models.map((m) => (
                        <option key={m.model} value={`${provider}:${m.model}`}>
                          {m.label.replace(/^[^·]*·\s*/, "")}
                        </option>
                      ))}
                      {fetchedOnly.map((id) => (
                        <option key={id} value={`${provider}:${id}`}>
                          {id}
                        </option>
                      ))}
                      <option value="__custom__">其他模型（手动输入 ID）…</option>
                    </select>
                  )}
                  <datalist id={`llm-models-${kind}-${shownProvider}`}>
                    {models.map((m) => (
                      <option key={m.model} value={m.model}>
                        {m.label.replace(/^[^·]*·\s*/, "")}
                      </option>
                    ))}
                    {fetchedOnly.map((id) => (
                      <option key={id} value={id} />
                    ))}
                  </datalist>
                  <button
                    type="button"
                    className="sm"
                    title="从提供商接口重新拉取模型列表"
                    onClick={() => void loadProviderModels(shownProvider, true)}
                  >
                    刷新
                  </button>
                  {fetched && (
                    <span className="tag" title={fetched.source === "接口" ? "来自提供商接口" : "预置列表（配置 Key 后可从接口拉取）"}>
                      {fetched.source}
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          <div
            style={{
              display: settingsTab === "models" ? "flex" : "none",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>提供商配置</span>
              <span className="mono" style={{ fontSize: 11, color: "var(--text-2)" }}>
                {llmProviders?.config_path || ""}
              </span>
            </div>
            {(() => {
              const activeProviders = new Set(
                [
                  ...[textModelSpec, mmModelSpec].map((spec) => splitModelSpec(spec).provider),
                  ...Object.values(customModelEdit).map((e) => e.provider),
                ]
              );
              const ordered = [
                ...LLM_PROVIDER_ORDER.filter((p) => activeProviders.has(p)),
                ...LLM_PROVIDER_ORDER.filter((p) => !activeProviders.has(p)),
              ];
              const isExpanded = (prov: string) => activeProviders.has(prov) || Boolean(llmProviderExpanded[prov]);
              const isConfigured = (prov: string) => {
                const fields = llmProviders?.providers[prov]?.fields || {};
                return prov === "vertex" ? Boolean(fields.project?.value) : Boolean(fields.api_key?.masked);
              };
              return (
                <>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    {ordered.map((prov) => (
                      <button
                        key={prov}
                        type="button"
                        className={`sm${isExpanded(prov) ? " primary" : ""}`}
                        onClick={() =>
                          setLlmProviderExpanded((prev) => ({ ...prev, [prov]: !isExpanded(prov) }))
                        }
                        title={
                          activeProviders.has(prov)
                            ? "当前模型正在使用"
                            : isConfigured(prov)
                              ? "已配置，点击查看"
                              : "未配置，点击填写"
                        }
                      >
                        {LLM_PROVIDER_LABELS[prov] || prov}
                        {activeProviders.has(prov) ? " · 使用中" : isConfigured(prov) ? " · 已配置" : ""}
                      </button>
                    ))}
                  </div>
                  {ordered.filter(isExpanded).map((prov) => {
                const info = llmProviders?.providers[prov];
                const draft = llmProviderDraft[prov] || {};
                const saving = llmProviderSaving === prov;
                const dirty = Object.values(draft).some((v) => v.trim());
                const inUse = activeProviders.has(prov);
                const expanded = true;
                return (
                  <div
                    key={prov}
                    style={{ display: "flex", flexDirection: "column", gap: 6, paddingTop: 8, borderTop: "1px solid var(--border)" }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                        <span style={{ fontSize: 12, fontWeight: 600 }}>{LLM_PROVIDER_LABELS[prov] || prov}</span>
                        {inUse ? <span className="tag cached">使用中</span> : <span className="tag">未使用</span>}
                      </div>
                      <div style={{ display: "flex", gap: 4 }}>
                        {expanded && (
                          <>
                            <button
                              type="button"
                              className="sm"
                              disabled={llmTesting === prov}
                              onClick={() => void handleTestLLMProvider(prov)}
                            >
                              {llmTesting === prov ? "测试中..." : "测试连接"}
                            </button>
                            <button
                              type="button"
                              className={`sm${dirty ? " primary" : ""}`}
                              disabled={!dirty || saving}
                              onClick={() => void handleSaveLLMProvider(prov)}
                            >
                              {saving ? "保存中..." : "保存"}
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                    {expanded && llmTestResult[prov] && (
                      <div
                        style={{
                          fontSize: 11,
                          color: llmTestResult[prov].startsWith("连接正常") ? "var(--green)" : "var(--red)",
                        }}
                      >
                        {llmTestResult[prov]}
                      </div>
                    )}
                    {expanded && Object.entries(info?.fields || {}).map(([field, meta]) => {
                      const isSecret = field === "api_key";
                      const secretKey = `${prov}:${field}`;
                      const draftValue = draft[field] ?? "";
                      const statusText = isSecret
                        ? meta.masked
                          ? `${meta.masked} · ${meta.source}`
                          : "未配置"
                        : meta.source === "默认"
                          ? `默认 ${meta.value}`
                          : meta.value
                            ? `${meta.value} · ${meta.source}`
                            : "未配置";
                      return (
                        <div
                          key={field}
                          style={{ display: "grid", gridTemplateColumns: "110px minmax(0, 1fr) auto", gap: 8, alignItems: "center" }}
                        >
                          <span style={{ fontSize: 12, color: "var(--text-2)" }}>{LLM_PROVIDER_FIELD_LABELS[field] || field}</span>
                          <div style={{ display: "flex", gap: 4, minWidth: 0 }}>
                            <input
                              style={{ flex: 1, minWidth: 0 }}
                              type={isSecret && !llmSecretVisible[secretKey] ? "password" : "text"}
                              autoComplete="off"
                              spellCheck={false}
                              placeholder={isSecret ? "输入新 Key" : "留空使用默认值"}
                              value={draftValue}
                              onChange={(e) =>
                                setLlmProviderDraft((prev) => ({
                                  ...prev,
                                  [prov]: { ...(prev[prov] || {}), [field]: e.target.value },
                                }))
                              }
                            />
                            {isSecret && (
                              <button
                                type="button"
                                className="sm"
                                onClick={() => setLlmSecretVisible((prev) => ({ ...prev, [secretKey]: !prev[secretKey] }))}
                              >
                                {llmSecretVisible[secretKey] ? "隐藏" : "显示"}
                              </button>
                            )}
                            {meta.source === "config/local.yaml" && !draftValue.trim() && (
                              <button
                                type="button"
                                className="sm"
                                disabled={saving}
                                onClick={() => void handleClearLLMProviderField(prov, field)}
                              >
                                清除
                              </button>
                            )}
                          </div>
                          <span
                            className="mono"
                            title={statusText}
                            style={{
                              fontSize: 11,
                              color: "var(--text-2)",
                              maxWidth: 210,
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                            }}
                          >
                            {statusText}
                          </span>
                        </div>
                      );
                    })}
                </div>
                );
                  })}
                </>
              );
            })()}
          </div>

          <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10 }}>
            <div style={{ fontSize: 12, color: "var(--text-2)", marginBottom: 4 }}>手动输入本地视频或目录路径</div>
            <div style={{ display: "flex", gap: 6 }}>
              <input
                type="text"
                style={{ flex: 1 }}
                value={inputPath}
                onChange={(e) => setInputPath(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleScanAndOpen()}
                placeholder="/path/to/video.mp4"
              />
              <input
                type="text"
                style={{ width: 170 }}
                value={sourceUrl}
                onChange={(e) => setSourceUrl(e.target.value)}
                placeholder="可选原链接"
              />
              <button type="button" className="primary" onClick={() => handleScanAndOpen()}>
                载入
              </button>
            </div>
          </div>

          <div
            style={{
              padding: "10px 12px",
              borderRadius: 8,
              border: "1px solid var(--border)",
              background: "var(--bg-2)",
              display: settingsTab === "render" ? "flex" : "none",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <span style={{ fontWeight: 600 }}>多段拼接的接缝过渡</span>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 140px", gap: 10 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                  接缝方式（切片剪接与全片净版共用同一条渲染链路）
                </span>
                <select
                  aria-label="接缝方式"
                  value={seamMode}
                  disabled={seamSaving}
                  onChange={(e) => setSeamMode(e.target.value as "hard" | "fade" | "dip")}
                >
                  <option value="fade">交叉淡化（相邻段重叠渐变）</option>
                  <option value="dip">压黑渐入渐出（成片时长不变）</option>
                  <option value="hard">硬切</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>过渡时长（毫秒）</span>
                <input
                  type="number"
                  aria-label="接缝过渡毫秒"
                  min={50}
                  max={1500}
                  step={10}
                  value={seamFadeMs}
                  disabled={seamSaving}
                  onChange={(e) => setSeamFadeMs(Math.max(50, Math.min(1500, Number(e.target.value) || 200)))}
                />
              </label>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                保存后已渲染成片会标记为过期，下次渲染按新接缝重出。
              </span>
              <button
                type="button"
                className="sm primary"
                disabled={seamSaving}
                onClick={() => void handleSaveSeamConfig()}
              >
                {seamSaving ? "保存中..." : "保存接缝设置"}
              </button>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", paddingTop: 6 }}>
            <button
              type="button"
              disabled={!manifest || jobRunning}
              onClick={() => {
                settingsDialogRef.current?.close();
                openReplanDialog();
              }}
            >
              重新执行当前任务…
            </button>
            <button type="button" onClick={openEditorialConfig}>
              编辑热点词表 YAML…
            </button>
          </div>
        </div>
      </dialog>

      {/* Editorial YAML Dialog */}
      <dialog
        ref={configDialogRef}
        aria-labelledby="config-title"
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="dialog-head">
          <h2 id="config-title">热点词表与配置 (editorial.yaml)</h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        <div className="dialog-body scroller">
          <textarea
            aria-label="编辑配置 YAML"
            value={yamlText}
            onChange={(e) => setYamlText(e.target.value)}
            rows={20}
            className="mono"
            style={{ width: "100%", resize: "vertical" }}
            autoFocus
          />
        </div>
        <div className="dialog-foot">
          <form method="dialog">
            <button type="submit">取消</button>
          </form>
          <button type="button" className="primary" disabled={yamlSaving} onClick={saveEditorialConfig}>
            {yamlSaving ? "保存中..." : "保存配置"}
          </button>
        </div>
      </dialog>

      {/* Multi-Platform Publish Dialog (WeChat Channels / Bilibili / Xiaohongshu) */}
      <dialog
        ref={publishDialogRef}
        aria-labelledby="publish-title"
        style={{ width: "min(96vw, 960px)", maxWidth: 960 }}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="dialog-head">
          <h2 id="publish-title">多平台一键分发</h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        <div className="dialog-body scroller pub-form-grid">
          <div className="pub-col">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
            <span style={{ fontSize: 12, color: "var(--text-2)" }}>选择发布平台与登录态</span>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              {activePublishTarget && activePublishRecords.some((r) => r.status === "error" || r.status === "running") && (
                <button
                  type="button"
                  className="sm"
                  disabled={jobRunning || pubResettingKey !== null}
                  onClick={() => handleResetPublish(activePublishTarget)}
                >
                  {pubResettingKey === `${activePublishTarget}:all` ? "复位中..." : "复位全部失败状态"}
                </button>
              )}
              <button type="button" className="sm" onClick={() => handleRefreshPublishStatus()}>
                刷新登录态
              </button>
            </div>
          </div>

          {pubLoginNotice && (
            <div className="pub-login-notice" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span>{pubLoginNotice}</span>
              <button type="button" className="sm" onClick={() => setPubLoginNotice(null)}>
                关闭
              </button>
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {(["wechat", "bilibili", "xiaohongshu"] as const).map((plat) => {
              const st = platStatus[plat];
              const logged = Boolean(st?.logged_in);
              const loginRunning = Boolean(st?.login_running);
              const updatedClock = formatShortClock(st?.login_updated_at);
              const targetRec = activePublishRecords.find((r) => r.platform === plat);
              const hasFailedRec = targetRec?.status === "error";
              const bvMatch =
                plat === "bilibili" && targetRec
                  ? `${targetRec.url_or_id || ""} ${targetRec.message || ""}`.match(/BV[0-9A-Za-z]{10}/)
                  : null;
              const isUploadedRec = Boolean(
                targetRec &&
                  (targetRec.status === "published" ||
                    targetRec.status === "draft" ||
                    bvMatch)
              );
              const errView = hasFailedRec && targetRec ? formatPublishErrorView(targetRec) : null;
              return (
                <div
                  key={plat}
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 4,
                    padding: "6px 8px",
                    borderRadius: 8,
                    border: "1px solid var(--border)",
                    background: "var(--bg-2)",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 8, cursor: "pointer", flexWrap: "wrap" }}>
                      <input
                        type="checkbox"
                        checked={Boolean(pubPlatforms[plat])}
                        onChange={(e) => setPubPlatforms((prev) => ({ ...prev, [plat]: e.target.checked }))}
                      />
                      <span style={{ fontWeight: 600 }}>{PLAT_LABELS[plat]}</span>
                      <span className={`tag ${loginRunning ? "running" : logged ? "cached" : "dirty"}`}>
                        {loginRunning ? "扫码中..." : logged ? "已登录" : "未登录"}
                      </span>
                      {updatedClock && (
                        <span style={{ fontSize: 11, color: "var(--text-2)" }}>更新 {updatedClock}</span>
                      )}
                      {targetRec?.status === "published" && <span className="tag cached">已发布</span>}
                      {targetRec?.status === "draft" && <span className="tag cached">已存草稿</span>}
                      {bvMatch && <span className="tag mono">{bvMatch[0]}</span>}
                      {hasFailedRec && <span className="tag dirty">上次失败</span>}
                    </label>
                    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                      {hasFailedRec && activePublishTarget && (
                        <button
                          type="button"
                          className="sm"
                          disabled={jobRunning || pubResettingKey !== null}
                          onClick={() => handleResetPublish(activePublishTarget, plat)}
                        >
                          {pubResettingKey === `${activePublishTarget}:${plat}` ? "复位中..." : "复位状态"}
                        </button>
                      )}
                      <button type="button" className="sm" onClick={() => handleLaunchLogin(plat)}>
                        {loginRunning ? "查看登录态" : logged ? "重扫码" : "扫码登录"}
                      </button>
                    </div>
                  </div>
                  {errView && (
                    <div style={{ fontSize: 11, lineHeight: 1.45, color: "#fca5a5", paddingLeft: 22 }}>
                      <div>原因：{errView.errorText}</div>
                      <div style={{ color: "#fde68a" }}>解决方案：{errView.solutionText}</div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <div style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)", background: "var(--bg-2)" }}>
            {renderCollectionField({
              value: pubCollection,
              onChange: (nextCol) => {
                setPubCollection(nextCol);
                persistCurrentPubForm({ collection: nextCol });
              },
              isNewMode: pubCollectionNewMode,
              onNewModeChange: setPubCollectionNewMode,
              label: "合集名称",
              helperText: "视频号自动选择/创建（限10字自动截断）；B站按名匹配已有合集；小红书自动加入/创建。",
            })}
          </div>

          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={pubPublic}
              onChange={(e) => {
                setPubPublic(e.target.checked);
                persistCurrentPubForm({ is_public: e.target.checked });
              }}
            />
            <span>公开发布（不勾选则存草稿 / 仅自己可见）</span>
          </label>

          {(() => {
            const uploadedChosen = (["wechat", "bilibili", "xiaohongshu"] as const).filter((plat) => {
              if (!pubPlatforms[plat]) return false;
              const rec = activePublishRecords.find((r) => r.platform === plat);
              if (!rec) return false;
              if (rec.status === "published" || rec.status === "draft") return true;
              return plat === "bilibili" && /BV[0-9A-Za-z]{10}/.test(`${rec.url_or_id || ""} ${rec.message || ""}`);
            });
            if (uploadedChosen.length === 0) return null;
            const biliRec = activePublishRecords.find((r) => r.platform === "bilibili");
            const biliBv = biliRec
              ? (`${biliRec.url_or_id || ""} ${biliRec.message || ""}`.match(/BV[0-9A-Za-z]{10}/)?.[0] ?? "")
              : "";
            return (
              <div
                style={{
                  padding: "8px 10px",
                  borderRadius: 8,
                  border: "1px solid rgba(245, 158, 11, 0.45)",
                  background: "rgba(245, 158, 11, 0.08)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer", fontWeight: 600 }}>
                  <input
                    type="checkbox"
                    checked={pubForceReupload}
                    onChange={(e) => setPubForceReupload(e.target.checked)}
                  />
                  <span>强制重新上传并替换已有条目（覆盖更新，避免保留双份）</span>
                </label>
                <div style={{ fontSize: 11, color: "var(--text-2)", lineHeight: 1.45, paddingLeft: 20 }}>
                  {uploadedChosen.includes("bilibili") && (
                    <div>
                      • B站：{biliBv ? `在原稿件 ${biliBv} 上原地替换影片并更新标题/简介/标签/封面` : "原地替换或重新投稿"}
                    </div>
                  )}
                  {uploadedChosen.includes("wechat") && (
                    <div>
                      • 视频号：先在草稿箱查找并删除旧草稿，再上传新视频与新元数据（若旧视频已公开则直接上传新版本）
                    </div>
                  )}
                  {uploadedChosen.includes("xiaohongshu") && <div>• 小红书：重新上传新视频与元数据</div>}
                </div>
              </div>
            );
          })()}
          </div>

          <div className="pub-col">
          {(() => {
            const pubTitleLen = pubTitle.trim().length;
            const pubWxLen = pubWechatTitle.trim().length;
            const longTitleErr = pubTitleErrors.some((e) => e.field === "title");
            const wechatTitleErr = pubTitleErrors.some((e) => e.field === "wechat_title");
            const titleOver80 = pubTitleLen > BILI_TITLE_MAX;
            const xhsOver20 = Boolean(pubPlatforms.xiaohongshu) && pubTitleLen > XHS_TITLE_MAX;
            const wxOver16 = pubWxLen > WECHAT_TITLE_MAX;
            return (
              <>
                <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                      发布标题（长标题 · B站限80字；小红书限20字）
                    </span>
                    <span
                      style={{
                        fontSize: 11,
                        fontWeight: titleOver80 || xhsOver20 || longTitleErr ? 700 : 400,
                        color: titleOver80 || xhsOver20 || longTitleErr ? "#f87171" : "var(--text-2)",
                      }}
                    >
                      {pubTitleLen} / {BILI_TITLE_MAX} 字
                      {titleOver80 ? `（B站超字数 +${pubTitleLen - BILI_TITLE_MAX}）` : ""}
                      {!titleOver80 && xhsOver20 ? `（小红书超限 +${pubTitleLen - XHS_TITLE_MAX}）` : ""}
                    </span>
                  </div>
                  <input
                    type="text"
                    value={pubTitle}
                    style={{
                      border:
                        titleOver80 || longTitleErr
                          ? "1px solid #ef4444"
                          : undefined,
                    }}
                    onChange={(e) => {
                      const next = e.target.value;
                      setPubTitle(next);
                      if (!pubWechatDirtyRef.current) {
                        const autoWx = smartShortenWechatTitleLocal(next);
                        setPubWechatTitle(autoWx);
                        persistCurrentPubForm({ title: next, wechat_title: autoWx });
                      } else {
                        persistCurrentPubForm({ title: next });
                      }
                    }}
                  />
                </label>

                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                    <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                      视频号标题（限16字 · 基于长标题智能截短）
                    </span>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span
                        style={{
                          fontSize: 11,
                          fontWeight: wxOver16 || wechatTitleErr ? 700 : 400,
                          color: wxOver16 || wechatTitleErr ? "#f87171" : "var(--text-2)",
                        }}
                      >
                        {pubWxLen} / {WECHAT_TITLE_MAX} 字
                        {wxOver16 ? `（超出 ${pubWxLen - WECHAT_TITLE_MAX} 字）` : ""}
                        {pubPlatforms.wechat && pubWxLen === 0 ? "（不能为空）" : ""}
                      </span>
                      <button
                        type="button"
                        className="sm"
                        disabled={pubWechatShortening || !pubTitle.trim()}
                        onClick={() =>
                          void triggerSmartShortenWechatTitle(
                            pubTitle,
                            activePublishTarget || undefined,
                            { onlyIfNotDirty: false }
                          )
                        }
                        title="根据上方长标题调用 AI 智能精炼为不超过 16 字的视频号短标题"
                      >
                        {pubWechatShortening ? "截短中..." : "AI 智能截短"}
                      </button>
                    </div>
                  </div>
                  <input
                    type="text"
                    aria-label="视频号标题"
                    placeholder="基于长标题智能截短（限16字）"
                    value={pubWechatTitle}
                    style={{
                      border:
                        wxOver16 || wechatTitleErr
                          ? "1px solid #ef4444"
                          : undefined,
                    }}
                    onChange={(e) => {
                      const nextWx = e.target.value;
                      pubWechatDirtyRef.current = true;
                      setPubWechatTitle(nextWx);
                      persistCurrentPubForm({ wechat_title: nextWx });
                    }}
                  />
                </div>

                {pubTitleErrors.length > 0 && (
                  <div
                    role="alert"
                    style={{
                      background: "rgba(239, 68, 68, 0.12)",
                      border: "1px solid rgba(239, 68, 68, 0.5)",
                      color: "#fca5a5",
                      padding: "8px 10px",
                      borderRadius: 8,
                      fontSize: 12,
                      lineHeight: 1.5,
                    }}
                  >
                    <div style={{ fontWeight: 600 }}>标题不符合字数要求，达到要求后才可发送：</div>
                    {pubTitleErrors.map((err, idx) => (
                      <div key={idx}>• {err.message}</div>
                    ))}
                  </div>
                )}
              </>
            );
          })()}

          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span style={{ fontSize: 12, color: "var(--text-2)" }}>封面标题（仅渲染在封面图上，可与发布标题不同）</span>
            <input
              type="text"
              value={pubCoverTitle}
              onChange={(e) => {
                setPubCoverTitle(e.target.value);
                persistCurrentPubForm({ cover_title: e.target.value });
              }}
            />
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <span style={{ fontSize: 12, color: "var(--text-2)" }}>简介文案</span>
              <button
                type="button"
                className="sm"
                disabled={pubDescSuggesting || !activePublishTarget}
                onClick={handleSuggestPublishDesc}
                title="由 AI 根据全片/片段内容提炼面向观众的中文简介，不含剪辑参数"
              >
                {pubDescSuggesting ? "提炼中..." : "AI 提炼简介"}
              </button>
            </div>
            <textarea
              rows={5}
              value={pubDesc}
              onChange={(e) => {
                setPubDesc(e.target.value);
                persistCurrentPubForm({ desc: e.target.value });
              }}
            />
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span style={{ fontSize: 12, color: "var(--text-2)" }}>标签（逗号分隔）</span>
            <input
              type="text"
              value={pubTags}
              onChange={(e) => {
                setPubTags(e.target.value);
                persistCurrentPubForm({ tags: e.target.value });
              }}
            />
          </label>

          </div>
        </div>
        <div className="dialog-foot">
          <button
            type="button"
            className="sm"
            style={{ marginRight: "auto" }}
            onClick={handleResetPublishFormToDefault}
            title="清除当前草稿缓存并恢复为此条目的默认标题/简介/合集"
          >
            恢复默认
          </button>
          <form method="dialog">
            <button type="submit">取消</button>
          </form>
          {(() => {
            const hasUploadedSelected =
              pubForceReupload &&
              (["wechat", "bilibili", "xiaohongshu"] as const).some((plat) => {
                if (!pubPlatforms[plat]) return false;
                const rec = activePublishRecords.find((r) => r.platform === plat);
                if (!rec) return false;
                if (rec.status === "published" || rec.status === "draft") return true;
                return plat === "bilibili" && /BV[0-9A-Za-z]{10}/.test(`${rec.url_or_id || ""} ${rec.message || ""}`);
              });
            return (
              <button
                type="button"
                className="primary"
                disabled={
                  pubTitleErrors.length > 0 ||
                  Object.values(pubPlatforms).every((v) => !v) ||
                  pubWechatShortening
                }
                title={
                  pubTitleErrors.length > 0
                    ? pubTitleErrors.map((e) => e.message).join("；")
                    : Object.values(pubPlatforms).every((v) => !v)
                    ? "请至少选择一个发布平台"
                    : hasUploadedSelected
                    ? "强制重新上传并替换所选平台的已有条目"
                    : "开始上传至所选平台"
                }
                onClick={handleConfirmPublish}
              >
                {hasUploadedSelected ? "强制替换并重传" : "开始上传"}
              </button>
            );
          })()}
        </div>
      </dialog>

      {/* Batch Publish Standalone Clips Dialog */}
      <dialog
        ref={batchPublishDialogRef}
        aria-labelledby="batch-publish-title"
        style={{ width: "min(94vw, 660px)", maxWidth: 660 }}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="dialog-head">
          <h2 id="batch-publish-title">批量发布选中内容并归入同一合集</h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        {manifest && (
          <>
            <div className="dialog-body scroller" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {renderCollectionField({
                value: batchCollection,
                onChange: setBatchCollection,
                isNewMode: batchCollectionNewMode,
                onNewModeChange: setBatchCollectionNewMode,
                label: "合集名称（本次选中内容统一加入此合集）",
                helperText: "视频号/小红书不存在同名合集时将自动新建；B站按名称匹配已有合集。",
                showCharCount: true,
              })}

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>选择发布平台与登录态</span>
                <button type="button" className="sm" onClick={() => handleRefreshPublishStatus()}>
                  刷新登录态
                </button>
              </div>

              {pubLoginNotice && (
                <div className="pub-login-notice" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span>{pubLoginNotice}</span>
                  <button type="button" className="sm" onClick={() => setPubLoginNotice(null)}>
                    关闭
                  </button>
                </div>
              )}

              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {(["wechat", "bilibili", "xiaohongshu"] as const).map((plat) => {
                  const st = platStatus[plat];
                  const logged = Boolean(st?.logged_in);
                  const loginRunning = Boolean(st?.login_running);
                  return (
                    <div
                      key={plat}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        padding: "7px 10px",
                        borderRadius: 8,
                        border: "1px solid var(--border)",
                        background: "var(--bg-2)",
                      }}
                    >
                      <label style={{ display: "inline-flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
                        <input
                          type="checkbox"
                          checked={Boolean(batchPlatforms[plat])}
                          onChange={(e) => setBatchPlatforms((prev) => ({ ...prev, [plat]: e.target.checked }))}
                        />
                        <span style={{ fontWeight: 600 }}>{PLAT_LABELS[plat]}</span>
                        <span className={`tag ${loginRunning ? "running" : logged ? "cached" : "dirty"}`}>
                          {loginRunning ? "扫码中..." : logged ? "已登录" : "未登录"}
                        </span>
                      </label>
                      <button type="button" className="sm" onClick={() => handleLaunchLogin(plat)}>
                        {loginRunning ? "查看登录态" : logged ? "重扫码" : "扫码登录"}
                      </button>
                    </div>
                  );
                })}
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: 12, color: "var(--text-1)", fontWeight: 600 }}>
                    待发布内容（{selectedBatchPublishTargets.filter((t) => t.ready && batchClipPick[t.id]).length}/{selectedBatchPublishTargets.length}）
                  </span>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      type="button"
                      className="sm"
                      onClick={() => {
                        const next: Record<string, boolean> = {};
                        selectedBatchPublishTargets.forEach((t) => {
                          next[t.id] = t.ready;
                        });
                        setBatchClipPick(next);
                      }}
                    >
                      全选已渲染
                    </button>
                    <button type="button" className="sm" onClick={() => setBatchClipPick({})}>
                      全不选
                    </button>
                  </div>
                </div>
                <div
                  className="scroller"
                  style={{
                    maxHeight: 240,
                    overflowY: "auto",
                    border: "1px solid var(--border)",
                    borderRadius: 8,
                    padding: 6,
                    display: "flex",
                    flexDirection: "column",
                    gap: 4,
                    background: "var(--bg-0)",
                  }}
                >
                  {selectedBatchPublishTargets.length === 0 ? (
                    <div style={{ padding: 12, textAlign: "center", color: "var(--text-2)", fontSize: 12 }}>
                      左侧尚未勾选任何混剪、精选集或独立切片
                    </div>
                  ) : (
                    selectedBatchPublishTargets.map((t) => {
                      const ready = t.ready;
                      const checked = ready && Boolean(batchClipPick[t.id]);
                      const longT = t.longTitle;
                      const wxT = t.wechatTitle;
                      const biliErr = Boolean(batchPlatforms.bilibili) && (!longT || longT.length > BILI_TITLE_MAX);
                      const wxErr = Boolean(batchPlatforms.wechat) && (!wxT || wxT.length > WECHAT_TITLE_MAX);
                      const xhsErr = Boolean(batchPlatforms.xiaohongshu) && (!longT || longT.length > XHS_TITLE_MAX);
                      return (
                        <label
                          key={t.id}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            gap: 8,
                            padding: "5px 8px",
                            borderRadius: 6,
                            background: "var(--bg-2)",
                            border:
                              checked && (biliErr || wxErr || xhsErr)
                                ? "1px solid rgba(239, 68, 68, 0.55)"
                                : undefined,
                            opacity: ready ? 1 : 0.5,
                            cursor: ready ? "pointer" : "not-allowed",
                          }}
                        >
                          <div style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0, flex: 1 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                              <input
                                type="checkbox"
                                disabled={!ready}
                                checked={checked}
                                onChange={(e) =>
                                  setBatchClipPick((prev) => ({ ...prev, [t.id]: e.target.checked }))
                                }
                              />
                              <span
                                className="tag"
                                style={{ fontSize: 10, padding: "1px 6px", flexShrink: 0 }}
                              >
                                {t.badge}
                              </span>
                              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                                {longT}
                              </span>
                            </div>
                            <div style={{ display: "flex", gap: 10, paddingLeft: 24, fontSize: 11, color: "var(--text-2)", flexWrap: "wrap" }}>
                              <span style={{ color: biliErr || xhsErr ? "#f87171" : undefined }}>
                                B站 {longT.length}/{BILI_TITLE_MAX}字
                              </span>
                              <span style={{ color: wxErr ? "#f87171" : undefined }}>
                                视频号：{wxT || "空"}（{wxT.length}/{WECHAT_TITLE_MAX}字）
                              </span>
                            </div>
                          </div>
                          <div style={{ display: "flex", gap: 4, alignItems: "center", flexShrink: 0 }}>
                            {!ready && <span className="tag dirty">未渲染·跳过</span>}
                            {renderPubBadges(t.publishRecords)}
                          </div>
                        </label>
                      );
                    })
                  )}
                </div>
                <span style={{ fontSize: 11, color: "var(--text-2)" }}>
                  各目标自动使用各自标题、封面标题、简介与标签顺序上传，单条失败不中断其余目标。
                </span>
              </div>

              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={batchSkipPublished}
                  onChange={(e) => setBatchSkipPublished(e.target.checked)}
                />
                <span>跳过所选平台已有成功/草稿记录的切片（不勾选则强制替换重传）</span>
              </label>
              {!batchSkipPublished && (
                <div style={{ fontSize: 11, color: "#fbbf24", paddingLeft: 20, lineHeight: 1.45 }}>
                  已开启强制重传：B站将在原稿件 (BVID) 上原地替换影片与元数据；视频号会先删除草稿箱旧草稿再重传。
                </div>
              )}

              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                <input type="checkbox" checked={batchPublic} onChange={(e) => setBatchPublic(e.target.checked)} />
                <span>公开发布（不勾选则安全模式：存草稿 / 仅自己可见）</span>
              </label>

              {batchTitleErrors.length > 0 && (
                <div
                  role="alert"
                  style={{
                    background: "rgba(239, 68, 68, 0.12)",
                    border: "1px solid rgba(239, 68, 68, 0.5)",
                    color: "#fca5a5",
                    padding: "8px 10px",
                    borderRadius: 8,
                    fontSize: 12,
                    lineHeight: 1.5,
                  }}
                >
                  <div style={{ fontWeight: 600 }}>以下切片标题未达到字数要求，修正后才可批量发送：</div>
                  {batchTitleErrors.map((msg, idx) => (
                    <div key={idx}>• {msg}</div>
                  ))}
                </div>
              )}
            </div>
            <div className="dialog-foot">
              <form method="dialog">
                <button type="submit" disabled={batchSubmitting}>
                  取消
                </button>
              </form>
              <button
                type="button"
                className="primary"
                disabled={
                  batchSubmitting ||
                  batchTitleErrors.length > 0 ||
                  Object.values(batchPlatforms).every((v) => !v) ||
                  selectedBatchPublishTargets.filter((t) => t.ready && batchClipPick[t.id]).length === 0
                }
                title={batchTitleErrors.length > 0 ? batchTitleErrors.join("；") : undefined}
                onClick={handleConfirmBatchPublish}
              >
                {batchSubmitting
                  ? "提交中..."
                  : `开始批量上传 (${selectedBatchPublishTargets.filter((t) => t.ready && batchClipPick[t.id]).length} 支)`}
              </button>
            </div>
          </>
        )}
      </dialog>

      {/* Replan Strategy Confirmation Dialog */}
      <dialog
        ref={replanDialogRef}
        aria-labelledby="replan-title"
        {...({ closedby: "any" } as Record<string, string>)}
        onClose={() => setReplanAssets(null)}
      >
        <div className="dialog-head">
          <h2 id="replan-title">
            {replanAssets?.has_rendered ? "检测到已有已渲染成片，是否删除并彻底重做？" : `重新执行（${taskLabel}）`}
          </h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        <div className="dialog-body scroller" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ fontSize: 12, color: "var(--text-1)" }}>
            当前勾选任务：<strong>{taskLabel}</strong>
          </div>
          {replanAssets?.has_rendered ? (
            <>
              <div style={{ lineHeight: 1.6 }}>
                {`该项目已经执行过渲染，若继续重新执行「${taskLabel}」，旧的分析结果与规划将被新方案替换。请选择如何处理输出目录中的已有成片文件：`}
              </div>
              <div
                style={{
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: "1px solid var(--border)",
                  background: "var(--bg-2)",
                  fontSize: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div>
                  输出目录：<span className="mono">{replanAssets.output_dir || "clips"}</span>
                </div>
                <div>
                  检测到：
                  <strong>{replanAssets.video_files.length}</strong> 个成片视频 ·{" "}
                  <strong>{replanAssets.cover_files.length}</strong> 张封面 ·{" "}
                  <strong>{replanAssets.doc_files.length}</strong> 个清单文件（共{" "}
                  {replanAssets.total_files} 项，约 {fmtSize(replanAssets.total_size_bytes)}）
                </div>
                {replanAssets.video_files.length > 0 && (
                  <div style={{ color: "var(--text-2)", maxHeight: 130, overflowY: "auto" }} className="mono">
                    {replanAssets.video_files.slice(0, 8).map((name) => (
                      <div key={name}>• {name}</div>
                    ))}
                    {replanAssets.video_files.length > 8 && (
                      <div>… 其余 {replanAssets.video_files.length - 8} 个视频文件</div>
                    )}
                  </div>
                )}
              </div>
              <div style={{ fontSize: 12, color: "var(--text-2)" }}>
                提示：「删除已有切片，彻底重做」仅清理输出目录的成片、封面、导出清单与临时渲染缓存，不会删除原始视频与字幕文件。
              </div>
            </>
          ) : (
            <div style={{ lineHeight: 1.6 }}>
              当前尚无已渲染成片文件，但检测到已有分析/扫描记录。继续将彻底清空旧的广告敏感识别、话题地图、切片列表与阶段状态，按最新规则从头重新规划。
            </div>
          )}
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              fontSize: 12,
              cursor: "pointer",
              paddingTop: 4,
            }}
          >
            <input
              type="checkbox"
              checked={replanForceSignals || manifest?.stages?.signals?.status !== "completed"}
              disabled={manifest?.stages?.signals?.status !== "completed"}
              onChange={(e) => setReplanForceSignals(e.target.checked)}
            />
            <span>
              强制重新提取声画信号（彻底从头重跑
              {manifest?.stages?.signals?.status !== "completed" ? " · 当前信号未就绪，将自动重提" : ""}）
            </span>
          </label>
        </div>
        <div className="dialog-foot">
          <form method="dialog">
            <button type="submit" disabled={replanSubmitting}>
              取消
            </button>
          </form>
          {replanAssets?.has_rendered ? (
            <>
              <button
                type="button"
                disabled={replanSubmitting}
                onClick={() => handleConfirmReplan(false)}
              >
                保留已有文件，仅重做策略
              </button>
              <button
                type="button"
                className="danger"
                disabled={replanSubmitting}
                onClick={() => handleConfirmReplan(true)}
                autoFocus
              >
                {replanSubmitting ? "清理并重置中..." : "删除已有切片，彻底重做"}
              </button>
            </>
          ) : (
            <button
              type="button"
              className="primary"
              disabled={replanSubmitting}
              onClick={() => handleConfirmReplan(true)}
              autoFocus
            >
              {replanSubmitting ? "重置中..." : "彻底清空并从头规划"}
            </button>
          )}
        </div>
      </dialog>

      {/* Political Sensitivity Policy Editor Dialog */}
      <dialog
        ref={policyDialogRef}
        aria-labelledby="policy-title"
        style={{ width: "min(94vw, 760px)", maxWidth: 760 }}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="dialog-head">
          <h2 id="policy-title">政审标准与各档规则配置</h2>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        {policyDraft && (
          <>
            <div className="dialog-body scroller" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                <div className="tabs">
                  {(["strict", "balanced", "loose"] as const).map((k) => (
                    <button
                      key={k}
                      type="button"
                      className={`tab-btn ${policyTab === k ? "active" : ""}`}
                      onClick={() => setPolicyTab(k)}
                    >
                      {policyDraft.political_profiles[k]?.label || SENS_SHORT_LABELS[k]}
                    </button>
                  ))}
                </div>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                  <span style={{ color: "var(--text-2)" }}>新建项目默认：</span>
                  <select
                    value={policyDraft.default_sensitivity}
                    onChange={(e) =>
                      setPolicyDraft({
                        ...policyDraft,
                        default_sensitivity: e.target.value as "strict" | "balanced" | "loose",
                      })
                    }
                  >
                    <option value="strict">严格从严</option>
                    <option value="balanced">平衡</option>
                    <option value="loose">仅硬红线</option>
                  </select>
                </label>
              </div>

              {(() => {
                const prof = policyDraft.political_profiles[policyTab];
                if (!prof) return null;
                return (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                      <span style={{ fontSize: 12, color: "var(--text-2)" }}>档位说明</span>
                      <input
                        type="text"
                        value={prof.description}
                        onChange={(e) =>
                          mutatePolicyProfile(policyTab, (p) => ({ ...p, description: e.target.value }))
                        }
                      />
                    </label>

                    <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap", fontSize: 12 }}>
                      <span style={{ color: "var(--text-2)" }}>生效拦截风险等级：</span>
                      {(
                        [
                          ["high", "高危 (high)"],
                          ["medium", "中危 (medium)"],
                          ["low", "低危 (low)"],
                        ] as const
                      ).map(([sev, label]) => {
                        const checked = prof.trigger_severities.includes(sev);
                        return (
                          <label key={sev} style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) => {
                                const on = e.target.checked;
                                mutatePolicyProfile(policyTab, (p) => {
                                  const next = new Set(p.trigger_severities);
                                  if (on) next.add(sev);
                                  else if (next.size > 1) next.delete(sev);
                                  const order: ("high" | "medium" | "low")[] = ["high", "medium", "low"];
                                  return {
                                    ...p,
                                    trigger_severities: order.filter((x) => next.has(x)),
                                  };
                                });
                              }}
                            />
                            <span>{label}</span>
                          </label>
                        );
                      })}
                    </div>

                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                        该档判定规则（共 {prof.rules.length} 条 · 修改后切换标准即时过滤，重扫按新规则识别）
                      </span>
                      <button
                        type="button"
                        className="sm primary"
                        onClick={() =>
                          mutatePolicyProfile(policyTab, (p) => ({
                            ...p,
                            rules: [
                              ...p.rules,
                              {
                                id: `custom_${Date.now().toString(36)}`,
                                name: "新规则名称",
                                severity: policyTab === "loose" ? "high" : policyTab === "balanced" ? "medium" : "low",
                                description: "",
                              },
                            ],
                          }))
                        }
                      >
                        + 新增规则
                      </button>
                    </div>

                    {prof.rules.map((rule, rIdx) => (
                      <div
                        key={`${rule.id}-${rIdx}`}
                        style={{
                          padding: "8px 10px",
                          borderRadius: 8,
                          border: "1px solid var(--border)",
                          background: "var(--bg-2)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 6,
                        }}
                      >
                        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                          <input
                            type="text"
                            style={{ flex: 1, fontWeight: 600 }}
                            placeholder="规则名称"
                            value={rule.name}
                            onChange={(e) =>
                              mutatePolicyProfile(policyTab, (p) => ({
                                ...p,
                                rules: p.rules.map((x, i) => (i === rIdx ? { ...x, name: e.target.value } : x)),
                              }))
                            }
                          />
                          <select
                            aria-label="规则风险级别"
                            value={rule.severity}
                            onChange={(e) =>
                              mutatePolicyProfile(policyTab, (p) => ({
                                ...p,
                                rules: p.rules.map((x, i) =>
                                  i === rIdx ? { ...x, severity: e.target.value as "high" | "medium" | "low" } : x
                                ),
                              }))
                            }
                          >
                            <option value="high">高危 (high)</option>
                            <option value="medium">中危 (medium)</option>
                            <option value="low">低危 (low)</option>
                          </select>
                          <button
                            type="button"
                            className="sm danger"
                            onClick={() =>
                              mutatePolicyProfile(policyTab, (p) => ({
                                ...p,
                                rules: p.rules.filter((_, i) => i !== rIdx),
                              }))
                            }
                          >
                            删除
                          </button>
                        </div>
                        <textarea
                          rows={2}
                          placeholder="详细判定标准与放行边界说明（直接注入 AI 审核 Prompt）"
                          value={rule.description}
                          onChange={(e) =>
                            mutatePolicyProfile(policyTab, (p) => ({
                              ...p,
                              rules: p.rules.map((x, i) => (i === rIdx ? { ...x, description: e.target.value } : x)),
                            }))
                          }
                        />
                      </div>
                    ))}
                  </div>
                );
              })()}
            </div>
            <div className="dialog-foot" style={{ justifyContent: "space-between" }}>
              <button
                type="button"
                disabled={policySaving}
                onClick={() => handleResetPolicyProfile(policyTab)}
              >
                恢复本档默认
              </button>
              <div style={{ display: "flex", gap: 8 }}>
                <form method="dialog">
                  <button type="submit" disabled={policySaving}>
                    取消
                  </button>
                </form>
                <button
                  type="button"
                  className="primary"
                  disabled={policySaving}
                  onClick={handleSavePolicyConfig}
                >
                  {policySaving ? "保存中..." : "保存政审规则"}
                </button>
              </div>
            </div>
          </>
        )}
      </dialog>

      {/* Video Metadata Editor Dialog */}
      <dialog ref={metadataDialogRef} className="modal" style={{ maxWidth: 460 }}>
        <div className="dialog-head">
          <span>编辑视频元数据</span>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        {manifest && (
          <>
            <div className="dialog-body" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-1)" }}>发布频道 / 栏目</span>
                <input
                  type="text"
                  value={metaChannelDraft}
                  onChange={(e) => setMetaChannelDraft(e.target.value)}
                  placeholder="例如：Charlie Rose 访谈"
                />
                {manifest.metadata.channel && manifest.metadata.channel !== metaChannelDraft && (
                  <span style={{ fontSize: 11, color: "var(--text-2)" }}>
                    原采集值：{manifest.metadata.channel}
                  </span>
                )}
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-1)" }}>被访谈人 / 嘉宾</span>
                <input
                  type="text"
                  value={metaGuestDraft}
                  onChange={(e) => setMetaGuestDraft(e.target.value)}
                  placeholder="例如：查理·芒格"
                />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                <span style={{ fontSize: 12, color: "var(--text-1)" }}>发布时间</span>
                <input
                  type="text"
                  value={metaDateDraft}
                  onChange={(e) => setMetaDateDraft(e.target.value)}
                  placeholder="例如：2015-05-02"
                />
              </label>
            </div>
            <div className="dialog-foot" style={{ justifyContent: "flex-end", gap: 8 }}>
              <button
                type="button"
                className="sm"
                style={{ marginRight: "auto" }}
                disabled={metaSaving || metaExtracting}
                onClick={() => void handleExtractMetadata(true)}
                title="调用 AI 从字幕与介绍中重新识别嘉宾、频道、中文主题"
              >
                {metaExtracting ? "AI 识别中..." : "AI 识别填充"}
              </button>
              <form method="dialog">
                <button type="submit" disabled={metaSaving}>
                  取消
                </button>
              </form>
              <button
                type="button"
                className="primary"
                disabled={metaSaving}
                onClick={handleSaveMetadata}
              >
                {metaSaving ? "保存中..." : "保存"}
              </button>
            </div>
          </>
        )}
      </dialog>

      {/* Clip-level Desensitization Selection Dialog */}
      <dialog ref={clipDesensDialogRef} className="modal" style={{ maxWidth: 560 }}>
        <div className="dialog-head">
          <span>按切片脱敏</span>
          <form method="dialog">
            <button type="submit" className="sm">
              关闭
            </button>
          </form>
        </div>
        {manifest && (
          <>
            <div className="dialog-body" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {cleanCutStats.fullVideoDesensitized ? (
                <div
                  style={{
                    padding: "10px 12px",
                    borderRadius: 6,
                    border: "1px solid rgba(16, 185, 129, 0.45)",
                    background: "rgba(16, 185, 129, 0.12)",
                    color: "#a7f3d0",
                    fontSize: 12,
                    lineHeight: 1.5,
                  }}
                >
                  全片已完成脱敏，所有切片均已自动继承脱敏结果，无需重复选择切片扫描。
                </div>
              ) : (
                <>
                  <div style={{ fontSize: 12, color: "var(--text-1)" }}>
                    全片尚未脱敏，可选择 1 个或多个独立切片仅扫描对应片段：
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                    <button
                      type="button"
                      className="sm"
                      onClick={() =>
                        setClipDesensSelectedIds(manifest.clips.filter((c) => c.enabled).map((c) => c.clip_id))
                      }
                    >
                      同步左侧已勾选
                    </button>
                    <button
                      type="button"
                      className="sm"
                      onClick={() =>
                        setClipDesensSelectedIds(
                          manifest.clips.filter((c) => !c.desensitize_scanned_at).map((c) => c.clip_id)
                        )
                      }
                    >
                      全选未脱敏
                    </button>
                    <button
                      type="button"
                      className="sm"
                      onClick={() => setClipDesensSelectedIds(manifest.clips.map((c) => c.clip_id))}
                    >
                      全选全部
                    </button>
                    <button type="button" className="sm" onClick={() => setClipDesensSelectedIds([])}>
                      清空
                    </button>
                  </div>
                  <div
                    className="scroller"
                    style={{
                      maxHeight: 240,
                      border: "1px solid var(--border)",
                      borderRadius: 6,
                      padding: 6,
                      display: "flex",
                      flexDirection: "column",
                      gap: 4,
                    }}
                  >
                    {manifest.clips.map((c) => {
                      const checked = clipDesensSelectedIds.includes(c.clip_id);
                      const statusLabel = c.desensitize_enabled
                        ? "已脱敏"
                        : c.desensitize_scanned_at
                          ? "已扫·未启用"
                          : "未脱敏";
                      return (
                        <label
                          key={c.clip_id}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 8,
                            padding: "4px 6px",
                            borderRadius: 4,
                            background: checked ? "rgba(56, 189, 248, 0.1)" : undefined,
                            cursor: "pointer",
                            fontSize: 12,
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) => {
                              if (e.target.checked) {
                                setClipDesensSelectedIds((prev) =>
                                  prev.includes(c.clip_id) ? prev : [...prev, c.clip_id]
                                );
                              } else {
                                setClipDesensSelectedIds((prev) => prev.filter((id) => id !== c.clip_id));
                              }
                            }}
                          />
                          <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {String(c.index).padStart(2, "0")}. {c.title}
                          </span>
                          <span className="mono" style={{ fontSize: 11, color: "var(--text-2)" }}>
                            {fmtTime(c.start_s)}–{fmtTime(c.end_s)}
                          </span>
                          <span
                            className="tag"
                            style={{
                              fontSize: 10,
                              color: c.desensitize_enabled ? "#7dd3fc" : "var(--text-2)",
                            }}
                          >
                            {statusLabel}
                          </span>
                        </label>
                      );
                    })}
                  </div>
                  <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap", fontSize: 12 }}>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <span>政审标准</span>
                      <select
                        value={clipDesensSens}
                        onChange={(e) => setClipDesensSens(e.target.value as "strict" | "balanced" | "loose")}
                      >
                        <option value="strict">严格</option>
                        <option value="balanced">平衡</option>
                        <option value="loose">红线</option>
                      </select>
                    </label>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <span>脱敏方式</span>
                      <select
                        value={clipDesensAction}
                        onChange={(e) => setClipDesensAction(e.target.value as PoliticalAction)}
                      >
                        <option value="delete">物理删段</option>
                        <option value="mask">常规遮蔽+消音</option>
                        <option value="precise_mask">精准关键词遮蔽</option>
                        <option value="substitute">词级替代</option>
                        <option value="auto">智能匹配</option>
                      </select>
                    </label>
                  </div>
                </>
              )}
              {clipDesensNotice && (
                <div style={{ fontSize: 12, color: "#fca5a5" }}>{clipDesensNotice}</div>
              )}
            </div>
            <div className="dialog-foot" style={{ justifyContent: "flex-end", gap: 8 }}>
              <button
                type="button"
                className="sm"
                style={{ marginRight: "auto" }}
                disabled={metaSaving || metaExtracting}
                onClick={() => void handleExtractMetadata(true)}
                title="调用 AI 从字幕与介绍中重新识别嘉宾、频道、中文主题"
              >
                {metaExtracting ? "AI 识别中..." : "AI 识别填充"}
              </button>
              <form method="dialog">
                <button type="submit" disabled={clipDesensSubmitting}>
                  取消
                </button>
              </form>
              {!cleanCutStats.fullVideoDesensitized && (
                <button
                  type="button"
                  className="primary"
                  disabled={clipDesensSubmitting || clipDesensSelectedIds.length === 0 || jobRunning}
                  onClick={() =>
                    void handleDesensitizeClips(clipDesensSelectedIds, {
                      sensitivity: clipDesensSens,
                      political_action: clipDesensAction,
                      closeDialog: true,
                    })
                  }
                >
                  {clipDesensSubmitting
                    ? "启动扫描中..."
                    : `开始脱敏选中切片 (${clipDesensSelectedIds.length} 支)`}
                </button>
              )}
            </div>
          </>
        )}
      </dialog>
    </div>
  );
}
