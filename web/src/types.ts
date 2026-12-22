export interface VideoFileCandidate {
  path: string;
  filename: string;
  size_bytes: number;
  duration_s: number;
  width: number;
  height: number;
  fps: number;
  is_hardsub: boolean;
  suggested_subtitle: string | null;
  suggested_info_json: string | null;
}

export interface ScanResult {
  input_path: string;
  is_directory: boolean;
  need_selection: boolean;
  videos: VideoFileCandidate[];
  subtitles: string[];
  info_jsons: string[];
}

export interface StageStatus {
  status: "idle" | "running" | "completed" | "error";
  started_at: string | null;
  finished_at: string | null;
  elapsed_ms: number;
  message: string;
  error: string | null;
}

export interface Utterance {
  id: number;
  start_s: number;
  end_s: number;
  en: string;
  zh: string;
  raw: string;
  speaker?: string;
  silence_before_ms: number;
  silence_after_ms: number;
  audio_rms_z: number;
  audio_peak_z: number;
  speech_rate_z: number;
  motion_z: number;
  rapid_turn: boolean;
  signal_tags: string[];
}

export interface TopicMapItem {
  topic_id: string;
  start_utt: number;
  end_utt: number;
  start_s: number;
  end_s: number;
  chapter_title: string;
  speaker?: string;
  title: string;
  summary: string;
  punchline_utt: number | null;
  is_filler: boolean;
  filler_reason: string;
  selected_clip_id: string | null;
  dropped_reason: string;
}

export interface SuppressedHotTopic {
  topic_id: string | null;
  start_utt: number;
  end_utt: number;
  matched_keyword: string;
  primary_topic_conflict: string;
  reason: string;
}

export interface PublishRecord {
  platform: "bilibili" | "wechat" | "xiaohongshu";
  status: "running" | "published" | "draft" | "error";
  mode: "draft" | "public";
  title: string;
  url_or_id: string;
  started_at?: string;
  updated_at: string;
  progress_pct?: number | null;
  progress_stage?: string;
  message: string;
  error: string | null;
  error_code?: string;
  solution?: string;
}

export interface PublishDraft {
  title: string;
  wechat_title?: string;
  cover_title: string;
  desc: string;
  tags: string[];
  collection: string;
  is_public: boolean;
  updated_at?: string;
}

export interface PublishJobInfo {
  job_id: string;
  kind: "single" | "batch";
  running: boolean;
  cancelling?: boolean;
  cancelled?: boolean;
  targets: string[];
  current_target: string | null;
  completed_targets: string[];
  failed_targets: string[];
  skipped_targets?: string[];
  platforms: string[];
  collection: string;
  error?: string | null;
}

export interface SubtitleRepairItem {
  utterance_id: number;
  zh?: string | null;
  en?: string | null;
}

export interface SubtitleRepairResponse {
  ok: boolean;
  changed_utterance_ids: number[];
  bi_srt_path: string;
  cn_srt_path: string;
  en_srt_path: string;
  ass_path: string;
  clip_output_path: string | null;
  full_hardsub_path: string | null;
  manifest: ProjectManifest;
}

export interface PlatformStatus {
  platform: string;
  label: string;
  logged_in: boolean;
  python_ready: boolean;
  script: string;
  hint: string;
  login_running?: boolean;
  login_returncode?: number | null;
  login_updated_at?: string;
  login_message?: string;
}

export interface LLMProviderField {
  value: string;
  masked?: string;
  source: string;
}

export interface LLMProviderConfig {
  label: string;
  fields: Record<string, LLMProviderField>;
}

export interface LLMProviders {
  providers: Record<string, LLMProviderConfig>;
  config_path: string;
}

export interface CropConfig {
  enabled: boolean;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ClipCropOverride {
  mode: "inherit" | "custom" | "none";
  x: number;
  y: number;
  w: number;
  h: number;
}

export type BlurEffectStyle =
  | "frosted_light"
  | "frosted_dark"
  | "gaussian"
  | "soft_mosaic"
  | "mosaic"
  | "solid_dark";

export type BlurShape = "rect" | "circle" | "ellipse" | "polygon";

export type BlurTrackMode = "static" | "face" | "person" | "object" | "auto" | "animal";

export interface DetectedTargetBox {
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
}

export interface DetectBlurTargetsResponse {
  t: number;
  mode: "face" | "person";
  boxes: DetectedTargetBox[];
}

export interface BlurTrackKeyframe {
  t: number;
  x: number;
  y: number;
  w: number;
  h: number;
  visible: boolean;
}

export interface BlurRegion {
  region_id: string;
  enabled: boolean;
  x: number;
  y: number;
  w: number;
  h: number;
  effect: BlurEffectStyle;
  strength: number;
  shape?: BlurShape;
  points?: number[][];
  track_mode?: BlurTrackMode;
  track_anchor_t?: number | null;
  track_keyframes?: BlurTrackKeyframe[];
  avoid_subtitle_y?: number | null;
}

export interface TrackBlurResponse {
  region: BlurRegion;
  mode: BlurTrackMode;
  detected_initial: boolean;
  frames_processed: number;
  keyframe_count: number;
  sample_fps: number;
  elapsed_ms: number;
}

export interface BlurMaskConfig {
  enabled: boolean;
  regions: BlurRegion[];
}

export interface ClipBlurOverride {
  mode: "inherit" | "custom" | "none";
  regions: BlurRegion[];
}

export interface SpliceSegment {
  seg_id: string;
  start_s: number;
  end_s: number;
  enabled: boolean;
  label?: string;
}

export interface SpliceConfig {
  enabled: boolean;
  segments: SpliceSegment[];
}

export interface ClipItem {
  clip_id: string;
  index: number;
  enabled: boolean;
  categories: string[];
  matched_hot_topics: string[];
  matched_topics?: string[];
  chapter_title: string;
  speaker?: string;
  title: string;
  cover_title?: string;
  title_en: string;
  slug: string;
  hook: string;
  reason: string;
  summary: string;
  key_quote: string;
  notes: string[];
  start_utt: number;
  end_utt: number;
  start_s: number;
  end_s: number;
  snap_delta_start_ms: number;
  snap_delta_end_ms: number;
  multimodal_status: string;
  score?: number;
  curation_tag?: string;
  render_hash: string;
  last_rendered_hash: string;
  output_file: string | null;
  cover_file: string | null;
  cover_hash?: string;
  rendered_filter_tag?: string;
  desensitize_enabled?: boolean;
  desensitize_scanned_at?: string | null;
  crop_override?: ClipCropOverride | null;
  blur_override?: ClipBlurOverride | null;
  splice_edit?: SpliceConfig | null;
  publish_records?: PublishRecord[];
  publish_draft?: PublishDraft | null;
}

export interface RemixItem {
  remix_id: string;
  order: number;
  enabled: boolean;
  source_clip_id: string | null;
  theme_id?: string;
  beat_type?: string;
  role: string;
  group_label: string;
  card_title: string;
  macro_intent?: string;
  start_utt: number;
  end_utt: number;
  start_s: number;
  end_s: number;
  quote: string;
  reason: string;
}

export type RemixSourceMode = "compilation" | "manual_clips" | "prompt" | "ai_auto";

export interface RemixConfig {
  enabled: boolean;
  title: string;
  cover_title?: string;
  publish_desc?: string;
  editorial_thesis?: string;
  card_mode: "group" | "every" | "none";
  card_duration_s: number;
  card_fade_s: number;
  enable_sfx: boolean;
  enable_bgm: boolean;
  bgm_volume: number;
  sfx_volume: number;
  source_mode?: RemixSourceMode;
  custom_prompt?: string;
  source_clip_ids?: string[] | null;
  manual_script_locked?: boolean;
  items: RemixItem[];
  render_hash: string;
  last_rendered_hash: string;
  output_file: string | null;
  cover_file?: string | null;
  cover_hash?: string;
  rendered_filter_tag?: string;
  publish_records?: PublishRecord[];
  publish_draft?: PublishDraft | null;
}

export interface CompilationConfig {
  enabled: boolean;
  title: string;
  cover_title?: string;
  publish_desc?: string;
  clip_ids?: string[] | null;
  card_duration_s: number;
  card_fade_s: number;
  render_hash: string;
  last_rendered_hash: string;
  output_file: string | null;
  cover_file?: string | null;
  cover_hash?: string;
  rendered_filter_tag?: string;
  publish_records?: PublishRecord[];
  publish_draft?: PublishDraft | null;
}

export type PoliticalAction = "auto" | "delete" | "mask" | "precise_mask" | "substitute";
export type DesensitizeScope = "full_video" | "clips";

export interface TermSubstitutionRule {
  rule_id: string;
  source_zh: string;
  target_zh: string;
  source_en: string;
  target_en: string;
  enabled: boolean;
}

export interface SpeakerInfo {
  speaker_id: string;
  name: string;
  aliases: string[];
  role: "host" | "guest" | "panelist" | "narrator" | "audience" | "other";
  turn_count: number;
  utterance_count: number;
  total_duration_s: number;
  sample_quote: string;
}

export interface SpeakerTurn {
  turn_id: string;
  speaker_id: string;
  speaker_name: string;
  start_utt: number;
  end_utt: number;
  start_s: number;
  end_s: number;
  title: string;
  summary: string;
  key_quote: string;
  is_filler: boolean;
}

export interface ClipPlanConfig {
  mode: "ai_auto" | "by_speaker" | "by_topic" | "by_topic_remix";
  target_speakers: string[];
  speaker_min_seconds: number;
  merge_same_speaker_gap_s: number;
  exclude_filler_turns: boolean;
  topic_query?: string;
  topic_min_seconds?: number;
  topic_include_context?: boolean;
  topic_auto_splice?: boolean;
  topic_splice_min_keep_s?: number;
  topic_splice_max_segments?: number;
}

export interface VisualMaskBox {
  x: number;
  y: number;
  w: number;
  h: number;
  text?: string;
}

export interface CutSegment {
  cut_id: string;
  kind: "ad" | "political_sensitive";
  subtype?: string;
  enabled: boolean;
  detector: "llm" | "visual" | "visual_ocr" | "manual";
  action?: "inherit" | "delete" | "mask" | "precise_mask" | "substitute";
  recommended_action?: "delete" | "mask";
  substitute_allowed?: boolean;
  substitute_forbidden_reason?: string;
  sensitive_terms_zh?: string[];
  sensitive_terms_en?: string[];
  precise_terms_zh?: string[];
  precise_terms_en?: string[];
  precise_terms_extracted?: boolean;
  visual_boxes?: VisualMaskBox[];
  start_utt?: number | null;
  end_utt?: number | null;
  start_s: number;
  end_s: number;
  quote?: string;
  reason?: string;
  severity?: "high" | "medium" | "low";
  chapter_title?: string;
}

export interface CleanCutConfig {
  enabled: boolean;
  title: string;
  cover_title?: string;
  publish_desc?: string;
  cut_ads: boolean;
  cut_political_sensitive: boolean;
  sensitivity: "strict" | "balanced" | "loose";
  political_action?: PoliticalAction;
  desensitize_scope?: DesensitizeScope;
  global_replace_enabled?: boolean;
  term_substitutions?: TermSubstitutionRule[] | null;
  apply_to_clips: boolean;
  cut_mode: "auto" | "precise" | "reencode";
  scanned_at?: string | null;
  ads_scanned_at?: string | null;
  political_scanned_at?: string | null;
  render_hash: string;
  last_rendered_hash: string;
  output_file: string | null;
  cover_file?: string | null;
  cover_hash?: string;
  rendered_filter_tag?: string;
  publish_records?: PublishRecord[];
  publish_draft?: PublishDraft | null;
}

export interface TaskSelection {
  desensitize: boolean;
  remove_ads: boolean;
  clip: boolean;
}

export interface ProjectManifest {
  project_id: string;
  revision: number;
  updated_at: string;
  source: {
    render_video: string;
    analysis_video: string;
    subtitle_path: string | null;
    output_dir: string;
    duration_s: number;
    width: number;
    height: number;
    fps: number;
  };
  metadata: {
    original_title: string;
    description: string;
    channel: string;
    guest_zh: string;
    channel_zh: string;
    original_theme_zh: string;
    full_summary_zh?: string;
    published_date?: string;
    metadata_source: string;
    chapters: { index: number; title: string; start_s: number; end_s: number }[];
    chapter_audits: { chapter_index: number; title: string; decision: string; reason: string }[];
  };
  stages: Record<string, StageStatus>;
  primary_topics: string[];
  tasks?: TaskSelection;
  clip_plan?: ClipPlanConfig;
  speakers?: SpeakerInfo[];
  speaker_turns?: SpeakerTurn[];
  utterances: Utterance[];
  topic_map: TopicMapItem[];
  suppressed_hot_topics: SuppressedHotTopic[];
  clips: ClipItem[];
  remix_only_pool?: unknown[];
  remix: RemixConfig;
  compilation?: CompilationConfig;
  cut_segments?: CutSegment[];
  clean_cut?: CleanCutConfig;
  crop?: CropConfig;
  blur_mask?: BlurMaskConfig;
  splice_edit?: SpliceConfig;
}

export interface Receipt {
  receipt_id: string;
  run_id: string;
  timestamp: string;
  stage: string;
  actor: "ai" | "system" | "human";
  action: string;
  model: string;
  prompt_tokens: number;
  output_tokens: number;
  elapsed_ms: number;
  summary: string;
  details: Record<string, unknown>;
  diff: Record<string, unknown>;
  error: string | null;
}

export interface ProjectSummary {
  project_id: string;
  title: string;
  video_path: string;
  duration_s: number;
  clip_count: number;
  tasks?: TaskSelection;
  updated_at: string;
}

export interface RenderedAssetsInfo {
  has_strategy: boolean;
  has_rendered: boolean;
  output_dir: string;
  video_files: string[];
  cover_files: string[];
  doc_files: string[];
  total_files: number;
  total_size_bytes: number;
  rendered_clips_count: number;
  remix_rendered: boolean;
  compilation_rendered: boolean;
  clean_cut_rendered: boolean;
}

export interface PoliticalRule {
  id: string;
  name: string;
  severity: "high" | "medium" | "low";
  description: string;
}

export interface PoliticalProfile {
  label: string;
  description: string;
  trigger_severities: ("high" | "medium" | "low")[];
  rules: PoliticalRule[];
}

export interface ContentFilterConfig {
  default_sensitivity: "strict" | "balanced" | "loose";
  default_political_action?: PoliticalAction;
  default_global_replace_enabled?: boolean;
  term_substitutions?: TermSubstitutionRule[];
  political_profiles: Record<"strict" | "balanced" | "loose", PoliticalProfile>;
}

export interface NavColorPreset {
  id: string;
  label: string;
  hex: string;
}

export type NavStyleMode = "top_nav" | "both" | "title_card";
export type ScreenLayoutMode = "portrait" | "landscape";
export type ProgressBarMode = "off" | "segment" | "global";

export interface NavigationConfig {
  style: NavStyleMode;
  remix_style: NavStyleMode;
  compilation_style: NavStyleMode;
  screen_layout: ScreenLayoutMode;
  color_scheme: string;
  custom_accent: string;
  progress_bar: ProgressBarMode;
  presets?: NavColorPreset[];
}

export interface WechatCollectionsResponse {
  collections: string[];
  updated_at: string | null;
  cached: boolean;
  logged_in: boolean;
  busy: boolean;
  error: string | null;
}
