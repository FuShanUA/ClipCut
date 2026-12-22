import type {
  BlurMaskConfig,
  BlurRegion,
  ClipBlurOverride,
  ClipCropOverride,
  ClipItem,
  ContentFilterConfig,
  CropConfig,
  DetectBlurTargetsResponse,
  LLMProviders,
  NavigationConfig,
  PlatformStatus,
  ProjectManifest,
  ProjectSummary,
  PublishJobInfo,
  Receipt,
  RenderedAssetsInfo,
  ScanResult,
  SpliceConfig,
  SpliceSegment,
  SubtitleRepairItem,
  SubtitleRepairResponse,
  TaskSelection,
  TrackBlurResponse,
  TermSubstitutionRule,
  WechatCollectionsResponse,
} from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  pickPath: (kind: "file" | "folder") =>
    req<{ cancelled: boolean; path: string | null }>("/api/pick-path", {
      method: "POST",
      body: JSON.stringify({ kind }),
    }),

  scan: (path: string) =>
    req<ScanResult>("/api/scan", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  listProjects: () => req<{ projects: ProjectSummary[] }>("/api/projects"),

  openProject: (payload: {
    video_path: string;
    subtitle_path?: string | null;
    info_json_path?: string | null;
    source_url?: string | null;
    manual_title?: string | null;
    manual_description?: string | null;
  }) =>
    req<{ project_id: string; manifest: ProjectManifest }>("/api/projects/open", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getProject: (projectId: string) =>
    req<{
      manifest: ProjectManifest;
      job: { running: boolean; cancelling?: boolean; cancelled?: boolean; stages?: string[]; error?: string | null };
      publish_jobs?: PublishJobInfo[];
      assets?: RenderedAssetsInfo;
      can_mask?: boolean;
      substitute_block_reasons?: Record<string, string>;
      effective_term_substitutions?: TermSubstitutionRule[];
    }>(`/api/projects/${projectId}`),

  runStages: (projectId: string, stages: string[], forceRender = false, renderTargets?: string[]) =>
    req<{ started: boolean; job_id: string }>(`/api/projects/${projectId}/run`, {
      method: "POST",
      body: JSON.stringify({
        stages,
        force_render: forceRender,
        ...(renderTargets ? { render_targets: renderTargets } : {}),
      }),
    }),

  patchTasks: (projectId: string, patch: Partial<TaskSelection>) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/tasks`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  runTasks: (
    projectId: string,
    payload: {
      include_render?: boolean;
      force_render?: boolean;
      tasks?: TaskSelection;
      render_targets?: string[];
    }
  ) =>
    req<{ started: boolean; job_id: string; stages?: string[]; message?: string }>(
      `/api/projects/${projectId}/run`,
      {
        method: "POST",
        body: JSON.stringify({
          stages: null,
          ...payload,
        }),
      }
    ),

  cancelJob: (projectId: string, payload?: { job_id?: string; target?: string }) =>
    req<{ cancelled: boolean; job_id?: string; message: string }>(`/api/projects/${projectId}/cancel`, {
      method: "POST",
      ...(payload ? { body: JSON.stringify(payload) } : {}),
    }),

  getRenderedAssets: (projectId: string) =>
    req<RenderedAssetsInfo>(`/api/projects/${projectId}/rendered-assets`),

  replanStrategy: (
    projectId: string,
    payload: { delete_rendered_files: boolean; force_signals?: boolean; tasks?: TaskSelection }
  ) =>
    req<{
      started: boolean;
      job_id: string;
      stages: string[];
      deleted_files: string[];
      deleted_count: number;
      freed_bytes: number;
      manifest: ProjectManifest;
    }>(`/api/projects/${projectId}/replan-strategy`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  patchClip: (
    projectId: string,
    clipId: string,
    patch: {
      enabled?: boolean;
      title?: string;
      cover_title?: string;
      start_utt?: number;
      end_utt?: number;
      desensitize_enabled?: boolean;
      crop_override?: ClipCropOverride | null;
      blur_override?: ClipBlurOverride | null;
      splice_edit?: SpliceConfig | null;
      clear_splice?: boolean;
    }
  ) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/clips/${clipId}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  patchSplice: (projectId: string, patch: Partial<SpliceConfig>) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/splice`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  createClipFromSplice: (
    projectId: string,
    payload: {
      title?: string;
      segments: SpliceSegment[];
      source_clip_id?: string | null;
    }
  ) =>
    req<{ clip: ClipItem; manifest: ProjectManifest }>(`/api/projects/${projectId}/clips/from-splice`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getSeamConfig: () => req<{ seam_mode: "hard" | "fade" | "dip"; seam_fade_ms: number }>("/api/config/seam"),

  patchSeamConfig: (patch: { seam_mode?: "hard" | "fade" | "dip"; seam_fade_ms?: number }) =>
    req<{ saved: boolean; seam_mode: "hard" | "fade" | "dip"; seam_fade_ms: number }>("/api/config/seam", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  instructClipSplice: (projectId: string, clipId: string, instruction: string, apply = true) =>
    req<{
      applied: boolean;
      changes: string[];
      unresolved: string;
      model: string;
      kept_seconds: number;
      segments: SpliceSegment[];
      manifest: ProjectManifest;
    }>(`/api/projects/${projectId}/clips/${clipId}/splice/instruct`, {
      method: "POST",
      body: JSON.stringify({ instruction, apply }),
    }),

  patchCrop: (projectId: string, patch: Partial<CropConfig>) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/crop`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  patchBlurMask: (projectId: string, patch: Partial<BlurMaskConfig>) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/blur-mask`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  trackBlurRegion: (
    projectId: string,
    payload: {
      region: BlurRegion;
      anchor_t: number;
      scope?: "project" | "clip";
      clip_id?: string | null;
      sample_fps?: number;
    }
  ) =>
    req<TrackBlurResponse>(`/api/projects/${projectId}/blur-mask/track`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  detectBlurTargets: (
    projectId: string,
    payload: {
      t: number;
      mode: "face" | "person";
    }
  ) =>
    req<DetectBlurTargetsResponse>(`/api/projects/${projectId}/blur-mask/detect-frame`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  batchClips: (projectId: string, action: "enable_all" | "disable_all" | "top_n", n = 5) =>
    req<{ manifest: ProjectManifest; enabled_count: number }>(`/api/projects/${projectId}/clips/batch`, {
      method: "POST",
      body: JSON.stringify({ action, n }),
    }),

  reorderClips: (projectId: string, clipIds: string[]) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/clips/reorder`, {
      method: "POST",
      body: JSON.stringify({ clip_ids: clipIds }),
    }),

  resetClipOrder: (projectId: string) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/clips/reset-order`, {
      method: "POST",
    }),

  patchClipPlan: (
    projectId: string,
    patch: {
      mode?: "ai_auto" | "by_speaker" | "by_topic" | "by_topic_remix";
      target_speakers?: string[];
      speaker_min_seconds?: number;
      merge_same_speaker_gap_s?: number;
      exclude_filler_turns?: boolean;
      topic_query?: string;
      topic_min_seconds?: number;
      topic_include_context?: boolean;
      topic_auto_splice?: boolean;
      topic_splice_min_keep_s?: number;
      topic_splice_max_segments?: number;
    }
  ) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/clip-plan`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  detectSpeakers: (
    projectId: string,
    payload: { force?: boolean; text_model?: string | null } = {}
  ) =>
    req<{ started: boolean; job_id: string }>(`/api/projects/${projectId}/speakers/detect`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  applySpeakerPlan: (
    projectId: string,
    payload: {
      target_speakers?: string[];
      speaker_min_seconds?: number;
      merge_same_speaker_gap_s?: number;
      exclude_filler_turns?: boolean;
      force_detect?: boolean;
      text_model?: string | null;
    } = {}
  ) =>
    req<{ applied_sync: boolean; started: boolean; job_id?: string; manifest: ProjectManifest }>(
      `/api/projects/${projectId}/clips/apply-speaker-plan`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  applyTopicPlan: (
    projectId: string,
    payload: {
      topic_query: string;
      topic_min_seconds?: number;
      topic_include_context?: boolean;
      topic_auto_splice?: boolean;
      topic_splice_min_keep_s?: number;
      topic_splice_max_segments?: number;
      topic_remix?: boolean;
      text_model?: string | null;
    }
  ) =>
    req<{ started: boolean; job_id: string; stages: string[]; manifest: ProjectManifest }>(
      `/api/projects/${projectId}/clips/apply-topic-plan`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  desensitizeClips: (
    projectId: string,
    payload: {
      clip_ids: string[];
      sensitivity?: string;
      political_action?: string;
      force?: boolean;
    }
  ) =>
    req<{
      started: boolean;
      already_desensitized?: boolean;
      scope?: string;
      job_id?: string;
      clip_ids?: string[];
      message?: string;
      manifest?: ProjectManifest;
    }>(`/api/projects/${projectId}/clips/desensitize`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  renderClip: (projectId: string, clipId: string, force = false) =>
    req<{ ok: boolean; output_file: string; manifest: ProjectManifest }>(
      `/api/projects/${projectId}/clips/${clipId}/render?force=${force}`,
      {
        method: "POST",
      }
    ),

  suggestClipTitle: (projectId: string, clipId: string) =>
    req<{ manifest: ProjectManifest; title: string }>(
      `/api/projects/${projectId}/clips/${clipId}/suggest-title`,
      {
        method: "POST",
      }
    ),

  repairClipSubtitles: (
    projectId: string,
    clipId: string,
    payload: {
      repairs: SubtitleRepairItem[];
      rebuild_full_subtitle?: boolean;
      render_clip?: boolean;
      render_full_video?: boolean;
    }
  ) =>
    req<SubtitleRepairResponse>(`/api/projects/${projectId}/clips/${clipId}/subtitle-repair`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  patchRemix: (projectId: string, patch: Record<string, unknown>) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/remix`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  suggestRemixTitle: (projectId: string) =>
    req<{ manifest: ProjectManifest; title: string }>(
      `/api/projects/${projectId}/remix/suggest-title`,
      {
        method: "POST",
      }
    ),

  patchMetadata: (
    projectId: string,
    patch: { channel_zh?: string; guest_zh?: string; published_date?: string }
  ) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/metadata`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  extractMetadata: (projectId: string, force = true) =>
    req<{ manifest: ProjectManifest; updated: boolean }>(
      `/api/projects/${projectId}/metadata/extract`,
      {
        method: "POST",
        body: JSON.stringify({ force }),
      }
    ),

  renderRemix: (projectId: string, force = true) =>
    req<{ started: boolean; job_id: string }>(
      `/api/projects/${projectId}/remix/render?force=${force}`,
      {
        method: "POST",
      }
    ),

  patchCompilation: (projectId: string, patch: Record<string, unknown>) =>
    req<{ manifest: ProjectManifest }>(`/api/projects/${projectId}/compilation`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  suggestCompilationTitle: (projectId: string) =>
    req<{ manifest: ProjectManifest; title: string }>(`/api/projects/${projectId}/compilation/suggest-title`, {
      method: "POST",
    }),

  renderCompilation: (projectId: string, force = true) =>
    req<{ started: boolean; job_id: string }>(
      `/api/projects/${projectId}/compilation/render?force=${force}`,
      {
        method: "POST",
      }
    ),

  scanCleanCut: (
    projectId: string,
    payload: { cut_ads?: boolean; cut_political_sensitive?: boolean; sensitivity?: string; clip_ids?: string[] } = {}
  ) =>
    req<{ started: boolean; job_id: string }>(`/api/projects/${projectId}/clean-cut/scan`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  patchCleanCut: (projectId: string, patch: Record<string, unknown>) =>
    req<{
      manifest: ProjectManifest;
      substitute_block_reasons?: Record<string, string>;
      effective_term_substitutions?: TermSubstitutionRule[];
    }>(`/api/projects/${projectId}/clean-cut`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),

  renderCleanCut: (projectId: string, force = false) =>
    req<{ started: boolean; job_id: string }>(
      `/api/projects/${projectId}/clean-cut/render?force=${force}`,
      {
        method: "POST",
      }
    ),

  suggestCleanCutTitle: (projectId: string) =>
    req<{ manifest: ProjectManifest; title: string }>(`/api/projects/${projectId}/clean-cut/suggest-title`, {
      method: "POST",
    }),

  extractPreciseTerms: (
    projectId: string,
    payload: { force?: boolean; cut_ids?: string[] } = {}
  ) =>
    req<{ manifest: ProjectManifest; updated_count: number }>(
      `/api/projects/${projectId}/clean-cut/extract-precise-terms`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  refreshCover: (projectId: string, target: string) =>
    req<{ refreshed: string; manifest: ProjectManifest }>(`/api/projects/${projectId}/covers/refresh`, {
      method: "POST",
      body: JSON.stringify({ target }),
    }),

  reuploadCovers: (
    projectId: string,
    payload: { target: string; platforms?: string[]; cover_title?: string }
  ) =>
    req<{
      ok: boolean;
      target: string;
      results: Array<{
        platform: string;
        label: string;
        ok: boolean;
        skipped?: boolean;
        message: string;
      }>;
      manifest: ProjectManifest;
    }>(`/api/projects/${projectId}/publish/reupload-covers`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPublishStatus: () =>
    req<{ platforms: Record<string, PlatformStatus> }>("/api/publish/status"),

  getWechatCollections: (refresh = false) =>
    req<WechatCollectionsResponse>(
      `/api/publish/wechat/collections?refresh=${refresh ? "1" : "0"}`
    ),

  launchPublishLogin: (platform: string) =>
    req<{ started: boolean; platform: string; pid: number; message: string }>(`/api/publish/login/${platform}`, {
      method: "POST",
    }),

  publishTarget: (
    projectId: string,
    payload: {
      target: string;
      platforms: string[];
      title?: string;
      wechat_title?: string;
      cover_title?: string;
      desc?: string;
      tags?: string[];
      is_public?: boolean;
      collection?: string;
      ui_schema?: number;
      force_reupload?: boolean;
    }
  ) =>
    req<{ started: boolean; job_id: string; target: string; platforms: string[] }>(
      `/api/projects/${projectId}/publish`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  shortenWechatTitle: (
    projectId: string,
    payload: { title: string; target?: string }
  ) =>
    req<{ wechat_title: string; source: string; length: number }>(
      `/api/projects/${projectId}/publish/shorten-wechat-title`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  publishBatch: (
    projectId: string,
    payload: {
      targets?: string[];
      platforms: string[];
      is_public?: boolean;
      collection?: string;
      skip_already_published?: boolean;
      force_reupload?: boolean;
      extra_tags?: string[];
    }
  ) =>
    req<{
      started: boolean;
      job_id: string;
      targets: string[];
      platforms: string[];
      collection: string;
      skipped_unrendered: string[];
      skipped_already_published: string[];
    }>(`/api/projects/${projectId}/publish/batch`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  suggestPublishDesc: (projectId: string, target: string) =>
    req<{ manifest: ProjectManifest; desc: string }>(`/api/projects/${projectId}/publish/suggest-desc`, {
      method: "POST",
      body: JSON.stringify({ target }),
    }),

  resetPublishRecords: (
    projectId: string,
    payload: { target: string; platform?: string | null; only_errors?: boolean }
  ) =>
    req<{ manifest: ProjectManifest; removed: string[] }>(
      `/api/projects/${projectId}/publish/reset`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  openOutputFolder: (projectId: string) =>
    req<{ opened: string }>(`/api/projects/${projectId}/open-output`, {
      method: "POST",
    }),

  undo: (projectId: string) =>
    req<{ restored: string; manifest: ProjectManifest }>(`/api/projects/${projectId}/undo`, {
      method: "POST",
    }),

  getReceipts: (projectId: string, stage?: string) => {
    const q = stage ? `?stage=${encodeURIComponent(stage)}` : "";
    return req<{ receipts: Receipt[]; pipeline_log: string[] }>(`/api/projects/${projectId}/receipts${q}`);
  },

  getModels: () =>
    req<{
      catalog: {
        text: { provider: string; model: string; label: string }[];
        multimodal: { provider: string; model: string; label: string }[];
      };
      selected: {
        text_provider: string;
        text_model: string;
        remix_model: string;
        multimodal_provider: string;
        multimodal_model: string;
      };
    }>("/api/models"),

  saveModels: (payload: {
    text_provider?: string;
    text_model?: string;
    multimodal_provider?: string;
    multimodal_model?: string;
  }) =>
    req<{
      saved: boolean;
      selected: {
        text_provider: string;
        text_model: string;
        remix_model: string;
        multimodal_provider: string;
        multimodal_model: string;
      };
    }>("/api/models", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  getLLMProviders: () => req<LLMProviders>("/api/models/providers"),

  saveLLMProvider: (payload: {
    provider: string;
    api_key?: string;
    base_url?: string;
    project?: string;
    location?: string;
    sa_key_path?: string;
  }) =>
    req<LLMProviders>("/api/models/providers", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  testLLMProvider: (payload: { provider: string; model?: string }) =>
    req<{ ok: boolean; provider: string; model: string; elapsed_ms: number; reply: string }>(
      "/api/models/providers/test",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  listLLMProviderModels: (provider: string) =>
    req<{ provider: string; models: string[]; source: string }>(`/api/models/providers/${provider}/models`),

  getEditorialYaml: () => req<{ raw_yaml: string }>("/api/config/editorial"),

  saveEditorialYaml: (rawYaml: string) =>
    req<{ saved: boolean; categories: number }>("/api/config/editorial", {
      method: "PUT",
      body: JSON.stringify({ raw_yaml: rawYaml }),
    }),

  getContentFilterConfig: () => req<ContentFilterConfig>("/api/config/content-filter"),

  saveContentFilterConfig: (payload: Partial<ContentFilterConfig>) =>
    req<{ saved: boolean } & ContentFilterConfig>("/api/config/content-filter", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  resetContentFilterConfig: (profile?: "strict" | "balanced" | "loose") =>
    req<{ reset: boolean } & ContentFilterConfig>("/api/config/content-filter/reset", {
      method: "POST",
      body: JSON.stringify({ profile: profile ?? null }),
    }),

  getNavigationConfig: () => req<NavigationConfig>("/api/config/navigation"),

  saveNavigationConfig: (
    payload: Partial<
      Pick<
        NavigationConfig,
        "style" | "remix_style" | "compilation_style" | "screen_layout" | "color_scheme" | "custom_accent" | "progress_bar"
      >
    >
  ) =>
    req<{ saved: boolean } & NavigationConfig>("/api/config/navigation", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
};
