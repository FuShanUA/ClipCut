from __future__ import annotations

from datetime import datetime, timezone
import copy
import json
import mimetypes
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..adapters.ingest import ingest_source, resolve_work_dir, scan_input_path
from ..blur_mask import resolve_effective_blur_regions, sanitize_blur_region
from ..blur_tracker import detect_blur_targets_at_time, track_blur_region
from ..cancel import JobCancelToken, JobCancelledError, use_cancel_token
from ..config import (
    PROJECT_ROOT,
    load_editorial_config,
    load_editorial_raw,
    load_local_config,
    local_config_path,
    save_editorial_config,
    save_editorial_raw,
    save_local_config,
)
from ..crop import is_full_frame, resolve_effective_crop, sanitize_crop_rect
from ..llm import (
    MODEL_CATALOG,
    OPENAI_COMPATIBLE_PROVIDERS,
    PROVIDER_LABELS,
    _detect_adc_project,
    parse_provider_model,
    resolve_llm_api_key,
    resolve_llm_base_url,
    resolve_llm_setting,
)
from ..models import (
    BlurRegion,
    ClipBlurOverride,
    ClipCropOverride,
    ClipItem,
    CutSegment,
    ProjectManifest,
    PublishDraft,
    PublishRecord,
    RemixItem,
    SpliceConfig,
    SpliceSegment,
    SubtitleRepairItem,
    TaskSelection,
    TermSubstitutionRule,
    utc_now_iso,
)
from ..pipeline.content_filter import (
    DEFAULT_POLITICAL_PROFILES,
    DEFAULT_TERM_SUBSTITUTIONS,
    VALID_POLITICAL_ACTIONS,
    VALID_SEGMENT_ACTIONS,
    VALID_SEVERITIES,
    compute_clean_cut_render_hash,
    extract_precise_terms_for_segments,
    get_active_cut_segments,
    get_active_cut_spans,
    get_active_delete_spans,
    get_clip_delete_spans,
    get_clip_mask_payload,
    get_default_term_substitutions,
    get_effective_term_substitutions,
    get_overlapping_mask_payload,
    get_political_profiles,
    get_scan_coverage,
    get_substitute_block_reason,
    has_active_clean_cut_work,
    has_clean_source_video,
    is_full_video_desensitized,
    normalize_term_substitutions,
    scan_cut_segments,
    segment_matches_sensitivity,
    sync_all_render_hashes,
)
from ..pipeline.speakers import (
    apply_speaker_plan_fast,
    detect_speakers_and_turns,
)
from ..pipeline.orchestrator import (
    ALL_STAGES,
    _apply_model_overrides,
    inspect_rendered_assets,
    reset_project_strategy,
    resolve_pending_task_stages,
    resolve_scan_flags,
    resolve_task_stages,
    run_existing_project_stages,
)
from ..pipeline.splice_instruct import run_splice_instruct
from ..pipeline.verify_and_plan import (
    GENERIC_COMPILATION_TITLES,
    _has_cjk,
    _load_audio_envelope,
    build_default_clean_cut_title,
    build_default_compilation_title,
    compute_clip_render_hash,
    compute_compilation_render_hash,
    compute_remix_render_hash,
    compute_remix_source_signature,
    distill_clean_cut_title,
    distill_clip_title,
    distill_compilation_title,
    distill_remix_title,
    distill_target_publish_description,
    distill_wechat_short_title,
    get_compilation_clips,
    is_untranslated_clean_cut_title,
    select_curated_top_clips,
    snap_bounds_with_acoustic_guard,
)
from ..publish import (
    BILI_TITLE_MAX_CHARS,
    WECHAT_TITLE_MAX_CHARS,
    XHS_TITLE_MAX_CHARS,
    get_platforms_status,
    get_wechat_collections,
    launch_platform_login,
    publish_batch_targets,
    publish_to_platforms,
    reset_publish_records,
    reupload_covers_to_platforms,
    smart_shorten_wechat_title_rule,
    validate_publish_titles,
)
from ..publish.publishers import _default_target_metadata, _get_target_publish_draft
from ..receipts import ProjectStore
from ..render.renderer import (
    refresh_single_cover,
    render_clean_cut_and_cover,
    render_compilation_and_cover,
    render_remix_and_cover,
    render_single_clip_and_cover,
)
from ..splice import (
    has_active_project_splice,
    is_identity_splice,
    manifest_duration_s,
    resolve_clip_splice_spans,
    sanitize_splice_segments,
    resolve_seam_settings,
    splice_total_duration,
)
from ..subtitle_repair import apply_subtitle_repairs

REGISTRY_PATH = PROJECT_ROOT / ".clipcut_registry.json"

app = FastAPI(title="ClipCut Studio API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_html(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response

# Background job state per project_id
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}
_JOB_CANCEL_TOKENS: dict[str, JobCancelToken] = {}
_ACTIVE_PUBLISH_JOBS: dict[str, dict[str, dict[str, Any]]] = {}
_PUBLISH_CANCEL_TOKENS: dict[str, dict[str, JobCancelToken]] = {}
_JOBS_LOCK = threading.Lock()
_SERVER_STARTED_AT = utc_now_iso()


def _list_running_publish_jobs_unlocked(project_id: str) -> list[dict[str, Any]]:
    proj_jobs = _ACTIVE_PUBLISH_JOBS.get(project_id) or {}
    return [copy.deepcopy(entry) for entry in proj_jobs.values() if entry.get("running")]


def _list_running_publish_jobs(project_id: str) -> list[dict[str, Any]]:
    with _JOBS_LOCK:
        return _list_running_publish_jobs_unlocked(project_id)


def _has_running_publish_for_target(project_id: str, target: str) -> bool:
    with _JOBS_LOCK:
        for entry in (_ACTIVE_PUBLISH_JOBS.get(project_id) or {}).values():
            if entry.get("running") and target in (entry.get("targets") or []):
                return True
    return False


def _start_job_entry(
    project_id: str,
    job_id: str,
    stages: list[str],
    *,
    cancellable: bool = True,
) -> JobCancelToken | None:
    token = JobCancelToken() if cancellable else None
    with _JOBS_LOCK:
        if _ACTIVE_JOBS.get(project_id, {}).get("running"):
            raise HTTPException(status_code=409, detail="该项目已有流水线任务正在运行中")
        if _list_running_publish_jobs_unlocked(project_id):
            raise HTTPException(status_code=409, detail="该项目有发布任务正在运行中，请先等待完成或中止后再执行规划/渲染")
        _ACTIVE_JOBS[project_id] = {
            "job_id": job_id,
            "running": True,
            "cancelling": False,
            "cancelled": False,
            "stages": list(stages),
            "error": None,
        }
        if token is not None:
            _JOB_CANCEL_TOKENS[project_id] = token
        else:
            _JOB_CANCEL_TOKENS.pop(project_id, None)
    return token


def _finish_job_entry(
    project_id: str,
    job_id: str,
    token: JobCancelToken | None,
    *,
    cancelled: bool = False,
    error: str | None = None,
) -> None:
    with _JOBS_LOCK:
        cur = _ACTIVE_JOBS.get(project_id)
        if cur and cur.get("job_id") == job_id:
            cur["running"] = False
            cur["cancelling"] = False
            cur["cancelled"] = cancelled
            cur["error"] = error
        if token is not None and _JOB_CANCEL_TOKENS.get(project_id) is token:
            _JOB_CANCEL_TOKENS.pop(project_id, None)


def _start_publish_job_entry(
    project_id: str,
    job_id: str,
    *,
    kind: str,
    targets: list[str],
    platforms: list[str],
    collection: str = "",
) -> JobCancelToken:
    token = JobCancelToken()
    target_set = set(targets)
    with _JOBS_LOCK:
        if _ACTIVE_JOBS.get(project_id, {}).get("running"):
            raise HTTPException(status_code=409, detail="该项目有渲染或规划任务正在运行，请等待完成或先中止")
        for existing in (_ACTIVE_PUBLISH_JOBS.get(project_id) or {}).values():
            if existing.get("running") and target_set.intersection(existing.get("targets") or []):
                raise HTTPException(status_code=409, detail="目标条目正在发布中，请等待完成或先中止")
        _ACTIVE_PUBLISH_JOBS.setdefault(project_id, {})[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "running": True,
            "cancelling": False,
            "cancelled": False,
            "targets": list(targets),
            "current_target": targets[0] if targets else None,
            "completed_targets": [],
            "failed_targets": [],
            "skipped_targets": [],
            "platforms": list(platforms),
            "collection": collection,
            "error": None,
            "started_at": utc_now_iso(),
            "finished_at": None,
        }
        _PUBLISH_CANCEL_TOKENS.setdefault(project_id, {})[job_id] = token
    return token


def _update_publish_job_entry(project_id: str, job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        cur = (_ACTIVE_PUBLISH_JOBS.get(project_id) or {}).get(job_id)
        if cur is None:
            return
        cur.update(fields)


def _finish_publish_job_entry(
    project_id: str,
    job_id: str,
    token: JobCancelToken | None,
    *,
    cancelled: bool = False,
    error: str | None = None,
) -> None:
    with _JOBS_LOCK:
        proj_jobs = _ACTIVE_PUBLISH_JOBS.get(project_id)
        if proj_jobs and job_id in proj_jobs:
            cur = proj_jobs[job_id]
            cur["running"] = False
            cur["cancelling"] = False
            cur["cancelled"] = cancelled
            cur["current_target"] = None
            cur["error"] = error
            cur["finished_at"] = utc_now_iso()
            # Prune finished entries while keeping any still-running jobs
            for k in [k for k, v in proj_jobs.items() if not v.get("running")]:
                proj_jobs.pop(k, None)
            if not proj_jobs:
                _ACTIVE_PUBLISH_JOBS.pop(project_id, None)
        proj_tokens = _PUBLISH_CANCEL_TOKENS.get(project_id)
        if proj_tokens and token is not None and proj_tokens.get(job_id) is token:
            proj_tokens.pop(job_id, None)
            if not proj_tokens:
                _PUBLISH_CANCEL_TOKENS.pop(project_id, None)


def _is_before_server_start(ts: str) -> bool:
    if not ts:
        return True
    try:
        t_rec = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        t_srv = datetime.fromisoformat(_SERVER_STARTED_AT.replace("Z", "+00:00"))
        if t_rec.tzinfo is None:
            t_rec = t_rec.replace(tzinfo=timezone.utc)
        if t_srv.tzinfo is None:
            t_srv = t_srv.replace(tzinfo=timezone.utc)
        return t_rec < t_srv
    except Exception:
        return ts < _SERVER_STARTED_AT


def _has_stale_running_record(manifest: ProjectManifest) -> bool:
    all_lists = [
        manifest.remix.publish_records,
        manifest.compilation.publish_records,
        manifest.clean_cut.publish_records,
        *[c.publish_records for c in manifest.clips],
    ]
    has_stale_pub = any(
        rec.status == "running" and _is_before_server_start(rec.updated_at)
        for recs in all_lists
        for rec in recs
    )
    if has_stale_pub:
        return True
    return any(
        st.status == "running" and _is_before_server_start(st.started_at or manifest.updated_at)
        for st in manifest.stages.values()
    )


def _cleanup_stale_running_publish_records(store: ProjectStore, job_running: bool) -> ProjectManifest:
    manifest = store.load()
    if job_running or not _has_stale_running_record(manifest):
        return manifest

    now_iso = utc_now_iso()

    def _mutate(m: ProjectManifest) -> None:
        all_lists = [
            m.remix.publish_records,
            m.compilation.publish_records,
            m.clean_cut.publish_records,
            *[c.publish_records for c in m.clips],
        ]
        for recs in all_lists:
            for rec in recs:
                if rec.status == "running" and _is_before_server_start(rec.updated_at):
                    rec.status = "error"
                    rec.progress_pct = None
                    rec.progress_stage = ""
                    rec.message = "上传因服务重启中断"
                    rec.error = "上次上传未完成（服务已重启），请重新发布"
                    rec.error_code = "interrupted"
                    rec.solution = "点击「复位状态」清除旧状态后重新发起上传。"
                    rec.updated_at = now_iso
        for st in m.stages.values():
            if st.status == "running" and _is_before_server_start(st.started_at or m.updated_at):
                st.status = "idle"
                st.message = "上次执行因服务重启中断"
                st.error = None

    return store.update_manifest(_mutate)


_REGISTRY_LOCK = threading.RLock()


def _is_unmounted_external_volume(path: Path) -> bool:
    parts = path.parts
    return len(parts) >= 3 and parts[:2] == ("/", "Volumes") and not (Path("/Volumes") / parts[2]).exists()


def _load_registry() -> dict[str, dict[str, Any]]:
    with _REGISTRY_LOCK:
        if not REGISTRY_PATH.exists():
            return {}
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}


def _save_registry(reg: dict[str, dict[str, Any]]) -> None:
    with _REGISTRY_LOCK:
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def _register_project(project_id: str, work_dir: Path, title: str, video_path: str) -> None:
    with _REGISTRY_LOCK:
        reg = _load_registry()
        reg[project_id] = {
            "project_id": project_id,
            "work_dir": str(work_dir),
            "title": title,
            "video_path": video_path,
        }
        _save_registry(reg)


def _get_store(project_id: str) -> ProjectStore:
    reg = _load_registry()
    entry = reg.get(project_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"未找到项目: {project_id}")
    work_dir = Path(entry["work_dir"])
    store = ProjectStore(work_dir, create=False)
    if not store.exists():
        raise HTTPException(status_code=404, detail=f"项目状态文件缺失: {store.manifest_path}")
    return store


# ── Request Schemas ──────────────────────────────────────────────────────────

class ScanRequest(BaseModel):
    path: str


class PickPathRequest(BaseModel):
    kind: str = "file"  # file | folder


class OpenProjectRequest(BaseModel):
    video_path: str
    subtitle_path: str | None = None
    info_json_path: str | None = None
    source_url: str | None = None
    manual_title: str | None = None
    manual_description: str | None = None
    fetch_online: bool = True
    tasks: TaskSelection | None = None


class PatchTasksRequest(BaseModel):
    desensitize: bool | None = None
    remove_ads: bool | None = None
    clip: bool | None = None


class RunStagesRequest(BaseModel):
    stages: list[str] | None = None
    include_render: bool = False
    force_render: bool = False
    render_targets: list[str] | None = None
    text_model: str | None = None
    multimodal_model: str | None = None
    tasks: TaskSelection | None = None
    scan_ads: bool | None = None
    scan_political: bool | None = None


class ReplanStrategyRequest(BaseModel):
    delete_rendered_files: bool = False
    force_signals: bool = False
    text_model: str | None = None
    multimodal_model: str | None = None
    tasks: TaskSelection | None = None


class BatchClipsRequest(BaseModel):
    action: str  # "enable_all" | "disable_all" | "top_n"
    n: int = 5


class UpdateModelsRequest(BaseModel):
    text_provider: str | None = None
    text_model: str | None = None
    remix_model: str | None = None
    multimodal_provider: str | None = None
    multimodal_model: str | None = None


class UpdateLLMProviderRequest(BaseModel):
    provider: str
    api_key: str | None = None
    base_url: str | None = None
    project: str | None = None
    location: str | None = None
    sa_key_path: str | None = None


class TestLLMProviderRequest(BaseModel):
    provider: str
    model: str | None = None


class PatchClipRequest(BaseModel):
    enabled: bool | None = None
    title: str | None = None
    cover_title: str | None = None
    title_en: str | None = None
    start_utt: int | None = None
    end_utt: int | None = None
    desensitize_enabled: bool | None = None
    crop_override: ClipCropOverride | None = None
    blur_override: ClipBlurOverride | None = None
    splice_edit: SpliceConfig | None = None
    clear_splice: bool = False


class PatchSpliceRequest(BaseModel):
    enabled: bool | None = None
    segments: list[SpliceSegment] | None = None


class CreateClipFromSpliceRequest(BaseModel):
    title: str = ""
    segments: list[SpliceSegment]
    source_clip_id: str | None = None


class SpliceInstructRequest(BaseModel):
    instruction: str
    apply: bool = True


class PatchSeamConfigRequest(BaseModel):
    seam_mode: Literal["hard", "fade", "dip"] | None = None
    seam_fade_ms: float | None = None


class PatchCropRequest(BaseModel):
    enabled: bool | None = None
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None


class PatchBlurMaskRequest(BaseModel):
    enabled: bool | None = None
    regions: list[BlurRegion] | None = None


class TrackBlurRegionRequest(BaseModel):
    region: BlurRegion
    anchor_t: float
    scope: Literal["project", "clip"] = "project"
    clip_id: str | None = None
    sample_fps: float | None = None


class DetectBlurTargetsRequest(BaseModel):
    t: float = 0.0
    mode: Literal["face", "person"] = "face"


class PatchRemixItem(BaseModel):
    remix_id: str
    order: int | None = None
    enabled: bool | None = None
    group_label: str | None = None
    card_title: str | None = None
    start_utt: int | None = None
    end_utt: int | None = None


class PatchRemixRequest(BaseModel):
    enabled: bool | None = None
    title: str | None = None
    cover_title: str | None = None
    card_mode: str | None = None
    card_duration_s: float | None = None
    enable_sfx: bool | None = None
    enable_bgm: bool | None = None
    bgm_volume: float | None = None
    sfx_volume: float | None = None
    source_mode: str | None = None
    custom_prompt: str | None = None
    source_clip_ids: list[str] | None = None
    clear_source_clip_ids: bool = False
    manual_script_locked: bool | None = None
    add_clip_id: str | None = None
    remove_remix_id: str | None = None
    items: list[PatchRemixItem] | None = None


class PatchCompilationRequest(BaseModel):
    enabled: bool | None = None
    title: str | None = None
    cover_title: str | None = None
    clip_ids: list[str] | None = None
    clear_clip_ids: bool = False
    card_duration_s: float | None = None
    card_fade_s: float | None = None


class ScanCleanCutRequest(BaseModel):
    cut_ads: bool | None = None
    cut_political_sensitive: bool | None = None
    sensitivity: str | None = None
    clip_ids: list[str] | None = None


class DesensitizeClipsRequest(BaseModel):
    clip_ids: list[str]
    sensitivity: str | None = None
    political_action: str | None = None
    force: bool = False


class CutSegmentPatch(BaseModel):
    cut_id: str
    enabled: bool | None = None
    kind: str | None = None
    severity: str | None = None
    action: str | None = None
    sensitive_terms_zh: list[str] | None = None
    sensitive_terms_en: list[str] | None = None
    precise_terms_zh: list[str] | None = None
    precise_terms_en: list[str] | None = None
    start_utt: int | None = None
    end_utt: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    reason: str | None = None


class ExtractPreciseTermsRequest(BaseModel):
    force: bool = False
    cut_ids: list[str] | None = None


class AddCutSegmentPayload(BaseModel):
    kind: str = "political_sensitive"
    start_s: float
    end_s: float
    reason: str = "人工手动屏蔽区间"


class PatchCleanCutRequest(BaseModel):
    enabled: bool | None = None
    title: str | None = None
    cover_title: str | None = None
    cut_ads: bool | None = None
    cut_political_sensitive: bool | None = None
    sensitivity: str | None = None
    political_action: str | None = None
    desensitize_scope: Literal["full_video", "clips"] | None = None
    global_replace_enabled: bool | None = None
    term_substitutions: list[TermSubstitutionRule] | None = None
    reset_term_substitutions: bool = False
    apply_to_clips: bool | None = None
    cut_mode: str | None = None
    segments: list[CutSegmentPatch] | None = None
    add_segment: AddCutSegmentPayload | None = None
    delete_ids: list[str] | None = None


class PatchClipPlanRequest(BaseModel):
    mode: Literal["ai_auto", "by_speaker", "by_topic", "by_topic_remix"] | None = None
    target_speakers: list[str] | None = None
    speaker_min_seconds: float | None = None
    merge_same_speaker_gap_s: float | None = None
    exclude_filler_turns: bool | None = None
    topic_query: str | None = None
    topic_min_seconds: float | None = None
    topic_include_context: bool | None = None
    topic_auto_splice: bool | None = None
    topic_splice_min_keep_s: float | None = None
    topic_splice_max_segments: int | None = None


class DetectSpeakersRequest(BaseModel):
    force: bool = False
    text_model: str | None = None


class ApplySpeakerPlanRequest(BaseModel):
    target_speakers: list[str] | None = None
    speaker_min_seconds: float | None = None
    merge_same_speaker_gap_s: float | None = None
    exclude_filler_turns: bool | None = None
    force_detect: bool = False
    text_model: str | None = None


class ApplyTopicPlanRequest(BaseModel):
    topic_query: str
    topic_min_seconds: float | None = None
    topic_include_context: bool | None = None
    topic_auto_splice: bool | None = None
    topic_splice_min_keep_s: float | None = None
    topic_splice_max_segments: int | None = None
    topic_remix: bool | None = None
    text_model: str | None = None


class PatchMetadataRequest(BaseModel):
    channel_zh: str | None = None
    guest_zh: str | None = None
    published_date: str | None = None


class ExtractMetadataRequest(BaseModel):
    force: bool = False


class RefreshCoverRequest(BaseModel):
    target: str = "remix"


class SubtitleRepairRequest(BaseModel):
    repairs: list[SubtitleRepairItem]
    rebuild_full_subtitle: bool = True
    render_clip: bool = True
    render_full_video: bool = False


class ReorderClipsRequest(BaseModel):
    clip_ids: list[str]


class CancelJobRequest(BaseModel):
    job_id: str | None = None
    target: str | None = None


class PublishRequest(BaseModel):
    target: str
    platforms: list[str]
    title: str | None = None
    wechat_title: str | None = None
    cover_title: str | None = None
    desc: str | None = None
    tags: list[str] | None = None
    is_public: bool = False
    collection: str | None = None
    tid: int | None = None
    ui_schema: int | None = None
    force_reupload: bool = False


class ShortenWechatTitleRequest(BaseModel):
    title: str
    target: str | None = None


class SuggestPublishDescRequest(BaseModel):
    target: str


class BatchPublishRequest(BaseModel):
    targets: list[str] | None = None
    platforms: list[str]
    is_public: bool = False
    collection: str | None = None
    skip_already_published: bool = True
    force_reupload: bool = False
    tid: int | None = None
    extra_tags: list[str] | None = None


class ResetPublishRequest(BaseModel):
    target: str
    platform: str | None = None
    only_errors: bool | None = None


class ReuploadCoversRequest(BaseModel):
    target: str
    platforms: list[str] | None = None
    cover_title: str | None = None


class UpdateEditorialRequest(BaseModel):
    raw_yaml: str


class PoliticalRuleSchema(BaseModel):
    id: str = ""
    name: str
    severity: str = "medium"
    description: str = ""


class PoliticalProfileSchema(BaseModel):
    label: str
    description: str = ""
    trigger_severities: list[str]
    rules: list[PoliticalRuleSchema] = Field(default_factory=list)


class UpdateContentFilterConfigRequest(BaseModel):
    default_sensitivity: str | None = None
    default_political_action: str | None = None
    default_global_replace_enabled: bool | None = None
    term_substitutions: list[TermSubstitutionRule] | None = None
    political_profiles: dict[str, PoliticalProfileSchema] | None = None


class ResetContentFilterConfigRequest(BaseModel):
    profile: str | None = None


class UpdateNavigationConfigRequest(BaseModel):
    style: str | None = None
    remix_style: str | None = None
    compilation_style: str | None = None
    screen_layout: str | None = None
    color_scheme: str | None = None
    custom_accent: str | None = None
    progress_bar: str | None = None


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "app": "clipcut", "version": "0.1.0"}


@app.post("/api/pick-path")
def pick_local_path(req: PickPathRequest):
    """macOS native Finder picker for selecting a video file or folder."""
    if req.kind == "folder":
        script = 'POSIX path of (choose folder with prompt "选择包含视频的文件夹")'
    else:
        script = 'POSIX path of (choose file with prompt "选择要切片的视频文件")'
    try:
        res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            return {"cancelled": True, "path": None}
        return {"cancelled": False, "path": res.stdout.strip()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"无法唤起系统选择器: {exc}")


@app.post("/api/scan")
def api_scan(req: ScanRequest):
    try:
        res = scan_input_path(req.path)
        data = res.model_dump()
        data["need_selection"] = len(res.videos) > 1
        return data
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/projects")
def list_projects():
    reg = _load_registry()
    items = []
    stale_pids: list[str] = []
    for pid, entry in reg.items():
        wd = Path(entry["work_dir"])
        store = ProjectStore(wd, create=False)
        if store.exists():
            try:
                m = store.load()
                items.append(
                    {
                        "project_id": pid,
                        "title": m.metadata.original_theme_zh or m.metadata.original_title,
                        "video_path": m.source.render_video,
                        "duration_s": m.source.duration_s,
                        "clip_count": len(m.clips),
                        "tasks": m.tasks.model_dump(),
                        "updated_at": m.updated_at,
                    }
                )
            except Exception:
                continue
        elif not _is_unmounted_external_volume(wd):
            stale_pids.append(pid)

    if stale_pids:
        with _REGISTRY_LOCK:
            latest_reg = _load_registry()
            changed = False
            for pid in stale_pids:
                latest_entry = latest_reg.get(pid)
                if not latest_entry:
                    continue
                latest_wd = Path(latest_entry["work_dir"])
                if not ProjectStore(latest_wd, create=False).exists():
                    latest_reg.pop(pid, None)
                    changed = True
            if changed:
                _save_registry(latest_reg)

    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return {"projects": items}


@app.post("/api/projects/open")
def open_project(req: OpenProjectRequest):
    try:
        vpath = Path(req.video_path).expanduser().resolve()
        wd = resolve_work_dir(vpath)
        store = ProjectStore(wd, create=False)
        if store.exists() and not any([req.subtitle_path, req.info_json_path, req.source_url, req.manual_title, req.manual_description]):
            manifest = store.load()
        else:
            manifest, store = ingest_source(
                video_path=vpath,
                subtitle_path=req.subtitle_path,
                info_json_path=req.info_json_path,
                source_url=req.source_url,
                manual_title=req.manual_title,
                manual_description=req.manual_description,
                fetch_online=req.fetch_online,
                run_id=f"open_{uuid.uuid4().hex[:6]}",
            )
            manifest.stages["ingest"].status = "completed"
            manifest.stages["ingest"].message = (
                f"字幕 {len(manifest.utterances)} 句 / 章节 {len(manifest.metadata.chapters)} 个"
                if manifest.utterances
                else "无字幕模式（支持画面裁剪与全片导出）"
            )
            if req.tasks is not None:
                manifest.tasks = req.tasks.model_copy(deep=True)
            store.save(manifest)
        if req.tasks is not None and manifest.tasks != req.tasks:
            manifest.tasks = req.tasks.model_copy(deep=True)
            store.save(manifest)

        _register_project(
            manifest.project_id,
            wd,
            manifest.metadata.original_theme_zh or manifest.metadata.original_title,
            manifest.source.render_video,
        )
        return {"project_id": manifest.project_id, "manifest": manifest.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    store = _get_store(project_id)
    with _JOBS_LOCK:
        job = dict(_ACTIVE_JOBS.get(project_id) or {"running": False})
        running_pub_jobs = _list_running_publish_jobs_unlocked(project_id)
    manifest = _cleanup_stale_running_publish_records(
        store,
        bool(job.get("running")) or bool(running_pub_jobs),
    )
    cfg = load_editorial_config()
    if not bool(job.get("running")) and manifest.clean_cut.enabled:
        if not has_active_clean_cut_work(manifest, cfg):
            manifest.clean_cut.enabled = False
            sync_all_render_hashes(manifest, cfg=cfg)
            store.save(manifest)
    if (
        not bool(job.get("running"))
        and manifest.clips
        and (manifest.compilation.title or "").strip() in GENERIC_COMPILATION_TITLES
    ):
        cand_title = build_default_compilation_title(manifest)
        if cand_title and cand_title not in GENERIC_COMPILATION_TITLES:
            manifest.compilation.title = cand_title
            manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
            store.save(manifest)
    if (
        not bool(job.get("running"))
        and (manifest.cut_segments or manifest.clean_cut.output_file)
        and is_untranslated_clean_cut_title(manifest, manifest.clean_cut.title)
    ):
        cand_cc_title = build_default_clean_cut_title(manifest)
        if cand_cc_title and _has_cjk(cand_cc_title) and cand_cc_title != manifest.clean_cut.title:
            cfg = load_editorial_config()
            cc = manifest.clean_cut
            was_up_to_date = bool(
                cc.output_file and Path(cc.output_file).exists() and cc.render_hash == cc.last_rendered_hash
            )
            cc.title = cand_cc_title
            cc.render_hash = compute_clean_cut_render_hash(manifest, cfg)
            if was_up_to_date:
                cc.last_rendered_hash = cc.render_hash
            store.save(manifest)
            if cc.cover_file and not cc.cover_title:
                refresh_single_cover(manifest, store, cfg, "clean_cut")
                manifest = store.load()
    if not bool(job.get("running")):
        dirty_hashes = False
        if manifest.remix.items:
            exp_rh = compute_remix_render_hash(manifest)
            if exp_rh != manifest.remix.render_hash:
                manifest.remix.render_hash = exp_rh
                dirty_hashes = True
        if manifest.clips:
            exp_ch = compute_compilation_render_hash(manifest)
            if exp_ch != manifest.compilation.render_hash:
                manifest.compilation.render_hash = exp_ch
                dirty_hashes = True
            for c in manifest.clips:
                exp_clip_h = compute_clip_render_hash(
                    c,
                    manifest.source.render_video,
                    get_clip_delete_spans(c, manifest, cfg),
                    manifest.source.subtitle_sha256,
                    mask_payload=get_clip_mask_payload(c, manifest, cfg),
                    crop_rect=resolve_effective_crop(manifest, c),
                    blur_regions=resolve_effective_blur_regions(manifest, c),
                    manifest=manifest,
                    cfg=cfg,
                )
                if exp_clip_h != c.render_hash:
                    c.render_hash = exp_clip_h
                    dirty_hashes = True
        if dirty_hashes:
            store.save(manifest)
    substitute_block_reasons = {
        s.cut_id: reason
        for s in manifest.cut_segments
        if s.kind == "political_sensitive"
        and (reason := get_substitute_block_reason(s, manifest, cfg))
    }
    effective_term_subs = [
        r.model_dump() for r in get_effective_term_substitutions(manifest, cfg, enabled_only=False)
    ]
    return {
        "manifest": manifest.model_dump(),
        "job": job,
        "publish_jobs": running_pub_jobs,
        "assets": inspect_rendered_assets(manifest),
        "can_mask": has_clean_source_video(manifest),
        "substitute_block_reasons": substitute_block_reasons,
        "effective_term_substitutions": effective_term_subs,
    }


def _sync_clean_cut_with_tasks(manifest: ProjectManifest, cfg: dict[str, Any]) -> None:
    """Keep clean_cut ad/political flags and enabled state aligned with manifest.tasks."""
    cc = manifest.clean_cut
    scope = str(getattr(cc, "desensitize_scope", "full_video") or "full_video")
    has_ads = any(s.kind == "ad" for s in manifest.cut_segments)
    has_pol = any(
        s.kind == "political_sensitive" and segment_matches_sensitivity(s, cc.sensitivity, cfg)
        for s in manifest.cut_segments
    )
    cc.cut_ads = bool(manifest.tasks.remove_ads and has_ads)
    cc.cut_political_sensitive = bool(manifest.tasks.desensitize and has_pol and scope == "full_video")
    if get_active_cut_segments(manifest, cfg):
        cc.enabled = True
    elif not has_active_clean_cut_work(manifest, cfg):
        cc.enabled = False


@app.patch("/api/projects/{project_id}/tasks")
def patch_project_tasks(project_id: str, req: PatchTasksRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "调整任务组合")

    if req.desensitize is not None:
        manifest.tasks.desensitize = bool(req.desensitize)
    if req.remove_ads is not None:
        manifest.tasks.remove_ads = bool(req.remove_ads)
    if req.clip is not None:
        manifest.tasks.clip = bool(req.clip)

    _sync_clean_cut_with_tasks(manifest, cfg)
    sync_all_render_hashes(manifest, cfg=cfg)
    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_tasks",
        summary=f"调整并列任务组合：{manifest.tasks.label_zh()}",
        details=manifest.tasks.model_dump(),
    )
    return {"manifest": manifest.model_dump()}



@app.post("/api/projects/{project_id}/run")
def run_project_stages(project_id: str, req: RunStagesRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    if req.tasks is not None:
        manifest.tasks = req.tasks.model_copy(deep=True)
        _sync_clean_cut_with_tasks(manifest, cfg)
        sync_all_render_hashes(manifest, cfg=cfg)
        store.save(manifest)

    if req.stages is None:
        if manifest.tasks.is_empty:
            raise HTTPException(status_code=400, detail="请至少选择脱敏、去广告或切片中的一项任务")
        derived_stages, derived_targets, d_ads, d_pol = resolve_pending_task_stages(
            manifest,
            include_render=req.include_render,
            has_subtitles=True,
        )
        if not derived_stages:
            return {"started": False, "job_id": "", "stages": [], "message": "当前勾选的任务均已完成"}
        effective_stages = derived_stages
        effective_render_targets = (
            req.render_targets
            if req.render_targets is not None
            else (derived_targets if "render" in effective_stages else None)
        )
        eff_scan_ads = d_ads if req.scan_ads is None else req.scan_ads
        eff_scan_pol = d_pol if req.scan_political is None else req.scan_political
    else:
        effective_stages = list(req.stages)
        effective_render_targets = req.render_targets
        eff_scan_ads = req.scan_ads
        eff_scan_pol = req.scan_political

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, effective_stages, cancellable=True)
    assert token is not None

    def _worker():
        try:
            with use_cancel_token(token):
                run_existing_project_stages(
                    store.work_dir,
                    effective_stages,
                    force_render=req.force_render,
                    render_targets=effective_render_targets,
                    text_model=req.text_model,
                    multimodal_model=req.multimodal_model,
                    cancel_token=token,
                    scan_ads=eff_scan_ads,
                    scan_political=eff_scan_pol,
                )
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "job_id": job_id, "stages": effective_stages}


@app.post("/api/projects/{project_id}/cancel")
def cancel_project_job(project_id: str, req: CancelJobRequest | None = Body(default=None)):
    store = _get_store(project_id)
    _ = store
    req_job_id = (req.job_id or "").strip() if req and req.job_id else ""
    req_target = (req.target or "").strip() if req and req.target else ""

    tokens_to_cancel: list[JobCancelToken] = []
    cancelled_job_ids: list[str] = []

    with _JOBS_LOCK:
        pub_jobs = _ACTIVE_PUBLISH_JOBS.get(project_id) or {}
        pub_tokens = _PUBLISH_CANCEL_TOKENS.get(project_id) or {}

        if req_job_id:
            if req_job_id in pub_jobs and pub_jobs[req_job_id].get("running"):
                tok = pub_tokens.get(req_job_id)
                if tok is None:
                    raise HTTPException(status_code=400, detail="当前发布任务不支持中途取消")
                pub_jobs[req_job_id]["cancelling"] = True
                tokens_to_cancel.append(tok)
                cancelled_job_ids.append(req_job_id)
            else:
                job = _ACTIVE_JOBS.get(project_id)
                if job and job.get("running") and job.get("job_id") == req_job_id:
                    tok = _JOB_CANCEL_TOKENS.get(project_id)
                    if tok is None:
                        raise HTTPException(status_code=400, detail="当前任务类型不支持中途取消")
                    job["cancelling"] = True
                    tokens_to_cancel.append(tok)
                    cancelled_job_ids.append(req_job_id)
        elif req_target:
            for jid, entry in pub_jobs.items():
                if entry.get("running") and req_target in (entry.get("targets") or []):
                    tok = pub_tokens.get(jid)
                    if tok is not None:
                        entry["cancelling"] = True
                        tokens_to_cancel.append(tok)
                        cancelled_job_ids.append(jid)
        else:
            job = _ACTIVE_JOBS.get(project_id)
            if job and job.get("running"):
                tok = _JOB_CANCEL_TOKENS.get(project_id)
                if tok is None:
                    raise HTTPException(status_code=400, detail="当前任务类型不支持中途取消")
                job["cancelling"] = True
                tokens_to_cancel.append(tok)
                cancelled_job_ids.append(str(job.get("job_id") or ""))
            else:
                for jid, entry in pub_jobs.items():
                    if entry.get("running"):
                        tok = pub_tokens.get(jid)
                        if tok is not None:
                            entry["cancelling"] = True
                            tokens_to_cancel.append(tok)
                            cancelled_job_ids.append(jid)

    if not tokens_to_cancel:
        return {"cancelled": False, "message": "当前没有正在运行的对应任务"}

    for tok in tokens_to_cancel:
        tok.cancel()
    return {
        "cancelled": True,
        "job_id": cancelled_job_ids[0],
        "job_ids": cancelled_job_ids,
        "message": "已发送中止信号，正在停止任务...",
    }


@app.get("/api/projects/{project_id}/rendered-assets")
def get_rendered_assets(project_id: str):
    store = _get_store(project_id)
    manifest = store.load()
    return inspect_rendered_assets(manifest)


@app.post("/api/projects/{project_id}/replan-strategy")
def replan_strategy(project_id: str, req: ReplanStrategyRequest):
    store = _get_store(project_id)
    manifest = store.load()
    if req.tasks is not None:
        manifest.tasks = req.tasks.model_copy(deep=True)
        store.save(manifest)
    if manifest.tasks.is_empty:
        raise HTTPException(status_code=400, detail="请至少选择脱敏、去广告或切片中的一项任务")
    has_signals = (
        not req.force_signals
        and (store.work_dir / "audio_envelope.npz").exists()
        and manifest.stages.get("signals") is not None
        and manifest.stages["signals"].status == "completed"
    )
    planned_stages, _ = resolve_task_stages(manifest.tasks, include_render=False, has_subtitles=True)
    stages = [s for s in planned_stages if not (has_signals and s == "signals")]
    scan_ads, scan_political = resolve_scan_flags(manifest)

    job_id = f"replan_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, stages, cancellable=True)
    assert token is not None

    try:
        cleanup_info = reset_project_strategy(
            manifest,
            store,
            delete_rendered_files=req.delete_rendered_files,
            force_signals=req.force_signals,
            run_id=job_id,
        )
        fresh_manifest = store.load()
    except Exception as exc:
        _finish_job_entry(project_id, job_id, token, error=str(exc))
        raise HTTPException(status_code=500, detail=f"重置策略失败: {exc}")

    def _worker():
        try:
            with use_cancel_token(token):
                run_existing_project_stages(
                    store.work_dir,
                    stages,
                    text_model=req.text_model,
                    multimodal_model=req.multimodal_model,
                    cancel_token=token,
                    scan_ads=scan_ads,
                    scan_political=scan_political,
                )
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "started": True,
        "job_id": job_id,
        "stages": stages,
        **cleanup_info,
        "manifest": fresh_manifest.model_dump(),
    }


def _sync_derived_hashes_after_clip_change(manifest: ProjectManifest, *, mark_remix_stale: bool = True) -> None:
    manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
    if mark_remix_stale and not manifest.remix.planned_source_signature:
        manifest.remix.planned_source_signature = "__stale__"
    manifest.remix.render_hash = compute_remix_render_hash(manifest)


def _apply_reordered_clips(manifest: ProjectManifest, ordered_clips: list[Any]) -> None:
    old_sig = compute_remix_source_signature(manifest)
    for idx, c in enumerate(ordered_clips, 1):
        c.index = idx
    manifest.clips = ordered_clips
    new_sig = compute_remix_source_signature(manifest)
    if manifest.remix.items and manifest.remix.planned_source_signature in ("", old_sig):
        clip_pos = {c.clip_id: i for i, c in enumerate(manifest.clips)}
        fallback_pos = len(manifest.clips)
        reordered_items = [
            it
            for _, it in sorted(
                enumerate(manifest.remix.items),
                key=lambda pair: (clip_pos.get(pair[1].source_clip_id or "", fallback_pos), pair[0]),
            )
        ]
        for idx, it in enumerate(reordered_items, 1):
            it.order = idx
        manifest.remix.items = reordered_items
        if manifest.remix.planned_source_signature == old_sig:
            manifest.remix.planned_source_signature = new_sig
    manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
    manifest.remix.render_hash = compute_remix_render_hash(manifest)


@app.post("/api/projects/{project_id}/clips/batch")
def batch_clips(project_id: str, req: BatchClipsRequest):
    store = _get_store(project_id)
    manifest = store.load()
    store.save_undo_snapshot(manifest, f"批量操作切片: {req.action}")

    if req.action == "enable_all":
        for c in manifest.clips:
            c.enabled = True
    elif req.action == "disable_all":
        for c in manifest.clips:
            c.enabled = False
            c.curation_tag = ""
    elif req.action == "top_n":
        curated = select_curated_top_clips(manifest, n=req.n)
        curated_ids = {c.clip_id: tag for c, tag in curated}
        for c in manifest.clips:
            if c.clip_id in curated_ids:
                c.enabled = True
                c.curation_tag = curated_ids[c.clip_id]
            else:
                c.enabled = False
                c.curation_tag = ""
    else:
        raise HTTPException(status_code=400, detail=f"不支持的批量操作: {req.action}")

    _sync_derived_hashes_after_clip_change(manifest, mark_remix_stale=True)
    store.save(manifest)
    enabled_count = sum(1 for c in manifest.clips if c.enabled)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="batch_clips",
        summary=f"批量更新切片状态 [{req.action}]：当前已启用 {enabled_count}/{len(manifest.clips)} 支",
    )
    return {"manifest": manifest.model_dump(), "enabled_count": enabled_count}


@app.post("/api/projects/{project_id}/clips/desensitize")
def desensitize_clips_endpoint(project_id: str, req: DesensitizeClipsRequest):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    wanted = [str(cid).strip() for cid in (req.clip_ids or []) if str(cid).strip()]
    if not wanted:
        raise HTTPException(status_code=400, detail="请至少选择 1 个切片执行脱敏")
    by_id = {c.clip_id for c in manifest.clips}
    valid_clip_ids = [cid for cid in dict.fromkeys(wanted) if cid in by_id]
    if not valid_clip_ids:
        raise HTTPException(status_code=404, detail="未找到指定的切片")
    if not manifest.utterances:
        raise HTTPException(status_code=400, detail="当前视频无字幕文本，无法执行切片脱敏扫描")

    if is_full_video_desensitized(manifest) and not req.force:
        return {
            "started": False,
            "already_desensitized": True,
            "scope": "full_video",
            "message": "全片已完成脱敏，所有切片均已自动脱敏，无需重复扫描",
            "manifest": manifest.model_dump(),
        }

    store.save_undo_snapshot(manifest, f"按切片脱敏（{len(valid_clip_ids)} 支切片）")
    if req.sensitivity in ("strict", "balanced", "loose"):
        manifest.clean_cut.sensitivity = req.sensitivity  # type: ignore[assignment]
    if req.political_action in VALID_POLITICAL_ACTIONS:
        manifest.clean_cut.political_action = req.political_action  # type: ignore[assignment]
    if not is_full_video_desensitized(manifest):
        manifest.clean_cut.desensitize_scope = "clips"
    store.save(manifest)

    job_id = f"clip_desens_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, ["clean_cut_scan"], cancellable=True)
    assert token is not None

    def _worker():
        try:
            m_run = store.load()
            with use_cancel_token(token):
                scan_cut_segments(
                    m_run,
                    store,
                    cfg,
                    job_id,
                    scan_ads=False,
                    scan_political=True,
                    sensitivity=req.sensitivity,
                    clip_ids=valid_clip_ids,
                )
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            store.log("[clean_cut] 切片脱敏扫描已手动中止")
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "started": True,
        "already_desensitized": False,
        "job_id": job_id,
        "clip_ids": valid_clip_ids,
    }


@app.post("/api/projects/{project_id}/clips/reorder")
def reorder_clips(project_id: str, req: ReorderClipsRequest):
    store = _get_store(project_id)
    manifest = store.load()
    existing_map = {c.clip_id: c for c in manifest.clips}
    if set(req.clip_ids) != set(existing_map.keys()):
        raise HTTPException(status_code=400, detail="切片列表ID与现有切片不一致")

    store.save_undo_snapshot(manifest, "手动调整切片顺序")
    new_clips = [existing_map[cid] for cid in req.clip_ids]
    _apply_reordered_clips(manifest, new_clips)
    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="reorder_clips",
        summary=f"手动重排切片顺序（共 {len(manifest.clips)} 支）",
    )
    return {"manifest": manifest.model_dump()}



@app.post("/api/projects/{project_id}/clips/reset-order")
def reset_clip_order(project_id: str):
    store = _get_store(project_id)
    manifest = store.load()
    store.save_undo_snapshot(manifest, "复原原片时间轴切片顺序")
    sorted_clips = sorted(manifest.clips, key=lambda c: (c.start_s, c.start_utt))
    _apply_reordered_clips(manifest, sorted_clips)
    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="reset_clip_order",
        summary="按原片时间轴顺序一键复原切片排序",
    )
    return {"manifest": manifest.model_dump()}

@app.patch("/api/projects/{project_id}/clip-plan")
def patch_clip_plan(project_id: str, req: PatchClipPlanRequest):
    store = _get_store(project_id)
    manifest = store.load()
    store.save_undo_snapshot(manifest, "修改切片策划模式与筛选条件")

    cp = manifest.clip_plan
    if req.mode in ("ai_auto", "by_speaker", "by_topic", "by_topic_remix"):
        cp.mode = req.mode
    if req.target_speakers is not None:
        cp.target_speakers = [str(s).strip() for s in req.target_speakers if str(s).strip()]
    if req.speaker_min_seconds is not None:
        cp.speaker_min_seconds = max(5.0, float(req.speaker_min_seconds))
    if req.merge_same_speaker_gap_s is not None:
        cp.merge_same_speaker_gap_s = max(0.0, float(req.merge_same_speaker_gap_s))
    if req.exclude_filler_turns is not None:
        cp.exclude_filler_turns = bool(req.exclude_filler_turns)
    if req.topic_query is not None:
        cp.topic_query = str(req.topic_query).strip()
    if req.topic_min_seconds is not None:
        cp.topic_min_seconds = max(10.0, float(req.topic_min_seconds))
    if req.topic_include_context is not None:
        cp.topic_include_context = bool(req.topic_include_context)
    if req.topic_auto_splice is not None:
        cp.topic_auto_splice = bool(req.topic_auto_splice)
    if req.topic_splice_min_keep_s is not None:
        cp.topic_splice_min_keep_s = max(0.5, float(req.topic_splice_min_keep_s))
    if req.topic_splice_max_segments is not None:
        cp.topic_splice_max_segments = max(2, int(req.topic_splice_max_segments))

    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_clip_plan",
        summary=(
            f"调整切片方式：{cp.mode}，主题={cp.topic_query or '未设'}，"
            f"指定发言人={cp.target_speakers or ['全部']}"
        ),
        details=cp.model_dump(),
    )
    return {"manifest": manifest.model_dump()}


@app.post("/api/projects/{project_id}/speakers/detect")
def detect_project_speakers(project_id: str, req: DetectSpeakersRequest | None = Body(default=None)):
    store = _get_store(project_id)
    manifest = store.load()
    if not manifest.utterances:
        raise HTTPException(status_code=400, detail="无字幕文件，无法识别发言人")
    req_obj = req or DetectSpeakersRequest()
    job_id = f"spk_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, ["analyze"], cancellable=True)
    assert token is not None

    def _worker():
        try:
            with use_cancel_token(token):
                cfg = _apply_model_overrides(load_editorial_config(), req_obj.text_model, None)
                m = store.load()
                detect_speakers_and_turns(m, store, cfg, run_id=job_id, force=req_obj.force)
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "job_id": job_id}


@app.post("/api/projects/{project_id}/clips/apply-speaker-plan")
def apply_speaker_plan_endpoint(project_id: str, req: ApplySpeakerPlanRequest | None = Body(default=None)):
    store = _get_store(project_id)
    manifest = store.load()
    if not manifest.utterances:
        raise HTTPException(status_code=400, detail="无字幕文件，无法按发言人切片")
    cfg = load_editorial_config()
    req_obj = req or ApplySpeakerPlanRequest()

    store.save_undo_snapshot(manifest, "按发言人筛选生成切片")
    cp = manifest.clip_plan
    cp.mode = "by_speaker"
    if req_obj.target_speakers is not None:
        cp.target_speakers = [str(s).strip() for s in req_obj.target_speakers if str(s).strip()]
    if req_obj.speaker_min_seconds is not None:
        cp.speaker_min_seconds = max(5.0, float(req_obj.speaker_min_seconds))
    if req_obj.merge_same_speaker_gap_s is not None:
        cp.merge_same_speaker_gap_s = max(0.0, float(req_obj.merge_same_speaker_gap_s))
    if req_obj.exclude_filler_turns is not None:
        cp.exclude_filler_turns = bool(req_obj.exclude_filler_turns)
    manifest.tasks.clip = True
    store.save(manifest)

    if manifest.speaker_turns and not req_obj.force_detect:
        updated = apply_speaker_plan_fast(manifest, store, cfg, run_id=f"spk_{uuid.uuid4().hex[:6]}")
        return {"applied_sync": True, "started": False, "manifest": updated.model_dump()}

    sig_st = manifest.stages.get("signals")
    stages: list[str] = []
    if not sig_st or sig_st.status != "completed":
        stages.append("signals")
    stages.extend(["analyze", "verify_and_plan"])

    job_id = f"spkplan_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, stages, cancellable=True)
    assert token is not None

    def _worker():
        try:
            with use_cancel_token(token):
                if req_obj.force_detect:
                    m = store.load()
                    m.speakers = []
                    m.speaker_turns = []
                    store.save(m)
                run_existing_project_stages(
                    store.work_dir,
                    stages,
                    text_model=req_obj.text_model,
                    cancel_token=token,
                )
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "applied_sync": False,
        "started": True,
        "job_id": job_id,
        "stages": stages,
        "manifest": manifest.model_dump(),
    }


@app.post("/api/projects/{project_id}/clips/apply-topic-plan")
def apply_topic_plan_endpoint(project_id: str, req: ApplyTopicPlanRequest):
    store = _get_store(project_id)
    manifest = store.load()
    if not manifest.utterances:
        raise HTTPException(status_code=400, detail="无字幕文件，无法按主题语义切片")
    topic_q = str(req.topic_query or "").strip()
    if not topic_q:
        raise HTTPException(status_code=400, detail="请先输入需要围绕切片的主题条件")

    store.save_undo_snapshot(manifest, "按主题语义切片")
    cp = manifest.clip_plan
    cp.mode = "by_topic_remix" if req.topic_remix else "by_topic"
    cp.topic_query = topic_q
    if req.topic_min_seconds is not None:
        cp.topic_min_seconds = max(10.0, float(req.topic_min_seconds))
    if req.topic_include_context is not None:
        cp.topic_include_context = bool(req.topic_include_context)
    if req.topic_auto_splice is not None:
        cp.topic_auto_splice = bool(req.topic_auto_splice)
    if req.topic_splice_min_keep_s is not None:
        cp.topic_splice_min_keep_s = max(0.5, float(req.topic_splice_min_keep_s))
    if req.topic_splice_max_segments is not None:
        cp.topic_splice_max_segments = max(2, int(req.topic_splice_max_segments))
    manifest.tasks.clip = True
    store.save(manifest)

    sig_st = manifest.stages.get("signals")
    stages: list[str] = []
    if not sig_st or sig_st.status != "completed":
        stages.append("signals")
    stages.extend(["analyze", "verify_and_plan"])

    job_id = f"topic_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, stages, cancellable=True)
    assert token is not None

    def _worker():
        try:
            with use_cancel_token(token):
                run_existing_project_stages(
                    store.work_dir,
                    stages,
                    text_model=req.text_model,
                    cancel_token=token,
                )
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "started": True,
        "job_id": job_id,
        "stages": stages,
        "manifest": manifest.model_dump(),
    }



@app.post("/api/projects/{project_id}/clips/from-splice")
def create_clip_from_splice(project_id: str, req: CreateClipFromSpliceRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    total_dur = manifest_duration_s(manifest)
    sanitized = sanitize_splice_segments(req.segments, 0.0, total_dur)
    enabled_segs = [s for s in sanitized if s.enabled]
    if not enabled_segs:
        raise HTTPException(status_code=400, detail="至少保留 1 个有效剪接片段")

    store.save_undo_snapshot(manifest, "剪接另存为新切片")

    min_s = min(s.start_s for s in enabled_segs)
    max_s = max(s.end_s for s in enabled_segs)
    if manifest.utterances:
        su = next((u.id for u in manifest.utterances if u.end_s > min_s), manifest.utterances[-1].id)
        eu = next((u.id for u in reversed(manifest.utterances) if u.start_s < max_s), manifest.utterances[0].id)
        if eu < su:
            su, eu = max(0, min(su, eu)), max(0, min(su, eu))
    else:
        su, eu = 0, 0

    existing_ids = {c.clip_id for c in manifest.clips}
    next_index = max((c.index for c in manifest.clips), default=0) + 1
    cand_num = next_index
    while f"clip_{cand_num:02d}" in existing_ids:
        cand_num += 1
    new_clip_id = f"clip_{cand_num:02d}"

    src_clip = (
        next((c for c in manifest.clips if c.clip_id == req.source_clip_id), None)
        if req.source_clip_id
        else None
    )
    title = req.title.strip()
    if not title:
        if src_clip is not None:
            title = f"{src_clip.title}（剪接版）"
        else:
            first_utt_txt = next(
                (
                    (u.zh or u.en).strip()
                    for u in manifest.utterances
                    if u.end_s > enabled_segs[0].start_s and u.start_s < enabled_segs[0].end_s and (u.zh or u.en).strip()
                ),
                "",
            )
            title = first_utt_txt[:22].strip() if first_utt_txt else f"自定义剪接 {next_index:02d}"

    is_single_contiguous = len(enabled_segs) == 1 and len(sanitized) == 1
    clip_start_s = enabled_segs[0].start_s if is_single_contiguous else round(min_s, 3)
    clip_end_s = enabled_segs[0].end_s if is_single_contiguous else round(max_s, 3)
    clip_splice = None if is_single_contiguous else SpliceConfig(enabled=True, segments=sanitized)

    hook_txt = ""
    if manifest.utterances:
        hook_txt = manifest.utterances[su].zh or manifest.utterances[su].en or ""

    new_clip = ClipItem(
        clip_id=new_clip_id,
        index=next_index,
        enabled=True,
        categories=["key_dialogue"],
        chapter_title=src_clip.chapter_title if src_clip else "",
        title=title,
        slug=f"splice-{cand_num:02d}",
        hook=hook_txt,
        reason="人工剪接生成的新切片",
        key_quote=hook_txt,
        start_utt=su,
        end_utt=eu,
        start_s=clip_start_s,
        end_s=clip_end_s,
        curation_tag="手工剪接",
        crop_override=src_clip.crop_override.model_copy(deep=True) if src_clip and src_clip.crop_override else None,
        blur_override=src_clip.blur_override.model_copy(deep=True) if src_clip and src_clip.blur_override else None,
        splice_edit=clip_splice,
    )

    new_clip.render_hash = compute_clip_render_hash(
        new_clip,
        manifest.source.render_video,
        get_clip_delete_spans(new_clip, manifest, cfg),
        manifest.source.subtitle_sha256,
        mask_payload=get_clip_mask_payload(new_clip, manifest, cfg),
        crop_rect=resolve_effective_crop(manifest, new_clip),
        blur_regions=resolve_effective_blur_regions(manifest, new_clip),
        manifest=manifest,
        cfg=cfg,
    )

    manifest.clips.append(new_clip)
    _sync_derived_hashes_after_clip_change(manifest, mark_remix_stale=True)
    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="create_clip_from_splice",
        summary=f"剪接另存为新切片 {new_clip.clip_id} ({new_clip.title})：保留 {len(enabled_segs)} 段",
        details={"clip_id": new_clip.clip_id, "segment_count": len(enabled_segs)},
    )
    return {"clip": new_clip.model_dump(), "manifest": manifest.model_dump()}


def _sync_target_publish_draft_titles(
    target_obj: Any,
    *,
    title_changed: bool,
    cover_title_changed: bool,
    new_title: str,
    new_cover_title: str,
) -> None:
    """Keep persisted publish_draft titles aligned when edited or regenerated in main workspace."""
    draft = getattr(target_obj, "publish_draft", None)
    if draft is None:
        return
    if title_changed:
        draft.title = new_title
        draft.wechat_title = ""
        if not (new_cover_title or "").strip():
            draft.cover_title = new_title
    if cover_title_changed:
        draft.cover_title = (new_cover_title or "").strip() or new_title
    draft.updated_at = utc_now_iso()


@app.patch("/api/projects/{project_id}/clips/{clip_id}")
def patch_clip(project_id: str, clip_id: str, req: PatchClipRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    target = next((c for c in manifest.clips if c.clip_id == clip_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"未找到切片: {clip_id}")

    before = {
        "enabled": target.enabled,
        "desensitize_enabled": target.desensitize_enabled,
        "title": target.title,
        "cover_title": target.cover_title,
        "start_utt": target.start_utt,
        "end_utt": target.end_utt,
        "start_s": target.start_s,
        "end_s": target.end_s,
        "crop_override": target.crop_override.model_dump() if target.crop_override else None,
        "blur_override": target.blur_override.model_dump() if target.blur_override else None,
        "splice_edit": target.splice_edit.model_dump() if target.splice_edit else None,
    }
    before_splice = target.splice_edit.model_copy(deep=True) if target.splice_edit else None
    store.save_undo_snapshot(manifest, f"修改切片 {clip_id}")

    n_utts = len(manifest.utterances)
    if req.enabled is not None:
        target.enabled = req.enabled
    if req.desensitize_enabled is not None:
        target.desensitize_enabled = bool(req.desensitize_enabled)
    title_changed = False
    if req.title is not None:
        new_t = req.title.strip() or target.title
        if new_t != target.title:
            target.title = new_t
            title_changed = True
    cover_title_changed = False
    if req.cover_title is not None:
        new_ct = req.cover_title.strip()
        if new_ct != target.cover_title:
            target.cover_title = new_ct
            cover_title_changed = True
    if req.title_en is not None:
        target.title_en = req.title_en.strip()
    if req.crop_override is not None:
        ov = req.crop_override
        if ov.mode == "inherit":
            target.crop_override = None
        elif ov.mode == "none":
            target.crop_override = ClipCropOverride(mode="none")
        else:
            sx, sy, sw, sh = sanitize_crop_rect(ov.x, ov.y, ov.w, ov.h)
            if is_full_frame(sx, sy, sw, sh):
                target.crop_override = ClipCropOverride(mode="none")
            else:
                target.crop_override = ClipCropOverride(mode="custom", x=sx, y=sy, w=sw, h=sh)
    if req.blur_override is not None:
        bov = req.blur_override
        if bov.mode == "inherit":
            target.blur_override = None
        elif bov.mode == "none":
            target.blur_override = ClipBlurOverride(mode="none")
        else:
            sanitized = [sanitize_blur_region(r, i) for i, r in enumerate(bov.regions)]
            if not any(r.enabled for r in sanitized):
                target.blur_override = ClipBlurOverride(mode="none")
            else:
                target.blur_override = ClipBlurOverride(mode="custom", regions=sanitized)

    bounds_changed = False
    if req.start_utt is not None:
        target.start_utt = max(0, min(req.start_utt, n_utts - 1))
        bounds_changed = True
    if req.end_utt is not None:
        target.end_utt = max(target.start_utt, min(req.end_utt, n_utts - 1))
        bounds_changed = True

    if bounds_changed:
        if target.end_utt < target.start_utt:
            target.end_utt = target.start_utt
        rms, hop_s = _load_audio_envelope(store)
        s_t, e_t, ds, de, _ = snap_bounds_with_acoustic_guard(
            start_utt=target.start_utt,
            end_utt=target.end_utt,
            utterances=manifest.utterances,
            rms=rms,
            hop_s=hop_s,
            video_duration=manifest.source.duration_s,
            cfg=cfg,
        )
        target.start_s = s_t
        target.end_s = e_t
        target.snap_delta_start_ms = ds
        target.snap_delta_end_ms = de
        target.hook = manifest.utterances[target.start_utt].zh or manifest.utterances[target.start_utt].en

    if req.clear_splice:
        target.splice_edit = None
    elif req.splice_edit is not None:
        total_dur = manifest_duration_s(manifest)
        sanitized = sanitize_splice_segments(req.splice_edit.segments, 0.0, total_dur)
        enabled_segs = [s for s in sanitized if s.enabled]
        if not req.splice_edit.enabled or not sanitized:
            target.splice_edit = None
        elif not enabled_segs:
            raise HTTPException(status_code=400, detail="至少保留 1 个有效剪接片段")
        elif is_identity_splice(sanitized, target.start_s, target.end_s):
            target.splice_edit = None
        else:
            target.splice_edit = SpliceConfig(enabled=True, segments=sanitized)
    elif bounds_changed:
        target.splice_edit = None

    splice_changed = target.splice_edit != before_splice
    target.render_hash = compute_clip_render_hash(
        target,
        manifest.source.render_video,
        get_clip_delete_spans(target, manifest, cfg),
        manifest.source.subtitle_sha256,
        mask_payload=get_clip_mask_payload(target, manifest, cfg),
        crop_rect=resolve_effective_crop(manifest, target),
        blur_regions=resolve_effective_blur_regions(manifest, target),
        manifest=manifest,
        cfg=cfg,
    )
    enabled_changed = req.enabled is not None and target.enabled != before["enabled"]
    desens_changed = req.desensitize_enabled is not None and target.desensitize_enabled != before["desensitize_enabled"]
    _sync_derived_hashes_after_clip_change(
        manifest,
        mark_remix_stale=(enabled_changed or bounds_changed or splice_changed or desens_changed),
    )
    if title_changed or cover_title_changed:
        _sync_target_publish_draft_titles(
            target,
            title_changed=title_changed,
            cover_title_changed=cover_title_changed,
            new_title=target.title,
            new_cover_title=target.cover_title,
        )
    store.save(manifest)
    if (cover_title_changed or (title_changed and not target.cover_title)) and target.cover_file:
        refresh_single_cover(manifest, store, cfg, clip_id)
        manifest = store.load()
        target = next((c for c in manifest.clips if c.clip_id == clip_id), target)

    after = {
        "enabled": target.enabled,
        "desensitize_enabled": target.desensitize_enabled,
        "title": target.title,
        "cover_title": target.cover_title,
        "start_utt": target.start_utt,
        "end_utt": target.end_utt,
        "start_s": target.start_s,
        "end_s": target.end_s,
        "crop_override": target.crop_override.model_dump() if target.crop_override else None,
        "blur_override": target.blur_override.model_dump() if target.blur_override else None,
        "splice_edit": target.splice_edit.model_dump() if target.splice_edit else None,
    }
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_clip",
        summary=f"人工微调切片 {clip_id} ({target.title})：u{target.start_utt:04d}-u{target.end_utt:04d} ({target.start_s:.2f}s–{target.end_s:.2f}s)",
        diff={"clip_id": clip_id, "before": before, "after": after},
    )
    return {"manifest": manifest.model_dump()}



@app.post("/api/projects/{project_id}/clips/{clip_id}/splice/instruct")
def instruct_clip_splice(project_id: str, clip_id: str, req: SpliceInstructRequest):
    """把一句自然语言剪接指令翻译成剪接段，默认直接落到该切片上。"""
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    target = next((c for c in manifest.clips if c.clip_id == clip_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"未找到切片: {clip_id}")
    instruction = str(req.instruction or "").strip()
    if not instruction:
        raise HTTPException(status_code=400, detail="请输入剪接指令")

    try:
        result = run_splice_instruct(
            manifest,
            store,
            cfg,
            clip_id,
            instruction,
            run_id=f"splice_{uuid.uuid4().hex[:6]}",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    total_dur = manifest_duration_s(manifest)
    sanitized = sanitize_splice_segments(result["segments"], 0.0, total_dur)
    enabled_segs = [s for s in sanitized if s.enabled]
    if not enabled_segs:
        raise HTTPException(status_code=400, detail="指令解析后没有任何保留片段，已放弃修改")
    kept_s = splice_total_duration([(s.start_s, s.end_s) for s in enabled_segs])
    payload: dict[str, Any] = {
        "changes": result["changes"],
        "unresolved": result["unresolved"],
        "model": result["model"],
        "kept_seconds": round(kept_s, 2),
        "segments": [s.model_dump() for s in sanitized],
    }
    if not req.apply:
        return {**payload, "applied": False, "manifest": manifest.model_dump()}

    store.save_undo_snapshot(manifest, f"指令剪接 {clip_id}")
    before_splice = target.splice_edit.model_dump() if target.splice_edit else None
    if is_identity_splice(sanitized, target.start_s, target.end_s):
        target.splice_edit = None
    else:
        target.splice_edit = SpliceConfig(enabled=True, segments=sanitized)
    target.render_hash = compute_clip_render_hash(
        target,
        manifest.source.render_video,
        get_clip_delete_spans(target, manifest, cfg),
        manifest.source.subtitle_sha256,
        mask_payload=get_clip_mask_payload(target, manifest, cfg),
        crop_rect=resolve_effective_crop(manifest, target),
        blur_regions=resolve_effective_blur_regions(manifest, target),
        manifest=manifest,
        cfg=cfg,
    )
    _sync_derived_hashes_after_clip_change(manifest, mark_remix_stale=True)
    store.save(manifest)
    store.log(f"[splice_instruct] {clip_id} 已应用：保留 {len(enabled_segs)} 段共 {kept_s:.1f}s")
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="apply_splice_instruct",
        summary=f"{clip_id} 应用指令剪接：{instruction[:60]}（保留 {len(enabled_segs)} 段 {kept_s:.1f}s）",
        diff={
            "clip_id": clip_id,
            "instruction": instruction,
            "before": before_splice,
            "after": target.splice_edit.model_dump() if target.splice_edit else None,
        },
    )
    return {**payload, "applied": True, "manifest": manifest.model_dump()}


@app.post("/api/projects/{project_id}/clips/{clip_id}/suggest-title")
def suggest_clip_title_endpoint(project_id: str, clip_id: str):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    if not any(c.clip_id == clip_id for c in manifest.clips):
        raise HTTPException(status_code=404, detail=f"未找到切片: {clip_id}")
    store.save_undo_snapshot(manifest, f"AI 提炼切片标题 {clip_id}")
    distilled = distill_clip_title(
        manifest,
        clip_id,
        store,
        cfg,
        run_id=f"cliptitle_{uuid.uuid4().hex[:6]}",
    )
    clip_obj = next((c for c in manifest.clips if c.clip_id == clip_id), None)
    if clip_obj and clip_obj.cover_file and not (clip_obj.cover_title or "").strip():
        refresh_single_cover(manifest, store, cfg, clip_id)
        manifest = store.load()
    return {"manifest": manifest.model_dump(), "title": distilled}


@app.post("/api/projects/{project_id}/clips/{clip_id}/render")
def render_single_clip(project_id: str, clip_id: str, force: bool = False):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    ok, res = render_single_clip_and_cover(manifest, store, clip_id, cfg, force=force)
    if not ok:
        raise HTTPException(status_code=500, detail=f"渲染切片失败: {res}")
    manifest = store.load()
    return {"ok": True, "output_file": res, "manifest": manifest.model_dump()}


@app.post("/api/projects/{project_id}/clips/{clip_id}/subtitle-repair")
def repair_clip_subtitles(project_id: str, clip_id: str, req: SubtitleRepairRequest):
    store = _get_store(project_id)
    manifest = store.load()
    try:
        outcome = apply_subtitle_repairs(
            manifest,
            store,
            clip_id,
            req.repairs,
            rebuild_full_subtitle=req.rebuild_full_subtitle,
            render_clip=req.render_clip,
            render_full_video=req.render_full_video,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    manifest = store.load()
    return {
        "ok": True,
        "changed_utterance_ids": outcome.changed_utterance_ids,
        "bi_srt_path": str(outcome.bi_srt_path),
        "cn_srt_path": str(outcome.cn_srt_path),
        "en_srt_path": str(outcome.en_srt_path),
        "ass_path": str(outcome.ass_path),
        "clip_output_path": str(outcome.clip_output_path) if outcome.clip_output_path else None,
        "full_hardsub_path": str(outcome.full_hardsub_path) if outcome.full_hardsub_path else None,
        "manifest": manifest.model_dump(),
    }


@app.patch("/api/projects/{project_id}/remix")
def patch_remix(project_id: str, req: PatchRemixRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "修改 Remix 编排")

    r = manifest.remix
    if req.enabled is not None:
        r.enabled = req.enabled
    title_changed = False
    if req.title is not None:
        new_t = req.title.strip() or r.title
        if new_t != r.title:
            r.title = new_t
            title_changed = True
    cover_title_changed = False
    if req.cover_title is not None:
        new_ct = req.cover_title.strip()
        if new_ct != r.cover_title:
            r.cover_title = new_ct
            cover_title_changed = True
    if req.card_mode in ("group", "every", "none"):
        r.card_mode = req.card_mode  # type: ignore[assignment]
    if req.card_duration_s is not None:
        r.card_duration_s = max(0.3, min(3.0, float(req.card_duration_s)))
    if req.enable_sfx is not None:
        r.enable_sfx = req.enable_sfx
    if req.enable_bgm is not None:
        r.enable_bgm = req.enable_bgm
    if req.bgm_volume is not None:
        r.bgm_volume = max(0.0, min(1.0, float(req.bgm_volume)))
    if req.sfx_volume is not None:
        r.sfx_volume = max(0.0, min(1.0, float(req.sfx_volume)))

    clip_by_id = {c.clip_id: c for c in manifest.clips}
    if req.source_mode is not None:
        sm = str(req.source_mode).strip().lower()
        if sm not in ("compilation", "manual_clips", "prompt", "ai_auto"):
            raise HTTPException(status_code=400, detail=f"未知混剪素材模式: {req.source_mode}")
        r.source_mode = sm  # type: ignore[assignment]
        r.manual_script_locked = False
        if sm != "manual_clips" and req.source_clip_ids is None:
            r.source_clip_ids = None
    if req.custom_prompt is not None:
        r.custom_prompt = str(req.custom_prompt).strip()
        if r.source_mode == "prompt":
            r.manual_script_locked = False
    if req.clear_source_clip_ids:
        r.source_clip_ids = None
        r.manual_script_locked = False
    elif req.source_clip_ids is not None:
        deduped_src: list[str] = []
        seen_src: set[str] = set()
        for cid in req.source_clip_ids:
            if cid in clip_by_id and cid not in seen_src:
                deduped_src.append(cid)
                seen_src.add(cid)
        r.source_clip_ids = deduped_src
        if req.source_mode is None:
            r.source_mode = "manual_clips" if deduped_src else "ai_auto"
        r.manual_script_locked = False

    if req.add_clip_id:
        add_c = clip_by_id.get(req.add_clip_id)
        if not add_c:
            raise HTTPException(status_code=404, detail=f"未找到切片: {req.add_clip_id}")
        next_order = max((it.order for it in r.items), default=0) + 1
        r.items.append(
            RemixItem(
                remix_id=f"rmx_{uuid.uuid4().hex[:6]}",
                order=next_order,
                enabled=True,
                source_clip_id=add_c.clip_id,
                role="core",
                beat_type="case_demo",
                theme_id=f"M{next_order:02d}",
                group_label=(add_c.chapter_title or add_c.title)[:10],
                card_title=(add_c.cover_title or add_c.title)[:24],
                start_utt=add_c.start_utt,
                end_utt=add_c.end_utt,
                start_s=add_c.start_s,
                end_s=add_c.end_s,
                quote=(add_c.hook or add_c.key_quote or add_c.title)[:160],
                reason="人工手动加入混剪",
            )
        )
        r.publish_desc = ""
        r.manual_script_locked = True

    if req.remove_remix_id:
        r.items = [it for it in r.items if it.remix_id != req.remove_remix_id]
        for idx, it in enumerate(sorted(r.items, key=lambda x: x.order), 1):
            it.order = idx
        r.publish_desc = ""
        r.manual_script_locked = True

    if req.items is not None:
        rms, hop_s = _load_audio_envelope(store)
        n_utts = len(manifest.utterances)
        by_id = {it.remix_id: it for it in r.items}
        for upd in req.items:
            it = by_id.get(upd.remix_id)
            if not it:
                continue
            if upd.order is not None:
                it.order = upd.order
            if upd.enabled is not None:
                it.enabled = upd.enabled
            if upd.group_label is not None:
                it.group_label = upd.group_label.strip()
            if upd.card_title is not None:
                it.card_title = upd.card_title.strip()
            bounds_changed = False
            if upd.start_utt is not None:
                it.start_utt = max(0, min(upd.start_utt, n_utts - 1))
                bounds_changed = True
            if upd.end_utt is not None:
                it.end_utt = max(it.start_utt, min(upd.end_utt, n_utts - 1))
                bounds_changed = True
            if bounds_changed:
                s_t, e_t, _, _, _ = snap_bounds_with_acoustic_guard(
                    start_utt=it.start_utt,
                    end_utt=it.end_utt,
                    utterances=manifest.utterances,
                    rms=rms,
                    hop_s=hop_s,
                    video_duration=manifest.source.duration_s,
                    cfg=cfg,
                )
                it.start_s = s_t
                it.end_s = e_t
        r.items.sort(key=lambda x: x.order)
        r.publish_desc = ""
        r.manual_script_locked = True

    if req.manual_script_locked is not None:
        r.manual_script_locked = bool(req.manual_script_locked)
    if r.manual_script_locked:
        r.planned_source_signature = compute_remix_source_signature(manifest)

    if title_changed or cover_title_changed:
        _sync_target_publish_draft_titles(
            r,
            title_changed=title_changed,
            cover_title_changed=cover_title_changed,
            new_title=r.title,
            new_cover_title=r.cover_title,
        )
    r.render_hash = compute_remix_render_hash(manifest)
    if title_changed or cover_title_changed:
        sync_all_render_hashes(manifest, cfg=cfg)
    store.save(manifest)
    if (cover_title_changed or (title_changed and not r.cover_title)) and r.cover_file:
        refresh_single_cover(manifest, store, cfg, "remix")
        manifest = store.load()
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_remix",
        summary=f"人工更新 Remix 编排（卡片:{r.card_mode}，BGM:{'开' if r.enable_bgm else '关'}，启用段落 {sum(1 for x in r.items if x.enabled)}/{len(r.items)}）",
    )
    return {"manifest": manifest.model_dump()}



def _set_render_stage_state(
    store: ProjectStore,
    *,
    status: str,
    message: str,
    elapsed_ms: int | None = None,
    error: str | None = None,
) -> None:
    def _mut(m: ProjectManifest) -> None:
        st = m.stages.get("render")
        if st is None:
            return
        st.status = status  # type: ignore[assignment]
        st.message = message
        if status == "running":
            st.started_at = utc_now_iso()
            st.finished_at = None
            st.error = None
        else:
            st.finished_at = utc_now_iso()
            st.error = error
        if elapsed_ms is not None:
            st.elapsed_ms = elapsed_ms

    store.update_manifest(_mut)


def _launch_target_render_job(
    project_id: str,
    store: ProjectStore,
    prefix: str,
    label: str,
    runner_fn: Any,
) -> dict[str, Any]:
    job_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, ["render"], cancellable=True)
    assert token is not None
    _set_render_stage_state(store, status="running", message=f"正在渲染{label}...")

    def _worker():
        t0 = time.monotonic()
        try:
            manifest = store.load()
            with use_cancel_token(token):
                ok, res = runner_fn(manifest)
                if not ok:
                    raise RuntimeError(res)
            elapsed = int((time.monotonic() - t0) * 1000)
            _set_render_stage_state(store, status="completed", message=f"{label}渲染完成", elapsed_ms=elapsed)
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            elapsed = int((time.monotonic() - t0) * 1000)
            _set_render_stage_state(store, status="idle", message="已手动中止", elapsed_ms=elapsed)
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            elapsed = int((time.monotonic() - t0) * 1000)
            _set_render_stage_state(
                store, status="error", message=str(exc)[:180], elapsed_ms=elapsed, error=str(exc)
            )
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "job_id": job_id}


@app.post("/api/projects/{project_id}/remix/suggest-title")
def suggest_remix_title_endpoint(project_id: str):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    store.save_undo_snapshot(manifest, "AI 提炼混剪标题")
    distilled = distill_remix_title(
        manifest,
        store,
        cfg,
        run_id=f"rmxtitle_{uuid.uuid4().hex[:6]}",
    )
    sync_all_render_hashes(manifest, cfg=cfg)
    store.save(manifest)
    if manifest.remix.cover_file and not (manifest.remix.cover_title or "").strip():
        refresh_single_cover(manifest, store, cfg, "remix")
        manifest = store.load()
    return {"manifest": manifest.model_dump(), "title": distilled}


@app.post("/api/projects/{project_id}/remix/render")
def render_remix_endpoint(project_id: str, force: bool = False):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest_chk = store.load()
    if manifest_chk.remix.items and not any(it.enabled for it in manifest_chk.remix.items):
        raise HTTPException(status_code=400, detail="未勾选任何混剪段落，请至少勾选 1 段后再渲染")
    if not manifest_chk.remix.items and not (manifest_chk.clips or manifest_chk.remix_only_pool):
        raise HTTPException(status_code=400, detail="没有可用于混剪的切片素材")
    return _launch_target_render_job(
        project_id,
        store,
        "remix",
        "AI 混剪",
        lambda m: render_remix_and_cover(m, store, cfg, force=force),
    )


@app.patch("/api/projects/{project_id}/compilation")
def patch_compilation(project_id: str, req: PatchCompilationRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "修改切片精选集设置")

    c = manifest.compilation
    if req.enabled is not None:
        c.enabled = req.enabled
    title_changed = False
    if req.title is not None:
        new_t = req.title.strip() or c.title
        if new_t != c.title:
            c.title = new_t
            title_changed = True
    cover_title_changed = False
    if req.cover_title is not None:
        new_ct = req.cover_title.strip()
        if new_ct != c.cover_title:
            c.cover_title = new_ct
            cover_title_changed = True
    if req.clear_clip_ids:
        c.clip_ids = []
        c.publish_desc = ""
    elif req.clip_ids is not None:
        valid_ids = {cl.clip_id for cl in manifest.clips}
        deduped_cids: list[str] = []
        seen_cids: set[str] = set()
        for cid in req.clip_ids:
            if cid in valid_ids and cid not in seen_cids:
                deduped_cids.append(cid)
                seen_cids.add(cid)
        c.clip_ids = deduped_cids
        c.publish_desc = ""
    if req.card_duration_s is not None:
        c.card_duration_s = max(0.5, min(5.0, float(req.card_duration_s)))
    if req.card_fade_s is not None:
        c.card_fade_s = max(0.05, min(1.0, float(req.card_fade_s)))

    if title_changed or cover_title_changed:
        _sync_target_publish_draft_titles(
            c,
            title_changed=title_changed,
            cover_title_changed=cover_title_changed,
            new_title=c.title,
            new_cover_title=c.cover_title,
        )
    c.render_hash = compute_compilation_render_hash(manifest)
    store.save(manifest)
    if (cover_title_changed or (title_changed and not c.cover_title)) and c.cover_file:
        refresh_single_cover(manifest, store, cfg, "compilation")
        manifest = store.load()
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_compilation",
        summary=f"人工更新切片精选集设置（启用:{c.enabled}，片头卡片停留:{c.card_duration_s:.1f}s，已选 {len(get_compilation_clips(manifest))} 支切片）",
    )
    return {"manifest": manifest.model_dump()}



@app.post("/api/projects/{project_id}/compilation/suggest-title")
def suggest_compilation_title_endpoint(project_id: str):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    if not manifest.clips:
        raise HTTPException(status_code=400, detail="该项目尚无切片可用于提炼精选集标题")
    store.save_undo_snapshot(manifest, "AI 提炼精选集标题")
    distilled = distill_compilation_title(
        manifest,
        store,
        cfg,
        run_id=f"comptitle_{uuid.uuid4().hex[:6]}",
    )
    _sync_target_publish_draft_titles(
        manifest.compilation,
        title_changed=True,
        cover_title_changed=False,
        new_title=manifest.compilation.title,
        new_cover_title=manifest.compilation.cover_title,
    )
    store.save(manifest)
    if manifest.compilation.cover_file and not manifest.compilation.cover_title:
        refresh_single_cover(manifest, store, cfg, "compilation")
        manifest = store.load()
    return {"manifest": manifest.model_dump(), "title": distilled}


@app.post("/api/projects/{project_id}/compilation/render")
def render_compilation_endpoint(project_id: str, force: bool = False):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest_chk = store.load()
    if not get_compilation_clips(manifest_chk):
        raise HTTPException(status_code=400, detail="精选集未选择任何切片，请先在精选集内勾选切片")
    return _launch_target_render_job(
        project_id,
        store,
        "comp",
        "切片精选集",
        lambda m: render_compilation_and_cover(m, store, cfg, force=force),
    )


@app.post("/api/projects/{project_id}/clean-cut/scan")
def scan_clean_cut_endpoint(project_id: str, req: ScanCleanCutRequest):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest_chk = store.load()
    def_ads, def_pol = resolve_scan_flags(manifest_chk)
    eff_ads = def_ads if req.cut_ads is None else bool(req.cut_ads)
    eff_pol = def_pol if req.cut_political_sensitive is None else bool(req.cut_political_sensitive)
    if not eff_ads and not eff_pol:
        raise HTTPException(status_code=400, detail="请至少选择脱敏或去广告中的一项进行扫描")

    job_id = f"scan_{uuid.uuid4().hex[:8]}"
    token = _start_job_entry(project_id, job_id, ["clean_cut_scan"], cancellable=True)
    assert token is not None

    def _worker():
        try:
            manifest = store.load()
            with use_cancel_token(token):
                scan_cut_segments(
                    manifest,
                    store,
                    cfg,
                    job_id,
                    scan_ads=eff_ads,
                    scan_political=eff_pol,
                    sensitivity=req.sensitivity,
                    clip_ids=req.clip_ids,
                )
            _finish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            store.log("[clean_cut] 合规扫描已手动中止")
            store.append_receipt(
                run_id=job_id,
                stage="clean_cut",
                actor="human",
                action="scan_cancelled",
                summary="广告/敏感内容扫描已手动中止",
            )
            _finish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "job_id": job_id}


@app.patch("/api/projects/{project_id}/metadata")
def patch_metadata(project_id: str, req: PatchMetadataRequest):
    store = _get_store(project_id)
    manifest = store.load()
    if req.channel_zh is not None:
        manifest.metadata.channel_zh = req.channel_zh.strip()
    if req.guest_zh is not None:
        manifest.metadata.guest_zh = req.guest_zh.strip()
    if req.published_date is not None:
        manifest.metadata.published_date = req.published_date.strip()
    manifest.remix.render_hash = compute_remix_render_hash(manifest)
    manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
    store.save(manifest)
    return {"manifest": manifest.model_dump()}


@app.post("/api/projects/{project_id}/metadata/extract")
def extract_metadata_endpoint(project_id: str, req: ExtractMetadataRequest | None = None):
    from ..pipeline.analyze import ensure_video_metadata

    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    force = bool(req.force) if req is not None else False
    updated = ensure_video_metadata(
        manifest,
        store,
        cfg,
        f"meta_{uuid.uuid4().hex[:6]}",
        force=force,
    )
    if updated:
        manifest = store.load()
        manifest.remix.render_hash = compute_remix_render_hash(manifest)
        manifest.compilation.render_hash = compute_compilation_render_hash(manifest)
        store.save(manifest)
    return {"manifest": manifest.model_dump(), "updated": updated}



@app.patch("/api/projects/{project_id}/crop")
def patch_project_crop(project_id: str, req: PatchCropRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "调整全局画面裁剪")

    cur = manifest.crop
    nx = cur.x if req.x is None else float(req.x)
    ny = cur.y if req.y is None else float(req.y)
    nw = cur.w if req.w is None else float(req.w)
    nh = cur.h if req.h is None else float(req.h)
    sx, sy, sw, sh = sanitize_crop_rect(nx, ny, nw, nh)
    next_enabled = cur.enabled if req.enabled is None else bool(req.enabled)
    if next_enabled and is_full_frame(sx, sy, sw, sh):
        next_enabled = False
        sx, sy, sw, sh = 0.0, 0.0, 1.0, 1.0

    manifest.crop.enabled = next_enabled
    manifest.crop.x = sx
    manifest.crop.y = sy
    manifest.crop.w = sw
    manifest.crop.h = sh

    has_active_cuts = bool(get_active_cut_segments(manifest, cfg))
    has_crop = resolve_effective_crop(manifest) is not None
    has_blur = bool(resolve_effective_blur_regions(manifest))
    has_splice = has_active_project_splice(manifest)
    if has_crop and not manifest.clips:
        manifest.clean_cut.enabled = True
    elif not has_active_cuts and not has_crop and not has_blur and not has_splice:
        manifest.clean_cut.enabled = False

    sync_all_render_hashes(manifest, cfg=cfg)
    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_project_crop",
        summary=(
            f"全局画面裁剪{'已启用' if manifest.crop.enabled else '已关闭'}"
            + (f" ({sx:.2f}, {sy:.2f}, {sw:.2f}x{sh:.2f})" if manifest.crop.enabled else "")
        ),
    )
    return {"manifest": manifest.model_dump()}



@app.patch("/api/projects/{project_id}/blur-mask")
def patch_project_blur_mask(project_id: str, req: PatchBlurMaskRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "调整全局画面遮蔽")

    if req.regions is not None:
        manifest.blur_mask.regions = [sanitize_blur_region(r, i) for i, r in enumerate(req.regions)]
    next_enabled = manifest.blur_mask.enabled if req.enabled is None else bool(req.enabled)
    if not any(r.enabled for r in manifest.blur_mask.regions):
        next_enabled = False
    manifest.blur_mask.enabled = next_enabled

    has_active_cuts = bool(get_active_cut_segments(manifest, cfg))
    has_crop = resolve_effective_crop(manifest) is not None
    has_blur = bool(resolve_effective_blur_regions(manifest))
    has_splice = has_active_project_splice(manifest)
    if has_blur and not manifest.clips:
        manifest.clean_cut.enabled = True
    elif not has_active_cuts and not has_crop and not has_blur and not has_splice:
        manifest.clean_cut.enabled = False

    sync_all_render_hashes(manifest, cfg=cfg)
    store.save(manifest)
    active_cnt = sum(1 for r in manifest.blur_mask.regions if r.enabled)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_project_blur_mask",
        summary=(
            f"全局画面遮蔽{'已启用' if manifest.blur_mask.enabled else '已关闭'}"
            + (f"（{active_cnt} 个区域）" if manifest.blur_mask.enabled else "")
        ),
    )
    return {"manifest": manifest.model_dump()}



@app.patch("/api/projects/{project_id}/splice")
def patch_project_splice(project_id: str, req: PatchSpliceRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "调整原片直接剪接")

    total_dur = manifest_duration_s(manifest)
    if req.segments is not None:
        manifest.splice_edit.segments = sanitize_splice_segments(req.segments, 0.0, total_dur)

    next_enabled = manifest.splice_edit.enabled if req.enabled is None else bool(req.enabled)
    enabled_segs = [s for s in manifest.splice_edit.segments if s.enabled]
    if next_enabled:
        if not manifest.splice_edit.segments:
            next_enabled = False
        elif not enabled_segs:
            raise HTTPException(status_code=400, detail="至少保留 1 个有效剪接片段")
        elif is_identity_splice(manifest.splice_edit.segments, 0.0, total_dur):
            next_enabled = False
    manifest.splice_edit.enabled = next_enabled

    has_active_cuts = bool(get_active_cut_segments(manifest, cfg))
    has_crop = resolve_effective_crop(manifest) is not None
    has_blur = bool(resolve_effective_blur_regions(manifest))
    has_splice = has_active_project_splice(manifest)
    if has_splice:
        manifest.clean_cut.enabled = True
    elif not has_active_cuts and not has_crop and not has_blur:
        manifest.clean_cut.enabled = False

    sync_all_render_hashes(manifest, cfg=cfg)
    store.save(manifest)
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_project_splice",
        summary=(
            f"原片直接剪接{'已启用' if has_splice else '已关闭'}"
            + (f"（保留 {len(enabled_segs)} 段）" if has_splice else "")
        ),
    )
    return {"manifest": manifest.model_dump()}



@app.post("/api/projects/{project_id}/blur-mask/track")
def track_project_blur_region(project_id: str, req: TrackBlurRegionRequest):
    store = _get_store(project_id)
    manifest = store.load()
    src_video = Path(manifest.source.render_video)
    if not src_video.is_file():
        src_video = Path(manifest.source.analysis_video)
    if not src_video.is_file():
        raise HTTPException(status_code=404, detail=f"未找到源视频文件: {manifest.source.render_video}")

    start_s = 0.0
    end_s = float(manifest.source.duration_s or 0.0) or None
    if req.scope == "clip":
        if not req.clip_id:
            raise HTTPException(status_code=400, detail="切片级追踪需要提供 clip_id")
        target_clip = next((c for c in manifest.clips if c.clip_id == req.clip_id), None)
        if not target_clip:
            raise HTTPException(status_code=404, detail=f"未找到切片: {req.clip_id}")
        start_s = max(0.0, float(target_clip.start_s))
        end_s = max(start_s + 0.4, float(target_clip.end_s))

    region = sanitize_blur_region(req.region)
    if region.track_mode == "static":
        raise HTTPException(status_code=400, detail="当前区域追踪模式为固定，请先选择追踪对象类型")

    t0 = time.monotonic()
    try:
        tracked_region, meta = track_blur_region(
            src_video,
            region,
            anchor_t=req.anchor_t,
            start_s=start_s,
            end_s=end_s,
            sample_fps=req.sample_fps,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed_ms = int(round((time.monotonic() - t0) * 1000))
    return {
        "region": tracked_region.model_dump(),
        "elapsed_ms": elapsed_ms,
        **meta,
    }


@app.post("/api/projects/{project_id}/blur-mask/detect-frame")
def detect_project_blur_targets(project_id: str, req: DetectBlurTargetsRequest):
    store = _get_store(project_id)
    manifest = store.load()
    src_video = Path(manifest.source.render_video)
    if not src_video.is_file():
        src_video = Path(manifest.source.analysis_video)
    if not src_video.is_file():
        raise HTTPException(status_code=404, detail=f"未找到源视频文件: {manifest.source.render_video}")
    try:
        return detect_blur_targets_at_time(src_video, mode=req.mode, t=req.t)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.patch("/api/projects/{project_id}/clean-cut")
def patch_clean_cut(project_id: str, req: PatchCleanCutRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    store.save_undo_snapshot(manifest, "修改全片净版设置与剪除区间")

    cc = manifest.clean_cut
    was_up_to_date = bool(
        cc.output_file and Path(cc.output_file).exists() and cc.render_hash == cc.last_rendered_hash
    )
    only_title_fields = (
        req.enabled is None
        and req.cut_ads is None
        and req.cut_political_sensitive is None
        and req.sensitivity is None
        and req.political_action is None
        and req.desensitize_scope is None
        and req.global_replace_enabled is None
        and req.term_substitutions is None
        and not req.reset_term_substitutions
        and req.apply_to_clips is None
        and req.cut_mode is None
        and req.segments is None
        and req.add_segment is None
        and req.delete_ids is None
    )
    prev_sens = str(cc.sensitivity or "strict")
    prev_has_pol = any(
        s.kind == "political_sensitive" and segment_matches_sensitivity(s, prev_sens, cfg)
        for s in manifest.cut_segments
    )
    if req.enabled is not None:
        cc.enabled = req.enabled
    title_changed = False
    if req.title is not None:
        new_t = req.title.strip()
        if new_t != cc.title:
            cc.title = new_t
            title_changed = True
    cover_title_changed = False
    if req.cover_title is not None:
        new_ct = req.cover_title.strip()
        if new_ct != cc.cover_title:
            cc.cover_title = new_ct
            cover_title_changed = True
    if req.sensitivity in ("strict", "balanced", "loose"):
        cc.sensitivity = req.sensitivity  # type: ignore[assignment]
    if req.political_action in VALID_POLITICAL_ACTIONS:
        cc.political_action = req.political_action  # type: ignore[assignment]
    scope_changed = False
    if req.desensitize_scope in ("full_video", "clips"):
        if req.desensitize_scope != getattr(cc, "desensitize_scope", "full_video"):
            cc.desensitize_scope = req.desensitize_scope  # type: ignore[assignment]
            scope_changed = True
    if req.reset_term_substitutions:
        cc.term_substitutions = None
    elif req.term_substitutions is not None:
        cc.term_substitutions = normalize_term_substitutions(req.term_substitutions)
    if req.global_replace_enabled is not None:
        cc.global_replace_enabled = bool(req.global_replace_enabled)
        if cc.global_replace_enabled and has_active_clean_cut_work(manifest, cfg):
            cc.enabled = True
    if req.apply_to_clips is not None:
        cc.apply_to_clips = req.apply_to_clips
    if req.cut_mode in ("auto", "precise", "reencode"):
        cc.cut_mode = req.cut_mode  # type: ignore[assignment]

    if req.delete_ids:
        del_set = set(req.delete_ids)
        manifest.cut_segments = [s for s in manifest.cut_segments if s.cut_id not in del_set]

    n_utts = len(manifest.utterances)
    dur = float(manifest.source.duration_s or (manifest.utterances[-1].end_s if manifest.utterances else 0.0))
    if req.segments:
        rms, hop_s = _load_audio_envelope(store)
        by_id = {s.cut_id: s for s in manifest.cut_segments}
        for upd in req.segments:
            seg = by_id.get(upd.cut_id)
            if not seg:
                continue
            if upd.enabled is not None:
                seg.enabled = upd.enabled
            if upd.kind in ("ad", "political_sensitive"):
                seg.kind = upd.kind  # type: ignore[assignment]
            if upd.severity in ("high", "medium", "low"):
                seg.severity = upd.severity  # type: ignore[assignment]
            if upd.action in VALID_SEGMENT_ACTIONS:
                seg.action = upd.action  # type: ignore[assignment]
            if upd.sensitive_terms_zh is not None:
                seg.sensitive_terms_zh = [str(x).strip() for x in upd.sensitive_terms_zh if str(x).strip()]
            if upd.sensitive_terms_en is not None:
                seg.sensitive_terms_en = [str(x).strip() for x in upd.sensitive_terms_en if str(x).strip()]
            if upd.precise_terms_zh is not None:
                seg.precise_terms_zh = [str(x).strip() for x in upd.precise_terms_zh if str(x).strip()]
                seg.precise_terms_extracted = True
            if upd.precise_terms_en is not None:
                seg.precise_terms_en = [str(x).strip() for x in upd.precise_terms_en if str(x).strip()]
                seg.precise_terms_extracted = True
            if upd.reason is not None:
                seg.reason = upd.reason.strip()
            utt_bounds_changed = False
            if n_utts > 0 and upd.start_utt is not None:
                seg.start_utt = max(0, min(upd.start_utt, n_utts - 1))
                utt_bounds_changed = True
            if n_utts > 0 and upd.end_utt is not None:
                base_su = seg.start_utt if seg.start_utt is not None else 0
                seg.end_utt = max(base_su, min(upd.end_utt, n_utts - 1))
                utt_bounds_changed = True
            if utt_bounds_changed and seg.start_utt is not None and seg.end_utt is not None:
                s_t, e_t, _, _, _ = snap_bounds_with_acoustic_guard(
                    start_utt=seg.start_utt,
                    end_utt=seg.end_utt,
                    utterances=manifest.utterances,
                    rms=rms,
                    hop_s=hop_s,
                    video_duration=dur,
                    cfg=cfg,
                )
                seg.start_s = s_t
                seg.end_s = e_t
                seg.quote = " ".join(
                    t
                    for t in (
                        (manifest.utterances[i].zh or manifest.utterances[i].en).strip()
                        for i in range(seg.start_utt, seg.end_utt + 1)
                    )
                    if t
                )
            else:
                if upd.start_s is not None:
                    seg.start_s = round(max(0.0, float(upd.start_s)), 3)
                if upd.end_s is not None:
                    seg.end_s = round(min(dur if dur > 0 else float(upd.end_s), max(seg.start_s + 0.2, float(upd.end_s))), 3)
                if n_utts > 0 and (upd.start_s is not None or upd.end_s is not None) and seg.detector != "visual_ocr":
                    seg.quote = " ".join(
                        t
                        for t in (
                            (u.zh or u.en).strip()
                            for u in manifest.utterances
                            if u.end_s > seg.start_s and u.start_s < seg.end_s
                        )
                        if t
                    )

    added_kind: str | None = None
    if req.add_segment is not None:
        ns = max(0.0, float(req.add_segment.start_s))
        ne = min(dur if dur > 0 else float(req.add_segment.end_s), max(ns + 0.5, float(req.add_segment.end_s)))
        su = next((u.id for u in manifest.utterances if u.end_s > ns), None)
        eu = next((u.id for u in reversed(manifest.utterances) if u.start_s < ne), None)
        if su is not None and eu is not None and eu < su:
            su, eu = None, None
        quote = ""
        if su is not None and eu is not None:
            quote = " ".join(
                t
                for t in (
                    (manifest.utterances[i].zh or manifest.utterances[i].en).strip()
                    for i in range(su, eu + 1)
                )
                if t
            )
        kind_val = req.add_segment.kind if req.add_segment.kind in ("ad", "political_sensitive") else "political_sensitive"
        added_kind = kind_val
        manifest.cut_segments.append(
            CutSegment(
                cut_id=f"cut_m_{uuid.uuid4().hex[:6]}",
                kind=kind_val,  # type: ignore[arg-type]
                subtype="manual",
                enabled=True,
                detector="manual",
                start_utt=su,
                end_utt=eu,
                start_s=round(ns, 3),
                end_s=round(ne, 3),
                quote=quote,
                reason=req.add_segment.reason.strip() or "人工手动屏蔽区间",
                severity="high",
            )
        )
        manifest.cut_segments.sort(key=lambda x: (x.start_s, x.end_s))

    has_ads = any(s.kind == "ad" for s in manifest.cut_segments)
    has_pol = any(
        s.kind == "political_sensitive" and segment_matches_sensitivity(s, cc.sensitivity, cfg)
        for s in manifest.cut_segments
    )
    if added_kind == "ad":
        cc.cut_ads = True
        manifest.tasks.remove_ads = True
    elif added_kind == "political_sensitive":
        cc.cut_political_sensitive = True
        manifest.tasks.desensitize = True
    if req.cut_ads is not None:
        cc.cut_ads = bool(req.cut_ads) and has_ads
    if req.cut_political_sensitive is not None:
        cc.cut_political_sensitive = bool(req.cut_political_sensitive) and has_pol
    elif cc.sensitivity != prev_sens:
        if not has_pol:
            cc.cut_political_sensitive = False
        elif not prev_has_pol and has_pol:
            cc.cut_political_sensitive = True
    if not has_ads:
        cc.cut_ads = False
    if not has_pol or getattr(cc, "desensitize_scope", "full_video") != "full_video":
        cc.cut_political_sensitive = False
    elif scope_changed and getattr(cc, "desensitize_scope", "full_video") == "full_video":
        _, pol_scanned = get_scan_coverage(manifest)
        if pol_scanned and manifest.tasks.desensitize:
            cc.cut_political_sensitive = True
            cc.enabled = True
    if not has_active_clean_cut_work(manifest, cfg):
        cc.enabled = False

    if title_changed or cover_title_changed:
        _sync_target_publish_draft_titles(
            cc,
            title_changed=title_changed,
            cover_title_changed=cover_title_changed,
            new_title=cc.title,
            new_cover_title=cc.cover_title,
        )
    sync_all_render_hashes(manifest, cfg=cfg)
    if only_title_fields and was_up_to_date:
        cc.last_rendered_hash = cc.render_hash
    store.save(manifest)
    if (cover_title_changed or (title_changed and not cc.cover_title)) and cc.cover_file:
        refresh_single_cover(manifest, store, cfg, "clean_cut")
        manifest = store.load()
    store.append_receipt(
        run_id=f"human_{uuid.uuid4().hex[:6]}",
        stage="human_edit",
        actor="human",
        action="edit_clean_cut",
        summary=f"人工更新全片净版设置（启用:{cc.enabled}，广告:{cc.cut_ads}，政敏:{cc.cut_political_sensitive}，同步切片:{cc.apply_to_clips}，分段 {len(manifest.cut_segments)} 处）",
    )
    substitute_block_reasons = {
        s.cut_id: reason
        for s in manifest.cut_segments
        if s.kind == "political_sensitive"
        and (reason := get_substitute_block_reason(s, manifest, cfg))
    }
    effective_term_subs = [
        r.model_dump() for r in get_effective_term_substitutions(manifest, cfg, enabled_only=False)
    ]
    return {
        "manifest": manifest.model_dump(),
        "substitute_block_reasons": substitute_block_reasons,
        "effective_term_substitutions": effective_term_subs,
    }



@app.post("/api/projects/{project_id}/clean-cut/suggest-title")
def suggest_clean_cut_title_endpoint(project_id: str):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    store.save_undo_snapshot(manifest, "AI 提炼全片净版标题")
    distilled = distill_clean_cut_title(
        manifest,
        store,
        cfg,
        run_id=f"cctitle_{uuid.uuid4().hex[:6]}",
    )
    _sync_target_publish_draft_titles(
        manifest.clean_cut,
        title_changed=True,
        cover_title_changed=False,
        new_title=manifest.clean_cut.title,
        new_cover_title=manifest.clean_cut.cover_title,
    )
    store.save(manifest)
    if manifest.clean_cut.cover_file and not manifest.clean_cut.cover_title:
        refresh_single_cover(manifest, store, cfg, "clean_cut")
        manifest = store.load()
    return {"manifest": manifest.model_dump(), "title": distilled}


@app.post("/api/projects/{project_id}/clean-cut/render")
def render_clean_cut_endpoint(project_id: str, force: bool = False):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest_chk = store.load()
    if not has_active_clean_cut_work(manifest_chk, cfg):
        if manifest_chk.clean_cut.enabled:
            manifest_chk.clean_cut.enabled = False
            sync_all_render_hashes(manifest_chk, cfg=cfg)
            store.save(manifest_chk)
        raise HTTPException(status_code=400, detail="当前没有任何需要剪切、脱敏、统一替换、画面裁剪或遮蔽的内容，无需输出全片净版")
    return _launch_target_render_job(
        project_id,
        store,
        "clean",
        "全片净版",
        lambda m: render_clean_cut_and_cover(m, store, cfg, force=force),
    )


@app.post("/api/projects/{project_id}/clean-cut/extract-precise-terms")
def extract_precise_terms_endpoint(project_id: str, req: ExtractPreciseTermsRequest):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    store.save_undo_snapshot(manifest, "AI 提取精准脱敏关键词")
    try:
        updated_manifest, updated_count = extract_precise_terms_for_segments(
            manifest,
            store,
            cfg,
            run_id=f"precise_{uuid.uuid4().hex[:6]}",
            cut_ids=req.cut_ids,
            force=req.force,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"提取精准关键词失败: {exc}")
    return {"manifest": updated_manifest.model_dump(), "updated_count": updated_count}



@app.post("/api/projects/{project_id}/covers/refresh")
def api_refresh_cover(project_id: str, req: RefreshCoverRequest):
    store = _get_store(project_id)
    manifest = store.load()
    cfg = load_editorial_config()
    out_p = refresh_single_cover(manifest, store, cfg, req.target)
    if out_p is None:
        raise HTTPException(status_code=400, detail=f"无法刷新封面: {req.target}")
    manifest = store.load()
    return {"refreshed": str(out_p), "manifest": manifest.model_dump()}


@app.get("/api/publish/status")
def api_publish_status():
    return {"platforms": get_platforms_status()}


@app.get("/api/publish/wechat/collections")
def api_publish_wechat_collections(refresh: bool = False):
    return get_wechat_collections(refresh=refresh)


@app.post("/api/publish/login/{platform}")
def api_publish_login(platform: str):
    try:
        return launch_platform_login(platform)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/projects/{project_id}/publish")
def api_publish_project(project_id: str, req: PublishRequest):
    store = _get_store(project_id)
    if not req.platforms:
        raise HTTPException(status_code=400, detail="请至少选择一个发布平台")
    manifest_chk = store.load()
    try:
        vpath, def_title, _, _, _, _ = _default_target_metadata(manifest_chk, req.target)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if vpath is None or not vpath.exists():
        raise HTTPException(status_code=400, detail="目标视频尚未渲染，请先执行渲染后再发布")

    eff_title = (req.title or "").strip() or def_title
    saved_draft = _get_target_publish_draft(manifest_chk, req.target)
    if req.wechat_title is not None:
        eff_wechat_title = req.wechat_title.strip()
    elif "wechat" in req.platforms:
        eff_wechat_title = (
            saved_draft.wechat_title.strip()
            if (
                saved_draft
                and saved_draft.wechat_title.strip()
                and (
                    not (req.title or "").strip()
                    or (req.title or "").strip() == (saved_draft.title or "").strip()
                )
            )
            else eff_title
        )
    else:
        eff_wechat_title = ""

    title_errors = validate_publish_titles(
        req.platforms,
        title=eff_title,
        wechat_title=eff_wechat_title,
    )
    if title_errors:
        raise HTTPException(status_code=400, detail="；".join(title_errors))

    job_id = f"pub_{uuid.uuid4().hex[:8]}"
    col_str = (req.collection or "").strip()
    token = _start_publish_job_entry(
        project_id,
        job_id,
        kind="single",
        targets=[req.target],
        platforms=req.platforms,
        collection=col_str,
    )

    def _worker():
        try:
            publish_to_platforms(
                store=store,
                target=req.target,
                platforms=req.platforms,
                title=req.title,
                wechat_title=req.wechat_title,
                cover_title=req.cover_title,
                desc=req.desc,
                tags=req.tags,
                is_public=req.is_public,
                collection=req.collection,
                tid=req.tid,
                ui_schema=req.ui_schema,
                force_reupload=req.force_reupload,
                cancel_token=token,
            )
            _finish_publish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_publish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_publish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "job_id": job_id, "target": req.target, "platforms": req.platforms}


@app.post("/api/projects/{project_id}/publish/shorten-wechat-title")
def shorten_wechat_title_endpoint(project_id: str, req: ShortenWechatTitleRequest):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    short_title, source = distill_wechat_short_title(
        req.title,
        manifest=manifest,
        target=req.target or "",
        cfg=cfg,
    )
    return {
        "wechat_title": short_title,
        "source": source,
        "length": len(short_title),
    }


@app.post("/api/projects/{project_id}/publish/suggest-desc")
def suggest_publish_desc_endpoint(project_id: str, req: SuggestPublishDescRequest):
    store = _get_store(project_id)
    cfg = load_editorial_config()
    manifest = store.load()
    target = str(req.target or "").strip()
    if target not in ("clean_cut", "remix", "compilation") and not any(c.clip_id == target for c in manifest.clips):
        raise HTTPException(status_code=404, detail=f"未找到发布目标: {req.target}")
    store.save_undo_snapshot(manifest, f"AI 提炼 {target} 发布简介")
    distilled = distill_target_publish_description(
        manifest,
        store,
        cfg,
        target,
        run_id=f"pubdesc_{uuid.uuid4().hex[:6]}",
    )
    return {"manifest": manifest.model_dump(), "desc": distilled}


def _resolve_batch_target_info(
    manifest: ProjectManifest,
    tid: str,
    clip_by_id: dict[str, ClipItem],
) -> tuple[str, str | None, list[PublishRecord], PublishDraft | None, str] | None:
    if tid == "remix":
        rmx = manifest.remix
        fallback_t = (rmx.title or manifest.metadata.original_theme_zh or rmx.cover_title or "高光混剪").strip()
        return ("AI混剪", rmx.output_file, rmx.publish_records, rmx.publish_draft, fallback_t)
    if tid == "compilation":
        cmp = manifest.compilation
        fallback_t = (cmp.title or manifest.metadata.original_theme_zh or cmp.cover_title or "切片精选集").strip()
        return ("精选集", cmp.output_file, cmp.publish_records, cmp.publish_draft, fallback_t)
    if tid == "clean_cut":
        cc = manifest.clean_cut
        fallback_t = (
            cc.title
            or cc.cover_title
            or f"{manifest.metadata.original_theme_zh or manifest.metadata.original_title or '全片'}（净版）"
        ).strip()
        return ("全片净版", cc.output_file, cc.publish_records, cc.publish_draft, fallback_t)
    clip = clip_by_id.get(tid)
    if clip is not None:
        fallback_t = (clip.title or clip.cover_title).strip()
        return (f"#{clip.index:02d}", clip.output_file, clip.publish_records, clip.publish_draft, fallback_t)
    return None


@app.post("/api/projects/{project_id}/publish/batch")
def api_publish_batch_project(project_id: str, req: BatchPublishRequest):
    store = _get_store(project_id)
    if not req.platforms:
        raise HTTPException(status_code=400, detail="请至少选择一个发布平台")

    manifest_chk = store.load()
    clip_by_id = {c.clip_id: c for c in manifest_chk.clips}
    if req.targets is not None:
        raw_targets = list(dict.fromkeys(str(t).strip() for t in req.targets if str(t).strip()))
        unknown = [t for t in raw_targets if _resolve_batch_target_info(manifest_chk, t, clip_by_id) is None]
        if unknown:
            raise HTTPException(status_code=400, detail=f"包含未知发布目标: {', '.join(unknown)}")
    else:
        raw_targets = []
        if (
            manifest_chk.remix.enabled
            and manifest_chk.remix.output_file
            and Path(manifest_chk.remix.output_file).exists()
        ):
            raw_targets.append("remix")
        if (
            manifest_chk.compilation.enabled
            and manifest_chk.compilation.output_file
            and Path(manifest_chk.compilation.output_file).exists()
        ):
            raw_targets.append("compilation")
        if (
            manifest_chk.clean_cut.enabled
            and manifest_chk.clean_cut.output_file
            and Path(manifest_chk.clean_cut.output_file).exists()
        ):
            raw_targets.append("clean_cut")
        raw_targets.extend(c.clip_id for c in manifest_chk.clips if c.enabled)

    if not raw_targets:
        raise HTTPException(status_code=400, detail="当前没有选中的目标可发布")

    skipped_unrendered: list[str] = []
    skipped_already_published: list[str] = []
    runnable_targets: list[str] = []
    for tid_str in raw_targets:
        info = _resolve_batch_target_info(manifest_chk, tid_str, clip_by_id)
        assert info is not None
        _, output_file, pub_records, _, _ = info
        vpath = Path(output_file) if output_file else None
        if vpath is None or not vpath.exists():
            skipped_unrendered.append(tid_str)
            continue
        if req.skip_already_published:
            done_plats = {r.platform for r in pub_records if r.status in ("published", "draft")}
            if all(p in done_plats for p in req.platforms):
                skipped_already_published.append(tid_str)
                continue
        runnable_targets.append(tid_str)

    if not runnable_targets:
        if skipped_unrendered and not skipped_already_published:
            raise HTTPException(status_code=400, detail="所选目标均尚未渲染，请先点击「渲染选中」生成成片")
        if skipped_already_published:
            raise HTTPException(status_code=400, detail="所选已渲染目标在目标平台均已存草稿或已发布（如需重传请取消「跳过已上传」）")
        raise HTTPException(status_code=400, detail="没有符合批量上传条件的已渲染目标")

    batch_title_errors: list[str] = []
    for tid_str in runnable_targets:
        info = _resolve_batch_target_info(manifest_chk, tid_str, clip_by_id)
        assert info is not None
        label, _, _, pub_draft, fallback_t = info
        eff_title = (
            pub_draft.title.strip()
            if pub_draft and pub_draft.title.strip()
            else fallback_t
        )
        saved_wx = (
            pub_draft.wechat_title.strip()
            if pub_draft and pub_draft.wechat_title
            else ""
        )
        if "bilibili" in req.platforms:
            if not eff_title:
                batch_title_errors.append(f"{label} B站标题不能为空")
            elif len(eff_title) > BILI_TITLE_MAX_CHARS:
                batch_title_errors.append(
                    f"{label} B站标题 {len(eff_title)} 字，超过 {BILI_TITLE_MAX_CHARS} 字上限"
                )
        if "wechat" in req.platforms and saved_wx and len(saved_wx) > WECHAT_TITLE_MAX_CHARS:
            batch_title_errors.append(
                f"{label} 视频号标题 {len(saved_wx)} 字，超过 {WECHAT_TITLE_MAX_CHARS} 字上限"
            )
        if "xiaohongshu" in req.platforms:
            if not eff_title:
                batch_title_errors.append(f"{label} 小红书标题不能为空")
            elif len(eff_title) > XHS_TITLE_MAX_CHARS:
                batch_title_errors.append(
                    f"{label} 小红书标题 {len(eff_title)} 字，超过 {XHS_TITLE_MAX_CHARS} 字上限"
                )
    if batch_title_errors:
        raise HTTPException(status_code=400, detail="；".join(batch_title_errors))

    job_id = f"pubbatch_{uuid.uuid4().hex[:8]}"
    col_str = (req.collection or "").strip()
    token = _start_publish_job_entry(
        project_id,
        job_id,
        kind="batch",
        targets=runnable_targets,
        platforms=req.platforms,
        collection=col_str,
    )

    def _on_progress(prog: dict[str, Any]) -> None:
        _update_publish_job_entry(
            project_id,
            job_id,
            current_target=prog.get("current_target"),
            completed_targets=prog.get("completed_targets", []),
            failed_targets=prog.get("failed_targets", []),
            skipped_targets=prog.get("skipped_targets", []),
        )

    def _worker():
        try:
            res = publish_batch_targets(
                store=store,
                targets=runnable_targets,
                platforms=req.platforms,
                is_public=req.is_public,
                collection=col_str,
                skip_already_published=req.skip_already_published,
                force_reupload=bool(req.force_reupload or (not req.skip_already_published)),
                tid=req.tid,
                extra_tags=req.extra_tags,
                run_id=job_id,
                cancel_token=token,
                on_progress=_on_progress,
            )
            _update_publish_job_entry(
                project_id,
                job_id,
                completed_targets=res.get("completed_targets", []),
                failed_targets=res.get("failed_targets", []),
                skipped_targets=res.get("skipped_targets", []),
            )
            _finish_publish_job_entry(project_id, job_id, token)
        except JobCancelledError:
            _finish_publish_job_entry(project_id, job_id, token, cancelled=True, error=None)
        except Exception as exc:
            _finish_publish_job_entry(project_id, job_id, token, error=str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "started": True,
        "job_id": job_id,
        "targets": runnable_targets,
        "platforms": req.platforms,
        "collection": col_str,
        "skipped_unrendered": skipped_unrendered,
        "skipped_already_published": skipped_already_published,
    }


@app.post("/api/projects/{project_id}/publish/reupload-covers")
def api_reupload_covers(project_id: str, req: ReuploadCoversRequest):
    store = _get_store(project_id)
    with _JOBS_LOCK:
        if _ACTIVE_JOBS.get(project_id, {}).get("running"):
            raise HTTPException(status_code=409, detail="当前有规划或渲染任务正在运行，请先等待完成")
    if _has_running_publish_for_target(project_id, req.target):
        raise HTTPException(status_code=409, detail="该条目正在发布中，请先等待完成后再重传封面")
    try:
        res = reupload_covers_to_platforms(
            store=store,
            target=req.target,
            platforms=req.platforms,
            cover_title=req.cover_title,
        )
        return {"ok": True, **res}
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/projects/{project_id}/publish/reset")
def api_reset_publish_records(project_id: str, req: ResetPublishRequest):
    store = _get_store(project_id)
    with _JOBS_LOCK:
        if _ACTIVE_JOBS.get(project_id, {}).get("running"):
            raise HTTPException(status_code=409, detail="当前有规划或渲染任务正在运行，请先中止后再复位发布状态")
    if _has_running_publish_for_target(project_id, req.target):
        raise HTTPException(status_code=409, detail="该条目正在发布中，请先中止后再复位发布状态")
    eff_only_errors = req.only_errors if req.only_errors is not None else (req.platform is None)
    try:
        manifest, removed = reset_publish_records(
            store,
            req.target,
            platform=req.platform,
            only_errors=eff_only_errors,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"manifest": manifest.model_dump(), "removed": removed}


@app.post("/api/projects/{project_id}/open-output")
def open_output_folder(project_id: str):
    store = _get_store(project_id)
    manifest = store.load()
    out_dir = Path(manifest.source.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["open", str(out_dir)], check=False)
    return {"opened": str(out_dir)}


@app.post("/api/projects/{project_id}/undo")
def undo_edit(project_id: str):
    store = _get_store(project_id)
    res = store.undo_last(f"undo_{uuid.uuid4().hex[:6]}")
    if res is None:
        raise HTTPException(status_code=400, detail="没有可撤销的人工修改记录")
    manifest, snap = res
    return {"restored": snap.get("label"), "manifest": manifest.model_dump()}


@app.get("/api/projects/{project_id}/receipts")
def get_receipts(project_id: str, stage: str | None = Query(None), limit: int = Query(200)):
    store = _get_store(project_id)
    receipts = store.list_receipts(stage=stage, limit=limit)
    logs = store.read_logs(tail=150)
    return {
        "receipts": [r.model_dump() for r in reversed(receipts)],
        "pipeline_log": logs,
    }


def _stream_file_range(file_path: Path, request: Request, download: bool = False):
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"媒体文件不存在: {file_path.name}")
    file_size = file_path.stat().st_size
    content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    range_header = request.headers.get("range")
    headers = {}
    if download:
        ascii_name = file_path.name.encode("ascii", "ignore").decode("ascii") or "download"
        headers["Content-Disposition"] = (
            f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(file_path.name)}"
        )

    if not range_header:
        return FileResponse(str(file_path), media_type=content_type, headers=headers)

    try:
        units, rng = range_header.split("=", 1)
        start_s, end_s = rng.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
    except Exception:
        start, end = 0, file_size - 1

    start = max(0, min(start, file_size - 1))
    end = max(start, min(end, file_size - 1))
    chunk_size = end - start + 1

    def iterfile():
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                buf = f.read(min(1024 * 256, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
        **headers,
    }
    return StreamingResponse(iterfile(), status_code=206, headers=headers, media_type=content_type)


@app.get("/api/projects/{project_id}/media/{kind}")
def stream_media(
    project_id: str,
    kind: str,
    request: Request,
    clip_id: str | None = Query(None),
    download: bool = Query(False),
):
    store = _get_store(project_id)
    manifest = store.load()
    if kind == "source":
        return _stream_file_range(Path(manifest.source.render_video), request, download=download)
    if kind == "remix":
        if not manifest.remix.output_file:
            raise HTTPException(status_code=404, detail="Remix 尚未渲染")
        return _stream_file_range(Path(manifest.remix.output_file), request, download=download)
    if kind == "clip":
        c = next((x for x in manifest.clips if x.clip_id == clip_id), None)
        if not c or not c.output_file:
            raise HTTPException(status_code=404, detail="该切片尚未渲染")
        return _stream_file_range(Path(c.output_file), request, download=download)
    if kind == "cover":
        c = next((x for x in manifest.clips if x.clip_id == clip_id), None)
        if not c or not c.cover_file:
            raise HTTPException(status_code=404, detail="封面不存在")
        return FileResponse(c.cover_file, media_type="image/jpeg")
    if kind == "remix_cover":
        if not manifest.remix.cover_file:
            raise HTTPException(status_code=404, detail="混剪封面不存在")
        return FileResponse(manifest.remix.cover_file, media_type="image/jpeg")
    if kind == "compilation":
        if not manifest.compilation.output_file:
            raise HTTPException(status_code=404, detail="精选集尚未渲染")
        return _stream_file_range(Path(manifest.compilation.output_file), request, download=download)
    if kind == "compilation_cover":
        if not manifest.compilation.cover_file:
            raise HTTPException(status_code=404, detail="精选集封面不存在")
        return FileResponse(manifest.compilation.cover_file, media_type="image/jpeg")
    if kind == "clean_cut":
        if not manifest.clean_cut.output_file:
            raise HTTPException(status_code=404, detail="全片净版尚未渲染")
        return _stream_file_range(Path(manifest.clean_cut.output_file), request, download=download)
    if kind == "clean_cut_cover":
        if not manifest.clean_cut.cover_file:
            raise HTTPException(status_code=404, detail="全片净版封面不存在")
        return FileResponse(manifest.clean_cut.cover_file, media_type="image/jpeg")
    raise HTTPException(status_code=400, detail=f"未知媒体类型: {kind}")


@app.get("/api/models")
def get_models():
    cfg = load_editorial_config()
    m = cfg.get("models", {})
    return {
        "catalog": MODEL_CATALOG,
        "selected": {
            "text_provider": m.get("text_provider", "dashscope"),
            "text_model": m.get("text_model", "qwen3.8-max"),
            "remix_model": m.get("remix_model") or m.get("text_model", "qwen3.8-max"),
            "multimodal_provider": m.get("multimodal_provider", "dashscope"),
            "multimodal_model": m.get("multimodal_model", "qwen3.5-omni-plus"),
        },
    }


@app.put("/api/models")
def update_models(req: UpdateModelsRequest):
    cfg = load_editorial_config()
    m = cfg.setdefault("models", {})
    if req.text_model:
        prov, mod = parse_provider_model(req.text_model, req.text_provider or m.get("text_provider", "dashscope"))
        m["text_provider"] = prov
        m["text_model"] = mod
        if req.remix_model is None:
            m["remix_model"] = ""
    elif req.text_provider:
        m["text_provider"] = req.text_provider
    if req.remix_model is not None:
        m["remix_model"] = req.remix_model.strip() or ""
    if req.multimodal_model:
        prov, mod = parse_provider_model(
            req.multimodal_model, req.multimodal_provider or m.get("multimodal_provider", "dashscope")
        )
        m["multimodal_provider"] = prov
        m["multimodal_model"] = mod
    elif req.multimodal_provider:
        m["multimodal_provider"] = req.multimodal_provider
    save_editorial_config(cfg)
    return {"saved": True, "selected": get_models()["selected"]}


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}****{value[-4:]}"


_LLM_PROVIDER_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    **{
        prov: (("api_key", "API Key"), ("base_url", "接口地址"))
        for prov in OPENAI_COMPATIBLE_PROVIDERS
    },
    "gemini": (("api_key", "API Key"), ("base_url", "接口地址")),
    "vertex": (("project", "项目 ID"), ("location", "区域"), ("sa_key_path", "服务账号密钥路径")),
}
_LLM_SECRET_FIELDS = {"api_key"}


def _llm_providers_view() -> dict[str, Any]:
    providers: dict[str, Any] = {}
    for prov, fields in _LLM_PROVIDER_FIELDS.items():
        view: dict[str, Any] = {}
        for field, _label in fields:
            if field == "api_key":
                value, source = resolve_llm_api_key(prov)
                view[field] = {"value": "", "masked": _mask_secret(value), "source": source}
            elif field == "base_url":
                value, source = resolve_llm_base_url(prov)
                view[field] = {"value": value, "masked": "", "source": source}
            else:
                value, source = resolve_llm_setting(f"{prov}_{field}")
                if not value and prov == "vertex" and field == "project":
                    value = _detect_adc_project() or ""
                    source = "本机 gcloud ADC" if value else ""
                view[field] = {"value": value, "masked": "", "source": source}
        providers[prov] = {"label": PROVIDER_LABELS.get(prov, prov), "fields": view}
    return {"providers": providers, "config_path": str(local_config_path())}


@app.get("/api/models/providers")
def get_llm_providers():
    return _llm_providers_view()


@app.put("/api/models/providers")
def put_llm_provider(req: UpdateLLMProviderRequest):
    prov = str(req.provider or "").strip().lower()
    if prov not in _LLM_PROVIDER_FIELDS:
        raise HTTPException(status_code=400, detail=f"不支持的提供商: {req.provider}")
    cfg = load_local_config()
    llm_cfg = cfg.setdefault("llm", {})
    if not isinstance(llm_cfg, dict):
        llm_cfg = {}
        cfg["llm"] = llm_cfg
    changed = False
    for field, _label in _LLM_PROVIDER_FIELDS[prov]:
        value = getattr(req, field)
        if value is None:
            continue
        value = value.strip()
        if value:
            llm_cfg[f"{prov}_{field}"] = value
        else:
            llm_cfg.pop(f"{prov}_{field}", None)
        changed = True
    if changed:
        save_local_config(cfg)
    return _llm_providers_view()


@app.post("/api/models/providers/test")
def test_llm_provider(req: TestLLMProviderRequest):
    from ..llm import ClipCutLLM

    prov = str(req.provider or "").strip().lower()
    if prov not in _LLM_PROVIDER_FIELDS:
        raise HTTPException(status_code=400, detail=f"不支持的提供商: {req.provider}")
    model = (req.model or "").strip()
    if not model:
        selected = get_models()["selected"]
        for spec in (
            f"{selected.get('text_provider', 'dashscope')}:{selected.get('text_model', '')}",
            f"{selected.get('multimodal_provider', 'dashscope')}:{selected.get('multimodal_model', '')}",
        ):
            p, m = parse_provider_model(str(spec or ""), "dashscope")
            if p == prov and m:
                model = m
                break
    if not model:
        for item in MODEL_CATALOG.get("text", []) + MODEL_CATALOG.get("multimodal", []):
            if item.get("provider") == prov and item.get("model"):
                model = str(item["model"])
                break
    if not model and prov in OPENAI_COMPATIBLE_PROVIDERS:
        defaults = OPENAI_COMPATIBLE_PROVIDERS[prov]["default_models"]
        model = defaults[0] if defaults else ""
    if not model:
        raise HTTPException(status_code=400, detail="请先填写要测试的模型 ID")
    try:
        return ClipCutLLM(load_editorial_config().get("models") or {}).test_connection(provider=prov, model=model)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/models/providers/{provider}/models")
def list_llm_provider_models(provider: str):
    from ..llm import ClipCutLLM

    prov = str(provider or "").strip().lower()
    if prov not in _LLM_PROVIDER_FIELDS:
        raise HTTPException(status_code=400, detail=f"不支持的提供商: {provider}")
    models, source = ClipCutLLM(load_editorial_config().get("models") or {}).list_models(prov)
    return {"provider": prov, "models": models, "source": source}


@app.get("/api/config/editorial")
def get_editorial_config():
    return {"raw_yaml": load_editorial_raw()}


@app.put("/api/config/editorial")
def put_editorial_config(req: UpdateEditorialRequest):
    try:
        parsed = save_editorial_raw(req.raw_yaml)
        return {"saved": True, "categories": len(parsed.get("hot_topics", {}).get("categories", []))}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"YAML 格式错误: {exc}")


@app.get("/api/config/content-filter")
def get_content_filter_config():
    cfg = load_editorial_config()
    cf = cfg.get("content_filter", {})
    default_sens = str(cf.get("sensitivity") or "strict").strip().lower()
    if default_sens not in ("strict", "balanced", "loose"):
        default_sens = "strict"
    default_action = str(cf.get("political_action") or "auto").strip().lower()
    if default_action not in VALID_POLITICAL_ACTIONS:
        default_action = "auto"
    return {
        "default_sensitivity": default_sens,
        "default_political_action": default_action,
        "default_global_replace_enabled": bool(cf.get("global_replace_enabled", False)),
        "term_substitutions": [r.model_dump() for r in get_default_term_substitutions(cfg)],
        "political_profiles": get_political_profiles(cfg),
    }


@app.put("/api/config/content-filter")
def put_content_filter_config(req: UpdateContentFilterConfigRequest):
    cfg = load_editorial_config()
    cf = cfg.setdefault("content_filter", {})

    if req.default_sensitivity is not None:
        def_sens = str(req.default_sensitivity or "strict").strip().lower()
        if def_sens not in ("strict", "balanced", "loose"):
            raise HTTPException(status_code=400, detail=f"未知政审默认标准: {req.default_sensitivity}")
        cf["sensitivity"] = def_sens

    if req.default_political_action is not None:
        def_action = str(req.default_political_action or "").strip().lower()
        if def_action not in VALID_POLITICAL_ACTIONS:
            raise HTTPException(status_code=400, detail=f"未知默认脱敏策略: {req.default_political_action}")
        cf["political_action"] = def_action

    if req.default_global_replace_enabled is not None:
        cf["global_replace_enabled"] = bool(req.default_global_replace_enabled)

    if req.term_substitutions is not None:
        normalized_subs = normalize_term_substitutions(req.term_substitutions)
        cf["term_substitutions"] = [r.model_dump() for r in normalized_subs]

    if req.political_profiles is not None:
        normalized: dict[str, dict[str, Any]] = {}
        for key in ("strict", "balanced", "loose"):
            prof = req.political_profiles.get(key)
            if prof is None:
                raise HTTPException(status_code=400, detail=f"缺少政审档位配置: {key}")
            trig = [s for s in VALID_SEVERITIES if s in {x.strip().lower() for x in prof.trigger_severities}]
            if not trig:
                raise HTTPException(status_code=400, detail=f"档位 {key} 至少须包含一个生效风险等级")
            clean_rules: list[dict[str, str]] = []
            seen_ids: set[str] = set()
            for idx, r in enumerate(prof.rules, 1):
                name = r.name.strip()
                desc = r.description.strip()
                if not name and not desc:
                    continue
                rid = (r.id or "").strip() or f"rule_{idx}"
                if rid in seen_ids:
                    rid = f"{rid}_{idx}"
                seen_ids.add(rid)
                sev = str(r.severity or "medium").strip().lower()
                if sev not in VALID_SEVERITIES:
                    raise HTTPException(status_code=400, detail=f"规则 {name or rid} 风险等级无效: {r.severity}")
                clean_rules.append(
                    {
                        "id": rid,
                        "name": name or rid,
                        "severity": sev,
                        "description": desc,
                    }
                )
            normalized[key] = {
                "label": prof.label.strip() or DEFAULT_POLITICAL_PROFILES[key]["label"],
                "description": prof.description.strip(),
                "trigger_severities": trig,
                "rules": clean_rules,
            }
        cf["political_profiles"] = normalized

    save_editorial_config(cfg)
    return {
        "saved": True,
        **get_content_filter_config(),
    }


@app.post("/api/config/content-filter/reset")
def reset_content_filter_config(req: ResetContentFilterConfigRequest):
    cfg = load_editorial_config()
    cf = cfg.setdefault("content_filter", {})
    profiles = get_political_profiles(cfg)
    if req.profile is not None:
        if req.profile not in ("strict", "balanced", "loose"):
            raise HTTPException(status_code=400, detail=f"未知政审档位: {req.profile}")
        profiles[req.profile] = copy.deepcopy(DEFAULT_POLITICAL_PROFILES[req.profile])
    else:
        profiles = copy.deepcopy(DEFAULT_POLITICAL_PROFILES)
        cf["sensitivity"] = "strict"
        cf["political_action"] = "auto"
        cf["global_replace_enabled"] = False
        cf["term_substitutions"] = copy.deepcopy(DEFAULT_TERM_SUBSTITUTIONS)
    cf["political_profiles"] = profiles
    save_editorial_config(cfg)
    return {
        "reset": True,
        **get_content_filter_config(),
    }


@app.get("/api/config/seam")
def get_seam_config():
    mode, secs = resolve_seam_settings(load_editorial_config())
    return {"seam_mode": mode, "seam_fade_ms": int(round(secs * 1000))}


@app.patch("/api/config/seam")
def patch_seam_config(req: PatchSeamConfigRequest):
    """多段拼接接缝的过渡方式，全局生效（切片剪接、全片净版共用同一条渲染链路）。"""
    cfg = load_editorial_config()
    b = cfg.setdefault("boundary", {})
    if req.seam_mode is not None:
        b["seam_mode"] = req.seam_mode
    if req.seam_fade_ms is not None:
        b["seam_fade_ms"] = min(1500.0, max(50.0, float(req.seam_fade_ms)))
    save_editorial_config(cfg)
    mode, secs = resolve_seam_settings(cfg)
    return {"saved": True, "seam_mode": mode, "seam_fade_ms": int(round(secs * 1000))}


@app.get("/api/config/navigation")
def get_navigation_config():
    from ..render.renderer import NAV_COLOR_PRESETS, resolve_navigation_settings

    cfg = load_editorial_config()
    settings = resolve_navigation_settings(cfg)
    return {
        **settings,
        "presets": [
            {"id": k, "label": v["label"], "hex": v["hex"]}
            for k, v in NAV_COLOR_PRESETS.items()
        ],
    }


@app.put("/api/config/navigation")
def put_navigation_config(req: UpdateNavigationConfigRequest):
    from ..render.renderer import NAV_COLOR_PRESETS, _normalize_hex_color

    cfg = load_editorial_config()
    nav = cfg.setdefault("navigation", {})
    valid_styles = ("top_nav", "both", "title_card")
    if req.style is not None:
        st = str(req.style).strip().lower()
        if st not in valid_styles:
            raise HTTPException(status_code=400, detail=f"未知导航模式: {req.style}")
        nav["style"] = st
        if req.remix_style is None:
            nav["remix_style"] = st
        if req.compilation_style is None:
            nav["compilation_style"] = st
    if req.remix_style is not None:
        rst = str(req.remix_style).strip().lower()
        if rst not in valid_styles:
            raise HTTPException(status_code=400, detail=f"未知混剪导航模式: {req.remix_style}")
        nav["remix_style"] = rst
    if req.compilation_style is not None:
        cst = str(req.compilation_style).strip().lower()
        if cst not in valid_styles:
            raise HTTPException(status_code=400, detail=f"未知精选集导航模式: {req.compilation_style}")
        nav["compilation_style"] = cst
    if req.screen_layout is not None:
        sl = str(req.screen_layout).strip().lower()
        if sl not in ("portrait", "landscape"):
            raise HTTPException(status_code=400, detail=f"未知屏幕布局: {req.screen_layout}")
        nav["screen_layout"] = sl
    if req.color_scheme is not None:
        sc = str(req.color_scheme).strip().lower()
        if sc not in NAV_COLOR_PRESETS and sc != "custom":
            raise HTTPException(status_code=400, detail=f"未知导航色系: {req.color_scheme}")
        nav["color_scheme"] = sc
    if req.custom_accent is not None:
        norm = _normalize_hex_color(req.custom_accent)
        if not norm:
            raise HTTPException(status_code=400, detail=f"自定义颜色格式无效（需 #RRGGBB）: {req.custom_accent}")
        nav["custom_accent"] = norm
    if req.progress_bar is not None:
        pb = str(req.progress_bar).strip().lower()
        if pb not in ("off", "segment", "global"):
            raise HTTPException(status_code=400, detail=f"未知进度条模式: {req.progress_bar}")
        nav["progress_bar"] = pb
    save_editorial_config(cfg)
    return {
        "saved": True,
        **get_navigation_config(),
    }


# Serve compiled React SPA if present
WEB_DIST = PROJECT_ROOT / "web" / "dist"
if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="web")
