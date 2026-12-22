from __future__ import annotations

from datetime import datetime
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from ..adapters.ingest import ingest_source, resolve_work_dir, sha256_file
from ..cancel import JobCancelToken, JobCancelledError, check_cancelled, use_cancel_token
from ..config import load_editorial_config
from ..llm import parse_provider_model
from ..models import ClipPlanConfig, ProjectManifest, StageStatus, TaskSelection, utc_now_iso
from ..receipts import ProjectStore
from ..render.renderer import run_render_stage
from .analyze import run_analyze_stage
from .content_filter import get_scan_coverage, is_full_video_desensitized, scan_cut_segments
from .signals import run_signals_stage
from .verify_and_plan import plan_remix_from_clips, run_verify_and_plan_stage

ALL_STAGES = ["ingest", "signals", "scan_cuts", "analyze", "verify_and_plan", "render"]

CLIP_RENDER_TARGETS = ["clips", "remix", "compilation"]
CLEAN_CUT_RENDER_TARGETS = ["clean_cut"]


def resolve_task_stages(
    tasks: TaskSelection,
    *,
    include_render: bool = False,
    has_subtitles: bool = True,
    desensitize_scope: str = "full_video",
) -> tuple[list[str], list[str]]:
    """Map the parallel task selection onto pipeline stages and render targets.

    脱敏 / 去广告 only need the compliance scan plus a clean-cut render, so a project
    can skip clip analysis entirely. 按切片脱敏模式下不自动跑全片脱敏扫描，而在选片阶段后针对选定切片执行。
    """
    needs_scan = bool(tasks.remove_ads or (tasks.desensitize and desensitize_scope == "full_video"))
    wants_clips = bool(tasks.clip and has_subtitles)
    stages: list[str] = []
    if has_subtitles and (needs_scan or wants_clips):
        stages.append("signals")
    if needs_scan and has_subtitles:
        stages.append("scan_cuts")
    if wants_clips:
        stages.extend(["analyze", "verify_and_plan"])

    render_targets: list[str] = []
    if wants_clips:
        render_targets.extend(CLIP_RENDER_TARGETS)
    if needs_scan:
        render_targets.extend(CLEAN_CUT_RENDER_TARGETS)
    if include_render and (needs_scan or wants_clips):
        stages.append("render")
    return stages, render_targets


def resolve_scan_flags(manifest: ProjectManifest) -> tuple[bool, bool]:
    """Return (scan_ads, scan_political) implied by the project's task selection and desensitize scope."""
    tasks = getattr(manifest, "tasks", None) or TaskSelection()
    scope = str(getattr(manifest.clean_cut, "desensitize_scope", "full_video") or "full_video")
    return bool(tasks.remove_ads), bool(tasks.desensitize and scope == "full_video")


def resolve_pending_task_stages(
    manifest: ProjectManifest,
    *,
    include_render: bool = False,
    has_subtitles: bool | None = None,
) -> tuple[list[str], list[str], bool | None, bool | None]:
    """Resolve only the missing pipeline stages and scan flags needed for manifest.tasks."""
    tasks = getattr(manifest, "tasks", None) or TaskSelection()
    subs_ok = bool(manifest.utterances) if has_subtitles is None else bool(has_subtitles)
    scope = str(getattr(manifest.clean_cut, "desensitize_scope", "full_video") or "full_video")
    ads_scanned, pol_scanned = get_scan_coverage(manifest)
    need_ads = bool(tasks.remove_ads and subs_ok and not ads_scanned)
    need_pol = bool(tasks.desensitize and scope == "full_video" and subs_ok and not pol_scanned)
    need_scan = need_ads or need_pol

    an_st = manifest.stages.get("analyze")
    vp_st = manifest.stages.get("verify_and_plan")
    clip_done = bool(an_st and an_st.status == "completed" and vp_st and vp_st.status == "completed")
    need_clip = bool(tasks.clip and subs_ok and not clip_done)

    sig_st = manifest.stages.get("signals")
    signals_done = bool(sig_st and sig_st.status == "completed")

    stages: list[str] = []
    if (need_scan or need_clip) and not signals_done:
        stages.append("signals")
    if need_scan:
        stages.append("scan_cuts")
    if need_clip:
        stages.extend(["analyze", "verify_and_plan"])

    _, render_targets = resolve_task_stages(
        tasks,
        include_render=include_render,
        has_subtitles=subs_ok,
        desensitize_scope=scope,
    )
    if include_render and render_targets:
        stages.append("render")

    return (
        stages,
        render_targets,
        need_ads if need_scan else None,
        need_pol if need_scan else None,
    )


DELIVERABLE_DOC_NAMES = {
    "clips_index.md",
    "clips_detail.md",
    "remix_script.md",
    "baocut_export_plan.json",
}
RENDERED_VIDEO_EXTS = {".mp4", ".mov", ".mkv"}
RENDERED_COVER_EXTS = {".jpg", ".jpeg", ".png"}


def find_existing_plan(
    video_path: str | Path,
    *,
    subtitle_path: str | Path | None = None,
    expected_title: str | None = None,
    tasks: TaskSelection | None = None,
    clip_mode: str | None = None,
    target_speakers: list[str] | None = None,
    topic_query: str | None = None,
) -> ProjectManifest | None:
    """Return a completed planning manifest for this exact media, subtitle, and task selection."""
    from ..receipts import ProjectStore

    vpath = Path(video_path).expanduser().resolve()
    work_dir = resolve_work_dir(vpath)
    manifest_path = work_dir / "project.json"
    if not manifest_path.exists():
        return None
    store = ProjectStore(work_dir)
    try:
        manifest = store.load()
    except Exception:
        return None

    if Path(manifest.source.render_video).expanduser().resolve() != vpath:
        return None
    if expected_title and manifest.metadata.original_title != expected_title.strip():
        return None
    if clip_mode is not None and getattr(manifest.clip_plan, "mode", "ai_auto") != clip_mode:
        return None
    if target_speakers is not None:
        want_spk = [s.strip().lower() for s in target_speakers if s.strip()]
        have_spk = [s.strip().lower() for s in (getattr(manifest.clip_plan, "target_speakers", None) or []) if s.strip()]
        if want_spk != have_spk:
            return None
    if topic_query is not None:
        want_tq = topic_query.strip().lower()
        have_tq = str(getattr(manifest.clip_plan, "topic_query", "") or "").strip().lower()
        if want_tq != have_tq:
            return None

    if tasks is None:
        required_stages = ("signals", "analyze", "verify_and_plan")
        for stage_name in required_stages:
            status = manifest.stages.get(stage_name)
            if not status or status.status != "completed":
                return None
        if not manifest.topic_map:
            return None
        if not (manifest.clips or manifest.remix.items):
            return None
    else:
        if tasks.is_empty:
            return None
        sig_status = manifest.stages.get("signals")
        if not sig_status or sig_status.status != "completed":
            return None
        if tasks.clip:
            for stage_name in ("analyze", "verify_and_plan"):
                status = manifest.stages.get(stage_name)
                if not status or status.status != "completed":
                    return None
            if not manifest.topic_map:
                return None
            if not (manifest.clips or manifest.remix.items):
                return None
        scope = str(getattr(manifest.clean_cut, "desensitize_scope", "full_video") or "full_video")
        if tasks.remove_ads or (tasks.desensitize and scope == "full_video"):
            scan_status = manifest.stages.get("scan_cuts")
            if not scan_status or scan_status.status != "completed":
                return None
            ads_scanned, pol_scanned = get_scan_coverage(manifest)
            if tasks.remove_ads and not ads_scanned:
                return None
            if tasks.desensitize and scope == "full_video" and not pol_scanned:
                return None

    if not manifest.source.subtitle_path:
        return None
    manifest_subtitle = Path(manifest.source.subtitle_path).expanduser().resolve()
    if not manifest_subtitle.exists():
        return None

    if not manifest.source.subtitle_sha256:
        # Projects created before the hash field was introduced can be migrated
        # only when the subtitle was not modified after analyze completed.
        planned_at = (
            manifest.stages["analyze"].finished_at
            or manifest.stages["scan_cuts"].finished_at
            or manifest.updated_at
        )
        try:
            planned_timestamp = datetime.fromisoformat(planned_at).timestamp()
        except (TypeError, ValueError):
            return None
        if manifest_subtitle.stat().st_mtime > planned_timestamp:
            return None
        manifest.source.subtitle_sha256 = sha256_file(manifest_subtitle)
        store.save(manifest)
    elif sha256_file(manifest_subtitle) != manifest.source.subtitle_sha256:
        return None

    if subtitle_path:
        current_subtitle = Path(subtitle_path).expanduser().resolve()
        if manifest_subtitle != current_subtitle:
            return None
    return manifest


def _apply_model_overrides(
    cfg: dict[str, Any],
    text_model: str | None = None,
    multimodal_model: str | None = None,
) -> dict[str, Any]:
    m_cfg = cfg.setdefault("models", {})
    if text_model:
        prov, mod = parse_provider_model(text_model, m_cfg.get("text_provider", "dashscope"))
        m_cfg["text_provider"] = prov
        m_cfg["text_model"] = mod
        m_cfg["remix_model"] = mod
    if multimodal_model:
        prov, mod = parse_provider_model(multimodal_model, m_cfg.get("multimodal_provider", "dashscope"))
        m_cfg["multimodal_provider"] = prov
        m_cfg["multimodal_model"] = mod
    return cfg


def _mark_stage(manifest: ProjectManifest, store: ProjectStore, stage: str, status: str, message: str = "", elapsed_ms: int = 0, error: str | None = None) -> None:
    st = manifest.stages.get(stage, StageStatus())
    st.status = status  # type: ignore[arg-type]
    if status == "running":
        st.started_at = utc_now_iso()
        st.error = None
    elif status in ("completed", "error"):
        st.finished_at = utc_now_iso()
        st.elapsed_ms = elapsed_ms
        st.error = error
    st.message = message
    manifest.stages[stage] = st
    store.save(manifest)


def run_pipeline(
    *,
    video_path: str | Path,
    subtitle_path: str | Path | None = None,
    info_json_path: str | Path | None = None,
    source_url: str | None = None,
    manual_title: str | None = None,
    manual_description: str | None = None,
    stages: list[str] | None = None,
    config_path: Path | None = None,
    force_render: bool = False,
    fetch_online: bool = True,
    text_model: str | None = None,
    multimodal_model: str | None = None,
    tasks: TaskSelection | None = None,
    clip_plan: ClipPlanConfig | None = None,
    political_action: str | None = None,
    global_replace_enabled: bool | None = None,
    desensitize_scope: str | None = None,
    desensitize_clip_ids: list[str] | None = None,
) -> tuple[ProjectManifest, ProjectStore]:
    cfg = _apply_model_overrides(load_editorial_config(config_path), text_model, multimodal_model)
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    target_stages = list(stages) if stages else list(ALL_STAGES)

    # Stage 1: ingest (always needed to locate/load manifest)
    t_ing = time.monotonic()
    manifest, store = ingest_source(
        video_path=video_path,
        subtitle_path=subtitle_path,
        info_json_path=info_json_path,
        source_url=source_url,
        manual_title=manual_title,
        manual_description=manual_description,
        fetch_online=fetch_online,
        run_id=run_id,
    )
    if tasks is not None:
        manifest.tasks = tasks.model_copy(deep=True)
    if clip_plan is not None:
        manifest.clip_plan = clip_plan.model_copy(deep=True)
    if political_action in ("auto", "delete", "mask", "precise_mask", "substitute"):
        manifest.clean_cut.political_action = political_action  # type: ignore[assignment]
    if desensitize_scope in ("full_video", "clips"):
        manifest.clean_cut.desensitize_scope = desensitize_scope  # type: ignore[assignment]
    if global_replace_enabled is not None:
        manifest.clean_cut.global_replace_enabled = bool(global_replace_enabled)
    if (
        tasks is not None
        or clip_plan is not None
        or political_action is not None
        or desensitize_scope is not None
        or global_replace_enabled is not None
    ):
        store.save(manifest)
    eff_scope = str(getattr(manifest.clean_cut, "desensitize_scope", "full_video") or "full_video")
    if tasks is not None:
        if not stages:
            derived, _ = resolve_task_stages(
                manifest.tasks,
                include_render="render" in target_stages,
                has_subtitles=bool(manifest.utterances),
                desensitize_scope=eff_scope,
            )
            target_stages = ["ingest", *derived]
    task_render_targets: list[str] | None = None
    if tasks is not None:
        _, task_render_targets = resolve_task_stages(
            manifest.tasks,
            has_subtitles=bool(manifest.utterances),
            desensitize_scope=eff_scope,
        )
    if task_render_targets and getattr(manifest.clip_plan, "mode", "ai_auto") == "by_topic_remix":
        # 混剪模式的产物只有那一支拼接片，不渲染 Remix 与集锦
        task_render_targets = [t for t in task_render_targets if t in ("clips", "clean_cut")]
    _mark_stage(
        manifest,
        store,
        "ingest",
        "completed",
        (
            f"字幕 {len(manifest.utterances)} 句 / 章节 {len(manifest.metadata.chapters)} 个"
            if manifest.utterances
            else "无字幕模式（支持画面裁剪与全片导出）"
        ),
        int((time.monotonic() - t_ing) * 1000),
    )

    def _run_scan_cuts_with_metadata(m: ProjectManifest) -> ProjectManifest:
        updated_m = scan_cut_segments(
            m, store, cfg, run_id, scan_ads=resolve_scan_flags(m)[0], scan_political=resolve_scan_flags(m)[1]
        )
        try:
            from .analyze import ensure_video_metadata

            ensure_video_metadata(updated_m, store, cfg, run_id)
        except Exception as exc:
            store.log(f"[pipeline] 扫描后自动补全中文元数据跳过: {exc}")
        return updated_m

    stage_runners: dict[str, Any] = {
        "signals": lambda m: run_signals_stage(m, store, run_id),
        "scan_cuts": _run_scan_cuts_with_metadata,
        "analyze": lambda m: run_analyze_stage(m, store, cfg, run_id),
        "verify_and_plan": lambda m: run_verify_and_plan_stage(m, store, cfg, run_id),
        "render": lambda m: run_render_stage(
            m, store, cfg, run_id, force=force_render, render_targets=task_render_targets
        ),
    }

    clip_desensitize_done = False

    def _maybe_run_clip_desensitize(cur_manifest: ProjectManifest) -> ProjectManifest:
        nonlocal clip_desensitize_done
        if clip_desensitize_done:
            return cur_manifest
        clip_desensitize_done = True
        scope_now = str(getattr(cur_manifest.clean_cut, "desensitize_scope", "full_video") or "full_video")
        if (
            scope_now != "clips"
            or not desensitize_clip_ids
            or is_full_video_desensitized(cur_manifest)
            or not cur_manifest.clips
        ):
            return cur_manifest
        raw_tokens = [str(tok).strip() for tok in desensitize_clip_ids if str(tok).strip()]
        resolved_ids: list[str] = []
        if any(tok.lower() == "all" for tok in raw_tokens):
            resolved_ids = [c.clip_id for c in cur_manifest.clips]
        else:
            by_id = {c.clip_id: c.clip_id for c in cur_manifest.clips}
            by_idx = {str(c.index): c.clip_id for c in cur_manifest.clips}
            for tok in raw_tokens:
                cid = by_id.get(tok) or by_idx.get(tok)
                if cid and cid not in resolved_ids:
                    resolved_ids.append(cid)
        if not resolved_ids:
            return cur_manifest
        return scan_cut_segments(
            cur_manifest,
            store,
            cfg,
            run_id,
            scan_ads=False,
            scan_political=True,
            clip_ids=resolved_ids,
        )

    for st_name in ALL_STAGES[1:]:
        if st_name not in target_stages:
            continue
        if st_name == "render":
            manifest = _maybe_run_clip_desensitize(manifest)
        _mark_stage(manifest, store, st_name, "running", "执行中...")
        t0 = time.monotonic()
        try:
            next_manifest = stage_runners[st_name](manifest)
            if next_manifest is not None:
                manifest = next_manifest
            elapsed = int((time.monotonic() - t0) * 1000)
            _mark_stage(manifest, store, st_name, "completed", "完成", elapsed)
        except Exception as exc:
            elapsed = int((time.monotonic() - t0) * 1000)
            _mark_stage(manifest, store, st_name, "error", str(exc)[:180], elapsed, error=str(exc))
            store.append_receipt(
                run_id=run_id,
                stage=st_name,
                actor="system",
                action="stage_failed",
                elapsed_ms=elapsed,
                summary=f"阶段 {st_name} 执行失败",
                error=str(exc),
            )
            raise

    manifest = _maybe_run_clip_desensitize(manifest)
    return manifest, store


def run_existing_project_stages(
    work_dir: Path,
    stages: list[str],
    *,
    force_render: bool = False,
    render_targets: list[str] | None = None,
    config_path: Path | None = None,
    text_model: str | None = None,
    multimodal_model: str | None = None,
    cancel_token: JobCancelToken | None = None,
    scan_ads: bool | None = None,
    scan_political: bool | None = None,
) -> ProjectManifest:
    cfg = _apply_model_overrides(load_editorial_config(config_path), text_model, multimodal_model)
    store = ProjectStore(work_dir)
    manifest = store.load()
    run_id = f"run_{uuid.uuid4().hex[:8]}"

    with use_cancel_token(cancel_token):
        check_cancelled()
        if "ingest" in stages:
            manifest, store = ingest_source(
                video_path=manifest.source.render_video,
                subtitle_path=manifest.source.subtitle_path,
                source_url=manifest.metadata.webpage_url,
                run_id=run_id,
            )
            _mark_stage(manifest, store, "ingest", "completed", "重新载入完成")

        def _run_replan_remix(m: ProjectManifest) -> ProjectManifest:
            m = plan_remix_from_clips(m, store, cfg, run_id)
            if m.remix.items:
                try:
                    from ..render.renderer import refresh_single_cover

                    refresh_single_cover(m, store, cfg, "remix")
                    m = store.load()
                except Exception:
                    pass
            return m

        def _run_scan_cuts_existing(m: ProjectManifest) -> ProjectManifest:
            updated_m = scan_cut_segments(
                m,
                store,
                cfg,
                run_id,
                scan_ads=resolve_scan_flags(m)[0] if scan_ads is None else scan_ads,
                scan_political=resolve_scan_flags(m)[1] if scan_political is None else scan_political,
            )
            try:
                from .analyze import ensure_video_metadata

                ensure_video_metadata(updated_m, store, cfg, run_id)
            except Exception as exc:
                store.log(f"[pipeline] 扫描后自动补全中文元数据跳过: {exc}")
            return updated_m

        stage_runners: dict[str, Any] = {
            "signals": lambda m: run_signals_stage(m, store, run_id),
            "analyze": lambda m: run_analyze_stage(m, store, cfg, run_id),
            "verify_and_plan": lambda m: run_verify_and_plan_stage(m, store, cfg, run_id),
            "replan_remix": _run_replan_remix,
            "scan_cuts": _run_scan_cuts_existing,
            "render": lambda m: run_render_stage(
                m, store, cfg, run_id, force=force_render, render_targets=render_targets
            ),
        }

        for st_name in stages:
            check_cancelled()
            if st_name == "ingest" or st_name not in stage_runners:
                continue
            stage_key = "verify_and_plan" if st_name == "replan_remix" else st_name
            _mark_stage(manifest, store, stage_key, "running", "执行中...")
            t0 = time.monotonic()
            try:
                next_manifest = stage_runners[st_name](manifest)
                if next_manifest is not None:
                    manifest = next_manifest
                check_cancelled()
                elapsed = int((time.monotonic() - t0) * 1000)
                _mark_stage(manifest, store, stage_key, "completed", "完成", elapsed)
            except JobCancelledError:
                elapsed = int((time.monotonic() - t0) * 1000)
                _mark_stage(manifest, store, stage_key, "idle", "已手动中止", elapsed, error=None)
                store.log(f"[pipeline] 阶段 {st_name} 已手动中止")
                store.append_receipt(
                    run_id=run_id,
                    stage=stage_key,
                    actor="human",
                    action="stage_cancelled",
                    elapsed_ms=elapsed,
                    summary=f"阶段 {st_name} 已手动中止",
                )
                raise
            except Exception as exc:
                elapsed = int((time.monotonic() - t0) * 1000)
                _mark_stage(manifest, store, stage_key, "error", str(exc)[:180], elapsed, error=str(exc))
                store.append_receipt(
                    run_id=run_id,
                    stage=stage_key,
                    actor="system",
                    action="stage_failed",
                    elapsed_ms=elapsed,
                    summary=f"阶段 {st_name} 执行失败",
                    error=str(exc),
                )
                raise
    return manifest


def _resolve_safe_output_dir(manifest: ProjectManifest) -> tuple[bool, Path, set[Path]]:
    """Verify output_dir is a dedicated directory distinct from the source video parent."""
    raw_out = (manifest.source.output_dir or "").strip()
    if not raw_out:
        return False, Path("."), set()
    out_dir = Path(raw_out).expanduser().resolve()
    protected: set[Path] = set()
    for raw_p in (
        manifest.source.render_video,
        manifest.source.analysis_video,
        manifest.source.subtitle_path or "",
    ):
        if raw_p:
            try:
                protected.add(Path(raw_p).expanduser().resolve())
            except Exception:
                pass
    try:
        render_parent = Path(manifest.source.render_video).expanduser().resolve().parent
    except Exception:
        render_parent = None
    safe = render_parent is None or out_dir != render_parent
    return safe, out_dir, protected


def inspect_rendered_assets(manifest: ProjectManifest) -> dict[str, Any]:
    """Inspect rendered videos, covers, and deliverable docs before re-planning strategy."""
    safe, out_dir, protected = _resolve_safe_output_dir(manifest)
    video_files: list[str] = []
    cover_files: list[str] = []
    doc_files: list[str] = []
    total_size_bytes = 0

    if safe and out_dir.exists() and out_dir.is_dir():
        for entry in sorted(out_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file():
                continue
            try:
                resolved = entry.resolve()
            except Exception:
                resolved = entry
            if resolved in protected:
                continue
            ext = entry.suffix.lower()
            if ext in RENDERED_VIDEO_EXTS:
                video_files.append(entry.name)
                total_size_bytes += entry.stat().st_size
            elif ext in RENDERED_COVER_EXTS:
                cover_files.append(entry.name)
                total_size_bytes += entry.stat().st_size
            elif entry.name in DELIVERABLE_DOC_NAMES:
                doc_files.append(entry.name)
                total_size_bytes += entry.stat().st_size

    rendered_clips_count = sum(1 for c in manifest.clips if c.output_file)
    remix_rendered = bool(manifest.remix.output_file)
    compilation_rendered = bool(manifest.compilation.output_file)
    clean_cut_rendered = bool(manifest.clean_cut.output_file)
    has_prior_stage = any(
        st.status == "completed"
        for name, st in manifest.stages.items()
        if name in ("scan_cuts", "analyze", "verify_and_plan", "render")
    )
    has_prior_analysis = bool(
        manifest.clips
        or manifest.topic_map
        or manifest.candidates
        or manifest.remix.items
        or manifest.cut_segments
        or manifest.clean_cut.scanned_at
        or has_prior_stage
    )
    total_files = len(video_files) + len(cover_files) + len(doc_files)
    has_rendered = bool(
        video_files
        or cover_files
        or rendered_clips_count > 0
        or remix_rendered
        or compilation_rendered
        or clean_cut_rendered
    )
    has_strategy = bool(has_prior_analysis or has_rendered)
    return {
        "has_strategy": has_strategy,
        "has_prior_analysis": has_prior_analysis,
        "has_rendered": has_rendered,
        "output_dir": str(out_dir) if manifest.source.output_dir else "",
        "video_files": video_files,
        "cover_files": cover_files,
        "doc_files": doc_files,
        "total_files": total_files,
        "total_size_bytes": total_size_bytes,
        "rendered_clips_count": rendered_clips_count,
        "remix_rendered": remix_rendered,
        "compilation_rendered": compilation_rendered,
        "clean_cut_rendered": clean_cut_rendered,
    }


def reset_project_strategy(
    manifest: ProjectManifest,
    store: ProjectStore,
    *,
    delete_rendered_files: bool = False,
    force_signals: bool = False,
    run_id: str = "",
) -> dict[str, Any]:
    """Snapshot manifest for undo, optionally delete rendered outputs, and reset planning fields."""
    store.save_undo_snapshot(manifest, "重新制定切片策略前备份")

    deleted_files: list[str] = []
    freed_bytes = 0
    if delete_rendered_files:
        safe, out_dir, protected = _resolve_safe_output_dir(manifest)
        if safe and out_dir.exists() and out_dir.is_dir():
            allowed_exts = RENDERED_VIDEO_EXTS | RENDERED_COVER_EXTS
            for entry in sorted(out_dir.iterdir(), key=lambda p: p.name):
                if not entry.is_file():
                    continue
                try:
                    resolved = entry.resolve()
                except Exception:
                    resolved = entry
                if resolved in protected:
                    continue
                if entry.suffix.lower() in allowed_exts or entry.name in DELIVERABLE_DOC_NAMES:
                    size_b = entry.stat().st_size
                    entry.unlink(missing_ok=True)
                    deleted_files.append(entry.name)
                    freed_bytes += size_b

        for tmp_name in ("cover_candidates", "remix_tmp", "compilation_tmp", "verify_previews"):
            tmp_dir = store.work_dir / tmp_name
            if tmp_dir.exists() and tmp_dir.is_dir():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest.primary_topics = []
    manifest.metadata.chapter_audits = []
    manifest.topic_map = []
    manifest.speakers = []
    manifest.speaker_turns = []
    manifest.suppressed_hot_topics = []
    manifest.candidates = []
    manifest.clips = []
    manifest.remix_only_pool = []

    manifest.remix.items = []
    manifest.remix.source_mode = "compilation"
    manifest.remix.custom_prompt = ""
    manifest.remix.source_clip_ids = None
    manifest.remix.manual_script_locked = False
    manifest.remix.title = "高光混剪集锦"
    manifest.remix.cover_title = ""
    manifest.remix.editorial_thesis = ""
    manifest.remix.planned_source_signature = ""
    manifest.remix.render_hash = ""
    manifest.remix.last_rendered_hash = ""
    manifest.remix.output_file = None
    manifest.remix.cover_file = None
    manifest.remix.cover_hash = ""
    manifest.remix.rendered_filter_tag = ""
    manifest.remix.publish_records = []

    manifest.compilation.title = "切片精选集"
    manifest.compilation.cover_title = ""
    manifest.compilation.clip_ids = None
    manifest.compilation.render_hash = ""
    manifest.compilation.last_rendered_hash = ""
    manifest.compilation.output_file = None
    manifest.compilation.cover_file = None
    manifest.compilation.cover_hash = ""
    manifest.compilation.rendered_filter_tag = ""
    manifest.compilation.publish_records = []

    manifest.cut_segments = []
    manifest.clean_cut.enabled = False
    manifest.clean_cut.title = ""
    manifest.clean_cut.cover_title = ""
    manifest.clean_cut.cut_ads = False
    manifest.clean_cut.cut_political_sensitive = False
    try:
        cf_cfg = load_editorial_config().get("content_filter", {}) or {}
        def_sens = str(cf_cfg.get("sensitivity") or "").strip().lower()
        if def_sens in ("strict", "balanced", "loose"):
            manifest.clean_cut.sensitivity = def_sens  # type: ignore[assignment]
        def_action = str(cf_cfg.get("political_action") or "").strip().lower()
        if def_action in ("auto", "delete", "mask", "precise_mask", "substitute"):
            manifest.clean_cut.political_action = def_action  # type: ignore[assignment]
        manifest.clean_cut.global_replace_enabled = bool(cf_cfg.get("global_replace_enabled", False))
    except Exception:
        pass
    manifest.clean_cut.scanned_at = None
    manifest.clean_cut.ads_scanned_at = None
    manifest.clean_cut.political_scanned_at = None
    manifest.clean_cut.render_hash = ""
    if delete_rendered_files:
        manifest.clean_cut.output_file = None
        manifest.clean_cut.cover_file = None
        manifest.clean_cut.cover_hash = ""
        manifest.clean_cut.last_rendered_hash = ""
        manifest.clean_cut.rendered_filter_tag = ""
        manifest.clean_cut.publish_records = []
        manifest.stages["render"] = StageStatus()

    if force_signals:
        (store.work_dir / "audio_envelope.npz").unlink(missing_ok=True)
        manifest.stages["signals"] = StageStatus()

    for st_name in ("scan_cuts", "analyze", "verify_and_plan"):
        manifest.stages[st_name] = StageStatus()

    store.save(manifest)
    summary = (
        f"重做切片策略：已清理 {len(deleted_files)} 个已渲染文件（释放 {freed_bytes / (1024 * 1024):.1f} MB）并清空旧策略"
        if delete_rendered_files
        else "重做切片策略：保留磁盘已有成片文件，已清空旧策略并准备重新分析"
    )
    store.append_receipt(
        run_id=run_id or f"replan_{uuid.uuid4().hex[:6]}",
        stage="replan",
        actor="human",
        action="replan_strategy",
        summary=summary,
        details={
            "delete_rendered_files": delete_rendered_files,
            "deleted_files": deleted_files,
            "deleted_count": len(deleted_files),
            "freed_bytes": freed_bytes,
        },
    )
    return {
        "deleted_files": deleted_files,
        "deleted_count": len(deleted_files),
        "freed_bytes": freed_bytes,
    }
