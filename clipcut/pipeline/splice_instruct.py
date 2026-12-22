from __future__ import annotations

import time
from typing import Any

from ..cancel import check_cancelled
from ..llm import ClipCutLLM, DEFAULT_TEXT_FALLBACK_MODELS
from ..models import ClipItem, ProjectManifest, SpliceSegment, Utterance
from ..receipts import ProjectStore
from ..splice import splice_total_duration

# 指令允许触及切片包络外的素材（例如「把前面那段自我介绍也接进来」），因此给模型一个带余量的字幕窗口。
CONTEXT_PAD_S = 120.0
MAX_WINDOW_UTTS = 900

# 模型按整句给边界，而既有剪接段带有声学吸附出的秒级边角，两者相减会剩下零点几秒的缝。
# 这类缝不值得单列一段，直接忽略（等价于在句间停顿处切干净）。
MIN_UNCOVERED_GAP_S = 0.8

SPLICE_INSTRUCT_SYSTEM = """你是视频剪接指令解析器，负责把用户的一句中文剪辑指令翻译成精确的剪接段列表。
必须严格遵循：
1. 你只决定「哪些句子保留、哪些句子删除、以什么顺序拼接」，不得改写字幕文本，不得自造时间戳。
2. 所有切点必须落在句子边界，即用 u 编号表达（start_utt / end_utt），严禁给出句内的秒数。
3. 输出必须覆盖当前切片包络（envelope）内的每一句：包络内每句要么落在某个 enabled 段，要么落在某个 enabled=false 段，不得遗漏、不得重叠。
4. 与指令无关的部分保持现状：原本保留的继续保留，原本已删的继续已删，不要顺手做用户没要求的调整。输出前逐段核对「当前已删句段」清单，除非用户明确要求恢复，这些句编号区间必须继续以 enabled=false 原样输出，边界句编号不得改动。
5. 边界措辞按字面解释：「某句之前」不含该句，「从某句开始」「包含某句」含该句，「某句之后」不含该句。若措辞含糊，在 unresolved 中写明你采用的解释。
6. 定位不到用户所指的那一句时不要猜，把情况写进 unresolved，并原样返回当前剪接状态。
7. segments 的数组顺序就是成片播放顺序，用户要求调整顺序时直接重排该数组。
8. label 用不超过 20 字写明该段的用途或删除理由，例如「提问」「正面回答」「跑题：讲公司历史」。
9. 只输出严格合法的 JSON，不附加 Markdown 围栏或多余文字。"""


def _fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, r = divmod(rem, 60)
    return f"{h}:{m:02d}:{r:02d}" if h else f"{m:02d}:{r:02d}"


def collect_window(
    clip: ClipItem,
    utts: list[Utterance],
    *,
    pad_s: float = CONTEXT_PAD_S,
    max_utts: int = MAX_WINDOW_UTTS,
) -> list[Utterance]:
    """Return utterances around the clip envelope, shrinking the pad if the window is too large."""
    if not utts:
        return []
    pad = max(0.0, float(pad_s))
    while True:
        lo = float(clip.start_s) - pad
        hi = float(clip.end_s) + pad
        win = [u for u in utts if float(u.end_s) >= lo and float(u.start_s) <= hi]
        if len(win) <= max_utts or pad <= 0.0:
            return win
        pad = max(0.0, pad / 2.0)


def current_segments(clip: ClipItem) -> list[SpliceSegment]:
    """Return the clip's saved splice segments, or one enabled segment covering the envelope."""
    if clip.splice_edit and clip.splice_edit.segments:
        return list(clip.splice_edit.segments)
    return [
        SpliceSegment(
            seg_id="s_01",
            start_s=round(float(clip.start_s), 3),
            end_s=round(float(clip.end_s), 3),
            enabled=True,
            label="整段连续",
        )
    ]


def build_prompt(clip: ClipItem, window: list[Utterance], instruction: str) -> str:
    segs = current_segments(clip)

    def _utt_ids(seg: SpliceSegment) -> str:
        ids = [
            int(u.id)
            for u in window
            if float(u.end_s) > float(seg.start_s) + 0.01 and float(u.start_s) < float(seg.end_s) - 0.01
        ]
        return f"u{min(ids):04d}-u{max(ids):04d}" if ids else "无对应句"

    seg_lines = "\n".join(
        f"{i}. [{'保留' if s.enabled else '已删'}] {_utt_ids(s)} ({s.start_s:.2f}s-{s.end_s:.2f}s)"
        + (f" | {s.label}" if s.label else "")
        for i, s in enumerate(segs, 1)
    )
    kept_s = splice_total_duration([(s.start_s, s.end_s) for s in segs if s.enabled])
    dropped_ids = "、".join(_utt_ids(s) for s in segs if not s.enabled) or "（当前没有已删句段）"

    def _state_at(t: float) -> str:
        for s in segs:
            if s.start_s <= t < s.end_s:
                return "保留" if s.enabled else "已删"
        return "片外"

    utt_lines = "\n".join(
        f"[u{u.id:04d} {_fmt_ts(u.start_s)}-{_fmt_ts(u.end_s)}|{_state_at(u.start_s)}] "
        + (u.zh or u.en or u.raw or "")
        + (f" / {u.en}" if u.zh and u.en and u.en != u.zh else "")
        for u in window
    )

    return f"""请把用户的剪接指令落实到下面这支切片的剪接段列表上。

【当前切片】
- clip_id: {clip.clip_id}
- 标题: {clip.title}
- 包络（envelope）: u{clip.start_utt:04d}-u{clip.end_utt:04d}，{clip.start_s:.2f}s-{clip.end_s:.2f}s
- 当前成片时长: {kept_s:.1f}s

【当前剪接段（数组顺序即播放顺序）】
{seg_lines}

【当前已删句段（除非用户明确要求恢复，必须继续以 enabled=false 原样输出）】
{dropped_ids}

【用户指令】
{instruction}

【输出 JSON Schema】
{{
  "segments": [
    {{"start_utt": {clip.start_utt}, "end_utt": {clip.start_utt}, "enabled": true, "label": "提问"}},
    {{"start_utt": {clip.start_utt}, "end_utt": {clip.end_utt}, "enabled": false, "label": "跑题：讲公司历史"}}
  ],
  "changes": ["删除 u0127-u0190：中途跑题讲公司历史"],
  "unresolved": ""
}}

【字幕窗口（标记为「片外」的句子当前不在切片内，只有用户明确要求时才纳入）】
{utt_lines}"""


def _parse_utt_int(val: Any, fallback: int) -> int:
    if isinstance(val, bool):
        return fallback
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip().lower().lstrip("u")
        if s.isdigit():
            return int(s)
    return fallback


def _fill_uncovered(
    segs: list[SpliceSegment],
    clip: ClipItem,
    utts: list[Utterance],
) -> tuple[list[SpliceSegment], list[str]]:
    """Keep the prior state for any envelope span the model forgot to mention, and report it."""
    lo = float(clip.start_s)
    hi = float(clip.end_s)
    covered: list[tuple[float, float]] = sorted(
        (max(lo, float(s.start_s)), min(hi, float(s.end_s))) for s in segs if float(s.end_s) > float(s.start_s)
    )
    gaps: list[tuple[float, float]] = []
    cur = lo
    for s, e in covered:
        if s > cur + MIN_UNCOVERED_GAP_S:
            gaps.append((cur, s))
        cur = max(cur, e)
    if hi > cur + MIN_UNCOVERED_GAP_S:
        gaps.append((cur, hi))
    if not gaps:
        return segs, []

    prior = current_segments(clip)
    extra: list[SpliceSegment] = []
    notes: list[str] = []
    for idx, (gs, ge) in enumerate(gaps, start=1):
        was_kept = any(p.enabled and p.start_s < ge and p.end_s > gs for p in prior)
        extra.append(
            SpliceSegment(
                seg_id=f"g_{idx:02d}",
                start_s=round(gs, 3),
                end_s=round(ge, 3),
                enabled=was_kept,
                label="指令未覆盖，保持原状",
            )
        )
        first = next((u for u in utts if float(u.end_s) >= gs and float(u.start_s) <= ge), None)
        notes.append(
            f"{gs:.2f}s-{ge:.2f}s 未被指令覆盖"
            + (f"（u{first.id:04d} 附近）" if first is not None else "")
            + f"，已保持原状（{'保留' if was_kept else '已删'}）"
        )
    combined = list(segs) + extra
    # 模型可能按用户要求重排了播放顺序，此时不能按时间排序，否则重排被抹掉；
    # 补进来的未覆盖段统一放到末尾，用户可在时间轴上再调。
    in_time_order = all(
        segs[i].start_s <= segs[i + 1].start_s + 0.05 for i in range(len(segs) - 1)
    )
    if in_time_order:
        combined.sort(key=lambda s: (s.start_s, s.end_s))
    return combined, notes


def run_splice_instruct(
    manifest: ProjectManifest,
    store: ProjectStore | None,
    cfg: dict[str, Any],
    clip_id: str,
    instruction: str,
    run_id: str = "splice_instruct",
) -> dict[str, Any]:
    """Translate one natural-language editing instruction into a new splice state for a clip."""
    clip = next((c for c in manifest.clips if c.clip_id == clip_id), None)
    if clip is None:
        raise ValueError(f"未找到切片: {clip_id}")
    text = str(instruction or "").strip()
    if not text:
        raise ValueError("请输入剪接指令")
    utts = manifest.utterances
    if not utts:
        raise ValueError("无字幕文件，无法按句解析剪接指令")

    t0 = time.monotonic()
    window = collect_window(clip, utts)
    if not window:
        raise ValueError("切片范围内没有可用字幕")

    models_cfg = cfg.get("models", {})
    llm = ClipCutLLM(models_cfg)
    text_provider = models_cfg.get("text_provider", "dashscope")
    text_model = models_cfg.get("text_model") or models_cfg.get("analyze_model") or "qwen3.8-max"
    fallback_models = list(models_cfg.get("text_fallback_models") or DEFAULT_TEXT_FALLBACK_MODELS)

    if store is not None:
        store.log(f"[splice_instruct] {clip_id} 解析指令：{text[:80]}")
    check_cancelled()
    res = llm.generate_json(
        prompt=build_prompt(clip, window, text),
        model=text_model,
        provider=text_provider,
        fallback_models=fallback_models,
        system_instruction=SPLICE_INSTRUCT_SYSTEM,
        temperature=0.1,
        max_output_tokens=8192,
    )
    data = res.parsed if isinstance(res.parsed, dict) else {}
    by_id = {int(u.id): u for u in utts}
    win_lo = int(window[0].id)
    win_hi = int(window[-1].id)

    segs: list[SpliceSegment] = []
    for idx, item in enumerate(data.get("segments") or [], start=1):
        if not isinstance(item, dict):
            continue
        su = _parse_utt_int(item.get("start_utt"), -1)
        eu = _parse_utt_int(item.get("end_utt"), su)
        if su < 0 or su not in by_id or eu not in by_id:
            continue
        su = min(max(su, win_lo), win_hi)
        eu = min(max(eu, win_lo), win_hi)
        if eu < su:
            su, eu = eu, su
        s_t = float(by_id[su].start_s)
        e_t = float(by_id[eu].end_s)
        if e_t - s_t < 0.2:
            continue
        segs.append(
            SpliceSegment(
                seg_id=f"s_{idx:02d}",
                start_s=round(s_t, 3),
                end_s=round(e_t, 3),
                enabled=bool(item.get("enabled", True)),
                label=str(item.get("label") or "").strip()[:40],
            )
        )
    if not segs:
        raise ValueError("模型未能解析出有效的剪接段，请换一种说法或直接在时间轴上调整")

    segs, gap_notes = _fill_uncovered(segs, clip, utts)
    changes = [str(c).strip() for c in (data.get("changes") or []) if str(c).strip()]
    unresolved = str(data.get("unresolved") or "").strip()
    if gap_notes:
        unresolved = (unresolved + " " if unresolved else "") + "；".join(gap_notes)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    model_label = f"{getattr(res, 'provider', text_provider)}:{getattr(res, 'model', text_model)}"
    if store is not None:
        store.append_receipt(
            run_id=run_id,
            stage="human_edit",
            actor="ai",
            action="splice_instruct",
            model=model_label,
            prompt_tokens=int(getattr(res, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(res, "output_tokens", 0) or 0),
            elapsed_ms=elapsed_ms,
            summary=f"{clip_id} 指令剪接：{text[:60]}",
            details={
                "clip_id": clip_id,
                "instruction": text,
                "changes": changes,
                "unresolved": unresolved,
                "segments": [s.model_dump() for s in segs],
            },
        )
    return {
        "segments": segs,
        "changes": changes,
        "unresolved": unresolved,
        "model": model_label,
    }
