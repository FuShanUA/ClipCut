from __future__ import annotations

import base64
import io
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import ASSETS_DIR

SWIFT_FACE_SRC = Path(__file__).resolve().parent.parent / "assets" / "face_detect.swift"
FACE_BIN_PATH = ASSETS_DIR / "clipcut_face_detect"
HERO_POOL_SCHEMA_VERSION = "v4-guest-order"
GUEST_PROFILE_VERSION = "v3"


@dataclass
class FaceBox:
    x: float
    y: float
    w: float
    h: float
    quality: float = 0.5
    yaw: float = 0.0
    embedding: list[float] | None = None
    is_guest: bool | None = None
    # Position in GuestProfile.guest_embeddings (first-appearing guest is 0).
    guest_index: int | None = None

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5


@dataclass
class SelectedFrame:
    image_path: Path
    timestamp_s: float
    faces: list[FaceBox] = field(default_factory=list)
    is_two_shot: bool = False
    score: float = 0.0
    from_fallback: bool = False


@dataclass
class GuestProfile:
    version: str = GUEST_PROFILE_VERSION
    source: str = ""
    guest_name: str = ""
    # The guest the episode metadata / OCR / VLM identified; kept for callers
    # that only need "is this a guest".
    guest_embedding: list[float] = field(default_factory=list)
    # Every non-host speaker, ordered by first on-screen appearance.
    guest_embeddings: list[list[float]] = field(default_factory=list)
    host_embeddings: list[list[float]] = field(default_factory=list)
    verified_by: str = "screen_time_fallback"
    reason: str = ""


def _decode_emb_b64(b64_str: str | None) -> list[float] | None:
    if not b64_str or not isinstance(b64_str, str):
        return None
    try:
        raw = base64.b64decode(b64_str)
        if not raw or len(raw) % 4 != 0:
            return None
        arr = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-6:
            arr = arr / norm
        return arr.tolist()
    except Exception:
        return None


def _encode_emb_b64(emb: list[float] | None) -> str | None:
    if not emb:
        return None
    try:
        arr = np.asarray(emb, dtype=np.float32)
        return base64.b64encode(arr.tobytes()).decode("ascii")
    except Exception:
        return None


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-8 or nb <= 1e-8:
        return -1.0
    return float(dot / (na * nb))


def _normalize_vec(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr.tolist()


def load_guest_profile(work_dir: Path) -> GuestProfile | None:
    prof_path = work_dir / "hero_frames" / "guest_profile.json"
    if not prof_path.exists():
        return None
    try:
        data = json.loads(prof_path.read_text(encoding="utf-8"))
        if data.get("version") != GUEST_PROFILE_VERSION:
            return None
        g_emb = _decode_emb_b64(data.get("guest_emb_b64")) or data.get("guest_embedding")
        if not g_emb or not isinstance(g_emb, list):
            return None
        h_embs: list[list[float]] = []
        for hb in data.get("host_embs_b64") or []:
            dec = _decode_emb_b64(hb)
            if dec:
                h_embs.append(dec)
        if not h_embs:
            for raw_h in data.get("host_embeddings") or []:
                if isinstance(raw_h, list) and raw_h:
                    h_embs.append([float(v) for v in raw_h])
        g_embs: list[list[float]] = []
        for gb in data.get("guest_embs_b64") or []:
            dec = _decode_emb_b64(gb)
            if dec:
                g_embs.append(dec)
        if not g_embs:
            g_embs = [[float(v) for v in g_emb]]
        return GuestProfile(
            version=GUEST_PROFILE_VERSION,
            source=str(data.get("source") or ""),
            guest_name=str(data.get("guest_name") or ""),
            guest_embedding=[float(v) for v in g_emb],
            guest_embeddings=g_embs,
            host_embeddings=h_embs,
            verified_by=str(data.get("verified_by") or "screen_time_fallback"),
            reason=str(data.get("reason") or ""),
        )
    except Exception:
        return None


def _save_guest_profile(work_dir: Path, profile: GuestProfile) -> None:
    prof_dir = work_dir / "hero_frames"
    prof_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": profile.version,
        "source": profile.source,
        "guest_name": profile.guest_name,
        "guest_emb_b64": _encode_emb_b64(profile.guest_embedding),
        "guest_embs_b64": [b for b in (_encode_emb_b64(g) for g in profile.guest_embeddings) if b],
        "host_embs_b64": [b for b in (_encode_emb_b64(h) for h in profile.host_embeddings) if b],
        "verified_by": profile.verified_by,
        "reason": profile.reason,
    }
    (prof_dir / "guest_profile.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def annotate_faces_with_guest(
    faces: list[FaceBox],
    guest_profile: GuestProfile | None,
) -> list[FaceBox]:
    if not faces:
        return []
    out: list[FaceBox] = []
    for f in faces:
        is_g = f.is_guest
        g_idx: int | None = None
        guests = [g for g in ((guest_profile.guest_embeddings if guest_profile else None) or []) if g]
        if not guests and guest_profile is not None and guest_profile.guest_embedding:
            guests = [guest_profile.guest_embedding]
        if guests and f.embedding:
            sims = [(_cosine_sim(f.embedding, g), i) for i, g in enumerate(guests)]
            sim_h = max((_cosine_sim(f.embedding, h) for h in guest_profile.host_embeddings), default=-1.0)
            sim_g, g_idx = max(sims, key=lambda item: (item[0], -item[1]))
            if sim_g >= sim_h + 0.04 and (guest_profile.host_embeddings or sim_g >= 0.72):
                is_g = True
            elif sim_h >= sim_g + 0.04:
                is_g = False
                g_idx = None
            elif not guest_profile.host_embeddings and sim_g >= 0.72:
                is_g = True
            else:
                is_g = None
                g_idx = None
        out.append(
            FaceBox(
                x=f.x,
                y=f.y,
                w=f.w,
                h=f.h,
                quality=f.quality,
                yaw=f.yaw,
                embedding=f.embedding,
                is_guest=is_g,
                guest_index=g_idx,
            )
        )
    return out


def solo_guest_rank(sf: SelectedFrame) -> int | None:
    """Guest order for a single-person frame; None when it shows no guest."""
    if sf.is_two_shot or not sf.faces:
        return None
    ranks = [f.guest_index for f in sf.faces if f.is_guest and f.guest_index is not None]
    if ranks:
        return min(ranks)
    return 99 if any(f.is_guest for f in sf.faces) else None


def _build_cluster_contact_sheet(
    clusters: list[dict[str, Any]],
    out_path: Path | None = None,
) -> bytes | None:
    if not clusters:
        return None
    tile_w, tile_h = 420, 540
    header_h = 42
    face_h = 266
    full_h = tile_h - header_h - face_h
    sheet = Image.new("RGB", (tile_w * len(clusters), tile_h), (18, 22, 30))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except Exception:
        font = ImageFont.load_default()

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for idx, cl in enumerate(clusters):
        _, fp, fb = cl["best_rep"]
        _, full_fp, _ = cl.get("ocr_rep") or cl["best_rep"]
        x0 = idx * tile_w
        try:
            with Image.open(fp) as raw:
                im = raw.convert("RGB")
                iw, ih = im.size
                cx0 = max(0.0, fb.x - 0.45 * fb.w)
                cy0 = max(0.0, fb.y - 0.45 * fb.h)
                cx1 = min(1.0, fb.x + fb.w + 0.45 * fb.w)
                cy1 = min(1.0, fb.y + fb.h + 0.50 * fb.h)
                crop = im.crop(
                    (
                        int(cx0 * iw),
                        int(cy0 * ih),
                        max(int(cx0 * iw) + 8, int(cx1 * iw)),
                        max(int(cy0 * ih) + 8, int(cy1 * ih)),
                    )
                )
                crop = crop.resize((tile_w, face_h), Image.Resampling.LANCZOS)
                sheet.paste(crop, (x0, header_h))
        except Exception:
            pass
        try:
            with Image.open(full_fp) as full_raw:
                full_im = full_raw.convert("RGB").resize((tile_w, full_h), Image.Resampling.LANCZOS)
                sheet.paste(full_im, (x0, header_h + face_h))
        except Exception:
            pass
        draw.rectangle([x0, 0, x0 + tile_w - 1, header_h], fill=(245, 158, 11))
        solo_n = int(cl.get("solo_count") or 0)
        tot_n = int(cl.get("total_count") or 0)
        lbl = f"Speaker {labels[idx]} ({solo_n} solo / {tot_n} total)"
        draw.text((x0 + 12, 9), lbl, font=font, fill=(15, 23, 42))
        draw.line([(x0, header_h + face_h), (x0 + tile_w, header_h + face_h)], fill=(71, 85, 105), width=2)
        if idx > 0:
            draw.line([(x0, 0), (x0, tile_h)], fill=(255, 255, 255), width=3)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path, format="JPEG", quality=88)
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _near_token_match(needle: str, haystack: str) -> bool:
    """Case-insensitive match allowing 1-char edit distance on >=6 char ASCII words (e.g. Mosley/Mosely)."""
    n = needle.lower().strip()
    h = haystack.lower()
    if not n:
        return False
    if n in h:
        return True
    if not n.isascii() or len(n) < 6:
        return False
    for w in re.findall(r"[a-z0-9]{5,}", h):
        if abs(len(w) - len(n)) > 1:
            continue
        if len(w) == len(n):
            diffs = sum(1 for a, b in zip(w, n) if a != b)
            if diffs <= 1:
                return True
            # Single adjacent transposition (e.g., Mosley vs Mosely)
            if diffs == 2 and sorted(w) == sorted(n):
                for k in range(len(w) - 1):
                    if w[k] != n[k] and w[k] == n[k + 1] and w[k + 1] == n[k]:
                        return True
        else:
            short_s, long_s = (w, n) if len(w) < len(n) else (n, w)
            i = j = diffs = 0
            while i < len(short_s) and j < len(long_s):
                if short_s[i] == long_s[j]:
                    i += 1
                    j += 1
                else:
                    diffs += 1
                    j += 1
                    if diffs > 1:
                        break
            if diffs <= 1:
                return True
    return False


def _extract_cluster_lower_third_ocr(clusters: list[dict[str, Any]]) -> None:
    """Populate `ocr_texts` and `ocr_rep` on each speaker cluster using lower-third OCR."""
    try:
        from ..pipeline.visual_ocr import _ensure_vision_ocr_binary, _ocr_frames_vision

        vision_bin = _ensure_vision_ocr_binary()
    except Exception:
        vision_bin = None
    if vision_bin is None:
        return

    cluster_frames: list[list[tuple[float, Path, FaceBox]]] = []
    all_paths: list[Path] = []
    seen_p: set[Path] = set()
    for cl in clusters:
        solo_frames = list(cl.get("solo_frames") or [])
        if not solo_frames:
            solo_frames = [cl["best_rep"]]
        # Prioritize earliest frames (where intro nameplates appear) + best_rep
        ordered: list[tuple[float, Path, FaceBox]] = []
        seen_cl_p: set[Path] = set()
        for item in sorted(solo_frames, key=lambda x: x[0])[:6] + [cl["best_rep"]]:
            if item[1] not in seen_cl_p:
                ordered.append(item)
                seen_cl_p.add(item[1])
                if item[1] not in seen_p:
                    all_paths.append(item[1])
                    seen_p.add(item[1])
        cluster_frames.append(ordered)

    if not all_paths:
        return
    try:
        ocr_map = _ocr_frames_vision(vision_bin, all_paths, mode="accurate", batch_size=32)
    except Exception:
        return

    raw_per_cluster: list[list[str]] = []
    best_frame_per_cluster: list[tuple[int, tuple[float, Path, FaceBox] | None]] = []
    text_cluster_presence: dict[str, set[int]] = {}

    for idx, frames in enumerate(cluster_frames):
        texts_seen: list[str] = []
        seen_norm: set[str] = set()
        best_lt_count = 0
        best_lt_rep: tuple[float, Path, FaceBox] | None = None
        for item in frames:
            _, fp, _ = item
            boxes = ocr_map.get(str(fp)) or []
            lt_lines: list[str] = []
            for b in boxes:
                if float(b.get("y", 0.0)) < 0.56 or float(b.get("h", 0.0)) < 0.012:
                    continue
                txt = re.sub(r"\s+", " ", str(b.get("text") or "")).strip()
                if len(txt) < 3:
                    continue
                lt_lines.append(txt)
                norm = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", txt.lower())
                if norm:
                    text_cluster_presence.setdefault(norm, set()).add(idx)
                if norm and norm not in seen_norm:
                    seen_norm.add(norm)
                    texts_seen.append(txt)
            if len(lt_lines) > best_lt_count:
                best_lt_count = len(lt_lines)
                best_lt_rep = item
        raw_per_cluster.append(texts_seen)
        best_frame_per_cluster.append((best_lt_count, best_lt_rep))

    # Drop static backdrop watermarks that appear identically in >=2 clusters
    for idx, cl in enumerate(clusters):
        distinctive: list[str] = []
        for txt in raw_per_cluster[idx]:
            norm = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", txt.lower())
            if len(text_cluster_presence.get(norm, set())) >= 2:
                continue
            distinctive.append(txt)
        cl["ocr_texts"] = distinctive
        if best_frame_per_cluster[idx][1] is not None and distinctive:
            cl["ocr_rep"] = best_frame_per_cluster[idx][1]


def _match_cluster_ocr_roles(
    clusters: list[dict[str, Any]],
    *,
    guest_name: str,
    channel: str,
    original_title: str,
    description: str,
) -> list[dict[str, Any]]:
    """Score each speaker cluster as guest vs host from lower-third OCR evidence."""
    guest_full_tokens: list[str] = []
    guest_part_tokens: list[str] = []
    raw_guest = str(guest_name or "").strip()
    if raw_guest:
        for grp in re.findall(r"[（(]([^()（）]+)[)）]", raw_guest):
            g_clean = grp.strip()
            if len(g_clean) >= 3:
                guest_full_tokens.append(g_clean)
                for p in re.split(r"\s+", g_clean):
                    if len(p) >= 4:
                        guest_part_tokens.append(p)
        zh_part = re.sub(r"[（(][^()（）]*[)）]", "", raw_guest).strip()
        if len(zh_part) >= 2:
            guest_full_tokens.append(zh_part)
        if not guest_full_tokens and len(raw_guest) >= 2:
            guest_full_tokens.append(raw_guest)

    host_full_tokens: list[str] = []
    channel_tokens: list[str] = []
    raw_chan = str(channel or "").strip()
    if raw_chan:
        for w in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,}", raw_chan):
            wl = w.lower()
            if wl not in {"live", "news", "media", "tv", "channel", "podcast", "official", "直播", "频道"}:
                channel_tokens.append(w)

    desc_str = str(description or "")
    for m in re.finditer(
        r"(?:with|by|from)\s+([A-Z][A-Za-z0-9&.-]{1,20})[’']s\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})",
        desc_str,
    ):
        channel_tokens.append(m.group(1))
        host_full_tokens.append(m.group(2))
    for m in re.finditer(
        r"(?:host(?:ed)?\s+by|interview(?:ed)?\s+by|moderator[:\s]+|anchor[:\s]+)\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})",
        desc_str,
        re.IGNORECASE,
    ):
        host_full_tokens.append(m.group(1))
    for m in re.finditer(
        r"(?:主持人|主播|记者)[：:\s]*([\u4e00-\u9fff·A-Za-z ]{2,20})",
        desc_str,
    ):
        host_full_tokens.append(m.group(1).strip())

    # Guest affiliation/company tokens from title & description (excluding channel/host words)
    chan_lower = {t.lower() for t in channel_tokens}
    host_lower = {t.lower() for t in host_full_tokens}
    stop_entities = chan_lower | host_lower | {
        "ai", "tech", "technology", "europe", "united", "kingdom", "america", "world",
        "discusses", "outlook", "london", "interview", "podcast", "subscribe", "youtube",
        "bloomberg", "cnbc", "cnn", "bbc", "reuters", "global", "senior", "executive",
    }
    guest_org_tokens: list[str] = []
    for src_txt in (original_title or "", desc_str[:320]):
        for tok in re.findall(r"\b[A-Z][A-Za-z0-9]{3,}\b", src_txt):
            tl = tok.lower()
            if tl in stop_entities:
                continue
            if any(tl in gf.lower() for gf in guest_full_tokens):
                continue
            if tok not in guest_org_tokens:
                guest_org_tokens.append(tok)

    host_role_keywords = (
        "senior executive editor",
        "executive editor",
        "managing editor",
        "anchor",
        "correspondent",
        "interviewer",
        "moderator",
        "journalist",
        "reporter",
        "主持人",
        "主播",
        "记者",
    )
    backdrop_noise = ("bloomberg tech", "omberg tech", "berg tech")

    evals: list[dict[str, Any]] = []
    for cl in clusters:
        ocr_lines = [t for t in (cl.get("ocr_texts") or []) if not any(bn in t.lower() for bn in backdrop_noise)]
        joined = " | ".join(ocr_lines)
        joined_low = joined.lower()
        g_score = 0
        h_score = 0
        reasons: list[str] = []

        for tok in guest_full_tokens:
            if _near_token_match(tok, joined):
                g_score += 8
                reasons.append(f"字幕条匹配嘉宾姓名:{tok}")
                break
        if g_score == 0:
            for tok in guest_part_tokens:
                if _near_token_match(tok, joined):
                    g_score += 4
                    reasons.append(f"字幕条匹配嘉宾姓名片段:{tok}")
                    break
        for org in guest_org_tokens:
            if re.search(rf"\b{re.escape(org.lower())}\b", joined_low):
                g_score += 5
                reasons.append(f"字幕条匹配嘉宾机构:{org}")
                break

        for htok in host_full_tokens:
            if _near_token_match(htok, joined):
                h_score += 8
                reasons.append(f"字幕条匹配主持人:{htok}")
                break
        for kw in host_role_keywords:
            if kw in joined_low:
                h_score += 4
                reasons.append(f"字幕条匹配主持职务:{kw}")
                break
        for ctok in channel_tokens:
            if len(ctok) >= 3 and re.search(rf"\b{re.escape(ctok.lower())}\b", joined_low):
                # Only count channel token if not purely a backdrop tech logo
                if any(t.strip().lower() == ctok.lower() or "editor" in t.lower() or "anchor" in t.lower() for t in ocr_lines):
                    h_score += 3
                    reasons.append(f"字幕条匹配栏目媒体:{ctok}")
                    break

        evals.append(
            {
                "guest_score": g_score,
                "host_score": h_score,
                "ocr_lines": ocr_lines,
                "reasons": reasons,
            }
        )
    return evals


def identify_guest_profile(
    *,
    sampled_frames: list[tuple[float, Path]],
    faces_map: dict[str, list[FaceBox]],
    source_video: Path,
    work_dir: Path,
    guest_name: str = "",
    channel: str = "",
    original_title: str = "",
    description: str = "",
    cfg: dict[str, Any] | None = None,
) -> GuestProfile | None:
    """Cluster speakers across sampled video frames and identify which cluster is the Guest."""
    cached = load_guest_profile(work_dir)
    if (
        cached is not None
        and cached.source == str(source_video)
        and cached.guest_name == guest_name
        and cached.guest_embedding
    ):
        return cached

    clusters: list[dict[str, Any]] = []
    for ts, fp in sampled_frames:
        valid = [f for f in (faces_map.get(str(fp)) or []) if f.h >= 0.16 and f.w >= 0.08 and f.embedding]
        solo_frame = len(valid) == 1
        for f in valid:
            emb = f.embedding or []
            best_idx = -1
            best_sim = 0.80
            for idx, cl in enumerate(clusters):
                sim = _cosine_sim(emb, cl["centroid"])
                if sim >= best_sim:
                    best_sim = sim
                    best_idx = idx
            rep_score = f.w * f.h * (0.4 + f.quality) * (1.25 if solo_frame else 1.0)
            if best_idx < 0:
                clusters.append(
                    {
                        "sum": np.asarray(emb, dtype=np.float64).copy(),
                        "centroid": _normalize_vec(emb),
                        "total_count": 1,
                        "solo_count": 1 if solo_frame else 0,
                        "best_rep": (rep_score, fp, f),
                        "solo_frames": [(ts, fp, f)] if solo_frame else [],
                        "first_seen": ts,
                    }
                )
            else:
                cl = clusters[best_idx]
                cl["sum"] = cl["sum"] + np.asarray(emb, dtype=np.float64)
                cl["centroid"] = _normalize_vec(cl["sum"].tolist())
                cl["total_count"] += 1
                if solo_frame:
                    cl["solo_count"] += 1
                    cl["solo_frames"].append((ts, fp, f))
                if rep_score > cl["best_rep"][0]:
                    cl["best_rep"] = (rep_score, fp, f)

    if not clusters:
        return None

    clusters.sort(key=lambda c: (c["total_count"], c["solo_count"], c["best_rep"][0]), reverse=True)
    clusters = clusters[:4]

    if len(clusters) == 1:
        prof = GuestProfile(
            version=GUEST_PROFILE_VERSION,
            source=str(source_video),
            guest_name=guest_name,
            guest_embedding=clusters[0]["centroid"],
            guest_embeddings=[clusters[0]["centroid"]],
            host_embeddings=[],
            verified_by="single_speaker",
            reason="全片仅检测到一位主要人物",
        )
        _save_guest_profile(work_dir, prof)
        return prof

    guest_idx = max(
        range(len(clusters)),
        key=lambda i: (clusters[i]["solo_count"], clusters[i]["total_count"], clusters[i]["best_rep"][0]),
    )
    verified_by = "screen_time_fallback"
    reason = "按单人出镜与总出镜频次确定主角"

    # Step 1: Deterministic lower-third OCR nameplate verification
    _extract_cluster_lower_third_ocr(clusters)
    ocr_evals = _match_cluster_ocr_roles(
        clusters,
        guest_name=guest_name,
        channel=channel,
        original_title=original_title,
        description=description,
    )
    ocr_locked = False
    net_scores = [e["guest_score"] - e["host_score"] for e in ocr_evals]
    best_net_idx = max(range(len(clusters)), key=lambda i: net_scores[i])
    sorted_nets = sorted(net_scores, reverse=True)
    if sorted_nets[0] >= 4 and (len(sorted_nets) == 1 or sorted_nets[0] > sorted_nets[1]):
        guest_idx = best_net_idx
        ocr_locked = True
        verified_by = "ocr_lower_third"
        ev = ocr_evals[guest_idx]
        reason = f"画面下栏字幕牌锁定位次：{'; '.join(ev['reasons'])}（OCR: {' / '.join(ev['ocr_lines'][:4])}）"
    else:
        non_host_indices = [i for i, e in enumerate(ocr_evals) if e["host_score"] == 0]
        host_locked_indices = [i for i, e in enumerate(ocr_evals) if e["host_score"] >= 6 and e["guest_score"] == 0]
        if len(non_host_indices) == 1 and len(host_locked_indices) == len(clusters) - 1:
            guest_idx = non_host_indices[0]
            ocr_locked = True
            verified_by = "ocr_lower_third"
            host_reasons = "; ".join(
                r for idx_h in host_locked_indices for r in ocr_evals[idx_h]["reasons"]
            )
            reason = f"画面下栏字幕牌排除主持人后锁定受访嘉宾：{host_reasons}"

    vlm_guest_labels: list[str] = []
    vlm_host_labels: list[str] = []
    if not ocr_locked and cfg and (guest_name or original_title or channel):
        sheet_path = work_dir / "hero_frames" / "guest_clusters.jpg"
        sheet_bytes = _build_cluster_contact_sheet(clusters, out_path=sheet_path)
        if sheet_bytes:
            labels = [chr(ord("A") + i) for i in range(len(clusters))]
            label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
            stats_lines = []
            for idx_c, cl in enumerate(clusters):
                ev = ocr_evals[idx_c]
                ocr_txt = " / ".join(ev["ocr_lines"][:4]) if ev["ocr_lines"] else "无明显名牌"
                stats_lines.append(
                    f"- Speaker {labels[idx_c]}: 单人镜头 {cl['solo_count']} 次 / 总出镜 {cl['total_count']} 次 | 下栏OCR: {ocr_txt}"
                )
            try:
                from ..llm import ClipCutLLM, DEFAULT_MULTIMODAL_FALLBACK_MODELS

                models_cfg = cfg.get("models", {})
                llm = ClipCutLLM(models_cfg)
                mm_model = str(models_cfg.get("multimodal_model") or "qwen3-vl-plus")
                mm_prov = str(models_cfg.get("multimodal_provider") or "dashscope")
                mm_fb = list(models_cfg.get("multimodal_fallback_models") or DEFAULT_MULTIMODAL_FALLBACK_MODELS)
                prompt = (
                    "这是一期访谈/播客节目中提取的几位说话人的画面拼接对比图（顶部标注为 Speaker A, Speaker B, ...；"
                    "每列上方为人物特写，下方为完整16:9节目画面）。\n"
                    f"原视频标题：{original_title or '未知'}\n"
                    f"频道/节目名：{channel or '未知'}\n"
                    f"本期受访嘉宾 / 主角姓名：{guest_name or '受访核心嘉宾'}\n"
                    + (f"节目简介：{description[:360]}\n" if description else "")
                    + "各说话人统计与下栏文字线索：\n"
                    + "\n".join(stats_lines)
                    + "\n\n请严格依据以下客观证据判断哪些说话人是本期受访嘉宾（被采访者，而非主持人/提问者），多位嘉宾按首次出镜顺序排列：\n"
                    "1. 优先读取下方完整画面中的人物名牌/字幕条（如公司名、职位、媒体名、Editor/Host 等）；\n"
                    "2. 严禁仅凭年龄、白发、西装等外貌刻板印象猜测“谁像高管或主持人”；\n"
                    "3. 参考节目画面中手持纸笔/提问姿态以及单人出镜与总出镜占比。\n"
                    f"可选编号：{', '.join(labels)}。\n"
                    "仅返回严格 JSON（不要加 markdown 代码块）：\n"
                    '{"guest_labels": ["A"], "host_labels": ["B"], "reason": "基于画面名牌/线索说明识别依据"}'
                )
                res = llm.generate_json(
                    prompt=prompt,
                    model=mm_model,
                    provider=mm_prov,
                    fallback_models=mm_fb,
                    temperature=0.0,
                    max_output_tokens=512,
                    media_bytes=sheet_bytes,
                    media_mime="image/jpeg",
                )
                parsed = res.parsed if isinstance(res.parsed, dict) else {}
                vlm_guest_labels = [
                    lbl[-1:]
                    for lbl in (str(x).strip().upper() for x in (parsed.get("guest_labels") or []))
                    if lbl and lbl[-1:] in label_to_idx
                ]
                raw_lbl = str(parsed.get("guest_label") or "").strip().upper()
                legacy_lbl = raw_lbl[-1:] if raw_lbl else ""
                if legacy_lbl in label_to_idx and legacy_lbl not in vlm_guest_labels:
                    vlm_guest_labels.insert(0, legacy_lbl)
                if vlm_guest_labels:
                    guest_idx = label_to_idx[vlm_guest_labels[0]]
                    verified_by = "vlm"
                    reason = str(parsed.get("reason") or reason).strip()
                    vlm_host_labels = [
                        lbl[-1:]
                        for lbl in (str(x).strip().upper() for x in (parsed.get("host_labels") or []))
                        if lbl and lbl[-1:] in label_to_idx
                    ]
            except Exception:
                pass

    # Only speakers the VLM classified as guests join the guest list; everyone
    # it did not name stays a host, so a second guest is never mistaken for one
    # and the host never reaches a portrait cover.
    host_indices = {i for i in range(len(clusters)) if i != guest_idx}
    if vlm_host_labels:
        host_indices = {label_to_idx[lbl] for lbl in vlm_host_labels}
        vlm_named = {label_to_idx[lbl] for lbl in vlm_guest_labels} | host_indices
        host_indices |= {i for i in range(len(clusters)) if i not in vlm_named}
    guest_indices = [i for i in range(len(clusters)) if i not in host_indices]
    guest_indices.sort(key=lambda i: (float(clusters[i].get("first_seen", 0.0)), i))

    prof = GuestProfile(
        version=GUEST_PROFILE_VERSION,
        source=str(source_video),
        guest_name=guest_name,
        guest_embedding=clusters[guest_idx]["centroid"],
        guest_embeddings=[clusters[i]["centroid"] for i in guest_indices],
        host_embeddings=[clusters[i]["centroid"] for i in sorted(host_indices)],
        verified_by=verified_by,
        reason=reason,
    )
    _save_guest_profile(work_dir, prof)
    return prof


def _ensure_face_detector_binary() -> Path | None:
    """Compile and cache macOS Apple Vision face detector binary on first use."""
    if not SWIFT_FACE_SRC.exists():
        return None
    if FACE_BIN_PATH.exists():
        try:
            if FACE_BIN_PATH.stat().st_mtime >= SWIFT_FACE_SRC.stat().st_mtime:
                return FACE_BIN_PATH
        except OSError:
            pass
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    FACE_BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [swiftc, "-O", str(SWIFT_FACE_SRC), "-o", str(FACE_BIN_PATH)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode == 0 and FACE_BIN_PATH.exists():
        return FACE_BIN_PATH
    return None


def detect_faces_batch(image_paths: list[Path]) -> dict[str, list[FaceBox]]:
    """Run batch Apple Vision face capture quality & embedding extraction on a list of frames."""
    existing = [str(p) for p in image_paths if p.exists()]
    if not existing:
        return {}
    bin_path = _ensure_face_detector_binary()
    if bin_path is None:
        return {p: [] for p in existing}

    try:
        res = subprocess.run(
            [str(bin_path), *existing],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {p: [] for p in existing}
        raw = json.loads(res.stdout)
        out: dict[str, list[FaceBox]] = {}
        for p in existing:
            boxes = []
            for item in raw.get(p) or []:
                boxes.append(
                    FaceBox(
                        x=float(item.get("x", 0.0)),
                        y=float(item.get("y", 0.0)),
                        w=float(item.get("w", 0.0)),
                        h=float(item.get("h", 0.0)),
                        quality=float(item.get("quality", 0.5)),
                        yaw=float(item.get("yaw", 0.0)),
                        embedding=_decode_emb_b64(item.get("emb_b64")),
                    )
                )
            out[p] = boxes
        return out
    except Exception:
        return {p: [] for p in existing}


def _compute_luma_and_sharpness(img_path: Path) -> tuple[float, float]:
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((160, 90), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32)
    mean_luma = float(arr.mean())
    gx = float(np.abs(np.diff(arr, axis=1)).mean())
    gy = float(np.abs(np.diff(arr, axis=0)).mean())
    sharpness = min(1.5, (gx + gy) / 18.0)
    return mean_luma, sharpness


def score_candidate_frame(
    img_path: Path,
    faces: list[FaceBox],
    prefer_two_shot: bool = False,
    guest_profile: GuestProfile | None = None,
    prefer_guest_solo: bool | None = None,
) -> tuple[float, list[FaceBox], bool]:
    """
    Score a candidate frame for cover / PiP aesthetics with guest-protagonist enforcement.
    Rejects very dark frames, tiny screen-share PiP corner faces, and host-only shots.
    """
    try:
        mean_luma, sharpness = _compute_luma_and_sharpness(img_path)
    except Exception:
        return 0.0, [], False

    if mean_luma < 24.0:
        return 0.05, [], False

    annotated = annotate_faces_with_guest(faces, guest_profile)
    valid = [f for f in annotated if f.h >= 0.16 and f.w >= 0.08]
    if not valid:
        base = min(0.45, 0.15 + 0.1 * sharpness + min(0.15, mean_luma / 600.0))
        return round(base, 4), [], False

    solo_priority = (not prefer_two_shot) if prefer_guest_solo is None else bool(prefer_guest_solo)

    # Sort descending by area * quality
    ranked = sorted(valid, key=lambda f: f.w * f.h * (0.5 + f.quality), reverse=True)

    # Check for clean two-shot framing (host + guest side by side)
    if len(ranked) >= 2:
        top_pair = sorted(ranked[:3], key=lambda f: f.cx)
        best_two: tuple[FaceBox, FaceBox] | None = None
        best_sep = 0.0
        for i in range(len(top_pair)):
            for j in range(i + 1, len(top_pair)):
                a, b = top_pair[i], top_pair[j]
                sep = abs(b.cx - a.cx)
                if sep >= 0.22 and min(a.h, b.h) >= 0.18 and min(a.w, b.w) >= 0.10 and sep > best_sep:
                    best_two = (a, b)
                    best_sep = sep
        if best_two is not None:
            a, b = best_two
            avg_q = (a.quality + b.quality) * 0.5
            max_bottom = max(a.bottom, b.bottom)
            bottom_safety = 0.6 if max_bottom <= 0.74 else max(0.0, 0.6 - (max_bottom - 0.74) * 2.5)
            yaw_bonus = max(0.0, 0.35 - 0.25 * (abs(a.yaw) + abs(b.yaw)) * 0.5)
            two_shot_bonus = 0.25 if solo_priority else 1.15
            guest_adj = 0.0
            if guest_profile is not None:
                if a.is_guest is True or b.is_guest is True:
                    guest_adj = 0.8
                elif a.is_guest is False and b.is_guest is False:
                    score = 2.6 + two_shot_bonus + 1.8 * avg_q + bottom_safety + yaw_bonus + 0.3 * sharpness
                    return round(min(0.55, score - 3.8), 4), [a, b], True
                elif guest_profile.host_embeddings:
                    guest_adj = -2.0
            score = 2.6 + two_shot_bonus + 1.8 * avg_q + bottom_safety + yaw_bonus + 0.3 * sharpness + guest_adj
            return round(score, 4), [a, b], True

    # Single dominant portrait
    dom = ranked[0]
    if 0.22 <= dom.h <= 0.65:
        size_score = 0.9 if solo_priority else 0.8
    elif dom.h < 0.22:
        size_score = 0.3
    elif dom.h <= 0.72:
        size_score = 0.55
    else:
        size_score = 0.1
    center_bonus = max(0.0, 0.45 * (1.0 - abs(dom.cx - 0.5) * 1.4))
    bottom_safety = 0.55 if dom.bottom <= 0.74 else max(0.0, 0.55 - (dom.bottom - 0.74) * 2.2)
    yaw_bonus = max(0.0, 0.4 - 0.45 * abs(dom.yaw))
    score = 1.6 + 2.2 * dom.quality + size_score + center_bonus + bottom_safety + yaw_bonus + 0.25 * sharpness
    if guest_profile is not None:
        if dom.is_guest is True:
            score += 2.3 if solo_priority else 1.5
        elif dom.is_guest is False:
            score = min(0.55, score - 3.8)
    return round(score, 4), [dom], False


def _extract_single_frame(video_path: Path, timestamp_s: float, out_path: Path) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, timestamp_s):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024


def _serialize_frame(sf: SelectedFrame) -> dict[str, Any]:
    return {
        "image_path": str(sf.image_path),
        "timestamp_s": round(sf.timestamp_s, 3),
        "is_two_shot": sf.is_two_shot,
        "score": sf.score,
        "from_fallback": sf.from_fallback,
        "faces": [
            {
                "x": f.x,
                "y": f.y,
                "w": f.w,
                "h": f.h,
                "quality": f.quality,
                "yaw": f.yaw,
                "is_guest": f.is_guest,
                "guest_index": f.guest_index,
                **({"emb_b64": eb} if (eb := _encode_emb_b64(f.embedding)) else {}),
            }
            for f in sf.faces
        ],
    }


def _deserialize_frame(data: dict[str, Any]) -> SelectedFrame | None:
    p = Path(str(data.get("image_path") or ""))
    if not p.exists():
        return None
    faces = [
        FaceBox(
            x=float(f.get("x", 0.0)),
            y=float(f.get("y", 0.0)),
            w=float(f.get("w", 0.0)),
            h=float(f.get("h", 0.0)),
            quality=float(f.get("quality", 0.5)),
            yaw=float(f.get("yaw", 0.0)),
            embedding=_decode_emb_b64(f.get("emb_b64")),
            is_guest=f.get("is_guest"),
            guest_index=(
                int(f["guest_index"])
                if isinstance(f.get("guest_index"), (int, float))
                else None
            ),
        )
        for f in (data.get("faces") or [])
    ]
    return SelectedFrame(
        image_path=p,
        timestamp_s=float(data.get("timestamp_s", 0.0)),
        faces=faces,
        is_two_shot=bool(data.get("is_two_shot", False)),
        score=float(data.get("score", 0.0)),
        from_fallback=bool(data.get("from_fallback", False)),
    )


def build_hero_portrait_pool(
    source_video: Path,
    duration_s: float,
    work_dir: Path,
    prefer_two_shot: bool = False,
    guest_name: str = "",
    channel: str = "",
    original_title: str = "",
    description: str = "",
    cfg: dict[str, Any] | None = None,
) -> list[SelectedFrame]:
    """Build and cache up to 6 top-scoring guest-verified portrait / two-shot frames across the full video."""
    hero_dir = work_dir / "hero_frames"
    index_path = hero_dir / "index.json"
    if index_path.exists():
        try:
            cached = json.loads(index_path.read_text(encoding="utf-8"))
            if cached.get("schema") == HERO_POOL_SCHEMA_VERSION and cached.get("source") == str(source_video):
                loaded = [x for item in (cached.get("frames") or []) if (x := _deserialize_frame(item)) is not None]
                if loaded:
                    return loaded
        except Exception:
            pass

    if not source_video.exists() or duration_s <= 1.0:
        return []

    hero_dir.mkdir(parents=True, exist_ok=True)
    intro_lo = max(1.0, duration_s * 0.01)
    intro_hi = max(intro_lo + 1.0, min(95.0, duration_s * 0.12))
    raw_timestamps: list[float] = [
        min(intro_hi, max(intro_lo, t)) for t in (15.0, 35.0, 55.0, 75.0) if t < duration_s * 0.85
    ]
    lo = duration_s * 0.06
    hi = max(lo + 5.0, duration_s * 0.94)
    ratios = np.linspace(0.0, 1.0, 16)
    for r in ratios:
        raw_timestamps.append(lo + float(r) * (hi - lo))

    sample_ts: list[float] = []
    for ts in sorted(raw_timestamps):
        if not sample_ts or (ts - sample_ts[-1]) >= 3.0:
            sample_ts.append(ts)

    cands: list[tuple[float, Path]] = []
    for idx, ts in enumerate(sample_ts):
        fp = hero_dir / f"cand_{idx:02d}.jpg"
        if _extract_single_frame(source_video, ts, fp):
            cands.append((ts, fp))

    if not cands:
        return []

    faces_map = detect_faces_batch([p for _, p in cands])
    guest_profile = identify_guest_profile(
        sampled_frames=cands,
        faces_map=faces_map,
        source_video=source_video,
        work_dir=work_dir,
        guest_name=guest_name,
        channel=channel,
        original_title=original_title,
        description=description,
        cfg=cfg,
    )
    prefer_solo = not prefer_two_shot
    scored: list[SelectedFrame] = []
    for ts, fp in cands:
        sc, valid_faces, is_two = score_candidate_frame(
            fp,
            faces_map.get(str(fp), []),
            prefer_two_shot=prefer_two_shot,
            guest_profile=guest_profile,
            prefer_guest_solo=prefer_solo,
        )
        if valid_faces and sc >= 1.2:
            scored.append(
                SelectedFrame(
                    image_path=fp,
                    timestamp_s=ts,
                    faces=valid_faces,
                    is_two_shot=is_two,
                    score=sc,
                    from_fallback=False,
                )
            )

    scored.sort(key=lambda x: x.score, reverse=True)
    guest_scored = [x for x in scored if any(f.is_guest is True for f in x.faces)]
    pool_base = guest_scored if (guest_profile is not None and guest_scored) else scored
    guest_solos = [x for x in pool_base if (not x.is_two_shot) and any(f.is_guest is True for f in x.faces)]
    guest_two_shots = [x for x in pool_base if x.is_two_shot]

    # Keep the best solo frame of every guest so a portrait cover can always
    # fall back to the first-appearing guest, not just the highest-scoring one.
    best_per_guest: dict[int, SelectedFrame] = {}
    for item in sorted(guest_solos, key=lambda x: x.score, reverse=True):
        rank = solo_guest_rank(item)
        if rank is not None and rank < 99 and rank not in best_per_guest:
            best_per_guest[rank] = item

    curated: list[SelectedFrame] = []
    seen_paths: set[Path] = set()
    ordered_candidates = (
        ([best_per_guest[r] for r in sorted(best_per_guest)] + guest_solos[:4] + guest_two_shots[:2] + pool_base)
        if prefer_solo
        else ([best_per_guest[r] for r in sorted(best_per_guest)] + guest_two_shots[:4] + guest_solos[:2] + pool_base)
    )
    for item in ordered_candidates:
        if item.image_path in seen_paths:
            continue
        curated.append(item)
        seen_paths.add(item.image_path)
        if len(curated) >= 6:
            break
    for item in guest_solos[:2]:
        if item.image_path not in seen_paths:
            if len(curated) >= 6:
                curated[-1] = item
            else:
                curated.append(item)
            seen_paths.add(item.image_path)
    curated.sort(key=lambda x: x.score, reverse=True)
    kept = curated[:6]
    if not kept:
        # Still keep highest-clarity middle frame if vision detected zero faces
        ts, fp = cands[len(cands) // 2]
        sc, valid_faces, is_two = score_candidate_frame(
            fp,
            faces_map.get(str(fp), []),
            prefer_two_shot=prefer_two_shot,
            guest_profile=guest_profile,
            prefer_guest_solo=prefer_solo,
        )
        kept = [SelectedFrame(image_path=fp, timestamp_s=ts, faces=valid_faces, is_two_shot=is_two, score=sc, from_fallback=False)]

    kept_paths = {x.image_path for x in kept}
    for _, fp in cands:
        if fp not in kept_paths:
            fp.unlink(missing_ok=True)

    index_path.write_text(
        json.dumps(
            {
                "schema": HERO_POOL_SCHEMA_VERSION,
                "source": str(source_video),
                "frames": [_serialize_frame(x) for x in kept],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return kept


def _fallback_from_hero_pool(hero_pool: list[SelectedFrame], fallback_index: int) -> SelectedFrame | None:
    if not hero_pool:
        return None
    solo_guests = [sf for sf in hero_pool if (not sf.is_two_shot) and any(f.is_guest is True for f in sf.faces)]
    guest_frames = [sf for sf in hero_pool if any(f.is_guest is True for f in sf.faces)]
    pool = solo_guests or guest_frames or hero_pool
    picked = pool[fallback_index % len(pool)]
    return SelectedFrame(
        image_path=picked.image_path,
        timestamp_s=picked.timestamp_s,
        faces=picked.faces,
        is_two_shot=picked.is_two_shot,
        score=picked.score,
        from_fallback=True,
    )


def selected_frame_cache_path(sample_dir: Path, cache_key: str) -> Path:
    """Cache file for a clip's chosen frame, versioned by the selection algorithm."""
    return sample_dir / f"{cache_key}_selected_{HERO_POOL_SCHEMA_VERSION}.jpg"


def select_best_frame_for_interval(
    source_video: Path,
    start_s: float,
    end_s: float,
    work_dir: Path,
    cache_key: str,
    hero_pool: list[SelectedFrame],
    fallback_index: int = 0,
    prefer_two_shot: bool = False,
    guest_profile: GuestProfile | None = None,
    prefer_guest_solo: bool = True,
    sample_count: int = 10,
) -> SelectedFrame | None:
    """Select the sharpest, cleanest guest portrait/two-shot frame in [start_s, end_s], or fallback to hero_pool."""
    if not source_video.exists():
        return _fallback_from_hero_pool(hero_pool, fallback_index)

    dur = max(1.0, end_s - start_s)
    pad = min(2.0, dur * 0.08)
    lo = start_s + pad
    hi = max(lo + 0.5, end_s - pad)
    sample_dir = work_dir / "cover_candidates"
    sample_dir.mkdir(parents=True, exist_ok=True)

    cands: list[tuple[float, Path]] = []
    for i, frac in enumerate(np.linspace(0.08, 0.92, max(2, sample_count))):
        ts = lo + float(frac) * (hi - lo)
        fp = sample_dir / f"{cache_key}_{i}.jpg"
        if _extract_single_frame(source_video, ts, fp):
            cands.append((ts, fp))

    faces_map = detect_faces_batch([p for _, p in cands])
    best_sf: SelectedFrame | None = None
    best_host: SelectedFrame | None = None
    guest_frames = 0
    host_frames = 0
    for ts, fp in cands:
        raw = faces_map.get(str(fp), [])
        sc, valid_faces, is_two = score_candidate_frame(
            fp,
            raw,
            prefer_two_shot=prefer_two_shot,
            guest_profile=guest_profile,
            prefer_guest_solo=prefer_guest_solo,
        )
        sf = SelectedFrame(
            image_path=fp,
            timestamp_s=ts,
            faces=valid_faces,
            is_two_shot=is_two,
            score=sc,
            from_fallback=False,
        )
        if best_sf is None or sf.score > best_sf.score:
            best_sf = sf
        if guest_profile is None or not valid_faces:
            continue
        # Screen-time tally: the clip's cover follows whoever is on screen
        # most, so a host-led clip is not stamped with a guest two-shot.
        if any(f.is_guest is True for f in valid_faces):
            guest_frames += 1
            continue
        host_frames += 1
        host_sc, host_faces, host_two = score_candidate_frame(
            fp,
            raw,
            prefer_two_shot=prefer_two_shot,
            guest_profile=None,
            prefer_guest_solo=prefer_guest_solo,
        )
        if host_faces and host_sc >= 1.2:
            host_sf = SelectedFrame(
                image_path=fp,
                timestamp_s=ts,
                faces=annotate_faces_with_guest(host_faces, guest_profile),
                is_two_shot=host_two,
                score=host_sc - (0.5 if host_two else 0.0),
                from_fallback=False,
            )
            if best_host is None or host_sf.score > best_host.score:
                best_host = host_sf

    # Check if we got a valid crisp guest-verified portrait/two-shot inside this interval
    has_guest = best_sf is not None and any(f.is_guest is True for f in best_sf.faces)
    guest_ok = (guest_profile is None) or has_guest
    host_led = best_host is not None and host_frames > guest_frames
    if not host_led and best_sf is not None and best_sf.faces and best_sf.score >= 1.2 and guest_ok:
        chosen_raw = selected_frame_cache_path(sample_dir, cache_key)
        best_sf.image_path.replace(chosen_raw)
        for _, fp in cands:
            fp.unlink(missing_ok=True)
        return SelectedFrame(
            image_path=chosen_raw,
            timestamp_s=best_sf.timestamp_s,
            faces=best_sf.faces,
            is_two_shot=best_sf.is_two_shot,
            score=best_sf.score,
            from_fallback=False,
        )

    # Host-led clip, or a guest frame too weak to use: keep the clip's own
    # speaker instead of borrowing a guest frame from elsewhere in the video.
    if best_host is not None:
        chosen_raw = selected_frame_cache_path(sample_dir, cache_key)
        best_host.image_path.replace(chosen_raw)
        for _, fp in cands:
            fp.unlink(missing_ok=True)
        return SelectedFrame(
            image_path=chosen_raw,
            timestamp_s=best_host.timestamp_s,
            faces=best_host.faces,
            is_two_shot=best_host.is_two_shot,
            score=best_host.score,
            from_fallback=False,
        )

    # No usable face at all (screen share, graphics): rotate through hero_pool.
    for _, fp in cands:
        fp.unlink(missing_ok=True)
    fb = _fallback_from_hero_pool(hero_pool, fallback_index)
    return fb if fb is not None else best_sf


def _pick_primary_face(cands: list[FaceBox]) -> FaceBox:
    first_guests = [f for f in cands if f.is_guest is True and f.guest_index == 0]
    guests = [f for f in cands if f.is_guest is True]
    non_hosts = [f for f in cands if f.is_guest is not False]
    pool = first_guests or guests or non_hosts or cands
    return max(pool, key=lambda f: f.w * f.h * (0.5 + f.quality))


def crop_frame_face_safe(
    img: Image.Image,
    target_w: int,
    target_h: int,
    faces: list[FaceBox],
    safe_bottom_ratio: float = 0.71,
) -> tuple[Image.Image, list[FaceBox]]:
    """
    Aspect-fill resize img to (target_w, target_h).
    On two-shot horizontal->portrait crops, locks onto the Guest face instead of the seam or host.
    If faces extend below safe_bottom_ratio, gently zoom up to 1.22x and anchor downward
    so faces lift clear of the bottom overlay box without slicing heads.
    """
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        return img.resize((target_w, target_h)), faces

    s_ar = orig_w / orig_h
    t_ar = target_w / target_h
    if s_ar >= t_ar:
        base_vh = 1.0
        base_vw = (orig_h * t_ar) / orig_w
    else:
        base_vw = 1.0
        base_vh = (orig_w / t_ar) / orig_h

    active_faces = list(faces or [])
    if len(active_faces) >= 2:
        span_x = max(f.x + f.w for f in active_faces) - min(f.x for f in active_faces)
        if span_x > base_vw * 0.90:
            active_faces = [_pick_primary_face(active_faces)]

    zoom = 1.0
    if active_faces:
        max_b = max(f.bottom for f in active_faces)
        min_t = min(f.y for f in active_faces)
        mapped_b = max_b / base_vh
        if mapped_b > safe_bottom_ratio and max_b < 0.96:
            # New bottom ratio when bottom-anchored is 1 - zoom * (1 - mapped_b)
            denom = max(0.05, 1.0 - mapped_b)
            needed_zoom = (1.0 - safe_bottom_ratio) / denom
            max_headroom_zoom = min(1.22, 1.0 / max(0.65, 1.0 - max(0.0, min_t - 0.04)))
            zoom = max(1.0, min(1.22, max_headroom_zoom, needed_zoom))

    vw = min(1.0, base_vw / zoom)
    vh = min(1.0, base_vh / zoom)

    if len(active_faces) >= 2:
        span_x = max(f.x + f.w for f in active_faces) - min(f.x for f in active_faces)
        if span_x > vw * 0.90:
            active_faces = [_pick_primary_face(active_faces)]

    if active_faces:
        avg_cx = sum(f.cx for f in active_faces) / len(active_faces)
        vx0 = max(0.0, min(1.0 - vw, avg_cx - vw * 0.5))
        max_b = max(f.bottom for f in active_faces)
        min_t = min(f.y for f in active_faces)
        if zoom > 1.001 or base_vh < 0.999:
            # Prefer shifting crop window downward (larger vy0) to lift faces above bottom box
            ideal_vy0 = min(1.0 - vh, max(0.0, max_b - safe_bottom_ratio * vh))
            max_safe_head = max(0.0, min_t - 0.04 * vh)
            vy0 = min(ideal_vy0, max_safe_head, 1.0 - vh)
        else:
            vy0 = 0.0
    else:
        vx0 = (1.0 - vw) * 0.5
        vy0 = (1.0 - vh) * 0.5

    px0 = int(round(vx0 * orig_w))
    py0 = int(round(vy0 * orig_h))
    px1 = max(px0 + 1, int(round((vx0 + vw) * orig_w)))
    py1 = max(py0 + 1, int(round((vy0 + vh) * orig_h)))
    cropped = img.crop((px0, py0, px1, py1)).resize((target_w, target_h), Image.Resampling.LANCZOS)

    new_faces: list[FaceBox] = []
    for f in faces:
        ix0 = max(f.x, vx0)
        iy0 = max(f.y, vy0)
        ix1 = min(f.x + f.w, vx0 + vw)
        iy1 = min(f.y + f.h, vy0 + vh)
        iw = max(0.0, ix1 - ix0)
        ih = max(0.0, iy1 - iy0)
        orig_area = max(1e-9, f.w * f.h)
        if (iw * ih) / orig_area < 0.35:
            continue
        nx = max(0.0, min(1.0, (ix0 - vx0) / vw))
        ny = max(0.0, min(1.0, (iy0 - vy0) / vh))
        nw = max(0.0, min(1.0 - nx, iw / vw))
        nh = max(0.0, min(1.0 - ny, ih / vh))
        new_faces.append(
            FaceBox(
                x=nx,
                y=ny,
                w=nw,
                h=nh,
                quality=f.quality,
                yaw=f.yaw,
                embedding=f.embedding,
                is_guest=f.is_guest,
            )
        )
    return cropped, new_faces


def compose_cinema_fit_width_frame(
    img: Image.Image,
    target_w: int,
    target_h: int,
    faces: list[FaceBox],
) -> tuple[Image.Image, list[FaceBox]]:
    """
    Preserve the complete 16:9 two-shot framing inside a 4:3 (e.g. 1080x810) canvas
    over a darkened ambient-blurred backdrop, leaving top room for badges and bottom room for the title plate.
    """
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        return img.resize((target_w, target_h)), faces

    rgba = img.convert("RGBA")
    s_ar = orig_w / orig_h
    t_ar = target_w / target_h
    if s_ar >= t_ar:
        crop_w = int(round(orig_h * t_ar))
        cx0 = max(0, (orig_w - crop_w) // 2)
        amb = rgba.crop((cx0, 0, min(orig_w, cx0 + crop_w), orig_h))
    else:
        crop_h = int(round(orig_w / t_ar))
        cy0 = max(0, (orig_h - crop_h) // 2)
        amb = rgba.crop((0, cy0, orig_w, min(orig_h, cy0 + crop_h)))

    amb = amb.resize((target_w, target_h), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=30))
    veil = Image.new("RGBA", (target_w, target_h), (6, 12, 16, 165))
    canvas = Image.alpha_composite(amb, veil)

    fit_w = target_w
    fit_h = max(1, min(target_h, int(round(target_w / s_ar))))
    y_offset = max(0, min(target_h - fit_h, int(target_h * 0.095)))

    fg = rgba.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
    canvas.paste(fg, (0, y_offset))

    new_faces: list[FaceBox] = []
    for f in faces:
        ny = max(0.0, min(1.0, (y_offset + f.y * fit_h) / target_h))
        nh = max(0.0, min(1.0 - ny, (f.h * fit_h) / target_h))
        new_faces.append(
            FaceBox(
                x=max(0.0, min(1.0, f.x)),
                y=ny,
                w=max(0.0, min(1.0 - f.x, f.w)),
                h=nh,
                quality=f.quality,
                yaw=f.yaw,
                embedding=f.embedding,
                is_guest=f.is_guest,
            )
        )
    return canvas, new_faces


def crop_pip_portrait(
    img: Image.Image,
    target_w: int,
    target_h: int,
    faces: list[FaceBox],
) -> Image.Image:
    """Crop an image cleanly to target_w x target_h centered slightly above midpoint around faces."""
    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        return img.resize((target_w, target_h))

    s_ar = orig_w / orig_h
    t_ar = target_w / target_h
    if s_ar >= t_ar:
        vh = 1.0
        vw = (orig_h * t_ar) / orig_w
    else:
        vw = 1.0
        vh = (orig_w / t_ar) / orig_h

    if faces:
        avg_cx = sum(f.cx for f in faces) / len(faces)
        avg_cy = sum(f.cy for f in faces) / len(faces)
        vx0 = max(0.0, min(1.0 - vw, avg_cx - vw * 0.5))
        vy0 = max(0.0, min(1.0 - vh, avg_cy - vh * 0.42))
        min_t = min(f.y for f in faces)
        vy0 = min(vy0, max(0.0, min_t - 0.03 * vh))
    else:
        vx0 = (1.0 - vw) * 0.5
        vy0 = (1.0 - vh) * 0.42

    px0 = int(round(vx0 * orig_w))
    py0 = int(round(vy0 * orig_h))
    px1 = max(px0 + 1, int(round((vx0 + vw) * orig_w)))
    py1 = max(py0 + 1, int(round((vy0 + vh) * orig_h)))
    return img.crop((px0, py0, px1, py1)).resize((target_w, target_h), Image.Resampling.LANCZOS)
