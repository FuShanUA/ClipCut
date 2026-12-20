from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from clipcut.render import frame_selector as fs
from clipcut.render import renderer as r_mod
from clipcut.render.frame_selector import (
    FaceBox,
    GuestProfile,
    SelectedFrame,
    annotate_faces_with_guest,
    identify_guest_profile,
    solo_guest_rank,
)


def _frame(path: Path, ts: float, faces: list[FaceBox], two_shot: bool = False, score: float = 4.0) -> SelectedFrame:
    return SelectedFrame(image_path=path, timestamp_s=ts, faces=faces, is_two_shot=two_shot, score=score)


def _face(is_guest: bool | None, guest_index: int | None = None, x: float = 0.4) -> FaceBox:
    return FaceBox(x=x, y=0.2, w=0.2, h=0.4, quality=0.8, is_guest=is_guest, guest_index=guest_index)


def test_solo_guest_rank_prefers_indexed_guests_and_rejects_two_shots(tmp_path: Path):
    img = tmp_path / "f.jpg"
    assert solo_guest_rank(_frame(img, 1.0, [_face(True, 1)])) == 1
    assert solo_guest_rank(_frame(img, 1.0, [_face(True, None)])) == 99
    assert solo_guest_rank(_frame(img, 1.0, [_face(False)])) is None
    assert solo_guest_rank(_frame(img, 1.0, [_face(True, 0)], two_shot=True)) is None


def test_portrait_frame_uses_first_guest_even_when_later_guest_scores_higher(tmp_path: Path):
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    host = tmp_path / "host.jpg"
    for p in (first, second, host):
        Image.new("RGB", (64, 64), (90, 90, 90)).save(p)
    pool = [
        _frame(second, 40.0, [_face(True, 1)], score=5.2),
        _frame(first, 12.0, [_face(True, 0)], score=3.6),
        _frame(host, 70.0, [_face(False)], score=4.9),
    ]
    two_shot = _frame(tmp_path / "two.jpg", 50.0, [_face(True, 1), _face(False, x=0.7)], two_shot=True, score=5.0)
    two_shot.image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (90, 90, 90)).save(two_shot.image_path)
    assert r_mod._pick_portrait_frame(two_shot, pool).image_path == first
    # A solo frame of the second guest still yields to the first guest.
    assert r_mod._pick_portrait_frame(pool[0], pool).image_path == first
    # The clip's own first-guest frame is kept.
    assert r_mod._pick_portrait_frame(pool[1], pool).image_path == first
    # A host-led clip keeps its own host frame instead of borrowing a guest.
    assert r_mod._pick_portrait_frame(pool[2], pool).image_path == host
    # A two-shot in a host-led clip still resolves to a single guest.
    assert r_mod._pick_portrait_frame(two_shot, [pool[0]]).image_path == second


def test_host_led_interval_keeps_its_own_speaker_frame(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    sample_dir = work / "cover_candidates"
    sample_dir.mkdir(parents=True)
    frames: list[Path] = []

    def fake_extract(video, ts, out_path):
        Image.new("RGB", (640, 360), (120, 130, 140)).save(out_path)
        frames.append(Path(out_path))
        return True

    host_emb = [1.0 if i == 0 else 0.0 for i in range(8)]
    guest_emb = [1.0 if i == 1 else 0.0 for i in range(8)]
    monkeypatch.setattr(fs, "_extract_single_frame", fake_extract)

    def fake_detect(paths):
        out = {}
        for idx, p in enumerate(paths):
            host_face = FaceBox(x=0.4, y=0.2, w=0.2, h=0.4, quality=0.8, embedding=list(host_emb))
            if idx == 0:
                # One brief two-shot that happens to include the guest.
                out[str(p)] = [
                    FaceBox(x=0.1, y=0.2, w=0.2, h=0.4, quality=0.8, embedding=list(host_emb)),
                    FaceBox(x=0.65, y=0.2, w=0.2, h=0.4, quality=0.8, embedding=list(guest_emb)),
                ]
            else:
                out[str(p)] = [host_face]
        return out

    monkeypatch.setattr(
        fs,
        "detect_faces_batch",
        fake_detect,
    )
    profile = GuestProfile(guest_embedding=guest_emb, guest_embeddings=[guest_emb], host_embeddings=[host_emb])
    hero = _frame(tmp_path / "hero.jpg", 999.0, [_face(True, 0)], score=6.0)
    Image.new("RGB", (64, 64), (90, 90, 90)).save(hero.image_path)
    src = tmp_path / "src.mp4"
    src.write_bytes(b"video")

    picked = fs.select_best_frame_for_interval(
        source_video=src,
        start_s=100.0,
        end_s=200.0,
        work_dir=work,
        cache_key="clip_x",
        hero_pool=[hero],
        guest_profile=profile,
        prefer_guest_solo=True,
    )
    assert picked is not None and not picked.from_fallback
    assert picked.image_path == fs.selected_frame_cache_path(sample_dir, "clip_x")
    assert picked.faces and all(f.is_guest is False for f in picked.faces)


def test_annotate_faces_marks_guest_order_from_multi_guest_profile():
    def unit(i: int) -> list[float]:
        v = [0.0] * 8
        v[i] = 1.0
        return v

    profile = GuestProfile(
        guest_embedding=unit(0),
        guest_embeddings=[unit(0), unit(1)],
        host_embeddings=[unit(2)],
    )

    def near(i: int) -> list[float]:
        return [1.0 if j == i else 0.02 for j in range(8)]

    faces = [_face(None), _face(None), _face(None)]
    faces[0].embedding = near(1)
    faces[1].embedding = near(2)
    faces[2].embedding = near(0)
    out = annotate_faces_with_guest(faces, profile)
    assert [(f.is_guest, f.guest_index) for f in out] == [(True, 1), (False, None), (True, 0)]


def test_identify_guest_profile_orders_additional_guests_by_first_appearance(tmp_path: Path, monkeypatch):
    work_dir = tmp_path / "work"
    frames: list[tuple[float, Path]] = []
    faces_map: dict[str, list[FaceBox]] = {}
    # Speaker A appears first, then B, then C; each shows up alone twice.
    schedule = [(10.0, 0), (20.0, 1), (30.0, 2), (40.0, 0), (50.0, 1), (60.0, 2)]
    for idx, (ts, speaker) in enumerate(schedule):
        p = work_dir / f"f{idx}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (320, 180), (80, 90, 100)).save(p)
        emb = [1.0 if j == speaker else 0.0 for j in range(8)]
        emb[(speaker + 3) % 8] = 0.05
        faces_map[str(p)] = [FaceBox(x=0.4, y=0.2, w=0.2, h=0.4, quality=0.8, embedding=emb)]
        frames.append((ts, p))

    monkeypatch.setattr(fs, "_extract_cluster_lower_third_ocr", lambda clusters: None)
    monkeypatch.setattr(fs, "_build_cluster_contact_sheet", lambda clusters, out_path: b"sheet")

    class FakeLLM:
        def __init__(self, models_cfg):
            pass

        def generate_json(self, **kwargs):
            # VLM names B and C as guests and A as the host.
            return SimpleNamespace(parsed={"guest_labels": ["B", "C"], "host_labels": ["A"], "reason": "test"})

    monkeypatch.setattr("clipcut.llm.ClipCutLLM", FakeLLM)
    profile = identify_guest_profile(
        sampled_frames=frames,
        faces_map=faces_map,
        source_video=tmp_path / "src.mp4",
        work_dir=work_dir,
        guest_name="嘉宾B",
        channel="频道",
        original_title="标题",
        description="",
        cfg={"models": {}},
    )
    assert profile is not None and profile.verified_by == "vlm"
    assert len(profile.guest_embeddings) == 2
    # B (first seen at 20s) comes before C (first seen at 30s); A is the host.
    assert profile.guest_embeddings[0][1] > 0.9
    assert profile.guest_embeddings[1][2] > 0.9
    assert len(profile.host_embeddings) == 1 and profile.host_embeddings[0][0] > 0.9
    saved = json.loads((work_dir / "hero_frames" / "guest_profile.json").read_text(encoding="utf-8"))
    assert len(saved["guest_embs_b64"]) == 2


class _FakeAutoSub:
    def __init__(self, fail: bool = False):
        self.calls: list[dict] = []
        self.fail = fail

    def generate_cover(self, video_path, output_path, title, orientation="landscape", **kwargs):
        if self.fail:
            raise RuntimeError("boom")
        self.calls.append({"video": video_path, "out": output_path, "title": title, "orientation": orientation, **kwargs})
        Image.new("RGB", (8, 8), (1, 2, 3)).save(output_path)


def _write(tmp_path: Path, fake, *, width, height, crop=None, blurs=None, video=True):
    out = tmp_path / "cover.jpg"
    vid = tmp_path / "clip.mp4"
    if video:
        vid.write_bytes(b"x")
    rendered: list[int] = []

    def render() -> Image.Image:
        rendered.append(1)
        return Image.new("RGB", (width, height), (200, 10, 10))

    r_mod._write_cover_jpeg(
        out,
        width=width,
        height=height,
        title="标题",
        published_date="2026-12-20",
        video_path=vid if video else None,
        crop_rect=crop,
        blur_regions=blurs,
        comment_orientation=None,
        allow_autosub=True,
        render_clipcut=render,
    )
    return out, rendered


def test_landscape_cover_routes_to_autosub_and_portrait_stays_in_clipcut(tmp_path: Path, monkeypatch):
    fake = _FakeAutoSub()
    monkeypatch.setattr(r_mod, "_load_autosub_cover_utils", lambda: fake)
    out, rendered = _write(tmp_path, fake, width=1920, height=1080)
    assert fake.calls[0]["orientation"] == "wide" and not rendered
    assert Image.open(out).size == (8, 8)

    out, rendered = _write(tmp_path, fake, width=1080, height=1440)
    assert len(fake.calls) == 1 and rendered == [1]
    assert Image.open(out).size == (1080, 1440)


def test_landscape_cover_falls_back_to_clipcut_for_crop_blur_or_autosub_failure(tmp_path: Path, monkeypatch):
    fake = _FakeAutoSub()
    monkeypatch.setattr(r_mod, "_load_autosub_cover_utils", lambda: fake)
    _, rendered = _write(tmp_path, fake, width=1920, height=1080, crop=object())
    _, rendered2 = _write(tmp_path, fake, width=1920, height=1080, blurs=[object()])
    _, rendered3 = _write(tmp_path, fake, width=1920, height=1080, video=False)
    assert rendered == [1] and rendered2 == [1] and rendered3 == [1]
    assert fake.calls == []

    failing = _FakeAutoSub(fail=True)
    monkeypatch.setattr(r_mod, "_load_autosub_cover_utils", lambda: failing)
    out, rendered4 = _write(tmp_path, failing, width=1080, height=810)
    assert rendered4 == [1] and Image.open(out).size == (1080, 810)


def test_clip_cover_hands_autosub_the_dominant_speaker_frame(tmp_path: Path, monkeypatch):
    fake = _FakeAutoSub()
    monkeypatch.setattr(r_mod, "_load_autosub_cover_utils", lambda: fake)
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"x")
    frame = tmp_path / "selected.jpg"
    Image.new("RGB", (1920, 1080), (90, 90, 90)).save(frame)
    out = tmp_path / "cover.jpg"
    r_mod._write_cover_jpeg(
        out,
        width=1920,
        height=1080,
        title="标题",
        published_date="",
        video_path=vid,
        crop_rect=None,
        blur_regions=None,
        comment_orientation=None,
        allow_autosub=True,
        render_clipcut=lambda: Image.new("RGB", (1920, 1080)),
        source_frame=frame,
    )
    assert fake.calls[0]["video"] == str(vid)
    assert fake.calls[0]["source_path"] == str(frame)
    # Without a chosen frame AutoSub still samples the video itself.
    r_mod._write_cover_jpeg(
        out,
        width=1920,
        height=1080,
        title="标题",
        published_date="",
        video_path=vid,
        crop_rect=None,
        blur_regions=None,
        comment_orientation=None,
        allow_autosub=True,
        render_clipcut=lambda: Image.new("RGB", (1920, 1080)),
    )
    assert "source_path" not in fake.calls[1]
