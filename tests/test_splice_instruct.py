from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from clipcut.api.server import app
from clipcut.models import (
    ClipItem,
    MediaSource,
    ProjectManifest,
    SpliceConfig,
    SpliceSegment,
    Utterance,
)
from clipcut.pipeline import splice_instruct as si_mod
from clipcut.receipts import ProjectStore

client = TestClient(app)


def _utts() -> list[Utterance]:
    return [
        Utterance(id=i, start_s=float(i * 10), end_s=float(i * 10 + 9), zh=f"第{i}句", en=f"line {i}")
        for i in range(10)
    ]


def _manifest(tmp_path: Path, *, spliced: bool = True) -> tuple[ProjectManifest, ProjectStore]:
    store = ProjectStore(tmp_path / "work")
    segments = (
        [
            SpliceSegment(seg_id="s_01", start_s=0.0, end_s=39.0, enabled=True, label="提问"),
            SpliceSegment(seg_id="d_01", start_s=40.0, end_s=69.0, enabled=False, label="跑题：讲公司历史"),
            SpliceSegment(seg_id="s_02", start_s=70.0, end_s=99.0, enabled=True, label="正面回答"),
        ]
        if spliced
        else None
    )
    m = ProjectManifest(
        project_id="instruct-01",
        source=MediaSource(
            analysis_video=str(tmp_path / "source.mp4"),
            render_video=str(tmp_path / "source.mp4"),
            duration_s=100.0,
            work_dir=str(tmp_path / "work"),
            output_dir=str(tmp_path / "clips"),
            metadata_source="manual",
        ),
        utterances=_utts(),
        clips=[
            ClipItem(
                clip_id="c1",
                index=1,
                enabled=True,
                title="Alex 回答招聘标准",
                start_utt=0,
                end_utt=9,
                start_s=0.0,
                end_s=99.0,
                splice_edit=SpliceConfig(enabled=True, segments=segments) if segments else None,
            )
        ],
    )
    store.save(m)
    return m, store


def _fake_llm(monkeypatch, parsed: dict, captured: list[str] | None = None) -> None:
    class FakeLLM:
        def __init__(self, *a, **kw):
            pass

        def generate_json(self, prompt: str, **kw):
            if captured is not None:
                captured.append(prompt)
            return SimpleNamespace(
                provider="dashscope",
                model="mock",
                prompt_tokens=100,
                output_tokens=60,
                elapsed_ms=20,
                parsed=parsed,
            )

    monkeypatch.setattr(si_mod, "ClipCutLLM", FakeLLM)


def test_prompt_marks_current_state_and_envelope(tmp_path: Path):
    m, _ = _manifest(tmp_path)
    clip = m.clips[0]
    win = si_mod.collect_window(clip, m.utterances)
    prompt = si_mod.build_prompt(clip, win, "把讲公司历史那段也放回来")
    assert "envelope" in prompt
    assert "已删" in prompt and "跑题：讲公司历史" in prompt
    assert "把讲公司历史那段也放回来" in prompt
    # 包络外的句子标记为片外，避免模型顺手把它们纳入
    assert "片外" not in prompt.split("【字幕窗口")[0]


def test_instruct_endpoint_applies_and_records_receipt(tmp_path: Path, monkeypatch):
    from clipcut.api import server as srv

    m, store = _manifest(tmp_path)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    captured: list[str] = []
    _fake_llm(
        monkeypatch,
        {
            "segments": [
                {"start_utt": 0, "end_utt": 3, "enabled": True, "label": "提问"},
                {"start_utt": 7, "end_utt": 9, "enabled": True, "label": "正面回答"},
            ],
            "changes": ["删除 u0004-u0006：与问题无关的公司宣传"],
            "unresolved": "",
        },
        captured,
    )

    r = client.post(
        "/api/projects/instruct-01/clips/c1/splice/instruct",
        json={"instruction": "只留提问和最后的正面回答"},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["applied"] is True
    assert data["kept_seconds"] == 68.0
    assert data["changes"] == ["删除 u0004-u0006：与问题无关的公司宣传"]
    # 模型没提到的 39s-70s 区间按原状补回（原本就是已删段），并在 unresolved 中说明
    assert "未被指令覆盖" in data["unresolved"]

    clip = next(c for c in data["manifest"]["clips"] if c["clip_id"] == "c1")
    sp = clip["splice_edit"]
    assert sp["enabled"] is True
    enabled = [s for s in sp["segments"] if s["enabled"]]
    assert [(s["start_s"], s["end_s"]) for s in enabled] == [(0.0, 39.0), (70.0, 99.0)]

    actions = [r_.action for r_ in store.list_receipts()]
    assert "splice_instruct" in actions
    assert "apply_splice_instruct" in actions


def test_instruct_preview_mode_does_not_mutate(tmp_path: Path, monkeypatch):
    from clipcut.api import server as srv

    m, store = _manifest(tmp_path)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    _fake_llm(
        monkeypatch,
        {
            "segments": [
                {"start_utt": 0, "end_utt": 1, "enabled": True, "label": "提问"},
                {"start_utt": 2, "end_utt": 9, "enabled": False, "label": "全部删掉"},
            ],
            "changes": ["仅保留前两句"],
        },
    )

    r = client.post(
        "/api/projects/instruct-01/clips/c1/splice/instruct",
        json={"instruction": "只留前两句", "apply": False},
    )
    assert r.status_code == 200, r.text
    assert r.json()["applied"] is False
    reloaded = store.load()
    assert reloaded.clips[0].splice_edit is not None
    assert len([s for s in reloaded.clips[0].splice_edit.segments if s.enabled]) == 2


def test_instruct_rejects_empty_result_and_blank_instruction(tmp_path: Path, monkeypatch):
    from clipcut.api import server as srv

    m, store = _manifest(tmp_path)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    _fake_llm(monkeypatch, {"segments": [], "changes": []})

    r = client.post(
        "/api/projects/instruct-01/clips/c1/splice/instruct",
        json={"instruction": "随便"},
    )
    assert r.status_code == 400
    assert "剪接段" in r.json()["detail"]

    r_blank = client.post(
        "/api/projects/instruct-01/clips/c1/splice/instruct",
        json={"instruction": "   "},
    )
    assert r_blank.status_code == 400


def test_instruct_preserves_requested_reorder(tmp_path: Path, monkeypatch):
    """用户要求重排时，补未覆盖区间不得把播放顺序按时间重新排回去。"""
    from clipcut.api import server as srv

    m, store = _manifest(tmp_path)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    _fake_llm(
        monkeypatch,
        {
            "segments": [
                {"start_utt": 7, "end_utt": 9, "enabled": True, "label": "结尾挪到开头"},
                {"start_utt": 0, "end_utt": 3, "enabled": True, "label": "提问"},
            ],
            "changes": ["把结尾三句移到最前"],
        },
    )

    r = client.post(
        "/api/projects/instruct-01/clips/c1/splice/instruct",
        json={"instruction": "把结尾挪到开头"},
    )
    assert r.status_code == 200, r.text
    clip = next(c for c in r.json()["manifest"]["clips"] if c["clip_id"] == "c1")
    enabled = [s for s in clip["splice_edit"]["segments"] if s["enabled"]]
    assert [(s["start_s"], s["end_s"]) for s in enabled] == [(70.0, 99.0), (0.0, 39.0)]


def test_instruct_full_restore_clears_splice(tmp_path: Path, monkeypatch):
    """指令要求整段恢复时，剪接记录被清空而不是留一份等价于原片的配置。"""
    from clipcut.api import server as srv

    m, store = _manifest(tmp_path)
    monkeypatch.setattr(srv, "_get_store", lambda pid: store)
    _fake_llm(
        monkeypatch,
        {
            "segments": [{"start_utt": 0, "end_utt": 9, "enabled": True, "label": "整段连续"}],
            "changes": ["恢复全部被删段落"],
        },
    )

    r = client.post(
        "/api/projects/instruct-01/clips/c1/splice/instruct",
        json={"instruction": "把删掉的都放回来"},
    )
    assert r.status_code == 200, r.text
    clip = next(c for c in r.json()["manifest"]["clips"] if c["clip_id"] == "c1")
    assert clip["splice_edit"] is None
    assert r.json()["kept_seconds"] == 99.0
