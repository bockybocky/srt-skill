"""過長字幕拆句的時間分配：預設按字數，有對齊工具時用聲音切點。用替身，不載模型。"""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "srt_correct"))
import srt_split_align as a  # noqa: E402
from srt_postprocess import force_split  # noqa: E402

LONG = "這是前面比較長的一整段話而且還沒說完，後面短短的"


def _book():
    entries = [{"start_ms": 0, "end_ms": 2000, "text": "前一條"},
               {"start_ms": 2000, "end_ms": 8000, "text": LONG},
               {"start_ms": 8000, "end_ms": 9000, "text": "後一條"}]
    return entries, [force_split(dict(e)) for e in entries]


@pytest.fixture
def tool(tmp_path, monkeypatch):
    exe = tmp_path / "speech"
    exe.write_text("")
    exe.chmod(0o755)
    monkeypatch.setenv("SRT_ALIGN_BIN", str(exe))


def _words(cut_s):
    """替身：後段第一個字落在片段內 cut_s 秒，其餘字都給 0。"""
    def run(binary, media, t0, dur, text, timeout):
        return [(cut_s if ch == "後" else 0.0, ch) for ch in text if ch.strip()]
    return run


def test_split_time_follows_character_count():
    first, second = force_split({"start_ms": 0, "end_ms": 6000, "text": LONG})
    assert first["end_ms"] == second["start_ms"] == 6000 * 18 // 23
    assert second["end_ms"] == 6000


def test_aligned_cut_moves_only_the_inner_boundary(tool):
    entries, groups = _book()
    assert a.align_groups(entries, groups, "m.mp4", run=_words(6.5)) == 1
    assert [(p["start_ms"], p["end_ms"]) for p in groups[1]] == [(2000, 6500), (6500, 8000)]
    assert groups[0] == [entries[0]] and groups[2] == [entries[2]]


@pytest.mark.parametrize("cut", [0.5, 7.95, 12.0])
def test_implausible_cut_keeps_proportional_time(tool, cut):
    entries, groups = _book()
    before = [dict(p) for p in groups[1]]
    assert a.align_groups(entries, groups, "m.mp4", run=_words(cut)) == 0
    assert groups[1] == before


def test_mismatched_text_keeps_proportional_time(tool):
    entries, groups = _book()
    before = [dict(p) for p in groups[1]]
    assert a.align_groups(entries, groups, "m.mp4", run=lambda *x: [(1.0, "別的字")]) == 0
    assert groups[1] == before


def test_broken_tool_warns_once_and_keeps_proportional_time(tool, capsys):
    entries, groups = _book()
    entries, groups = entries * 2, groups + [[dict(p) for p in g] for g in groups]
    calls = []

    def run(*args):
        calls.append(1)
        raise subprocess.CalledProcessError(1, "speech")

    assert a.align_groups(entries, groups, "m.mp4", run=run) == 0
    assert len(calls) == 1
    assert capsys.readouterr().err.count("WARNING") == 1


def test_without_tool_nothing_runs(monkeypatch):
    monkeypatch.delenv("SRT_ALIGN_BIN", raising=False)
    entries, groups = _book()
    assert a.align_groups(entries, groups, "m.mp4", run=None) == 0


def test_punctuation_only_tokens_do_not_break_mapping():
    assert a.part_starts([(0.0, "，A"), (1.0, "好")], ["A -", "—好"]) == [0.0, 1.0]
