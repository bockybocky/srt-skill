import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "srt_correct" / "srt_apply_review.py"
SOURCE = [
    "還有它裡面的一些 k 線特徵", "跟均線的表現", "而且重點是離 300 均不遠",
    "沒有到離 300 均很遠很遠的地方", "它卻出現箱子", "這個就是拼絕對地點",
    "所以在拼絕對地點之前", "那你前面有一些其他方法其他的機會",
]


def time_line(i):
    return f"00:00:{i * 2:02d},000 --> 00:00:{i * 2 + 2:02d},000"


def run(tmp_path, *segments):
    corrected = tmp_path / "x_2b_corrected.srt"
    corrected.write_text(
        "\n\n".join(f"{i + 1}\n{time_line(i)}\n{t}" for i, t in enumerate(SOURCE)) + "\n", encoding="utf-8")
    for n, fixes in enumerate(segments):
        text = fixes if isinstance(fixes, str) else "\n\n".join(f"{t}\n{x}" for t, x in fixes)
        (tmp_path / f"_review_seg_{n}_fixes.txt").write_text(text, encoding="utf-8")
    output = tmp_path / "x_2c_reviewed.srt"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--workdir", str(tmp_path),
         "--corrected", str(corrected), "--output", str(output)], capture_output=True, text=True)
    texts = [b.split("\n", 2)[2] for b in output.read_text(encoding="utf-8").strip().split("\n\n")] if output.exists() else None
    return proc.returncode, json.loads(proc.stdout), texts


def test_applies_fixes_and_tolerates_index_line(tmp_path):
    code, report, texts = run(
        tmp_path, [(time_line(0), "還有它裡面的一些K線特徵"), ("6\n" + time_line(5), "這個就是拼絕對低點")], "NO_FIXES")
    assert (code, report["applied"], report["misplaced"]) == (0, 2, [])
    assert texts == ["還有它裡面的一些K線特徵", *SOURCE[1:5], "這個就是拼絕對低點", *SOURCE[6:]]


def test_skips_fix_written_on_the_next_cue_from_real_incident(tmp_path):
    code, report, texts = run(tmp_path, [(time_line(1), "還有它裡面的一些K線特徵")])
    assert (code, report["applied"], texts) == (0, 0, SOURCE)
    assert report["misplaced"][0]["kept"] == "跟均線的表現"
    assert report["misplaced"][0]["looks_like"] == f"{time_line(0)} {SOURCE[0]}"


def test_three_misplaced_fixes_in_one_segment_fail_without_output(tmp_path):
    bad = [(time_line(1), "還有它裡面的一些K線特徵"), (time_line(4), "沒有到離300均很遠很遠的地方"),
           (time_line(7), "所以在拼絕對低點之前")]
    code, report, texts = run(tmp_path, [(time_line(5), "這個就是拼絕對低點")], bad)
    assert (code, report["failed_segments"], texts) == (2, [1], None)


def test_misplaced_fixes_are_counted_per_segment(tmp_path):
    code, report, _ = run(
        tmp_path, [(time_line(1), "還有它裡面的一些K線特徵"), (time_line(4), "沒有到離300均很遠很遠的地方")],
        [(time_line(7), "所以在拼絕對低點之前")])
    assert (code, len(report["misplaced"])) == (0, 3)


def test_allows_rewrite_that_resembles_no_neighbour(tmp_path):
    code, report, texts = run(tmp_path, [(time_line(4), "股價突破箱型整理")])
    assert (code, report["misplaced"], texts[4]) == (0, [], "股價突破箱型整理")


def test_reports_fix_whose_time_matches_nothing(tmp_path):
    code, report, texts = run(tmp_path, [("00:09:00,000 --> 00:09:02,000", "不存在的時間")])
    assert (code, report["applied"], texts) == (0, 0, SOURCE)
    assert report["unmatched"][0]["text"] == "不存在的時間"
