#!/usr/bin/env python3
"""Step 2c：把複查修正套回 _2b_corrected.srt，擋下貼到隔壁條目的修正。

複查 subagent 有時把第 N 條的修正寫到第 N+1 條的時間上：真正講過的那句被蓋掉，前一句重複。
實測 111 部舊片約 1,200 個改動裡有 50 個左右。這種修正不套用、列在 misplaced；
同一段達 3 個就不寫輸出，exit 2，該段要重做。
"""

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

from srt_merge_segments import TS_RE, normalize, split_blocks, strip_tool_residue, ts_to_ms

MIN_CHARS = 4
MAX_DISTANCE = 3
MAX_OWN_KEPT = 0.5
MIN_SIMILARITY = 0.65
MAX_MISPLACED_PER_SEGMENT = 3


def parse_times(line):
    match = TS_RE.match(line.strip())
    return tuple(ts_to_ms(ts) for ts in match.groups()) if match else None


def read_fixes(path):
    """回傳 [(時間軸原文, 文字行)]。容忍時間軸前多寫一行序號。"""
    fixes = []
    for block in split_blocks(path):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if index is not None and lines[index + 1:]:
            fixes.append((lines[index], lines[index + 1:]))
    return fixes


def misplaced_from(originals, i, lines):
    """修正其實是前後 1–3 條的句子時，回傳那一條的位置。"""
    own = originals[i]
    text = normalize("".join(lines))
    if min(len(own), len(text)) < MIN_CHARS:
        return None
    blocks = SequenceMatcher(None, own, text, autojunk=False).get_matching_blocks()
    if sum(b.size for b in blocks if b.size > 1) / len(own) >= MAX_OWN_KEPT:
        return None
    candidates = {text, *(normalize(line) for line in lines)}
    similarity, source = max((
        (SequenceMatcher(None, candidate, originals[j], autojunk=False).ratio(), j)
        for j in range(max(0, i - MAX_DISTANCE), min(len(originals), i + MAX_DISTANCE + 1))
        if j != i
        for candidate in candidates if len(candidate) >= MIN_CHARS
    ), default=(0, None))
    return source if similarity >= MIN_SIMILARITY else None


def main():
    parser = argparse.ArgumentParser(description="Apply Step 2c review fixes to the corrected SRT.")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--corrected", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    blocks = [block.strip().split("\n") for block in split_blocks(args.corrected)]
    cues = [b for b in blocks if len(b) >= 2 and parse_times(b[1])]
    position = {parse_times(cue[1]): i for i, cue in enumerate(cues)}
    originals = [normalize("".join(strip_tool_residue(cue[2:])[0])) for cue in cues]

    applied, misplaced, unmatched, failed = {}, [], [], []
    files = Path(args.workdir).glob("_review_seg_*_fixes.txt")
    for path in sorted(files, key=lambda p: int(re.search(r"_seg_(\d+)_", p.name).group(1))):
        n = int(re.search(r"_seg_(\d+)_", path.name).group(1))
        count = 0
        for time_line, lines in read_fixes(path):
            i = position.get(parse_times(time_line))
            if i is None:
                unmatched.append({"n": n, "time": time_line, "text": "\n".join(lines)})
                continue
            source = misplaced_from(originals, i, lines)
            if source is None:
                applied[i] = lines
                continue
            count += 1
            misplaced.append({
                "n": n,
                "time": time_line,
                "kept": "\n".join(cues[i][2:]),
                "fix": "\n".join(lines),
                "looks_like": f"{cues[source][1]} {' '.join(cues[source][2:])}",
            })
        if count >= MAX_MISPLACED_PER_SEGMENT:
            failed.append(n)

    report = {"gate": "fail" if failed else "pass", "failed_segments": failed,
              "applied": len(applied), "misplaced": misplaced, "unmatched": unmatched}
    if not failed:
        for i, lines in applied.items():
            cues[i][2:] = lines
        Path(args.output).write_text(
            "\n\n".join("\n".join(block) for block in blocks) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
