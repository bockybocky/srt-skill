"""過長字幕拆開後，用 Qwen3 ForcedAligner 從聲音找真正的切點（選用）。

需要 Apple 晶片的 Mac 與 speech-swift 的 `speech` 執行檔（SRT_ALIGN_BIN 指向它）。
沒設定、跑失敗或結果不合理的條目，保留 force_split 給的按字數比例時間。
"""

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "aufklarer/Qwen3-ForcedAligner-0.6B-CoreML-INT8"
MAX_WINDOW_MS = 28000  # 模型單次上限 30 秒
PAD_MS = 300
FIRST_TIMEOUT = 600  # 首次執行要下載並編譯模型
TIMEOUT = 60


def _chars(text):
    """只留文字與數字；對齊工具會丟掉單獨的標點。"""
    return re.sub(r"[\W_]", "", text)


def part_starts(words, texts):
    """每段文字第一個字的開始秒數；聽寫文字與對齊結果對不上時回 None。"""
    if _chars("".join(w for _, w in words)) != _chars("".join(texts)):
        return None
    at = [start for start, w in words for _ in _chars(w)]
    starts, pos = [], 0
    for text in texts:
        if not _chars(text):
            return None
        starts.append(at[pos])
        pos += len(_chars(text))
    return starts


def _plausible(edges, parts):
    """每條至少 0.2 秒，且不能快到每字不到 0.06 秒。"""
    return all(b - a >= max(200, 60 * len(_chars(p["text"])))
               for a, b, p in zip(edges, edges[1:], parts))


def _run_aligner(binary, media, t0_ms, dur_ms, text, timeout):
    with tempfile.TemporaryDirectory() as tmp:
        wav = str(Path(tmp) / "clip.wav")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t0_ms / 1000:.3f}", "-i", str(media),
                        "-t", f"{dur_ms / 1000:.3f}", "-vn", "-ac", "1", "-ar", "16000", wav],
                       check=True, capture_output=True, timeout=timeout)
        out = subprocess.run([binary, "align", wav, f"--text={text}", "--engine", "coreml",
                              "--aligner-model", MODEL, "--language", "Chinese"],
                             env={"SPEECH_COREML_COMPUTE_UNITS": "ane", **os.environ},
                             check=True, capture_output=True, text=True, timeout=timeout).stdout
    return [(float(s), w) for s, w in re.findall(r"^\[([\d.]+)s - [\d.]+s\] (.*)$", out, re.M)]


def align_groups(entries, groups, media, run=_run_aligner):
    """就地修正 groups 裡被拆開條目的切點，回傳成功對齊的條目數。

    entries[i] 是拆之前的條目，groups[i] 是它拆出來的各條。前後各帶一條當上下文。
    """
    todo = [i for i, g in enumerate(groups) if len(g) > 1]
    if not todo:
        return 0
    binary = os.environ.get("SRT_ALIGN_BIN", "")
    if not os.access(binary, os.X_OK) or not os.path.isfile(binary):
        print("未設定對齊工具（SRT_ALIGN_BIN），拆開的字幕按字數比例分配時間。", file=sys.stderr)
        return 0

    def one(i, timeout=TIMEOUT):
        lo, hi = max(0, i - 1), min(len(entries) - 1, i + 1)
        if entries[hi]["end_ms"] - entries[lo]["start_ms"] > MAX_WINDOW_MS:
            lo = hi = i
        if entries[hi]["end_ms"] - entries[lo]["start_ms"] > MAX_WINDOW_MS:
            return False
        t0 = max(0, entries[lo]["start_ms"] - PAD_MS)
        texts = [p["text"] for k in range(lo, hi + 1) for p in (groups[i] if k == i else [entries[k]])]
        first = i - lo  # groups[i] 第一條在 texts 裡的位置
        words = run(binary, media, t0, entries[hi]["end_ms"] + PAD_MS - t0, "\n".join(texts), timeout)
        starts = part_starts(words, texts)
        if starts is None:
            return False
        parts = groups[i]
        cuts = [t0 + round(s * 1000) for s in starts[first + 1:first + len(parts)]]
        edges = [entries[i]["start_ms"], *cuts, entries[i]["end_ms"]]
        if not _plausible(edges, parts):
            return False
        for p, a, b in zip(parts, edges, edges[1:]):
            p["start_ms"], p["end_ms"] = a, b
        return True

    # 第一條單獨跑：可能要下載編譯模型；工具本身壞掉也在這裡就停，不必每條都等逾時
    try:
        done = int(one(todo[0], FIRST_TIMEOUT))
    except (OSError, subprocess.SubprocessError) as e:
        print(f"WARNING: 對齊工具無法使用，拆開的字幕按字數比例分配時間：{e}", file=sys.stderr)
        return 0

    def safe(i):
        try:
            return one(i)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"WARNING: 一條字幕對齊失敗，改按字數比例：{e}", file=sys.stderr)
            return False

    with ThreadPoolExecutor(2) as pool:
        return done + sum(pool.map(safe, todo[1:]))
