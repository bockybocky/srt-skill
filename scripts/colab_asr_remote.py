#!/usr/bin/env python3
"""Standalone remote ASR runner executed on Google Colab VMs.

Supports:
  --mode breeze : faster-whisper Breeze ASR 25 (float16, identical to cloud_asr.sh)
  --mode vv     : VibeVoice ASR with silence-aware ~30 min parts for >55 min media, one split retry per
                  bad part, and a checkpoint after every part so a rerun can resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

BREEZE_MODEL_ID = "SoybeanMilk/faster-whisper-Breeze-ASR-25"
VV_MODEL_ID = "microsoft/VibeVoice-ASR"
VVC_RELEASE_URL = "https://github.com/Ar4ikov/vibevoice.c/releases/download/v0.5.1/vibevoice.c-0.5.1-linux-x86_64.tar.gz"
VVC_SHA256_URL = "https://github.com/Ar4ikov/vibevoice.c/releases/download/v0.5.1/vibevoice.c-0.5.1-linux-x86_64.tar.gz.sha256"
VVC_SOURCE_URL = "https://github.com/Ar4ikov/vibevoice.c.git"
VVC_EXPECTED_COMMIT = "1338cb00ddef2f13c61361164dee6e8371ff01fe"  # v0.5.1
VVC_EXPECTED_SHA256 = "2a67b06061b7714c684eb049289599df1ac32b80d36604c8cf847c254ee9e4cc"

# Media over 55 min is cut into ~28-35 min parts: 30 min is the length whose accuracy was measured,
# and shorter parts mean less work lost when one part or the VM fails.
MAX_PART_SEC = 2100.0
LONG_AUDIO_THRESHOLD_SEC = 3300.0
# faster-whisper builds features for the whole file in RAM, so multi-hour Breeze input is cut too.
BREEZE_LONG_THRESHOLD_SEC = 5400.0
BREEZE_MAX_PART_SEC = 3600.0


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def ffprobe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        check=True, text=True, capture_output=True,
    )
    return float(proc.stdout.strip())


def detect_silence_ends(path: Path) -> list[float]:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-af", "silencedetect=noise=-30dB:d=0.5", "-f", "null", "-",
        ],
        check=True, text=True, capture_output=True,
    )
    return [float(m.group(1)) for m in re.finditer(r"silence_end:\s*([0-9.]+)", proc.stderr)]


def choose_cut_points(total_sec: float, max_part_sec: float, silence_ends: list[float]) -> list[float]:
    if total_sec <= max_part_sec:
        return []
    part_count = int(math.ceil(total_sec / max_part_sec))
    spacing = total_sec / part_count
    usable = sorted({round(s, 6) for s in silence_ends if 0 < s < total_sec})
    cuts: list[float] = []
    for i in range(1, part_count):
        ideal = spacing * i
        nearby = [s for s in usable if s not in cuts and abs(s - ideal) <= 300.0]
        chosen = min(nearby, key=lambda s: (abs(s - ideal), s)) if nearby else ideal
        if 0 < chosen < total_sec and chosen not in cuts:
            cuts.append(chosen)
    return sorted(cuts)


def part_ranges(total_sec: float, cut_points: list[float]) -> list[dict[str, float]]:
    points = [0.0, *sorted(cut_points), total_sec]
    return [
        {"start": points[i], "end": points[i + 1], "dur": points[i + 1] - points[i]}
        for i in range(len(points) - 1)
    ]


def cut_part_wav(media_file: Path, output_wav: Path, start: float, duration: float, sample_rate: int = 24000) -> None:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-y",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
            "-i", str(media_file),
            "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le",
            str(output_wav),
        ],
        check=True,
    )


def normalize_segment(segment: dict[str, object], offset: float) -> dict[str, object] | None:
    start = segment.get("Start", segment.get("Start time", segment.get("start", segment.get("start_time", 0.0))))
    end = segment.get("End", segment.get("End time", segment.get("end", segment.get("end_time", start))))
    text = segment.get("Content", segment.get("text", segment.get("content", "")))
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    if not text or text == "[Silence]":
        return None
    try:
        st = float(start) + offset
        en = float(end) + offset
    except (TypeError, ValueError):
        return None
    return {"start": round(st, 3), "end": round(en, 3), "text": text}


def compute_vv_max_seq_len(max_part_dur: float) -> int:
    """Compute KV window size with headroom for long 40-55 min parts.

    30 min needs ~13.5k audio + ~10.2k text (~24k -> 32768).
    50 min needs ~22.5k audio + ~17k text + prompt (~41k -> 49152, ~10.7 GiB VRAM on T4).
    55 min needs ~24.8k audio + ~19k text + prompt (~45k -> 54272, ~11.1 GiB VRAM on T4).
    """
    needed = max_part_dur * 15.0 + 4096.0
    rounded = int(math.ceil(needed / 1024.0)) * 1024
    return max(32768, rounded)


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text)


def stitch_segments(segments: list[dict[str, object]]) -> list[dict[str, object]]:
    stitched: list[dict[str, object]] = []
    for segment in segments:
        if not stitched:
            stitched.append(segment)
            continue
        prev = stitched[-1]
        if (
            compact_text(str(segment["text"])) == compact_text(str(prev["text"]))
            and float(segment["start"]) - float(prev["end"]) <= 1.0
        ):
            prev["end"] = max(float(prev["end"]), float(segment["end"]))
            continue
        if float(segment["start"]) < float(prev["end"]):
            segment = dict(segment)
            segment["start"] = float(prev["end"])
        if float(segment["end"]) <= float(segment["start"]):
            continue
        stitched.append(segment)
    return stitched


def check_part_anomalies(part_idx: int, dur: float, segs: list[dict[str, object]], log_delta: str = "") -> list[str]:
    issues: list[str] = []
    if not segs:
        issues.append(f"part {part_idx}: empty output (0 segments for {dur:.1f}s audio)")
        return issues
    if log_delta and ("KV window is full" in log_delta or "VV_ERR_OVERFLOW" in log_delta):
        issues.append(f"part {part_idx}: stopped due to KV length limit (max-seq-len reached)")
    tail_gap = max(0.0, dur - float(segs[-1]["end"]))
    if tail_gap >= 30.0:
        issues.append(f"part {part_idx}: trailing gap {tail_gap:.1f}s (possible length truncation)")
    inner_gaps = [float(segs[0]["start"])] + [float(b["start"]) - float(a["end"]) for a, b in zip(segs, segs[1:])]
    max_inner = max(inner_gaps) if inner_gaps else 0.0
    if max_inner >= 30.0:
        issues.append(f"part {part_idx}: large internal gap detected ({max_inner:.1f}s)")
    return issues


def collect_gpu_info(env_dir: Path, session_name: str) -> str:
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "pod_id.txt").write_text(f"{session_name}\n", encoding="utf-8")
    p = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    (env_dir / "nvidia-smi.txt").write_text((p.stdout or "") + (p.stderr or ""), encoding="utf-8")
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    return q.stdout.strip()


# ---------- Breeze mode ----------

def ensure_breeze_venv(venv_dir: Path) -> Path:
    py = venv_dir / "bin" / "python"
    if py.exists():
        return py
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(["uv", "venv", "--python", "3.12", str(venv_dir)], check=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", str(py), "faster-whisper", "av<16", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"],
        check=True,
    )
    return py


def run_breeze_worker(args: argparse.Namespace) -> int:
    import ctypes
    venv_site = Path(sys.prefix) / "lib"
    for libdir in venv_site.glob("python*/site-packages/nvidia/*/lib"):
        if libdir.is_dir():
            for so in sorted(libdir.glob("libcublas*.so*")) + sorted(libdir.glob("libcudnn*.so*")):
                try:
                    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    import ctranslate2
    from faster_whisper import WhisperModel

    env_dir = Path(args.env_dir)
    gpu_info = collect_gpu_info(env_dir, args.session_name)

    request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    model_id = str(request.get("model_id") or BREEZE_MODEL_ID)
    audio_path = Path(request["audio_path"])
    json_path = Path(request["json_path"])
    language = str(request.get("language") or "zh")
    prompt = request.get("initial_prompt") or ""
    (env_dir / "prompt_sent.txt").write_text(str(prompt), encoding="utf-8")

    t_ld0 = time.monotonic()
    model = WhisperModel(model_id, device="cuda", compute_type="float16")
    load_s = time.monotonic() - t_ld0

    transcribe_kwargs: dict[str, object] = {
        "language": language,
        "task": "transcribe",
        "condition_on_previous_text": False,
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "compression_ratio_threshold": 2.4,
        "log_prob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "beam_size": 1,
        "word_timestamps": True,
        "vad_filter": False,
    }
    if isinstance(prompt, str) and prompt:
        transcribe_kwargs["initial_prompt"] = prompt

    audio_seconds = ffprobe_duration(audio_path)
    cuts: list[float] = []
    if audio_seconds > BREEZE_LONG_THRESHOLD_SEC:
        cuts = choose_cut_points(audio_seconds, BREEZE_MAX_PART_SEC, detect_silence_ends(audio_path))
    ranges = part_ranges(audio_seconds, cuts)

    t_inf0 = time.monotonic()
    segments: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="breezeparts-", dir=str(json_path.parent)) as td:
        for idx, part in enumerate(ranges, start=1):
            offset = float(part["start"])
            source = audio_path
            if len(ranges) > 1:
                source = Path(td) / f"part{idx}.wav"
                cut_part_wav(audio_path, source, offset, float(part["dur"]), sample_rate=16000)
            segments_iter, _info = model.transcribe(str(source), **transcribe_kwargs)
            for seg in segments_iter:
                segments.append({
                    "start": float(seg.start) + offset,
                    "end": float(seg.end) + offset,
                    "text": seg.text,
                    "words": [
                        {
                            "start": float(w.start) + offset,
                            "end": float(w.end) + offset,
                            "word": w.word,
                            "probability": float(w.probability),
                        }
                        for w in (seg.words or [])
                    ],
                })
            if len(ranges) > 1:
                source.unlink()
            print(f"[colab_asr_remote] breeze part {idx}/{len(ranges)} done, {len(segments)} segments so far", flush=True)
    infer_s = time.monotonic() - t_inf0

    write_json(json_path, segments)
    write_json(
        env_dir / "breeze_run.json",
        {
            "gpu": gpu_info,
            "model_id": model_id,
            "ctranslate2": ctranslate2.__version__,
            "model_load_s": round(load_s, 3),
            "inference_s": round(infer_s, 3),
            "audio_duration_s": round(audio_seconds, 3),
            "parts": len(ranges),
            "segments": len(segments),
        },
    )
    print(f"[colab_asr_remote] breeze done: {len(segments)} segments in {infer_s:.2f}s -> {json_path}", flush=True)
    return 0


# ---------- VibeVoice mode ----------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_vvc_binary(vv_dir: Path) -> Path:
    vv_bin = vv_dir / "vv_cli"
    if vv_bin.exists():
        return vv_bin
    vv_dir.mkdir(parents=True, exist_ok=True)
    tgz = vv_dir / "vibevoice.c-0.5.1-linux-x86_64.tar.gz"
    sha_f = vv_dir / "vibevoice.c-0.5.1-linux-x86_64.tar.gz.sha256"
    urllib.request.urlretrieve(VVC_RELEASE_URL, tgz)
    urllib.request.urlretrieve(VVC_SHA256_URL, sha_f)
    author_sha = sha_f.read_text(encoding="utf-8").strip().split()[0].lower()
    actual_sha = sha256_file(tgz).lower()
    if actual_sha != author_sha or actual_sha != VVC_EXPECTED_SHA256:
        raise RuntimeError(f"vibevoice.c SHA256 mismatch: actual={actual_sha} expected={VVC_EXPECTED_SHA256}")
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(vv_dir)
    found = next((p for p in vv_dir.rglob("vv_cli") if p.is_file()), None)
    if found is None:
        raise RuntimeError("vv_cli binary not found in archive")
    if found != vv_bin:
        shutil.copy2(found, vv_bin)
    os.chmod(vv_bin, 0o755)
    return vv_bin


def fetch_vvc_source(src: Path) -> None:
    """Check out the pinned commit into a fresh directory; a moved tag cannot change what we build."""
    if src.exists():
        shutil.rmtree(src)
    git = ["git", "-C", str(src)]
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    subprocess.run([*git, "fetch", "-q", "--depth", "1", VVC_SOURCE_URL, VVC_EXPECTED_COMMIT], check=True)
    subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != VVC_EXPECTED_COMMIT:
        raise RuntimeError(f"vibevoice.c source mismatch: actual={head} expected={VVC_EXPECTED_COMMIT}")


def ensure_vvc_binary_patched(vv_dir: Path, needs_large_prompt: bool) -> tuple[Path, str]:
    """Return (vv_cli_path, binary_kind).

    Uses sha256-verified v0.5.1 release binary when prompt fits stock limits
    (<=850 UTF-8 bytes and <32 commas). When prompt exceeds stock limits, builds
    v0.5.1 from source for the host GPU architecture with 16384B / 512-term buffers
    so original comma-separated prompts pass untruncated.
    """
    if not needs_large_prompt:
        return ensure_vvc_binary(vv_dir), "release-0.5.1"

    built_bin = vv_dir / "vv_cli_large_prompt"
    if built_bin.exists():
        return built_bin, "source-0.5.1-16k"

    vv_dir.mkdir(parents=True, exist_ok=True)
    src = vv_dir / "vvc_src"
    build = src / "build"
    fetch_vvc_source(src)

    patches = [
        ("include/vibevoice/inference.h", [("#define VV_HOTWORDS_MAX 1024", "#define VV_HOTWORDS_MAX 16384")]),
        ("src/inference/family.c", [("char buf[1024];", "char buf[16384];")]),
        ("src/server/api.c", [
            ("char fmt[32], prompt[1024], temperature[32];", "char fmt[32], prompt[16384], temperature[32];"),
            ("const char* hot[32];", "const char* hot[512];"),
            ("char hotbuf[1024];", "char hotbuf[16384];"),
            ("while (tok && n_hot < 32)", "while (tok && n_hot < 512)"),
            ("snprintf(prompt, 1024,", "snprintf(prompt, 16384,"),
        ]),
        ("cli/main.c", [
            ("char hotword_buf[512];", "char hotword_buf[16384];"),
            ("const char* hotword_list[32];", "const char* hotword_list[512];"),
            ("hotword_list, 32);", "hotword_list, 512);"),
        ]),
    ]
    for rel, repls in patches:
        p = src / rel
        txt = p.read_text(encoding="utf-8")
        for old, new in repls:
            if old not in txt:
                raise RuntimeError(f"vibevoice.c prompt patch no longer applies: {rel}: {old}")
            txt = txt.replace(old, new)
        p.write_text(txt, encoding="utf-8")

    cc = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0].replace(".", "")
    subprocess.run(
        [
            "cmake", "-B", str(build), "-S", str(src),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={cc}",
            "-DVV_BUILD_TESTS=OFF",
            "-DVV_BUILD_BENCH=OFF",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--target", "vv_cli", "-j"], check=True)
    shutil.copy2(build / "vv_cli", built_bin)
    os.chmod(built_bin, 0o755)
    return built_bin, f"source-0.5.1-16k-sm{cc}"


def prepare_vv_prompt_terms(prompt: str, max_bytes: int = 15000, max_terms: int = 500) -> tuple[str, list[str], list[str]]:
    """Keep comma-separated terms intact up to max_bytes / max_terms.

    Never silently truncates: returns (joined_prompt, kept_terms, dropped_terms)
    cutting strictly at term boundaries.
    """
    raw_terms = [t.strip() for t in prompt.split(",") if t.strip()]
    kept: list[str] = []
    dropped: list[str] = []
    used_bytes = 0
    for term in raw_terms:
        piece = (", " if kept else "") + term
        piece_b = len(piece.encode("utf-8"))
        if len(kept) < max_terms and used_bytes + piece_b <= max_bytes:
            kept.append(term)
            used_bytes += piece_b
        else:
            dropped.append(term)
    return ", ".join(kept), kept, dropped


def is_hard_failure(issues: list[str]) -> bool:
    """True when speech is missing outright, not merely a pause worth a look."""
    return any(k in i for i in issues for k in ("empty output", "request failed", "KV length limit", "trailing gap"))


def covered_seconds(segs: list[dict[str, object]]) -> float:
    return sum(max(0.0, float(s["end"]) - float(s["start"])) for s in segs)


def transcribe_with_retry(transcribe, idx: int, start: float, dur: float, silence_ends: list[float]):
    """Run one part; if it looks bad, rerun it once as two halves and keep whichever covers more speech.

    transcribe(idx, start, dur) -> (segments relative to start, issues). Returns (segments, issues, retried).
    """
    segs, issues = transcribe(idx, start, dur)
    if not issues or dur < 120.0:
        return segs, issues, False
    print(f"[colab_asr_remote] part {idx} looks incomplete; retrying it as two halves", flush=True)
    mid = choose_cut_points(dur, dur / 2 + 1.0, [s - start for s in silence_ends if start < s < start + dur])
    halves = part_ranges(dur, mid)
    new_segs: list[dict[str, object]] = []
    new_issues: list[str] = []
    for half in halves:
        h_segs, h_issues = transcribe(idx, start + float(half["start"]), float(half["dur"]))
        new_issues.extend(h_issues)
        for seg in h_segs:
            new_segs.append({
                "start": round(float(seg["start"]) + float(half["start"]), 3),
                "end": round(float(seg["end"]) + float(half["start"]), 3),
                "text": seg["text"],
            })
    old_key = (not is_hard_failure(issues), covered_seconds(segs))
    new_key = (not is_hard_failure(new_issues), covered_seconds(new_segs))
    if new_key > old_key:
        return new_segs, new_issues, True
    return segs, issues, True


def load_checkpoint(path: Path, identity: dict[str, object]) -> dict[str, dict[str, object]]:
    """Healthy parts from an earlier run of the same audio, terms and settings, keyed by range."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("identity") != identity:
        print("[colab_asr_remote] checkpoint belongs to different audio or settings; ignoring it", flush=True)
        return {}
    return {str(p["key"]): p for p in data.get("parts", []) if not is_hard_failure(p["issues"])}


def run_vv_vvc(args: argparse.Namespace, request: dict, env_dir: Path, gpu_info: str) -> int:
    import requests
    from huggingface_hub import hf_hub_download, snapshot_download

    audio_path = Path(request["audio_path"])
    json_path = Path(request["json_path"])
    prompt = str(request.get("prompt") or "")
    quant = str(request.get("vv_quant") or "int4")
    attn = str(request.get("vv_attn") or "auto")
    kv_cache = str(request.get("vv_kv_cache") or "fp16")

    raw_bytes = len(prompt.encode("utf-8"))
    raw_commas = prompt.count(",")
    needs_large_prompt = raw_bytes > 850 or raw_commas >= 32
    prompt_send, kept_terms, dropped_terms = prepare_vv_prompt_terms(
        prompt,
        max_bytes=15000 if needs_large_prompt else 850,
        max_terms=500 if needs_large_prompt else 32,
    )
    if dropped_terms:
        print(
            f"WARNING: VV terms truncated at term boundary: sent {len(kept_terms)} / {len(kept_terms) + len(dropped_terms)}, "
            f"dropped ({len(dropped_terms)}): {', '.join(dropped_terms)}",
            file=sys.stderr,
            flush=True,
        )
    (env_dir / "terms_sent.txt").write_text(f"{prompt_send}\n", encoding="utf-8")

    vv_bin, bin_kind = ensure_vvc_binary_patched(Path("/workspace/vv_c"), needs_large_prompt=needs_large_prompt)
    model_dir = Path("/workspace/models/VibeVoice-ASR")
    t_dl0 = time.monotonic()
    if not (model_dir / "config.json").exists():
        snapshot_download(repo_id=VV_MODEL_ID, local_dir=str(model_dir))
    if not (model_dir / "tokenizer.json").exists():
        tok = hf_hub_download(repo_id="Qwen/Qwen2.5-7B", filename="tokenizer.json")
        shutil.copy2(tok, model_dir / "tokenizer.json")
    dl_s = time.monotonic() - t_dl0

    write_json(env_dir / "vv_env.json", {
        "backend": "vibevoice.c",
        "binary_kind": bin_kind,
        "quant": quant,
        "attn": attn,
        "kv_cache": kv_cache,
        "gpu": gpu_info,
        "prompt_bytes": len(prompt_send.encode("utf-8")),
        "prompt_terms_sent": len(kept_terms),
        "prompt_terms_dropped": len(dropped_terms),
    })

    audio_seconds = ffprobe_duration(audio_path)
    silence_ends = detect_silence_ends(audio_path) if audio_seconds > LONG_AUDIO_THRESHOLD_SEC else []
    cut_points = choose_cut_points(
        audio_seconds,
        MAX_PART_SEC if audio_seconds > LONG_AUDIO_THRESHOLD_SEC else max(MAX_PART_SEC, audio_seconds),
        silence_ends,
    )
    ranges = part_ranges(audio_seconds, cut_points)
    for idx, part in enumerate(ranges, start=1):
        if float(part["dur"]) > 3600.0:
            raise RuntimeError(f"VibeVoice part {idx} exceeds 60-minute limit: {part['dur']:.1f}s")

    max_part_dur = max(float(p["dur"]) for p in ranges)
    max_seq_len = compute_vv_max_seq_len(max_part_dur)
    port = 8081
    srv_log = env_dir / "vv_server.log"
    cmd = [
        str(vv_bin), "serve",
        "--model", str(model_dir),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--slots", "1",
        "--quant", quant,
        "--attn", attn,
        "--kv-cache", kv_cache,
        "--max-seq-len", str(max_seq_len),
    ]
    identity = {
        "audio_sha256": sha256_file(audio_path),
        "prompt": prompt_send,
        "quant": quant,
        "kv_cache": kv_cache,
        "max_part_sec": MAX_PART_SEC,
    }
    checkpoint_path = env_dir / "vv_checkpoint.json"
    resumed = load_checkpoint(checkpoint_path, identity) if checkpoint_path.exists() else {}

    t_ld0 = time.monotonic()
    done_parts: list[dict[str, object]] = []

    with srv_log.open("w", encoding="utf-8") as logf, tempfile.TemporaryDirectory(
        prefix="vvparts-", dir=str(json_path.parent)
    ) as td:
        proc: subprocess.Popen | None = None

        def stop_server() -> None:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        def ensure_server() -> None:
            nonlocal proc
            if proc is not None and proc.poll() is None:
                return
            if proc is not None:
                print(f"WARNING: vv_cli serve died (rc={proc.returncode}); restarting it", file=sys.stderr, flush=True)
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 360:
                if proc.poll() is not None:
                    raise RuntimeError(f"vv_cli serve exited early (rc={proc.returncode})")
                try:
                    if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        return
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            raise RuntimeError("vv_cli serve timed out waiting for /health")

        def transcribe(idx: int, start: float, dur: float) -> tuple[list[dict[str, object]], list[str]]:
            pwav = Path(td) / "part.wav"
            segs: list[dict[str, object]] = []
            err_msg = ""
            log_pos = srv_log.stat().st_size
            try:
                cut_part_wav(audio_path, pwav, start, dur, sample_rate=24000)
                ensure_server()
                with pwav.open("rb") as fh:
                    resp = requests.post(
                        f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                        files={"file": (pwav.name, fh, "audio/wav")},
                        data={"response_format": "verbose_json", "prompt": prompt_send},
                        timeout=max(600.0, dur),
                    )
                resp.raise_for_status()
                for raw_seg in resp.json().get("segments", []):
                    norm = normalize_segment(raw_seg, 0.0) if isinstance(raw_seg, dict) else None
                    if norm is not None:
                        segs.append(norm)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                # A timed-out request keeps the only slot busy, so start the next one on a fresh server.
                stop_server()
            with srv_log.open("rb") as lf:
                lf.seek(log_pos)
                log_delta = lf.read().decode("utf-8", errors="replace")
            issues = check_part_anomalies(idx, dur, segs, log_delta=log_delta)
            if err_msg:
                issues.insert(0, f"part {idx}: request failed: {err_msg}")
            for iss in issues:
                print(f"WARNING: {iss}", file=sys.stderr, flush=True)
            return segs, issues

        try:
            if len(resumed) < len(ranges):
                ensure_server()
            load_s = time.monotonic() - t_ld0
            for idx, part in enumerate(ranges, start=1):
                start, dur = float(part["start"]), float(part["dur"])
                key = f"{start:.3f}+{dur:.3f}"
                if key in resumed:
                    done_parts.append(resumed[key])
                    print(f"[colab_asr_remote] vv part {idx}/{len(ranges)} reused from checkpoint", flush=True)
                else:
                    t_p0 = time.monotonic()
                    segs, issues, retried = transcribe_with_retry(transcribe, idx, start, dur, silence_ends)
                    seconds = round(time.monotonic() - t_p0, 2)
                    done_parts.append({
                        "key": key, "part": idx, "offset": start, "dur": dur, "seconds": seconds,
                        "retried": retried, "issues": issues, "segments": segs,
                    })
                    print(f"[colab_asr_remote] vv part {idx}/{len(ranges)} done: {len(segs)} segments in {seconds}s", flush=True)
                write_json(checkpoint_path, {"identity": identity, "parts": done_parts})
        finally:
            stop_server()

    merged: list[dict[str, object]] = []
    part_reports: list[dict[str, object]] = []
    failed_parts: list[dict[str, object]] = []
    for p in done_parts:
        for seg in p["segments"]:
            merged.append({
                "start": round(float(seg["start"]) + float(p["offset"]), 3),
                "end": round(float(seg["end"]) + float(p["offset"]), 3),
                "text": str(seg["text"]),
            })
        part_reports.append({**{k: v for k, v in p.items() if k not in ("key", "segments")}, "segments": len(p["segments"])})
        if p["issues"]:
            failed_parts.append({
                "part": p["part"], "offset": p["offset"], "dur": p["dur"],
                "issues": p["issues"], "missing": is_hard_failure(p["issues"]),
            })

    if not merged:
        raise RuntimeError(f"All VibeVoice parts failed or produced 0 segments: {failed_parts}")

    merged = stitch_segments(sorted(merged, key=lambda x: (float(x["start"]), float(x["end"]))))
    write_json(json_path, merged)
    write_json(
        env_dir / "vv_run.json",
        {
            "backend": "vibevoice.c",
            "binary_kind": bin_kind,
            "quant": quant,
            "attn": attn,
            "kv_cache": kv_cache,
            "max_seq_len": max_seq_len,
            "gpu": gpu_info,
            "download_s": round(dl_s, 3),
            "model_load_s": round(load_s, 3),
            "audio_seconds": round(audio_seconds, 3),
            "parts": len(ranges),
            "segments": len(merged),
            "part_reports": part_reports,
            "failed_parts": failed_parts,
        },
    )
    print(f"[colab_asr_remote] vv(vibevoice.c) done: {len(merged)} segments, max_seq_len={max_seq_len}, failed_parts={len(failed_parts)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["breeze", "vv"], required=True)
    ap.add_argument("--request-json", required=True)
    ap.add_argument("--env-dir", required=True)
    ap.add_argument("--session-name", required=True)
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()

    if args.mode == "breeze":
        if args.worker:
            return run_breeze_worker(args)
        py = ensure_breeze_venv(Path("/workspace/breeze-venv"))
        env = dict(os.environ)
        nvidia_libs = [str(p) for p in (Path("/workspace/breeze-venv") / "lib").glob("python*/site-packages/nvidia/*/lib") if p.is_dir()]
        if nvidia_libs:
            env["LD_LIBRARY_PATH"] = ":".join(nvidia_libs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        return subprocess.run([
            str(py), str(Path(__file__).resolve()),
            "--mode", "breeze", "--worker",
            "--request-json", args.request_json,
            "--env-dir", args.env_dir,
            "--session-name", args.session_name,
        ], env=env).returncode

    # VV mode (vibevoice.c)
    env_dir = Path(args.env_dir)
    gpu_info = collect_gpu_info(env_dir, args.session_name)
    request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    return run_vv_vvc(args, request, env_dir, gpu_info)


if __name__ == "__main__":
    raise SystemExit(main())
