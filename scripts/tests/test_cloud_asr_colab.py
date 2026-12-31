"""Offline unit tests for scripts/cloud_asr_colab.sh using fake colab/ssh/scp binaries."""
from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
COLAB_SH = SCRIPTS / "cloud_asr_colab.sh"
CLOUD_ASR = SCRIPTS / "cloud_asr.sh"
SUBTITLE = SCRIPTS / "subtitle.sh"


FAKE_COLAB = r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >>"$FAKE_COLAB_LOG"
state_file="$FAKE_COLAB_STATE"
touch "$state_file"

cmd="${1:-}"
shift || true
case "$cmd" in
    usage)
        if [[ "${FAKE_COLAB_LOGGED_OUT:-0}" == "1" ]]; then
            echo "Not logged in" >&2
            exit 1
        fi
        printf 'Current balance: %s compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n' "${FAKE_COLAB_BALANCE:-50.00}"
        ;;
    sessions)
        if [[ "${FAKE_COLAB_SESSIONS_FAIL:-0}" == "1" ]]; then
            echo "API error" >&2
            exit 1
        fi
        if [[ ! -s "$state_file" ]]; then
            echo "[colab] No active sessions found on server."
        else
            while IFS= read -r s; do
                [[ -n "$s" ]] && printf '[%s] GPU READY\n' "$s"
            done <"$state_file"
        fi
        ;;
    new)
        sname=""
        gpu=""
        while [[ $# -gt 0 ]]; do
            case "$1" in
                -s|--session) sname="$2"; shift 2 ;;
                --gpu) gpu="$2"; shift 2 ;;
                *) shift ;;
            esac
        done
        if [[ ",${FAKE_COLAB_FAIL_GPUS:-}," == *",$gpu,"* ]]; then
            echo "ColabRequestError: POST /tun/m/assign?accelerator=${gpu}: Service Unavailable" >&2
            exit 1
        fi
        printf '%s\n' "$sname" >>"$state_file"
        echo "[colab] Creating session '${sname}'..."
        echo "[colab] Session READY."
        ;;
    stop)
        sname=""
        while [[ $# -gt 0 ]]; do
            case "$1" in
                -s|--session) sname="$2"; shift 2 ;;
                *) shift ;;
            esac
        done
        if [[ "${FAKE_COLAB_STOP_FAIL:-0}" == "1" ]]; then
            echo "Stop failed" >&2
            exit 1
        fi
        tmp="${state_file}.tmp"
        grep -vxF "$sname" "$state_file" >"$tmp" || true
        mv "$tmp" "$state_file"
        echo "[colab] Session terminated."
        ;;
    exec)
        exit 0
        ;;
    ssh)
        echo "PROXY_INVOKED $*" >>"$FAKE_COLAB_LOG"
        exit 0
        ;;
    *)
        exit 1
        ;;
esac
"""

FAKE_SSH = r"""#!/usr/bin/env bash
set -euo pipefail
printf 'ssh %s\n' "$*" >>"$FAKE_SSH_LOG"
# Detect -O check / -O exit / -fN master
for arg in "$@"; do
    case "$arg" in
        check)
            [[ -f "${FAKE_SSH_MASTER_FLAG}" ]] && exit 0 || exit 1
            ;;
        exit)
            rm -f "${FAKE_SSH_MASTER_FLAG}"
            exit 0
            ;;
        -fN)
            if [[ "${FAKE_SSH_CONNECT_FAIL:-0}" == "1" ]]; then
                exit 255
            fi
            touch "${FAKE_SSH_MASTER_FLAG}"
            exit 0
            ;;
    esac
done
# Last argument is the remote command
remote_cmd="${!#}"
if [[ "$remote_cmd" == *"echo SSH_READY"* ]]; then
    echo "SSH_READY"
    exit 0
fi
if [[ "$remote_cmd" == *"nvidia-smi"* ]]; then
    if [[ "${FAKE_CUDA_FAIL:-0}" == "1" ]]; then
        exit 0
    fi
    echo "Tesla T4"
    exit 0
fi
if [[ "$remote_cmd" == *"echo SRT_POLL"* ]]; then
    n=$(cat "$FAKE_REMOTE_DIR/polls" 2>/dev/null || echo 0)
    echo $((n + 1)) >"$FAKE_REMOTE_DIR/polls"
    if [[ "$n" -lt "${FAKE_POLL_DROP:-0}" ]]; then
        exit 255
    fi
    if [[ -n "${FAKE_POLL_LINE:-}" ]]; then
        echo "$FAKE_POLL_LINE"
        exit 0
    fi
    echo "SRT_POLL $(cat "$FAKE_REMOTE_DIR/env/exit_code" 2>/dev/null || echo RUNNING) 0 ${FAKE_PARTS_DONE:-0}"
    exit 0
fi
if [[ "$remote_cmd" == *"colab_asr_remote.py"* ]]; then
    mkdir -p "$FAKE_REMOTE_DIR/env"
    if [[ "${FAKE_INFER_FAIL:-0}" == "1" ]]; then
        [[ -z "${FAKE_CHECKPOINT:-}" ]] || printf '%s\n' "$FAKE_CHECKPOINT" >"$FAKE_REMOTE_DIR/env/vv_checkpoint.json"
        echo 1 >"$FAKE_REMOTE_DIR/env/exit_code"
        exit 0
    fi
    echo 0 >"$FAKE_REMOTE_DIR/env/exit_code"
    if [[ "$remote_cmd" == *"--mode vv"* ]]; then
        printf '%s\n' "$FAKE_VV_RAW_JSON" >"$FAKE_REMOTE_DIR/${FAKE_BASENAME}.vv.raw.json"
        printf '%s\n' "$FAKE_VV_RUN_JSON" >"$FAKE_REMOTE_DIR/env/vv_run.json"
        printf '{"backend":"vibevoice.c"}\n' >"$FAKE_REMOTE_DIR/env/vv_env.json"
        printf 'mock-terms\n' >"$FAKE_REMOTE_DIR/env/terms_sent.txt"
    else
        printf '%s\n' "$FAKE_BREEZE_RAW_JSON" >"$FAKE_REMOTE_DIR/${FAKE_BASENAME}.cloud.json"
        printf '{"model_id":"SoybeanMilk/faster-whisper-Breeze-ASR-25"}\n' >"$FAKE_REMOTE_DIR/env/breeze_run.json"
        printf '\n' >"$FAKE_REMOTE_DIR/env/prompt_sent.txt"
        printf '{}\n' >"$FAKE_REMOTE_DIR/env/asr_request.json"
    fi
    printf 'Tesla T4\n' >"$FAKE_REMOTE_DIR/env/nvidia-smi.txt"
    printf 'mock-session\n' >"$FAKE_REMOTE_DIR/env/pod_id.txt"
    exit 0
fi
exit 0
"""

FAKE_SCP = r"""#!/usr/bin/env bash
set -euo pipefail
printf 'scp %s\n' "$*" >>"$FAKE_SSH_LOG"
# Last two args are src dst
n=$#
args=("$@")
src="${args[$((n-2))]}"
dst="${args[$((n-1))]}"
if [[ "$src" == root@colab:* ]]; then
    rpath="${src#root@colab:}"
    rel="${rpath#/workspace/srt_asr/}"
    if [[ -f "$FAKE_REMOTE_DIR/$rel" ]]; then
        mkdir -p "$(dirname "$dst")"
        cp "$FAKE_REMOTE_DIR/$rel" "$dst"
        exit 0
    fi
    exit 1
else
    rpath="${dst#root@colab:}"
    rel="${rpath#/workspace/srt_asr/}"
    mkdir -p "$(dirname "$FAKE_REMOTE_DIR/$rel")"
    cp "$src" "$FAKE_REMOTE_DIR/$rel"
    exit 0
fi
"""


def _make_wav(path: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(path)],
        check=True,
    )
    return path


def _setup_harness(tmp_path: Path, extra_env: dict[str, str] | None = None, basename: str = "demo") -> tuple[Path, Path, dict[str, str]]:
    wav = _make_wav(tmp_path / "input.wav")
    out = tmp_path / "out"
    out.mkdir()

    def write_exec(name: str, body: str) -> Path:
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
        return p

    fake_colab = write_exec("fake_colab", FAKE_COLAB)
    fake_ssh = write_exec("fake_ssh", FAKE_SSH)
    fake_scp = write_exec("fake_scp", FAKE_SCP)

    ssh_key = tmp_path / "id_ed25519"
    ssh_pub = tmp_path / "id_ed25519.pub"
    ssh_key.write_text("dummy-private\n", encoding="utf-8")
    ssh_pub.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeKey test@host\n", encoding="utf-8")

    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    settings = tmp_path / "colab_settings.json"
    settings.write_text('{"enable_update_check": true}\n', encoding="utf-8")

    env = os.environ.copy()
    env.update({
        "CLOUD_ASR_COLAB_BIN": str(fake_colab),
        "CLOUD_ASR_COLAB_SSH_BIN": str(fake_ssh),
        "CLOUD_ASR_COLAB_SCP_BIN": str(fake_scp),
        "CLOUD_ASR_COLAB_SETTINGS_FILE": str(settings),
        "CLOUD_ASR_COLAB_KEEPALIVE_SEC": "60",
        "CLOUD_ASR_COLAB_POLL_SECONDS": "0.1",
        "CLOUD_ASR_COLAB_PROVISION_TIMEOUT_SECONDS": "3",
        "CLOUD_ASR_COLAB_RETRY_WAIT_SECONDS": "1",
        "CLOUD_ASR_COLAB_TERMINATE_BACKOFF_SECONDS": "0",
        "SSH_PRIVATE_KEY": str(ssh_key),
        "SSH_PUBLIC_KEY_PATH": str(ssh_pub),
        "FAKE_COLAB_LOG": str(tmp_path / "colab.log"),
        "FAKE_COLAB_STATE": str(tmp_path / "colab.state"),
        "FAKE_SSH_LOG": str(tmp_path / "ssh.log"),
        "FAKE_SSH_MASTER_FLAG": str(tmp_path / "ssh.master"),
        "FAKE_REMOTE_DIR": str(remote_dir),
        "FAKE_BASENAME": basename,
        "FAKE_VV_RAW_JSON": json.dumps([{"start": 0.0, "end": 1.5, "text": "你好世界"}], ensure_ascii=False),
        "FAKE_VV_RUN_JSON": json.dumps({"parts": 1, "segments": 1, "failed_parts": []}),
        "FAKE_BREEZE_RAW_JSON": json.dumps([{"start": 0.0, "end": 1.5, "text": "你好台灣"}], ensure_ascii=False),
    })
    if extra_env:
        env.update(extra_env)
    return wav, out, env


def _run(args: list[str], env: dict[str, str], script: Path = COLAB_SH) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=env, timeout=60)


def test_vv_happy_path_forwards_terms_renders_json_srt_and_stops_vm(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path)
    terms = tmp_path / "terms.txt"
    terms.write_text("# comment\nTermOne\nTermTwo\nTermThree\n", encoding="utf-8")

    r = _run([str(wav), str(out), "demo", "zh", "--vv", "--terms", str(terms), "--terms-max", "2", "--json"], env)
    assert r.returncode == 0, r.stderr
    assert (out / "demo_vibevoice.srt").exists()
    assert (out / "demo_vibevoice.json").exists()
    vv_json = json.loads((out / "demo_vibevoice.json").read_text(encoding="utf-8"))
    assert vv_json == [{"start": 0.0, "end": 1.5, "text": "你好世界"}]

    # Terms forwarded to remote request JSON (max 2)
    uploaded_req = json.loads((tmp_path / "remote" / "env" / "asr_request.json").read_text(encoding="utf-8"))
    assert uploaded_req["prompt"] == "TermOne, TermTwo"

    # Settings auto-update disabled
    assert json.loads((tmp_path / "colab_settings.json").read_text(encoding="utf-8"))["enable_update_check"] is False

    # VM created and stopped cleanly; state empty
    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "new -s srt-vv-" in colab_log
    assert "stop -s srt-vv-" in colab_log
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == ""


def test_breeze_happy_path_and_distinct_session_names_do_not_stop_other_session(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path)
    # Pre-seed an active VV session to verify Breeze uses its own session name and leaves VV untouched
    (tmp_path / "colab.state").write_text("srt-vv-existing-123\n", encoding="utf-8")

    r = _run([str(wav), str(out), "demo", "zh", "--breeze"], env)
    assert r.returncode == 0, r.stderr
    assert (out / "demo.srt").exists()
    assert "你好台灣" in (out / "demo.srt").read_text(encoding="utf-8")

    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "new -s srt-breeze-" in colab_log
    assert "stop -s srt-breeze-" in colab_log
    assert "stop -s srt-vv-existing-123" not in colab_log
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == "srt-vv-existing-123"


def test_largev3_rejected_without_booting(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path)
    r = _run([str(wav), str(out), "demo", "zh", "--largev3"], env)
    assert r.returncode not in (0, 75)
    assert "does not support --largev3" in r.stderr
    assert not (tmp_path / "colab.log").exists()


def test_inference_failure_still_stops_vm_and_is_not_75(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {"FAKE_INFER_FAIL": "1"})
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode not in (0, 75), r.stderr
    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "stop -s srt-vv-" in colab_log
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == ""


def test_stop_failure_prints_loud_error_and_manual_action_and_is_not_0_or_75(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {"FAKE_COLAB_STOP_FAIL": "1"})
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode not in (0, 75), r.stderr
    assert "CLEANUP FAILURE" in r.stderr
    assert "MANUAL ACTION REQUIRED" in r.stderr


def test_no_gpu_available_returns_75_after_stepping_down_gpu_list(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {
        "CLOUD_ASR_COLAB_VV_GPUS": "A100,L4",
        "FAKE_COLAB_FAIL_GPUS": "A100,L4",
        "CLOUD_ASR_COLAB_PROVISION_TIMEOUT_SECONDS": "1",
    })
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 75, r.stderr
    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "--gpu A100" in colab_log
    assert "--gpu L4" in colab_log


def test_gpu_fallback_succeeds_on_second_gpu_when_first_returns_503(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {
        "CLOUD_ASR_COLAB_BREEZE_GPUS": "L4,T4,A100",
        "FAKE_COLAB_FAIL_GPUS": "L4",
    })
    r = _run([str(wav), str(out), "demo", "zh", "--breeze"], env)
    assert r.returncode == 0, r.stderr
    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "--gpu L4" in colab_log
    assert "--gpu T4" in colab_log
    assert "--gpu A100" not in colab_log


def test_proxy_script_refuses_when_session_not_listed(tmp_path: Path) -> None:
    # Verify the proxy guard embedded in cloud_asr_colab.sh rejects unlisted sessions
    wav, out, env = _setup_harness(tmp_path)
    # Build the exact proxy guard logic and test it against empty colab.state
    proxy = tmp_path / "proxy_test.sh"
    proxy.write_text(
        f'#!/bin/bash\n'
        f'"{env["CLOUD_ASR_COLAB_BIN"]}" sessions </dev/null 2>/dev/null | grep -qF "[srt-vv-gone]" '
        f'|| {{ echo "refusing proxy" >&2; exit 1; }}\n'
        f'exec "{env["CLOUD_ASR_COLAB_BIN"]}" ssh --proxy-mode -s "srt-vv-gone"\n',
        encoding="utf-8",
    )
    proxy.chmod(0o700)
    r = subprocess.run([str(proxy)], capture_output=True, text=True, env=env, timeout=15)
    assert r.returncode == 1
    assert "refusing proxy" in r.stderr
    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "PROXY_INVOKED" not in colab_log
    # Also verify cloud_asr_colab.sh itself contains the same sessions guard before proxy-mode
    src = COLAB_SH.read_text(encoding="utf-8")
    assert 'sessions </dev/null 2>/dev/null | grep -qF "[$SESSION_NAME]"' in src


def test_failed_part_warning_reported_loudly_without_dropping_healthy_parts(tmp_path: Path) -> None:
    vv_run = json.dumps({
        "parts": 2,
        "segments": 1,
        "failed_parts": [{"part": 2, "offset": 3000.0, "dur": 1200.0, "issues": ["part 2: repetition loop detected"]}],
    })
    wav, out, env = _setup_harness(tmp_path, {"FAKE_VV_RUN_JSON": vv_run})
    r = _run([str(wav), str(out), "demo", "zh", "--vv", "--json"], env)
    assert r.returncode == 0, r.stderr
    assert "WARNING: VV part 2 issues: part 2: repetition loop detected" in r.stderr
    assert (out / "demo_vibevoice.srt").exists()
    assert (out / "demo_vibevoice.json").exists()


def test_subtitle_accepts_colab_engine(tmp_path: Path) -> None:
    env = os.environ.copy()
    r = subprocess.run(
        ["bash", str(SUBTITLE), "--engine=colab", str(tmp_path / "nope.mp4")],
        capture_output=True, text=True, env=env, timeout=30,
    )
    combined = r.stdout + r.stderr
    assert "未知引擎" not in combined
    assert "找不到檔案" in combined


def test_vv_long_terms_over_1024_bytes_preserved_with_commas(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path)
    # 50 long CJK+ASCII terms totaling >1600 UTF-8 bytes
    long_terms = [f"專有名詞測試條目第{i:02d}號 (CustomTerm{i:02d})" for i in range(1, 51)]
    terms_file = tmp_path / "long_terms.txt"
    terms_file.write_text("\n".join(long_terms) + "\n", encoding="utf-8")

    r = _run([str(wav), str(out), "demo", "zh", "--vv", "--terms", str(terms_file), "--terms-max", "50", "--json"], env)
    assert r.returncode == 0, r.stderr

    uploaded_req = json.loads((tmp_path / "remote" / "env" / "asr_request.json").read_text(encoding="utf-8"))
    prompt = uploaded_req["prompt"]
    assert len(prompt.encode("utf-8")) > 1024
    assert ", " in prompt
    assert "; " not in prompt
    assert long_terms[-1] in prompt

    # Also unit-test colab_asr_remote.prepare_vv_prompt_terms boundary truncation
    import importlib.util
    spec = importlib.util.spec_from_file_location("colab_asr_remote", SCRIPTS / "colab_asr_remote.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    joined, kept, dropped = mod.prepare_vv_prompt_terms(prompt, max_bytes=15000, max_terms=500)
    assert len(kept) == 50 and dropped == []
    assert long_terms[-1] in joined

    # Truncation boundary test (never cuts mid-term, reports dropped terms)
    joined_s, kept_s, dropped_s = mod.prepare_vv_prompt_terms(prompt, max_bytes=200, max_terms=500)
    assert len(joined_s.encode("utf-8")) <= 200
    assert len(kept_s) + len(dropped_s) == 50
    assert len(dropped_s) > 0
    assert all(t in long_terms for t in kept_s)
    assert all(t in long_terms for t in dropped_s)


def test_review_4_sigterm_during_boot_still_stops_session_and_exits_nonzero(tmp_path: Path) -> None:
    """Review #4 & #6: SIGTERM while colab new is running must check/stop session and exit non-0."""
    import signal as _sig
    import time as _time

    wav, out, env = _setup_harness(tmp_path)
    # Slow fake colab that writes session to state then sleeps during `new`
    slow_colab = tmp_path / "slow_colab"
    slow_colab.write_text(
        FAKE_COLAB.replace(
            'echo "[colab] Session READY."',
            'touch "$FAKE_COLAB_BOOT_STARTED"; sleep 10; echo "[colab] Session READY."',
        ),
        encoding="utf-8",
    )
    slow_colab.chmod(0o755)
    boot_marker = tmp_path / "boot_started"
    env["CLOUD_ASR_COLAB_BIN"] = str(slow_colab)
    env["FAKE_COLAB_BOOT_STARTED"] = str(boot_marker)

    proc = subprocess.Popen(
        ["bash", str(COLAB_SH), str(wav), str(out), "demo", "zh", "--vv"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    deadline = _time.monotonic() + 10
    while _time.monotonic() < deadline and not boot_marker.exists():
        _time.sleep(0.05)
    assert boot_marker.exists(), "colab new never started"
    proc.send_signal(_sig.SIGTERM)
    _stdout, stderr = proc.communicate(timeout=15)
    assert proc.returncode not in (0, 75), f"expected non-0/non-75 on SIGTERM, got {proc.returncode}: {stderr}"
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == "", f"leaked session after SIGTERM: {stderr}"


def test_review_5_unclear_boot_and_sessions_query_failure_aborts_not_75(tmp_path: Path) -> None:
    """Review #5: unclear colab new output + sessions query failure (lrc=2) must attempt stop and fail non-75."""
    wav, out, env = _setup_harness(tmp_path, {"CLOUD_ASR_COLAB_VV_GPUS": "A100,T4"})
    weird_colab = tmp_path / "weird_colab"
    weird_colab.write_text(
        FAKE_COLAB.replace(
            'echo "[colab] Session READY."',
            'echo "weird unclear response"; exit 1',
        ).replace(
            'if [[ "${FAKE_COLAB_SESSIONS_FAIL:-0}" == "1" ]]; then',
            'if [[ -f "$FAKE_COLAB_BOOT_TRIED" ]]; then echo "sessions API broken" >&2; exit 1; fi; if [[ "${FAKE_COLAB_SESSIONS_FAIL:-0}" == "1" ]]; then',
        ).replace(
            'printf \'%s\\n\' "$sname" >>"$state_file"',
            'printf \'%s\\n\' "$sname" >>"$state_file"; touch "$FAKE_COLAB_BOOT_TRIED"',
        ),
        encoding="utf-8",
    )
    weird_colab.chmod(0o755)
    env["CLOUD_ASR_COLAB_BIN"] = str(weird_colab)
    env["FAKE_COLAB_BOOT_TRIED"] = str(tmp_path / "boot_tried")

    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode not in (0, 75), f"must not fall back with 75 when lrc=2: rc={r.returncode}\n{r.stderr}"
    colab_log = (tmp_path / "colab.log").read_text(encoding="utf-8")
    assert "stop -s srt-vv-" in colab_log
    assert "--gpu T4" not in colab_log, "must not open a second GPU when first session status is unknown"


def test_review_6_sigterm_during_inference_interrupts_promptly_and_exits_143(tmp_path: Path) -> None:
    """Review #6: SIGTERM during remote SSH inference must abort immediately, stop VM, and exit non-0."""
    import signal as _sig
    import time as _time

    wav, out, env = _setup_harness(tmp_path)
    slow_ssh = tmp_path / "slow_ssh"
    slow_ssh.write_text(
        FAKE_SSH.replace(
            'if [[ "$remote_cmd" == *"colab_asr_remote.py"* ]]; then',
            'if [[ "$remote_cmd" == *"colab_asr_remote.py"* ]]; then touch "$FAKE_INFER_STARTED"; sleep 30; exit 0',
        ),
        encoding="utf-8",
    )
    slow_ssh.chmod(0o755)
    infer_marker = tmp_path / "infer_started"
    env["CLOUD_ASR_COLAB_SSH_BIN"] = str(slow_ssh)
    env["FAKE_INFER_STARTED"] = str(infer_marker)

    proc = subprocess.Popen(
        ["bash", str(COLAB_SH), str(wav), str(out), "demo", "zh", "--vv"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    deadline = _time.monotonic() + 10
    while _time.monotonic() < deadline and not infer_marker.exists():
        _time.sleep(0.05)
    assert infer_marker.exists(), "inference never started"
    t0 = _time.monotonic()
    proc.send_signal(_sig.SIGTERM)
    _stdout, stderr = proc.communicate(timeout=15)
    elapsed = _time.monotonic() - t0
    assert elapsed < 8.0, f"SIGTERM waited too long ({elapsed:.1f}s) for foreground ssh"
    assert proc.returncode == 143, f"expected 143 on SIGTERM, got {proc.returncode}: {stderr}"
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == ""


def test_review_7_gpu_check_nonzero_with_stderr_text_is_rejected(tmp_path: Path) -> None:
    """Review #7: nvidia-smi exiting non-zero with error text must NOT pass GPU check."""
    wav, out, env = _setup_harness(tmp_path, {"CLOUD_ASR_COLAB_VV_GPUS": "T4", "CLOUD_ASR_COLAB_PROVISION_TIMEOUT_SECONDS": "1"})
    bad_gpu_ssh = tmp_path / "bad_gpu_ssh"
    bad_gpu_ssh.write_text(
        FAKE_SSH.replace(
            'echo "Tesla T4"\n    exit 0',
            'echo "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver." >&2\n    exit 9',
        ),
        encoding="utf-8",
    )
    bad_gpu_ssh.chmod(0o755)
    env["CLOUD_ASR_COLAB_SSH_BIN"] = str(bad_gpu_ssh)

    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 75, f"broken GPU must fail GPU check and return 75, got {r.returncode}: {r.stderr}"
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == ""


def test_review_1_seq_len_computed_sufficiently_for_over_60min_audio() -> None:
    """Review #1: >60 min audio parts (~50-55 min) must get max_seq_len > 32768 with headroom."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("colab_asr_remote", SCRIPTS / "colab_asr_remote.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # 30 min -> 32768; 50 min -> >= 49152; 55 min -> >= 53248
    assert mod.compute_vv_max_seq_len(1800.0) >= 32768
    assert mod.compute_vv_max_seq_len(3000.0) >= 49152
    assert mod.compute_vv_max_seq_len(3300.0) >= 53248


def _remote_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("colab_asr_remote", SCRIPTS / "colab_asr_remote.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_long_dropped_connection_does_not_kill_the_job(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {"FAKE_POLL_DROP": "3"})
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 0, r.stderr
    assert "lost contact" in r.stderr
    assert (out / "demo_vibevoice.srt").exists()
    starts = [line for line in (tmp_path / "ssh.log").read_text(encoding="utf-8").splitlines() if "setsid" in line]
    assert len(starts) == 1


def test_long_contact_lost_for_good_gives_up_and_stops_vm(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {"FAKE_POLL_DROP": "9999", "CLOUD_ASR_COLAB_LOST_CONTACT_SECONDS": "1"})
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 1, r.stderr
    assert (tmp_path / "colab.state").read_text(encoding="utf-8").strip() == ""


def test_long_failure_keeps_finished_parts_and_rerun_uploads_them(tmp_path: Path) -> None:
    wav, out, env = _setup_harness(tmp_path, {"FAKE_INFER_FAIL": "1", "FAKE_CHECKPOINT": '{"parts": ["kept"]}'})
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    partial = out / "demo.vv.partial.json"
    assert r.returncode == 1
    assert "kept" in partial.read_text(encoding="utf-8")
    assert "run the same command again" in r.stderr

    (tmp_path / "remote" / "env" / "vv_checkpoint.json").unlink()
    env["FAKE_INFER_FAIL"] = "0"
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 0, r.stderr
    assert "kept" in (tmp_path / "remote" / "env" / "vv_checkpoint.json").read_text(encoding="utf-8")
    assert not partial.exists()


def test_long_missing_part_fails_with_time_range_and_can_be_rerun(tmp_path: Path) -> None:
    bad = {"part": 3, "offset": 3600.0, "dur": 1800.0, "issues": ["part 3: empty output"], "missing": True}
    wav, out, env = _setup_harness(tmp_path, {"FAKE_VV_RUN_JSON": json.dumps({"failed_parts": [bad]})})
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 1
    assert "01:00:00-01:30:00" in r.stderr
    assert (out / "demo_vibevoice.srt").exists()
    env["FAKE_VV_RUN_JSON"] = json.dumps({"failed_parts": []})
    assert _run([str(wav), str(out), "demo", "zh", "--vv"], env).returncode == 0


def test_long_seven_hours_is_cut_into_tested_lengths_that_cover_everything() -> None:
    mod = _remote_module()
    total = 7 * 3600.0
    ranges = mod.part_ranges(total, mod.choose_cut_points(total, mod.MAX_PART_SEC, [i * 7.3 for i in range(1, 3400)]))
    assert ranges[0]["start"] == 0.0 and ranges[-1]["end"] == total
    assert all(a["end"] == b["start"] for a, b in zip(ranges, ranges[1:]))
    assert all(1500.0 < r["dur"] < 2200.0 for r in ranges)


def test_long_bad_part_is_retried_as_halves_with_correct_times() -> None:
    mod = _remote_module()
    calls = []

    def transcribe(idx, start, dur):
        calls.append((start, dur))
        if dur > 1000:
            return [], ["part 2: empty output"]
        return [{"start": 1.0, "end": dur - 1.0, "text": "x"}], []

    segs, issues, retried = mod.transcribe_with_retry(transcribe, 2, 1800.0, 1800.0, [2690.0])
    assert retried and issues == []
    assert calls == [(1800.0, 1800.0), (1800.0, 890.0), (2690.0, 910.0)]
    assert [s["start"] for s in segs] == [1.0, 891.0]


def test_long_checkpoint_only_reused_for_same_audio_and_only_healthy_parts(tmp_path: Path) -> None:
    mod = _remote_module()
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"identity": {"a": 1}, "parts": [
        {"key": "good", "issues": []}, {"key": "bad", "issues": ["part 2: empty output"]},
    ]}), encoding="utf-8")
    assert set(mod.load_checkpoint(path, {"a": 1})) == {"good"}
    assert mod.load_checkpoint(path, {"a": 2}) == {}


def test_malformed_poll_reply_is_never_evaluated(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    wav, out, env = _setup_harness(tmp_path, {
        "FAKE_POLL_LINE": f"SRT_POLL RUNNING SECONDS[$(touch${{IFS}}{marker})] 0",
        "CLOUD_ASR_COLAB_LOST_CONTACT_SECONDS": "1",
        "CLOUD_ASR_COLAB_TIMEOUT_SECONDS": "3",
    })
    r = _run([str(wav), str(out), "demo", "zh", "--vv"], env)
    assert r.returncode == 1, r.stderr
    assert not marker.exists()


def test_vvc_source_is_pinned_and_verified(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_asr_remote_pin", Path(__file__).resolve().parents[1] / "colab_asr_remote.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    up = tmp_path / "up"
    git = ["git", "-C", str(up), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(up)], check=True)
    shas = []
    for text in ("reviewed", "tampered"):
        (up / "f").write_text(text)
        subprocess.run([*git, "add", "f"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", text], check=True)
        shas.append(subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip())
    subprocess.run([*git, "tag", "v0.5.1"], check=True)
    subprocess.run([*git, "config", "uploadpack.allowAnySHA1InWant", "true"], check=True)
    monkeypatch.setattr(mod, "VVC_SOURCE_URL", up.as_uri())
    monkeypatch.setattr(mod, "VVC_EXPECTED_COMMIT", shas[0])
    src = tmp_path / "src"
    src.mkdir()
    (src / "f").write_text("leftover")
    mod.fetch_vvc_source(src)
    assert (src / "f").read_text() == "reviewed"
