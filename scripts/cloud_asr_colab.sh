#!/usr/bin/env bash
# Google Colab cloud ASR runner for --vv (VibeVoice) and --breeze (Breeze ASR 25).
# Interface matches cloud_asr.sh so cloud_asr.sh can delegate directly to it.

set -euo pipefail
IFS=$'\n\t'
exec 1>&2

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=vv_prompt_lib.sh
source "$SCRIPT_DIR/vv_prompt_lib.sh"

# Git Bash on Windows has neither SSH ControlMaster nor pkill; use the runner that needs no SSH.
case "$(uname -s)" in
    MINGW*|MSYS*) exec python3 "$SCRIPT_DIR/cloud_asr_colab_win.py" "$@" ;;
esac

COLAB_BIN="${CLOUD_ASR_COLAB_BIN:-$(command -v colab 2>/dev/null || true)}"
SSH_BIN="${CLOUD_ASR_COLAB_SSH_BIN:-ssh}"
SCP_BIN="${CLOUD_ASR_COLAB_SCP_BIN:-scp}"
COLAB_SETTINGS="${CLOUD_ASR_COLAB_SETTINGS_FILE:-$HOME/.config/colab-cli/settings.json}"
SSH_PRIVATE_KEY="${SSH_PRIVATE_KEY:-$HOME/.ssh/id_ed25519}"
SSH_PUBLIC_KEY_PATH="${SSH_PUBLIC_KEY_PATH:-${SSH_PRIVATE_KEY}.pub}"

COLAB_TIMEOUT_OVERRIDE="${CLOUD_ASR_COLAB_TIMEOUT_SECONDS:-}"
COLAB_TIMEOUT_SECONDS="${CLOUD_ASR_COLAB_TIMEOUT_SECONDS:-3600}"
COLAB_PROVISION_TIMEOUT_SECONDS="${CLOUD_ASR_COLAB_PROVISION_TIMEOUT_SECONDS:-300}"
COLAB_KEEPALIVE_SEC="${CLOUD_ASR_COLAB_KEEPALIVE_SEC:-60}"
COLAB_MIN_BALANCE="${CLOUD_ASR_COLAB_MIN_BALANCE:-1.0}"
COLAB_TERMINATE_ATTEMPTS="${CLOUD_ASR_COLAB_TERMINATE_ATTEMPTS:-3}"
COLAB_TERMINATE_BACKOFF_SECONDS="${CLOUD_ASR_COLAB_TERMINATE_BACKOFF_SECONDS:-2}"
# 缺卡時不可密集重試：有付費帳號因程式自動反覆開機被 Colab 封鎖（googlecolab/colabtools #6593、#6594）
COLAB_RETRY_WAIT_SECONDS="${CLOUD_ASR_COLAB_RETRY_WAIT_SECONDS:-120}"
COLAB_VV_QUANT="${CLOUD_ASR_COLAB_VV_QUANT:-int4}"
COLAB_VV_ATTN="${CLOUD_ASR_COLAB_VV_ATTN:-flashinfer}"
COLAB_VV_KV_CACHE="${CLOUD_ASR_COLAB_VV_KV_CACHE:-fp16}"
COLAB_POLL_SECONDS="${CLOUD_ASR_COLAB_POLL_SECONDS:-20}"
COLAB_LOST_CONTACT_SECONDS="${CLOUD_ASR_COLAB_LOST_CONTACT_SECONDS:-900}"
FLAC_COMPRESSION_LEVEL="${FLAC_COMPRESSION_LEVEL:-12}"

REMOTE_BREEZE_MODEL_ID="SoybeanMilk/faster-whisper-Breeze-ASR-25"
REMOTE_WORK_DIR="/workspace/srt_asr"

TIMEOUT_BIN="$(command -v timeout 2>/dev/null || command -v gtimeout 2>/dev/null || true)"
SCRIPT_PID=$$

info() {
    printf '[cloud_asr_colab.sh] %s - %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >&2
}

error() {
    printf '[cloud_asr_colab.sh] ERROR: %s - %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >&2
}

die() {
    error "$1"
    exit "${2:-1}"
}

colab_unavailable() {
    if [[ "${CLOUD_ASR_AUTO_CHILD:-}" == "1" ]]; then
        info "$1; Colab unavailable, falling back"
        exit 75
    fi
    die "$1" 75
}

colab_not_configured() {
    if [[ "${CLOUD_ASR_AUTO_CHILD:-}" == "1" ]]; then
        info "$1; Colab not configured, falling back"
        exit 75
    fi
    die "$1" 1
}

maybe_timeout() {
    local secs="$1"
    shift
    if [[ -n "$TIMEOUT_BIN" ]]; then
        "$TIMEOUT_BIN" -k 10 "$secs" "$@"
        return $?
    fi
    # Fallback when GNU timeout is absent (macOS without coreutils)
    "$@" &
    local cmd_pid=$!
    (
        sleep "$secs"
        kill -TERM "$cmd_pid" 2>/dev/null || true
        sleep 10
        kill -KILL "$cmd_pid" 2>/dev/null || true
    ) &
    local wd_pid=$!
    local rc=0
    wait "$cmd_pid" || rc=$?
    kill "$wd_pid" 2>/dev/null || true
    wait "$wd_pid" 2>/dev/null || true
    return "$rc"
}

show_help() {
    cat <<EOF
Usage: cloud_asr_colab.sh <audio_or_video> <output_dir> <output_basename> <language> (--breeze|--vv) [--terms FILE] [--terms-max N] [--json]

Run cloud ASR on Google Colab (via google-colab-cli), download outputs, render SRT/JSON, and stop the VM.

Environment:
  CLOUD_ASR_COLAB_GPU                     Override GPU list (comma-separated, e.g. A100,L4,T4)
  CLOUD_ASR_COLAB_VV_GPUS                 Qualified GPU list for --vv (default: T4)
  CLOUD_ASR_COLAB_BREEZE_GPUS             Qualified GPU list for --breeze (default: T4)
  CLOUD_ASR_COLAB_TIMEOUT_SECONDS         Override ASR timeout (default: max(3600, audio_sec*0.6 + 1200))
  CLOUD_ASR_COLAB_PROVISION_TIMEOUT_SECONDS Max GPU search window in seconds (default: 300)
  CLOUD_ASR_COLAB_MIN_BALANCE             Minimum compute units required (default: 1.0)
  SSH_PRIVATE_KEY                         ed25519/ecdsa private key (default: ~/.ssh/id_ed25519)
EOF
}

# ---------- Argument parsing ----------
if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    show_help
    exit 0
fi

if [[ $# -lt 5 ]]; then
    error "missing model flag: choose --breeze or --vv"
    show_help
    exit 2
fi

WAV_PATH="$1"
OUTPUT_DIR="$2"
BASENAME="$3"
LANGUAGE="$4"
shift 4

MODEL_FLAGS=()
VV_TERMS_FILE=""
VV_TERMS_MAX="50"
VV_JSON_ENABLED=false
INITIAL_PROMPT_SEEN=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --breeze|--largev3|--turbo|--vv)
            MODEL_FLAGS+=("$1")
            shift
            ;;
        --initial-prompt)
            [[ $# -ge 2 ]] || die "missing value for --initial-prompt" 2
            INITIAL_PROMPT_SEEN=true
            shift 2
            ;;
        --terms)
            [[ $# -ge 2 ]] || die "missing value for --terms" 2
            VV_TERMS_FILE="$2"
            shift 2
            ;;
        --terms-max)
            [[ $# -ge 2 ]] || die "missing value for --terms-max" 2
            VV_TERMS_MAX="$2"
            shift 2
            ;;
        --json)
            VV_JSON_ENABLED=true
            shift
            ;;
        *)
            die "invalid argument: $1" 2
            ;;
    esac
done

ASR_MODE=""
case "${#MODEL_FLAGS[@]}" in
    0)
        die "missing model flag: choose --breeze or --vv" 2
        ;;
    1)
        case "${MODEL_FLAGS[0]}" in
            --breeze) ASR_MODE="breeze" ;;
            --vv)     ASR_MODE="vv" ;;
            --largev3)
                die "Colab does not support --largev3 (only --vv and --breeze are supported); use Vast.ai or RunPod." 2
                ;;
            --turbo)
                die "cloud ASR rejects --turbo: use --breeze or --vv." 2
                ;;
        esac
        ;;
    *)
        die "invalid model flag combination: ${MODEL_FLAGS[*]}" 2
        ;;
esac

if [[ "$ASR_MODE" != "vv" && ( -n "$VV_TERMS_FILE" || "$VV_TERMS_MAX" != "50" || "$VV_JSON_ENABLED" == true ) ]]; then
    die "invalid argument: VV options are only valid with --vv" 2
fi
if [[ "$INITIAL_PROMPT_SEEN" == true ]]; then
    die "invalid argument: --initial-prompt is not supported on Colab (--breeze/--vv)" 2
fi
if [[ -z "$BASENAME" || "$BASENAME" == */* ]]; then
    die "output basename must be a single path component" 2
fi
if [[ ! -r "$WAV_PATH" ]]; then
    die "input audio not readable: $WAV_PATH" 1
fi

VV_PROMPT=""
if [[ "$ASR_MODE" == "vv" && -n "$VV_TERMS_FILE" ]]; then
    [[ -r "$VV_TERMS_FILE" ]] || die "VV terms file not found: $VV_TERMS_FILE" 1
    case "$VV_TERMS_MAX" in
        ''|*[!0-9]*) die "invalid --terms-max: $VV_TERMS_MAX" 2 ;;
    esac
    VV_PROMPT="$(build_vv_prompt "$VV_TERMS_FILE" "$VV_TERMS_MAX")"
fi

# ---------- Lifecycle globals & cleanup ----------
TMP_DIR=""
COLAB_SSH_DIR=""
COLAB_CM_DIR=""
COLAB_KEEPALIVE_PID=""
ACTIVE_CHILD_PID=""
SIGNAL_EXIT_CODE=""
SESSION_NAME=""
SESSION_BOOT_ATTEMPTED=false
SESSION_CREATED=false
SESSION_TERMINATED=false
CLEANUP_IN_PROGRESS=false
TERMINATE_LAST_ERROR=""

# rc: 0=listed, 1=not listed, 2=query failed
colab_session_listed() {
    local target="$1"
    local out
    out="$("$COLAB_BIN" sessions </dev/null 2>&1)" || return 2
    grep -qF "[$target]" <<<"$out"
}

colab_teardown_local() {
    if [[ -n "$COLAB_KEEPALIVE_PID" ]]; then
        pkill -TERM -P "$COLAB_KEEPALIVE_PID" 2>/dev/null || true
        kill "$COLAB_KEEPALIVE_PID" 2>/dev/null || true
        wait "$COLAB_KEEPALIVE_PID" 2>/dev/null || true
        COLAB_KEEPALIVE_PID=""
    fi
    if [[ -n "$COLAB_SSH_DIR" && -f "$COLAB_SSH_DIR/config" ]]; then
        "$SSH_BIN" -F "$COLAB_SSH_DIR/config" -O exit root@colab </dev/null >/dev/null 2>&1 || true
    fi
    if [[ -n "$COLAB_SSH_DIR" && -d "$COLAB_SSH_DIR" ]]; then
        rm -rf "$COLAB_SSH_DIR"
    fi
    if [[ -n "$COLAB_CM_DIR" && -d "$COLAB_CM_DIR" ]]; then
        rm -rf "$COLAB_CM_DIR"
    fi
    COLAB_SSH_DIR=""
    COLAB_CM_DIR=""
    return 0
}

terminate_session_once() {
    local out rc=0
    out="$("$COLAB_BIN" stop -s "$SESSION_NAME" </dev/null 2>&1)" || true
    colab_session_listed "$SESSION_NAME" || rc=$?
    case "$rc" in
        1)
            SESSION_TERMINATED=true
            TERMINATE_LAST_ERROR=""
            return 0
            ;;
        0)
            TERMINATE_LAST_ERROR="session [$SESSION_NAME] still listed after colab stop: $(printf '%s' "$out" | tr '\n' ' ' | cut -c1-200)"
            return 1
            ;;
        *)
            TERMINATE_LAST_ERROR="colab sessions query failed after colab stop; cannot confirm [$SESSION_NAME] is gone"
            return 1
            ;;
    esac
}

terminate_session() {
    if [[ "$SESSION_CREATED" != true && "$SESSION_BOOT_ATTEMPTED" != true ]]; then
        return 0
    fi
    if [[ "$SESSION_TERMINATED" == true || -z "$SESSION_NAME" ]]; then
        return 0
    fi
    # If boot was only attempted (never confirmed READY), check whether it exists first.
    if [[ "$SESSION_CREATED" != true ]]; then
        local chk_rc=0
        colab_session_listed "$SESSION_NAME" || chk_rc=$?
        if [[ "$chk_rc" -eq 1 ]]; then
            SESSION_TERMINATED=true
            return 0
        fi
    fi
    colab_teardown_local
    local attempt=1
    while [[ "$attempt" -le "$COLAB_TERMINATE_ATTEMPTS" ]]; do
        if terminate_session_once; then
            info "terminated Colab session [$SESSION_NAME] and verified removed from colab sessions"
            return 0
        fi
        if [[ "$attempt" -lt "$COLAB_TERMINATE_ATTEMPTS" ]]; then
            info "Colab stop attempt $attempt/$COLAB_TERMINATE_ATTEMPTS failed for [$SESSION_NAME]; retrying in ${COLAB_TERMINATE_BACKOFF_SECONDS}s"
            sleep "$COLAB_TERMINATE_BACKOFF_SECONDS"
        fi
        attempt=$((attempt + 1))
    done
    error "CLEANUP FAILURE: Colab session [$SESSION_NAME] could not be confirmed stopped: ${TERMINATE_LAST_ERROR:-unknown}"
    error "MANUAL ACTION REQUIRED: $COLAB_BIN sessions && $COLAB_BIN stop -s $SESSION_NAME"
    return 1
}

# shellcheck disable=SC2329 # invoked via trap
on_signal() {
    local code="$1"
    SIGNAL_EXIT_CODE="$code"
    if [[ -n "$ACTIVE_CHILD_PID" ]]; then
        pkill -TERM -P "$ACTIVE_CHILD_PID" 2>/dev/null || true
        kill -TERM "$ACTIVE_CHILD_PID" 2>/dev/null || true
    fi
    exit "$code"
}

# shellcheck disable=SC2329 # invoked via trap
cleanup() {
    local status=$?
    if [[ -n "$SIGNAL_EXIT_CODE" ]]; then
        status="$SIGNAL_EXIT_CODE"
    fi
    if [[ "$CLEANUP_IN_PROGRESS" == true ]]; then
        return "$status"
    fi
    CLEANUP_IN_PROGRESS=true
    trap - EXIT INT TERM HUP QUIT
    set +e

    if [[ -n "$ACTIVE_CHILD_PID" ]]; then
        pkill -TERM -P "$ACTIVE_CHILD_PID" 2>/dev/null || true
        kill -TERM "$ACTIVE_CHILD_PID" 2>/dev/null || true
        wait "$ACTIVE_CHILD_PID" 2>/dev/null || true
        ACTIVE_CHILD_PID=""
    fi
    pkill -TERM -P "$$" 2>/dev/null || true

    colab_teardown_local
    if [[ ( "$SESSION_CREATED" == true || "$SESSION_BOOT_ATTEMPTED" == true ) && "$SESSION_TERMINATED" != true && -n "$SESSION_NAME" ]]; then
        if ! terminate_session; then
            # Never return 0 or 75 if a VM may still be billing (prevents auto fallback double-billing)
            if [[ "$status" -eq 0 || "$status" -eq 75 ]]; then
                status=1
            fi
        fi
    fi
    if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
        rm -rf "$TMP_DIR"
    fi
    exit "$status"
}

trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP
trap 'on_signal 131' QUIT

# ---------- Pre-boot checks (zero compute units spent) ----------
for tool in ffmpeg ffprobe python3; do
    command -v "$tool" >/dev/null 2>&1 || die "missing required command: $tool" 1
done

if [[ -z "$COLAB_BIN" || ! -x "$COLAB_BIN" ]]; then
    colab_not_configured "colab CLI not found (install google-colab-cli or set CLOUD_ASR_COLAB_BIN)"
fi
case "$COLAB_BIN" in
    /*) ;;
    *) COLAB_BIN="$(command -v "$COLAB_BIN" 2>/dev/null || printf '%s' "$COLAB_BIN")" ;;
esac

if [[ ! -r "$SSH_PRIVATE_KEY" || ! -r "$SSH_PUBLIC_KEY_PATH" ]]; then
    colab_not_configured "SSH key not found: $SSH_PRIVATE_KEY(.pub)"
fi
case "$(awk '{print $1}' "$SSH_PUBLIC_KEY_PATH")" in
    ssh-ed25519|ecdsa-sha2-*) ;;
    *) colab_not_configured "Colab only accepts ed25519/ecdsa SSH keys (ssh-rsa rejected): $SSH_PUBLIC_KEY_PATH" ;;
esac

COLAB_USAGE="$("$COLAB_BIN" usage </dev/null 2>&1)" || true
if ! grep -q "Current balance" <<<"$COLAB_USAGE"; then
    colab_unavailable "Colab not logged in or unable to query balance (run: colab usage)"
fi

BALANCE_OK="$(python3 - "$COLAB_USAGE" "$COLAB_MIN_BALANCE" <<'PY'
import re, sys
m = re.search(r"Current balance:\s*([0-9.]+)", sys.argv[1])
if not m:
    print("NO")
else:
    bal = float(m.group(1))
    print(f"OK:{bal:.2f}" if bal >= float(sys.argv[2]) else f"LOW:{bal:.2f}")
PY
)"
case "$BALANCE_OK" in
    OK:*) info "Colab balance: ${BALANCE_OK#OK:} compute units" ;;
    LOW:*) colab_unavailable "Colab balance too low (${BALANCE_OK#LOW:} < ${COLAB_MIN_BALANCE} compute units)" ;;
    *) colab_unavailable "unable to parse Colab compute unit balance" ;;
esac

# Disable auto-update check so update notices never corrupt SSH proxy stdout
if [[ -f "$COLAB_SETTINGS" ]]; then
    python3 - "$COLAB_SETTINGS" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)
if isinstance(data, dict) and data.get("enable_update_check") is not False:
    data["enable_update_check"] = False
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
PY
fi

# Session name isolated per mode + run id so concurrent VV and Breeze never stop each other
if [[ -n "${CLOUD_ASR_COLAB_SESSION_NAME:-}" ]]; then
    SESSION_NAME="$CLOUD_ASR_COLAB_SESSION_NAME"
else
    RUN_TAG="$(date '+%Y%m%d%H%M%S')-${SCRIPT_PID}"
    SESSION_NAME="srt-${ASR_MODE}-${RUN_TAG}"
fi

PRE_LISTED=0
colab_session_listed "$SESSION_NAME" || PRE_LISTED=$?
if [[ "$PRE_LISTED" -eq 0 ]]; then
    die "Colab session [$SESSION_NAME] already exists; refusing to collide" 1
elif [[ "$PRE_LISTED" -eq 2 ]]; then
    colab_unavailable "colab sessions query failed before boot"
fi

# Evidence non-overwrite guard (matches cloud_asr.sh)
mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/env"
if [[ "$ASR_MODE" == "vv" ]]; then
    for ev_name in vv_env.json pod_id.txt nvidia-smi.txt terms_sent.txt; do
        [[ ! -e "$OUTPUT_DIR/env/$ev_name" ]] || die "refusing to overwrite existing evidence file: $OUTPUT_DIR/env/$ev_name" 1
    done
else
    for ev_name in nvidia-smi.txt pod_id.txt prompt_sent.txt asr_request.json; do
        [[ ! -e "$OUTPUT_DIR/env/$ev_name" ]] || die "refusing to overwrite existing evidence file: $OUTPUT_DIR/env/$ev_name" 1
    done
fi

# Normalize audio BEFORE booting any GPU VM
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cloud_asr_colab.XXXXXX")"
LOCAL_FLAC_PATH="${TMP_DIR}/${BASENAME}.flac"
TARGET_SR="16000"
[[ "$ASR_MODE" == "vv" ]] && TARGET_SR="24000"
info "normalizing input audio → ${TARGET_SR} Hz mono FLAC (before booting Colab)"
if ! ffmpeg -nostdin -y -i "$WAV_PATH" -vn -ar "$TARGET_SR" -ac 1 -sample_fmt s16 \
        -c:a flac -compression_level "$FLAC_COMPRESSION_LEVEL" \
        "$LOCAL_FLAC_PATH" >"${TMP_DIR}/normalize.log" 2>&1; then
    error "ffmpeg log tail: $(tail -3 "${TMP_DIR}/normalize.log" 2>/dev/null | tr '\n' ' ')"
    die "failed to normalize input audio (no Colab VM created): $WAV_PATH" 1
fi

# Dynamic ASR timeout: max(3600s, audio_dur * 0.6 + 1200s) unless explicitly overridden
if [[ -z "$COLAB_TIMEOUT_OVERRIDE" ]]; then
    AUDIO_DUR_SEC="$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$LOCAL_FLAC_PATH" 2>/dev/null || echo "0")"
    COLAB_TIMEOUT_SECONDS="$(python3 - "$AUDIO_DUR_SEC" <<'PY'
import sys
try:
    dur = float(sys.argv[1])
except ValueError:
    dur = 0.0
print(max(3600, int(dur * 0.6 + 1200)))
PY
)"
fi

# ---------- SSH setup (single ControlMaster + sessions guard + keepalive) ----------
colab_setup_ssh() {
    COLAB_SSH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/srt-colab-ssh.XXXXXX")"
    COLAB_CM_DIR="$(mktemp -d /tmp/srtcm.XXXXXX)"
    cat >"$COLAB_SSH_DIR/proxy.sh" <<PROXY
#!/bin/bash
"$COLAB_BIN" sessions </dev/null 2>/dev/null | grep -qF "[$SESSION_NAME]" \\
    || { echo "[cloud_asr_colab.sh] session $SESSION_NAME not listed; refusing proxy" >&2; exit 1; }
exec "$COLAB_BIN" ssh --proxy-mode -s "$SESSION_NAME" -i "$SSH_PRIVATE_KEY"
PROXY
    chmod 700 "$COLAB_SSH_DIR/proxy.sh"
    printf 'Host *\n  ProxyCommand %s\n  LogLevel ERROR\n  ControlMaster no\n  ControlPath %s/%%C\n  ServerAliveInterval 15\n  ServerAliveCountMax 4\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n' \
        "$COLAB_SSH_DIR/proxy.sh" "$COLAB_CM_DIR" >"$COLAB_SSH_DIR/config"
    chmod 600 "$COLAB_SSH_DIR/config"
}

colab_master_ensure() {
    [[ -n "$COLAB_SSH_DIR" ]] || return 1
    "$SSH_BIN" -F "$COLAB_SSH_DIR/config" -O check root@colab </dev/null >/dev/null 2>&1 && return 0
    maybe_timeout 60 "$SSH_BIN" -F "$COLAB_SSH_DIR/config" -o ConnectTimeout=20 \
        -o ControlMaster=yes -o ControlPersist=yes -i "$SSH_PRIVATE_KEY" -fN root@colab \
        </dev/null >/dev/null 2>&1
}

colab_keepalive_start() {
    (
        while kill -0 "$SCRIPT_PID" 2>/dev/null; do
            printf 'pass\n' | maybe_timeout 45 "$COLAB_BIN" exec -s "$SESSION_NAME" >/dev/null 2>&1 || true
            colab_master_ensure || true
            sleep "$COLAB_KEEPALIVE_SEC"
        done
    ) </dev/null >/dev/null 2>&1 &
    COLAB_KEEPALIVE_PID=$!
}

colab_ssh() {
    local secs="$1"
    shift
    maybe_timeout "$secs" "$SSH_BIN" -F "$COLAB_SSH_DIR/config" -o ConnectTimeout=20 -i "$SSH_PRIVATE_KEY" root@colab "$@"
}

colab_scp_upload() {
    local local_file="$1" remote_file="$2"
    # A 7-hour FLAC is several hundred MB: allow down to ~0.5 MB/s instead of a flat 10 minutes.
    local secs=$(( $(wc -c <"$local_file") / 500000 + 600 ))
    maybe_timeout "$secs" "$SCP_BIN" -F "$COLAB_SSH_DIR/config" -i "$SSH_PRIVATE_KEY" "$local_file" "root@colab:${remote_file}"
}

colab_scp_download() {
    local remote_file="$1" local_file="$2"
    maybe_timeout 300 "$SCP_BIN" -F "$COLAB_SSH_DIR/config" -i "$SSH_PRIVATE_KEY" "root@colab:${remote_file}" "$local_file"
}

# Run a command in the background and wait, so INT/TERM act at once instead of after it returns.
run_interruptible() {
    local rc=0
    "$@" &
    ACTIVE_CHILD_PID=$!
    wait "$ACTIVE_CHILD_PID" || rc=$?
    ACTIVE_CHILD_PID=""
    return "$rc"
}

# The ASR job runs detached on the VM and leaves a log plus an exit code. A multi-hour job therefore
# survives a dropped connection; this loop just reconnects and keeps reading.
colab_run_remote_job() {
    local job_cmd="$1" deadline="$2"
    local run_log="${REMOTE_ENV_DIR}/run.log" rc_file="${REMOTE_ENV_DIR}/exit_code" started="${REMOTE_ENV_DIR}/started"
    local poll_out="${TMP_DIR}/poll.txt" offset=0 last_ok now state size parts parts_seen=0 try=1

    local poll_re='^SRT_POLL (RUNNING|[0-9]{1,3}) ([0-9]{1,15}) ?([0-9]{0,9})$'

    # The "started" marker makes a retry after an unclear reply harmless.
    until run_interruptible colab_ssh 60 "if [ ! -e ${started} ]; then touch ${started}; setsid nohup sh -c '${job_cmd} >${run_log} 2>&1; echo \$? >${rc_file}.tmp; mv ${rc_file}.tmp ${rc_file}' </dev/null >/dev/null 2>&1 & fi"; do
        [[ "$try" -lt 5 ]] || { error "could not start the ASR job on [$SESSION_NAME]"; return 1; }
        try=$((try + 1))
        run_interruptible sleep "$COLAB_POLL_SECONDS"
        colab_master_ensure || true
    done

    last_ok="$(date +%s)"
    while :; do
        run_interruptible sleep "$COLAB_POLL_SECONDS"
        now="$(date +%s)"
        if run_interruptible colab_ssh 60 "echo SRT_POLL \$(cat ${rc_file} 2>/dev/null || echo RUNNING) \$(stat -c %s ${run_log} 2>/dev/null || echo 0) \$(grep -c 'vv part .*\(done:\|reused\)' ${run_log} 2>/dev/null); tail -c +$((offset + 1)) ${run_log} 2>/dev/null | head -c 200000" >"$poll_out" 2>/dev/null \
            && [[ "$(head -n 1 "$poll_out")" =~ $poll_re ]]; then
            # Only digits get past the pattern: these values are used in shell arithmetic below.
            state="${BASH_REMATCH[1]}" size="${BASH_REMATCH[2]}" parts="${BASH_REMATCH[3]:-0}"
            [[ $((now - last_ok)) -lt 120 ]] || info "reconnected to [$SESSION_NAME]; the job kept running"
            last_ok="$now"
            if [[ "$size" -gt "$offset" ]]; then
                tail -n +2 "$poll_out" | grep -E '^(WARNING|\[colab_asr_remote\]|Traceback|[A-Za-z]*Error)' || true
                offset=$(( size - offset > 200000 ? offset + 200000 : size ))
            fi
            if [[ "$parts" -gt "$parts_seen" ]]; then
                parts_seen="$parts"
                colab_save_checkpoint
            fi
            if [[ "$state" != RUNNING ]]; then
                [[ "$state" == 0 ]] && return 0
                error "remote ASR exited with ${state}; log tail:"
                tail -n 15 "$poll_out" >&2 || true
                return 1
            fi
        else
            info "lost contact with [$SESSION_NAME] for $((now - last_ok))s; reconnecting"
            if [[ $((now - last_ok)) -ge "$COLAB_LOST_CONTACT_SECONDS" ]]; then
                error "no contact with [$SESSION_NAME] for ${COLAB_LOST_CONTACT_SECONDS}s; giving up"
                return 1
            fi
            colab_master_ensure || true
        fi
        if [[ "$now" -ge "$deadline" ]]; then
            error "remote ASR exceeded ${COLAB_TIMEOUT_SECONDS}s"
            return 1
        fi
    done
}

colab_save_checkpoint() {
    [[ "$ASR_MODE" == vv ]] || return 0
    if colab_scp_download "${REMOTE_ENV_DIR}/vv_checkpoint.json" "${LOCAL_CHECKPOINT}.tmp" >/dev/null 2>&1; then
        mv "${LOCAL_CHECKPOINT}.tmp" "$LOCAL_CHECKPOINT"
    fi
}

# ---------- Provision GPU within 5-minute window ----------
if [[ -n "${CLOUD_ASR_COLAB_GPU:-}" ]]; then
    GPU_LIST_CSV="$CLOUD_ASR_COLAB_GPU"
elif [[ "$ASR_MODE" == "breeze" ]]; then
    GPU_LIST_CSV="${CLOUD_ASR_COLAB_BREEZE_GPUS:-T4}"
else
    GPU_LIST_CSV="${CLOUD_ASR_COLAB_VV_GPUS:-T4}"
fi

GPU_CANDIDATES=()
OLD_IFS="$IFS"
IFS=','
for g in $GPU_LIST_CSV; do
    g_trim="$(printf '%s' "$g" | tr -d '[:space:]')"
    [[ -n "$g_trim" ]] && GPU_CANDIDATES+=("$g_trim")
done
IFS="$OLD_IFS"
[[ "${#GPU_CANDIDATES[@]}" -gt 0 ]] || die "no Colab GPU candidates configured" 2

PROVISION_DEADLINE=$(( $(date +%s) + COLAB_PROVISION_TIMEOUT_SECONDS ))
BOOTED_GPU=""
PROVISION_ROUND=0

while :; do
    PROVISION_ROUND=$((PROVISION_ROUND + 1))
    for gpu in "${GPU_CANDIDATES[@]}"; do
        now="$(date +%s)"
        if [[ "$PROVISION_ROUND" -gt 1 && "$now" -ge "$PROVISION_DEADLINE" ]]; then
            break
        fi
        info "trying Colab GPU=$gpu (session=$SESSION_NAME)"
        SESSION_BOOT_ATTEMPTED=true
        SESSION_TERMINATED=false
        boot_out_file="${TMP_DIR}/boot_out.txt"
        boot_rc=0
        maybe_timeout 90 "$COLAB_BIN" new -s "$SESSION_NAME" --gpu "$gpu" </dev/null >"$boot_out_file" 2>&1 &
        ACTIVE_CHILD_PID=$!
        wait "$ACTIVE_CHILD_PID" || boot_rc=$?
        ACTIVE_CHILD_PID=""
        boot_out="$(cat "$boot_out_file" 2>/dev/null || true)"
        if grep -q "Session READY" <<<"$boot_out"; then
            SESSION_CREATED=true
            SESSION_TERMINATED=false
            BOOTED_GPU="$gpu"
            info "Colab session [$SESSION_NAME] READY on GPU=$gpu"
        else
            lrc=0
            colab_session_listed "$SESSION_NAME" || lrc=$?
            if [[ "$lrc" -eq 0 || "$lrc" -eq 2 ]]; then
                SESSION_CREATED=true
                SESSION_TERMINATED=false
                info "colab new output unclear and session check rc=$lrc for [$SESSION_NAME]; attempting stop"
                if ! terminate_session; then
                    die "aborted: Colab session [$SESSION_NAME] status unknown or could not be stopped" 1
                fi
                SESSION_CREATED=false
                SESSION_BOOT_ATTEMPTED=false
            else
                SESSION_BOOT_ATTEMPTED=false
            fi
            info "Colab GPU=$gpu unavailable (rc=$boot_rc): $(printf '%s' "$boot_out" | tr '\n' ' ' | cut -c1-180)"
            continue
        fi

        # Establish single SSH ControlMaster & validate CUDA before committing to this VM
        colab_setup_ssh
        ssh_ok=false
        ssh_try=1
        while [[ "$ssh_try" -le 5 ]]; do
            if colab_master_ensure && colab_ssh 30 "echo SSH_READY" >/dev/null 2>&1; then
                ssh_ok=true
                break
            fi
            sleep 3
            ssh_try=$((ssh_try + 1))
        done

        if [[ "$ssh_ok" != true ]]; then
            info "SSH failed on [$SESSION_NAME] (GPU=$gpu); stopping VM"
            if ! terminate_session; then
                die "aborted: SSH failed and Colab session [$SESSION_NAME] could not be stopped" 1
            fi
            SESSION_CREATED=false
            SESSION_BOOT_ATTEMPTED=false
            BOOTED_GPU=""
            continue
        fi

        cuda_out=""
        cuda_rc=0
        cuda_out="$(colab_ssh 60 "nvidia-smi --query-gpu=name --format=csv,noheader" 2>/dev/null)" || cuda_rc=$?
        if [[ "$cuda_rc" -ne 0 || -z "$cuda_out" ]]; then
            info "GPU check failed (rc=$cuda_rc) on [$SESSION_NAME] (GPU=$gpu); stopping VM"
            if ! terminate_session; then
                die "aborted: GPU check failed and Colab session [$SESSION_NAME] could not be stopped" 1
            fi
            SESSION_CREATED=false
            SESSION_BOOT_ATTEMPTED=false
            BOOTED_GPU=""
            continue
        fi

        info "SSH + GPU verified on [$SESSION_NAME]: $(printf '%s' "$cuda_out" | head -n 1)"
        break 2
    done

    now="$(date +%s)"
    if [[ "$now" -ge "$PROVISION_DEADLINE" ]]; then
        colab_unavailable "no usable Colab GPU from [${GPU_LIST_CSV}] within ${COLAB_PROVISION_TIMEOUT_SECONDS}s"
    fi
    sleep_left=$(( PROVISION_DEADLINE - now ))
    if [[ "$sleep_left" -gt "$COLAB_RETRY_WAIT_SECONDS" ]]; then
        sleep_left="$COLAB_RETRY_WAIT_SECONDS"
    fi
    info "all GPUs [${GPU_LIST_CSV}] currently unavailable; retrying in ${sleep_left}s"
    sleep "$sleep_left"
done

colab_keepalive_start

# ---------- Upload remote runner, request JSON, and FLAC ----------
REMOTE_ENV_DIR="${REMOTE_WORK_DIR}/env"
REMOTE_FLAC_PATH="${REMOTE_WORK_DIR}/${BASENAME}.flac"
REMOTE_REQ_PATH="${REMOTE_ENV_DIR}/asr_request.json"
REMOTE_SCRIPT_PATH="${REMOTE_WORK_DIR}/colab_asr_remote.py"

if [[ "$ASR_MODE" == "vv" ]]; then
    REMOTE_JSON_PATH="${REMOTE_WORK_DIR}/${BASENAME}.vv.raw.json"
else
    REMOTE_JSON_PATH="${REMOTE_WORK_DIR}/${BASENAME}.cloud.json"
fi

LOCAL_REQ_PATH="${TMP_DIR}/asr_request.json"
python3 - "$LOCAL_REQ_PATH" "$ASR_MODE" "$REMOTE_BREEZE_MODEL_ID" "$REMOTE_FLAC_PATH" "$REMOTE_JSON_PATH" "$LANGUAGE" "$VV_PROMPT" "$COLAB_VV_QUANT" "$COLAB_VV_ATTN" "$COLAB_VV_KV_CACHE" <<'PY'
import json, pathlib, sys
req = {
    "mode": sys.argv[2],
    "model_id": sys.argv[3],
    "audio_path": sys.argv[4],
    "json_path": sys.argv[5],
    "language": sys.argv[6],
    "prompt": sys.argv[7],
    "vv_quant": sys.argv[8],
    "vv_attn": sys.argv[9],
    "vv_kv_cache": sys.argv[10],
}
pathlib.Path(sys.argv[1]).write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

colab_ssh 60 "mkdir -p ${REMOTE_WORK_DIR} ${REMOTE_ENV_DIR}" || die "failed to prepare remote workspace on Colab" 1
colab_scp_upload "$SCRIPT_DIR/colab_asr_remote.py" "$REMOTE_SCRIPT_PATH" || die "failed to upload colab_asr_remote.py" 1
colab_scp_upload "$LOCAL_REQ_PATH" "$REMOTE_REQ_PATH" || die "failed to upload asr_request.json" 1
run_interruptible colab_scp_upload "$LOCAL_FLAC_PATH" "$REMOTE_FLAC_PATH" \
    || run_interruptible colab_scp_upload "$LOCAL_FLAC_PATH" "$REMOTE_FLAC_PATH" \
    || die "failed to upload audio FLAC" 1
LOCAL_CHECKPOINT="${OUTPUT_DIR}/${BASENAME}.vv.partial.json"
if [[ "$ASR_MODE" == vv && -s "$LOCAL_CHECKPOINT" ]]; then
    info "found $LOCAL_CHECKPOINT from an earlier run; finished parts will be reused"
    colab_scp_upload "$LOCAL_CHECKPOINT" "${REMOTE_ENV_DIR}/vv_checkpoint.json" || die "failed to upload checkpoint" 1
fi

# Fault injection hook BEFORE inference starts (for live failure-teardown verification; must NOT return 75)
if [[ "${CLOUD_ASR_FAIL_STEP:-}" == "6" || ( "$ASR_MODE" == "vv" && "${CLOUD_VV_FAIL_STEP:-}" == "inference" ) ]]; then
    die "fault injection: deliberately failing before Colab inference" 1
fi

# ---------- Execute remote ASR (past this point, failures NEVER return 75) ----------
info "running Colab ${ASR_MODE} ASR on [${SESSION_NAME}] (GPU=${BOOTED_GPU}, timeout=${COLAB_TIMEOUT_SECONDS}s)"
if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -i -w "$SCRIPT_PID" </dev/null >/dev/null 2>&1 &
fi
infer_rc=0
colab_run_remote_job \
    "python3 -u ${REMOTE_SCRIPT_PATH} --mode ${ASR_MODE} --request-json ${REMOTE_REQ_PATH} --env-dir ${REMOTE_ENV_DIR} --session-name ${SESSION_NAME}" \
    "$(( $(date +%s) + COLAB_TIMEOUT_SECONDS ))" || infer_rc=$?
if [[ "$infer_rc" -ne 0 ]]; then
    colab_save_checkpoint
    if [[ "$ASR_MODE" == vv && -s "$LOCAL_CHECKPOINT" ]]; then
        error "finished parts are saved in $LOCAL_CHECKPOINT; run the same command again to continue from there"
    fi
    die "Colab ${ASR_MODE} ASR failed on [${SESSION_NAME}] (exit=${infer_rc})" 1
fi

# ---------- Download outputs and evidence ----------
if [[ "$ASR_MODE" == "vv" ]]; then
    LOCAL_RAW_JSON="${TMP_DIR}/${BASENAME}.vv.raw.json"
    LOCAL_SRT_PATH="${OUTPUT_DIR}/${BASENAME}_vibevoice.srt"
    LOCAL_VV_JSON="${TMP_DIR}/${BASENAME}_vibevoice.json"
    [[ "$VV_JSON_ENABLED" == true ]] && LOCAL_VV_JSON="${OUTPUT_DIR}/${BASENAME}_vibevoice.json"

    colab_scp_download "$REMOTE_JSON_PATH" "$LOCAL_RAW_JSON" || die "failed to download VV raw JSON" 1
    for ev_name in pod_id.txt nvidia-smi.txt terms_sent.txt vv_env.json vv_run.json run.log; do
        colab_scp_download "${REMOTE_ENV_DIR}/${ev_name}" "${OUTPUT_DIR}/env/${ev_name}" || true
    done

    # Report any failed/salvaged/gap parts loudly without discarding healthy parts
    if [[ -f "${OUTPUT_DIR}/env/vv_run.json" ]]; then
        python3 - "${OUTPUT_DIR}/env/vv_run.json" <<'PY'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
failed = data.get("failed_parts") or []
if failed:
    for item in failed:
        print(f"[cloud_asr_colab.sh] WARNING: VV part {item.get('part')} issues: {'; '.join(item.get('issues') or [])}", file=sys.stderr)
PY
    fi

    info "normalizing VibeVoice JSON via cloud_to_srt.py"
    python3 "$SCRIPT_DIR/cloud_to_srt.py" vv "$LOCAL_RAW_JSON" "$LOCAL_VV_JSON"
    info "rendering VibeVoice SRT via cloud_to_srt.py"
    python3 "$SCRIPT_DIR/cloud_to_srt.py" breeze "$LOCAL_VV_JSON" "$LOCAL_SRT_PATH"
    MISSING_PARTS="$(python3 - "${OUTPUT_DIR}/env/vv_run.json" <<'PY'
import json, pathlib, sys
def ts(s):
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(", ".join(f"{ts(p['offset'])}-{ts(p['offset'] + p['dur'])}" for p in data.get("failed_parts") or [] if p.get("missing")))
PY
)" || die "cannot read vv_run.json; completeness of $LOCAL_SRT_PATH is unknown" 1
    if [[ -n "$MISSING_PARTS" ]]; then
        # Evidence of an incomplete run must not block the rerun that fills the holes.
        colab_save_checkpoint
        for ev_name in pod_id.txt nvidia-smi.txt terms_sent.txt vv_env.json; do
            rm -f "${OUTPUT_DIR}/env/${ev_name}"
        done
        die "VibeVoice output is INCOMPLETE at ${MISSING_PARTS}; kept $LOCAL_SRT_PATH. Run the same command again to redo only those parts" 1
    fi
    rm -f "$LOCAL_CHECKPOINT"
    info "completed Colab VV ASR: $LOCAL_SRT_PATH"
else
    LOCAL_JSON_PATH="${OUTPUT_DIR}/${BASENAME}.cloud.json"
    LOCAL_SRT_PATH="${OUTPUT_DIR}/${BASENAME}.srt"

    colab_scp_download "$REMOTE_JSON_PATH" "$LOCAL_JSON_PATH" || die "failed to download Breeze raw JSON" 1
    for ev_name in pod_id.txt nvidia-smi.txt prompt_sent.txt asr_request.json breeze_run.json; do
        colab_scp_download "${REMOTE_ENV_DIR}/${ev_name}" "${OUTPUT_DIR}/env/${ev_name}" || true
    done

    info "rendering Breeze SRT via cloud_to_srt.py"
    python3 "$SCRIPT_DIR/cloud_to_srt.py" breeze "$LOCAL_JSON_PATH" "$LOCAL_SRT_PATH"
    info "completed Colab Breeze ASR: $LOCAL_SRT_PATH"
fi

# Stop VM explicitly before exit so termination failure always fails the run cleanly
if ! terminate_session; then
    die "ASR succeeded but Colab session [$SESSION_NAME] could not be confirmed stopped" 1
fi
exit 0
