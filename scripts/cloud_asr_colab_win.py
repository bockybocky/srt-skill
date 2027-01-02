#!/usr/bin/env python3
"""Colab cloud ASR for native Windows. Same arguments, outputs and exit codes as cloud_asr_colab.sh.

cloud_asr_colab.sh needs an SSH ControlMaster and pkill, which Git Bash does not provide. This runner
only uses `colab new / upload / exec / download / stop`, so no SSH key is needed. The recognition
itself is the same colab_asr_remote.py.

Usage: cloud_asr_colab_win.py <audio_or_video> <output_dir> <basename> <language> (--breeze|--vv)
                              [--terms FILE] [--terms-max N] [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BREEZE_MODEL_ID = "SoybeanMilk/faster-whisper-Breeze-ASR-25"
REMOTE_DIR = "/content/srt_asr"
REMOTE_ENV = f"{REMOTE_DIR}/env"
MARK = "SRT_REPLY "
VV_EVIDENCE = ("pod_id.txt", "nvidia-smi.txt", "terms_sent.txt", "vv_env.json")
BREEZE_EVIDENCE = ("pod_id.txt", "nvidia-smi.txt", "prompt_sent.txt", "asr_request.json")


def env_num(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


CHUNK_BYTES = int(env_num("CLOUD_ASR_COLAB_CHUNK_BYTES", 16 * 1024 * 1024))
POLL_SECONDS = env_num("CLOUD_ASR_COLAB_POLL_SECONDS", 20)
LOST_CONTACT_SECONDS = env_num("CLOUD_ASR_COLAB_LOST_CONTACT_SECONDS", 900)
PROVISION_SECONDS = env_num("CLOUD_ASR_COLAB_PROVISION_TIMEOUT_SECONDS", 300)
# Rapid automated retries have got paid Colab accounts blocked; see cloud_asr_colab.sh.
RETRY_WAIT_SECONDS = env_num("CLOUD_ASR_COLAB_RETRY_WAIT_SECONDS", 120)


class Fail(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


def info(message: str) -> None:
    print(f"[cloud_asr_colab_win] {time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


def keep_awake() -> bool:
    """Ask Windows not to idle-sleep until this process exits. Closing the lid still sleeps."""
    if sys.platform != "win32":
        return False
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required))


def find_colab() -> str:
    found = os.environ.get("CLOUD_ASR_COLAB_BIN") or shutil.which("colab")
    if not found:
        local = Path.home() / ".local" / "bin" / "colab.exe"  # uv / pipx default, often not on PATH
        found = str(local) if local.is_file() else ""
    if not found:
        code = 75 if os.environ.get("CLOUD_ASR_AUTO_CHILD") == "1" else 1
        raise Fail("colab CLI not found (uv tool install google-colab-cli, or set CLOUD_ASR_COLAB_BIN)", code)
    return found


class Colab:
    def __init__(self, binary: str, session: str):
        self.binary, self.session = binary, session

    def call(self, *args: str, timeout: float = 90, stdin: str = "") -> tuple[int, str]:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        # Output goes to a file: on Windows a surviving grandchild holding a pipe defeats the timeout.
        with tempfile.TemporaryFile() as out:
            try:
                rc = subprocess.run(
                    [self.binary, *args], input=stdin.encode(), stdout=out, stderr=subprocess.STDOUT,
                    timeout=timeout, env=env,
                ).returncode
            except subprocess.TimeoutExpired:
                rc = 124
            out.seek(0)
            return rc, out.read().decode("utf-8", errors="replace")

    def listed(self) -> bool | None:
        """True / False, or None when the query failed."""
        rc, out = self.call("sessions")
        return None if rc else f"[{self.session}]" in out

    def execute(self, body: str, timeout: float = 60, attempts: int = 1) -> object:
        """Run body on the VM; it must set `reply` to a JSON-serialisable value.

        A lost reply does not tell whether body ran, so only use attempts > 1 when rerunning is harmless.
        """
        for left in range(attempts - 1, 0, -1):
            try:
                return self.execute(body, timeout)
            except Fail as exc:
                info(f"{str(exc)[:80]!r}; {left} more attempts")
                time.sleep(POLL_SECONDS)
        code = f"import json\n{body}\nprint({MARK!r} + json.dumps(reply))\n"
        rc, out = self.call("exec", "-s", self.session, "--timeout", str(int(timeout)), timeout=timeout + 45, stdin=code)
        for line in out.splitlines():
            if MARK in line:
                try:
                    return json.loads(line.split(MARK, 1)[1])
                except json.JSONDecodeError:  # connection dropped mid-line: same as no reply
                    break
        raise Fail(f"no reply from Colab (rc={rc}): {out.strip()[-400:]}")

    def upload(self, local: Path, remote: str) -> None:
        """Send in chunks: the CLI posts each file as one request. Verified by SHA-256."""
        digest, names = hashlib.sha256(), []
        with tempfile.TemporaryDirectory(prefix="colab-up-") as td, local.open("rb") as fh:
            piece = Path(td) / "piece.bin"
            while data := fh.read(CHUNK_BYTES):
                digest.update(data)
                piece.write_bytes(data)
                name = f"{remote}.part{len(names):04d}"
                for attempt in range(3):
                    rc, out = self.call("upload", "-s", self.session, str(piece), name, timeout=600)
                    if rc == 0:
                        break
                    time.sleep(5 * (attempt + 1))
                else:
                    raise Fail(f"upload failed: {out.strip()[-300:]}")
                names.append(name)
        reply = self.execute(
            "import hashlib, os, shutil\n"
            f"names, dst = {names!r}, {remote!r}\n"
            "if all(map(os.path.exists, names)):\n"  # parts go only after dst is whole, so a rerun is safe
            "    with open(dst, 'wb') as out:\n"
            "        for n in names:\n"
            "            with open(n, 'rb') as part: shutil.copyfileobj(part, out)\n"
            "    for n in names: os.remove(n)\n"
            "with open(dst, 'rb') as done: reply = hashlib.file_digest(done, 'sha256').hexdigest()",
            timeout=120, attempts=4,
        )
        if reply != digest.hexdigest():
            raise Fail(f"upload of {local.name} is corrupt on the VM")

    def download(self, remote: str, local: Path) -> bool:
        tmp = local.with_name(local.name + ".tmp")
        for attempt in range(3):
            tmp.unlink(missing_ok=True)
            rc, _ = self.call("download", "-s", self.session, remote, str(tmp), timeout=300)
            if rc == 0 and tmp.is_file():
                tmp.replace(local)
                return True
            time.sleep(3 * attempt)
        tmp.unlink(missing_ok=True)
        return False

    def stop(self) -> bool:
        for attempt in range(3):
            self.call("stop", "-s", self.session)
            if self.listed() is False:
                info(f"stopped [{self.session}] and confirmed it is gone")
                return True
            time.sleep(2 * (attempt + 1))
        info(f"ERROR: [{self.session}] may still be billing. Run: colab sessions; colab stop -s {self.session}")
        return False


def boot(colab: Colab, gpus: list[str]) -> str:
    deadline = time.monotonic() + PROVISION_SECONDS
    while True:
        for gpu in gpus:
            info(f"trying Colab GPU={gpu} (session={colab.session})")
            _, out = colab.call("new", "-s", colab.session, "--gpu", gpu, timeout=120)
            if "Session READY" in out:
                try:
                    name = colab.execute(
                        "import subprocess\n"
                        "reply = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],"
                        " capture_output=True, text=True).stdout.strip()"
                    )
                except Fail as exc:
                    name = ""
                    info(str(exc))
                if name:
                    info(f"GPU verified: {name}")
                    return gpu
            if colab.listed() is not False and not colab.stop():
                raise Fail("session state unknown after a failed start")
            info(f"GPU={gpu} unavailable: {' '.join(out.split())[-200:]}")
        left = deadline - time.monotonic()
        if left <= 0:
            raise Fail(f"no usable Colab GPU from {gpus} within {PROVISION_SECONDS:.0f}s", 75)
        time.sleep(min(left, RETRY_WAIT_SECONDS))


def run_job(colab: Colab, mode: str, timeout: float, save_checkpoint) -> None:
    """Start the job detached on the VM, then poll its log. A dropped connection does not stop it."""
    command = (
        f"python3 -u {REMOTE_DIR}/colab_asr_remote.py --mode {mode} --request-json {REMOTE_ENV}/asr_request.json"
        f" --env-dir {REMOTE_ENV} --session-name {colab.session} >{REMOTE_ENV}/run.log 2>&1;"
        f" echo $? >{REMOTE_ENV}/exit_code.tmp; mv {REMOTE_ENV}/exit_code.tmp {REMOTE_ENV}/exit_code"
    )
    start = (
        "import os, subprocess\n"
        f"started = {REMOTE_ENV + '/started'!r}\n"
        "if not os.path.exists(started):\n"  # makes a retry after an unclear reply harmless
        "    open(started, 'w').close()\n"
        f"    subprocess.Popen(['sh', '-c', {command!r}], stdin=subprocess.DEVNULL,"
        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        "reply = True"
    )
    colab.execute(start, attempts=5)

    offset = parts_seen = 0
    begin = last_ok = time.monotonic()
    while True:
        time.sleep(POLL_SECONDS)
        now = time.monotonic()
        try:
            state = colab.execute(
                "import os\n"
                f"log, rc = {REMOTE_ENV + '/run.log'!r}, {REMOTE_ENV + '/exit_code'!r}\n"
                "code = open(rc).read().strip() if os.path.exists(rc) else None\n"
                "text, pos = '', 0\n"
                "if os.path.exists(log):\n"
                f"    with open(log, 'rb') as fh: fh.seek({offset}); raw = fh.read(200000); pos = fh.tell()\n"
                "    text = raw.decode('utf-8', 'replace')\n"
                "reply = {'code': code, 'text': text, 'pos': pos}"
            )
        except Fail as exc:
            if now - last_ok >= LOST_CONTACT_SECONDS:
                raise Fail(f"no contact with the VM for {now - last_ok:.0f}s: {exc}") from exc
            info(f"lost contact for {now - last_ok:.0f}s; retrying")
            state = None
        if state is not None:
            last_ok, offset = now, max(offset, state["pos"])
            for line in state["text"].splitlines():
                if re.match(r"WARNING|\[colab_asr_remote\]|Traceback|[A-Za-z]*Error", line):
                    print(line, file=sys.stderr, flush=True)
            parts = len(re.findall(r"vv part .*(?:done:|reused)", state["text"]))
            if parts:
                parts_seen += parts
                save_checkpoint()
            if state["code"] is not None:
                if state["code"] == "0":
                    return
                raise Fail(f"remote ASR exited with {state['code']}; log tail:\n{state['text'][-2000:]}")
        if now - begin >= timeout:
            raise Fail(f"remote ASR exceeded {timeout:.0f}s ({parts_seen} parts finished)")


def read_terms(path: Path | None, limit: int) -> str:
    if path is None:
        return ""
    lines = (line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
    return ", ".join([line for line in lines if line and not line.startswith("#")][:limit])


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def missing_ranges(report: dict) -> str:
    return ", ".join(
        f"{clock(p['offset'])}-{clock(p['offset'] + p['dur'])}" for p in report.get("failed_parts") or [] if p.get("missing")
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("media", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("basename")
    ap.add_argument("language")
    model = ap.add_mutually_exclusive_group(required=True)
    model.add_argument("--breeze", dest="mode", action="store_const", const="breeze")
    model.add_argument("--vv", dest="mode", action="store_const", const="vv")
    ap.add_argument("--terms", type=Path)
    ap.add_argument("--terms-max", type=int)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.mode != "vv" and (args.terms or args.terms_max is not None or args.json):
        ap.error("--terms / --terms-max / --json are only valid with --vv")
    if not args.basename or re.search(r'[\\/:*?"<>|]', args.basename):
        ap.error("output basename must be a single path component")
    return args


def transcribe(args: argparse.Namespace, colab: Colab, tmp: Path) -> None:
    mode, out, env_dir = args.mode, args.output_dir, args.output_dir / "env"
    checkpoint = out / f"{args.basename}.vv.partial.json"

    flac = tmp / "audio.flac"
    info("normalizing audio before booting Colab")
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-i", str(args.media), "-vn", "-ar", "24000" if mode == "vv" else "16000",
         "-ac", "1", "-sample_fmt", "s16", "-c:a", "flac", str(flac)],
        stdin=subprocess.DEVNULL, capture_output=True,
    )
    if done.returncode:
        raise Fail(f"ffmpeg failed: {done.stderr.decode('utf-8', 'replace')[-400:]}")
    seconds = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(flac)],
        check=True, capture_output=True, text=True,
    ).stdout)
    timeout = env_num("CLOUD_ASR_COLAB_TIMEOUT_SECONDS", max(3600, seconds * 0.6 + 1200))

    raw_remote = f"{REMOTE_DIR}/result.json"
    request = tmp / "asr_request.json"
    request.write_text(json.dumps({
        "mode": mode, "model_id": BREEZE_MODEL_ID, "audio_path": f"{REMOTE_DIR}/audio.flac",
        "json_path": raw_remote, "language": args.language,
        "prompt": read_terms(args.terms, 50 if args.terms_max is None else args.terms_max),
        "vv_quant": os.environ.get("CLOUD_ASR_COLAB_VV_QUANT") or "int4",
        "vv_attn": os.environ.get("CLOUD_ASR_COLAB_VV_ATTN") or "flashinfer",
        "vv_kv_cache": os.environ.get("CLOUD_ASR_COLAB_VV_KV_CACHE") or "fp16",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    gpus = os.environ.get("CLOUD_ASR_COLAB_GPU") or os.environ.get(f"CLOUD_ASR_COLAB_{mode.upper()}_GPUS") or "T4"
    boot(colab, [g.strip() for g in gpus.split(",") if g.strip()])
    colab.execute(f"import os\nfor d in ('/workspace', {REMOTE_ENV!r}): os.makedirs(d, exist_ok=True)\nreply = True", attempts=4)
    colab.upload(SCRIPT_DIR / "colab_asr_remote.py", f"{REMOTE_DIR}/colab_asr_remote.py")
    colab.upload(request, f"{REMOTE_ENV}/asr_request.json")
    info(f"uploading {flac.stat().st_size / 1e6:.1f} MB of audio ({clock(seconds)})")
    colab.upload(flac, f"{REMOTE_DIR}/audio.flac")
    if mode == "vv" and checkpoint.is_file():
        info(f"found {checkpoint.name} from an earlier run; finished parts will be reused")
        colab.upload(checkpoint, f"{REMOTE_ENV}/vv_checkpoint.json")

    def save_checkpoint() -> None:
        if mode == "vv":
            colab.download(f"{REMOTE_ENV}/vv_checkpoint.json", checkpoint)

    info(f"running {mode} on the VM (timeout {timeout:.0f}s)")
    try:
        run_job(colab, mode, timeout, save_checkpoint)
    except Fail as exc:
        save_checkpoint()
        hint = f"\nfinished parts are in {checkpoint}; run the same command again to continue" if checkpoint.is_file() else ""
        raise Fail(f"{exc}{hint}") from exc

    def convert(kind: str, src: Path, dst: Path) -> None:
        subprocess.run([sys.executable, str(SCRIPT_DIR / "cloud_to_srt.py"), kind, str(src), str(dst)],
                       check=True, stdout=sys.stderr, env={**os.environ, "PYTHONUTF8": "1"})

    raw = tmp / "raw.json" if mode == "vv" else out / f"{args.basename}.cloud.json"
    if not colab.download(raw_remote, raw):
        raise Fail("failed to download the transcript")
    extra = ("vv_run.json", "run.log") if mode == "vv" else ("breeze_run.json", "run.log")
    for name in (*(VV_EVIDENCE if mode == "vv" else BREEZE_EVIDENCE), *extra):
        if not colab.download(f"{REMOTE_ENV}/{name}", env_dir / name):
            info(f"WARNING: could not download {name}")

    if mode == "breeze":
        srt = out / f"{args.basename}.srt"
        convert("breeze", raw, srt)
    else:
        srt = out / f"{args.basename}_vibevoice.srt"
        vv_json = (out if args.json else tmp) / f"{args.basename}_vibevoice.json"
        convert("vv", raw, vv_json)
        convert("breeze", vv_json, srt)
        try:
            report = json.loads((env_dir / "vv_run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Fail(f"cannot read vv_run.json; completeness of {srt} is unknown") from exc
        for part in report.get("failed_parts") or []:
            info(f"WARNING: part {part['part']}: {'; '.join(part['issues'])}")
        if missing := missing_ranges(report):
            save_checkpoint()
            for name in VV_EVIDENCE:  # must not block the rerun that fills the holes
                (env_dir / name).unlink(missing_ok=True)
            raise Fail(f"output is INCOMPLETE at {missing}; kept {srt}. Run the same command again to redo only those parts")
        checkpoint.unlink(missing_ok=True)
    info(f"completed: {srt}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(143))
    colab: Colab | None = None
    code, touched = 0, False
    try:
        for path in filter(None, (args.media, args.terms)):
            if not path.is_file():
                raise Fail(f"file not found: {path}")
        for tool in ("ffmpeg", "ffprobe"):
            if not shutil.which(tool):
                raise Fail(f"missing required command: {tool}")
        if args.mode == "vv":
            try:
                import opencc  # noqa: F401  # needed after the paid step, so check before it
            except ImportError as exc:
                raise Fail("missing Python package: pip install opencc-python-reimplemented") from exc
        session = os.environ.get("CLOUD_ASR_COLAB_SESSION_NAME") or f"srt-{args.mode}-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}"
        colab = Colab(find_colab(), session)
        _, usage = colab.call("usage")
        balance = re.search(r"Current balance:\s*([0-9.]+)", usage)
        if not balance:
            raise Fail("Colab not logged in, or the balance could not be read (run: colab usage)", 75)
        if float(balance[1]) < env_num("CLOUD_ASR_COLAB_MIN_BALANCE", 1.0):
            raise Fail(f"Colab balance too low: {balance[1]}", 75)
        info(f"Colab balance: {balance[1]} compute units")
        listed = colab.listed()
        if listed is not False:
            raise Fail("session name already in use" if listed else "could not list Colab sessions", 1 if listed else 75)

        env_dir = args.output_dir / "env"
        env_dir.mkdir(parents=True, exist_ok=True)
        for name in VV_EVIDENCE if args.mode == "vv" else BREEZE_EVIDENCE:
            if (env_dir / name).exists():
                raise Fail(f"refusing to overwrite existing evidence file: {env_dir / name}")
        with tempfile.TemporaryDirectory(prefix="colab-asr-") as td:
            touched = True
            if sys.platform == "win32" and not keep_awake():
                info("WARNING: could not block automatic sleep; turn it off for long recordings")
            transcribe(args, colab, Path(td))
    except Fail as exc:
        info(f"ERROR: {exc}")
        code = exc.code
    except subprocess.CalledProcessError as exc:
        info(f"ERROR: {exc}")
        code = 1
    except KeyboardInterrupt:
        code = 130
    finally:
        if touched and colab and colab.listed() is not False and not colab.stop():
            # Never 0 or 75 while a VM may be billing: 75 would make auto mode rent a second one.
            code = code if code not in (0, 75) else 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
