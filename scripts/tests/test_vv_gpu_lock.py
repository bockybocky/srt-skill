"""gpu_lock() between two real processes."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
HOLDER = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from vv_longaudio import gpu_lock
with gpu_lock(Path(sys.argv[2])):
    print("locked", flush=True)
    sys.stdin.readline()
"""


def start(lock: Path, log: Path) -> subprocess.Popen:
    with log.open("wb") as err:
        return subprocess.Popen(
            [sys.executable, "-c", HOLDER, str(SCRIPTS), str(lock)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
        )


def test_second_process_waits_for_the_first(tmp_path):
    lock, log = tmp_path / "gpu.lock", tmp_path / "second.log"
    first = start(lock, tmp_path / "first.log")
    second = None
    try:
        assert first.stdout.readline().strip() == "locked"
        second = start(lock, log)
        deadline = time.monotonic() + 30
        while "waiting for GPU lock" not in log.read_text(encoding="utf-8", errors="replace"):
            assert second.poll() is None, log.read_text(encoding="utf-8", errors="replace")
            assert time.monotonic() < deadline, "second process never reported waiting"
            time.sleep(0.1)
        time.sleep(1.5)
        assert second.poll() is None  # still waiting while the first holds the lock
        first.communicate("\n", timeout=30)
        assert first.returncode == 0
        out, _ = second.communicate("\n", timeout=30)
        assert (out.strip(), second.returncode) == ("locked", 0)
    finally:
        for proc in (first, second):
            if proc and proc.poll() is None:
                proc.kill()
                proc.wait()
