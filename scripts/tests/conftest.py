"""Shared pytest safety guards for cloud-ASR mocks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

MOCK_TIMEOUTS = {
    "POLL_INTERVAL_SECONDS": "1",
    "SSH_READY_TIMEOUT_SECONDS": "5",
    "SSH_PROBE_TIMEOUT_SECONDS": "2",
}
LIVE_DEFAULTS = {
    "POLL_INTERVAL_SECONDS": "15",
    "SSH_READY_TIMEOUT_SECONDS": "420",
    "SSH_PROBE_TIMEOUT_SECONDS": "25",
}


def needs_unix_shell(args: object) -> bool:
    if not isinstance(args, (list, tuple)) or not args:
        return False
    program = Path(str(args[0]))
    if program.name == "bash" or program.suffix == ".sh":
        return True
    try:
        with program.open("rb") as handle:
            return handle.read(2) == b"#!"
    except OSError:
        return False


if sys.platform == "win32":
    # The *.sh runners are macOS / Linux only. On Windows "bash" resolves to the WSL stub in
    # System32, so these tests would fail without ever running the script under test.
    _popen_init = subprocess.Popen.__init__

    def _popen_or_skip(self, args, *rest, **kwargs):
        if needs_unix_shell(args):
            self.returncode = 0  # never started; keeps Popen.__del__ quiet
            pytest.skip("runs a Unix shell script; not supported on native Windows")
        _popen_init(self, args, *rest, **kwargs)

    subprocess.Popen.__init__ = _popen_or_skip


def apply_fast_mock_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shorten waits only when a cloud-ASR mock hook is explicitly active."""
    if os.environ.get("CLOUD_ASR_TEST_HOOK"):
        for name, value in MOCK_TIMEOUTS.items():
            monkeypatch.setenv(name, value)


@pytest.fixture(autouse=True)
def _fast_mock_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock tests must not inherit production provisioning waits.

    The condition is essential: applying these values to live execution would
    turn a real 3.7-minute direct-port startup into false timeouts and pod churn.
    """
    apply_fast_mock_timeouts(monkeypatch)
    # Legacy RunPod mock tests predate auto; never let them rent a real Colab or Vast machine.
    monkeypatch.setenv("CLOUD_ASR_PROVIDER", "runpod")
    monkeypatch.setenv("CLOUD_ASR_COLAB_BIN", "/nonexistent-colab-cli-for-tests")
