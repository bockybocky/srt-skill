"""Exercise actual cloud driver with fake provider APIs (Colab -> Vast -> RunPod, no rented machines)."""
import json
from pathlib import Path

from test_cloud_asr_colab import _setup_harness as _setup_colab_harness
from test_cloud_asr_vast import _run, OFFERS, RUNNING, CLOUD_ASR

NO_COLAB = {"CLOUD_ASR_COLAB_BIN": "/nonexistent-colab-cli-for-tests"}


def test_auto_prefers_colab_and_never_touches_vast_when_colab_succeeds(tmp_path: Path) -> None:
    wav, out, env = _setup_colab_harness(tmp_path)
    vast_calls = tmp_path / "vast_calls.log"
    vast_calls.write_text("", encoding="utf-8")
    env["FAKE_CALLS"] = str(vast_calls)
    env["VAST_LIB_CLI"] = "/nonexistent-vast-cli"
    env.pop("CLOUD_ASR_PROVIDER", None)

    import subprocess
    r = subprocess.run(
        ["bash", str(CLOUD_ASR), str(wav), str(out), "demo", "zh", "--vv", "--json"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert (out / "demo_vibevoice.srt").exists()
    assert "trying Vast.ai" not in r.stderr
    assert "creating RunPod pod" not in r.stderr


def test_auto_colab_75_falls_back_to_vast(tmp_path: Path) -> None:
    log, calls, rc = _run(tmp_path, {**NO_COLAB, "FAKE_OFFERS_JSON": json.dumps(OFFERS)}, provider=None)
    assert rc == 1, log[-2000:]
    assert "Colab not configured, falling back" in log
    assert "trying Vast.ai" in log
    assert any("create instance" in c for c in calls)
    assert "install_env failed" in log
    assert "creating RunPod pod" not in log
    assert "terminated Vast.ai instance" in log


def test_auto_colab_non_75_failure_does_not_fallback_to_vast_or_runpod(tmp_path: Path) -> None:
    wav, out, env = _setup_colab_harness(tmp_path, {"FAKE_INFER_FAIL": "1"})
    env["VAST_API_KEY"] = "mock"
    env["RUNPOD_API_KEY"] = "mock"
    env.pop("CLOUD_ASR_PROVIDER", None)

    import subprocess
    r = subprocess.run(
        ["bash", str(CLOUD_ASR), str(wav), str(out), "demo", "zh", "--vv"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert r.returncode not in (0, 75), r.stderr
    assert "trying Vast.ai" not in r.stderr
    assert "trying RunPod" not in r.stderr


def test_auto_largev3_skips_colab_and_starts_at_vast(tmp_path: Path) -> None:
    wav, out, env = _setup_colab_harness(tmp_path)
    # Use invalid vastai so Vast falls back to RunPod mock, verifying Colab was NEVER called
    env.update({
        "CLOUD_ASR_TEST_HOOK": "provisioning_retry",
        "CLOUD_ASR_MOCK_FAIL_LABEL": "nope",
        "CLOUD_ASR_MOCK_READY_FROM_ATTEMPT": "1",
        "RUNPOD_API_KEY": "mock",
        "VAST_LIB_CLI": str(tmp_path / "no-vastai"),
        "POLL_INTERVAL_SECONDS": "1",
        "SSH_READY_TIMEOUT_SECONDS": "3",
        "SSH_PROBE_TIMEOUT_SECONDS": "1",
    })
    env.pop("CLOUD_ASR_PROVIDER", None)

    import subprocess
    r = subprocess.run(
        ["bash", str(CLOUD_ASR), str(wav), str(out), "demo", "zh", "--largev3"],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert not (tmp_path / "colab.log").exists(), "Colab must not be invoked for --largev3"
    assert "trying Vast.ai" not in r.stderr
    assert "trying RunPod" in r.stderr


def test_auto_all_three_unavailable_fails(tmp_path: Path) -> None:
    log, calls, rc = _run(
        tmp_path,
        {**NO_COLAB, "FAKE_OFFERS_JSON": "[]", "RUNPOD_API_KEY": ""},
        provider=None,
    )
    assert rc != 0, log[-2000:]
    assert "trying Vast.ai" in log
    assert "trying RunPod" in log


def test_no_offers_falls_back_only_in_auto(tmp_path: Path) -> None:
    log, calls, rc = _run(tmp_path, {**NO_COLAB, "FAKE_OFFERS_JSON": "[]"}, provider=None)
    assert rc != 75, log[-2000:]
    assert any("search offers" in c for c in calls)
    assert not any("create instance" in c for c in calls)
    assert "trying RunPod" in log and "creating RunPod pod" in log


def test_explicit_vast_no_offers_returns_75_without_runpod(tmp_path: Path) -> None:
    log, calls, rc = _run(tmp_path, {**NO_COLAB, "FAKE_OFFERS_JSON": "[]"}, provider="vast")
    assert rc == 75, log[-2000:]
    assert "creating RunPod pod" not in log


def test_vast_auth_denied_swaps_machine(tmp_path: Path) -> None:
    log, calls, rc = _run(tmp_path, {**NO_COLAB, "FAKE_OFFERS_JSON": json.dumps(OFFERS),
                                     "FAKE_INSTANCE_JSON": json.dumps(RUNNING),
                                     "MOCK_PROBE_AUTH_DENIED": "1"}, provider="vast")
    assert rc != 0 and "trying next machine" in log, log[-2000:]
    assert len([c for c in calls if "create instance" in c]) == 2
    assert len([c for c in calls if "destroy instance" in c]) == 2
    assert "creating RunPod pod" not in log


def test_auto_does_not_fallback_when_vast_machine_cannot_be_deleted(tmp_path: Path) -> None:
    log, calls, rc = _run(tmp_path, {**NO_COLAB, "FAKE_OFFERS_JSON": json.dumps(OFFERS),
                                     "FAKE_INSTANCE_JSON": json.dumps(RUNNING),
                                     "FAKE_INSTANCES_JSON": json.dumps([RUNNING]),
                                     "MOCK_PROBE_AUTH_DENIED": "1"}, provider=None)
    assert rc not in (0, 75), log[-2000:]
    assert "could not be terminated" in log
    assert "trying RunPod" not in log and "creating RunPod pod" not in log


def test_subtitle_accepts_cloud_engine(tmp_path: Path) -> None:
    import os
    import subprocess
    subtitle = Path(__file__).resolve().parents[1] / "subtitle.sh"
    r = subprocess.run(["bash", str(subtitle), "--engine=cloud", str(tmp_path / "nope.mp4")],
                       capture_output=True, text=True, env=dict(os.environ), timeout=60)
    out = r.stdout + r.stderr
    assert "未知引擎" not in out
    assert "找不到檔案" in out, out[-600:]


def test_auto_falls_back_when_vast_is_not_configured(tmp_path: Path) -> None:
    for extra in ({"FAKE_SSH_KEYS_JSON": "[]"}, {"VAST_LIB_CLI": str(tmp_path / "no-vastai")}):
        case = tmp_path / str(len(extra) + len(next(iter(extra.values()))))
        case.mkdir()
        log, calls, rc = _run(case, {**NO_COLAB, **extra}, provider=None)
        assert "Vast.ai not configured, falling back" in log, log[-2000:]
        assert "trying RunPod" in log and "creating RunPod pod" in log
        assert not any("create instance" in c for c in calls)


def test_explicit_vast_not_configured_is_plain_error(tmp_path: Path) -> None:
    log, calls, rc = _run(tmp_path, {**NO_COLAB, "FAKE_SSH_KEYS_JSON": "[]"}, provider="vast")
    assert rc == 1, log[-2000:]
    assert "no SSH key on the Vast.ai account" in log
    assert "creating RunPod pod" not in log
