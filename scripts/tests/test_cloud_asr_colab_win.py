"""cloud_asr_colab_win.py against a fake colab CLI. No network, no real VM."""
from __future__ import annotations

import io
import contextlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cloud_asr_colab_win as win  # noqa: E402


class FakeColab(win.Colab):
    """Remote paths live under `root`; exec runs the code in this process."""

    def __init__(self, root: Path):
        super().__init__("colab", "srt-test")
        self.root, self.up, self.stoppable, self.has_gpu, self.corrupt = root, False, True, True, False

    def call(self, *args, timeout=90, stdin=""):
        cmd = args[0]
        if cmd == "usage":
            return 0, "Current balance: 50.00 compute units"
        if cmd == "sessions":
            return 0, f"[{self.session}] T4" if self.up else "No active sessions"
        if cmd == "new":
            self.up = self.has_gpu
            return 0, "Session READY" if self.has_gpu else "no capacity"
        if cmd == "stop":
            self.up = self.up and not self.stoppable
            return 0, ""
        if cmd == "upload":
            data = Path(args[3]).read_bytes()
            Path(args[4]).write_bytes(data[:-1] if self.corrupt else data)
            return 0, ""
        if cmd == "download":
            if not Path(args[3]).is_file():
                return 1, "404"
            Path(args[4]).write_bytes(Path(args[3]).read_bytes())
            return 0, ""
        if cmd == "exec":
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(stdin, {})
            return 0, out.getvalue()
        raise AssertionError(cmd)


@pytest.fixture
def colab(tmp_path, monkeypatch):
    monkeypatch.setattr(win.time, "sleep", lambda _s: None)
    monkeypatch.setattr(win, "CHUNK_BYTES", 10)
    monkeypatch.setattr(win, "PROVISION_SECONDS", 0)
    return FakeColab(tmp_path)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the VM side uses hashlib.file_digest")
def test_upload_is_split_and_reassembled(colab, tmp_path):
    src, dst = tmp_path / "a.bin", tmp_path / "b.bin"
    src.write_bytes(bytes(range(47)))
    colab.upload(src, str(dst))
    assert dst.read_bytes() == src.read_bytes()
    assert not list(tmp_path.glob("b.bin.part*"))
    colab.corrupt = True
    with pytest.raises(win.Fail, match="corrupt"):
        colab.upload(src, str(dst))


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the VM side uses hashlib.file_digest")
@pytest.mark.parametrize("ran_before_drop", [True, False])
def test_upload_survives_a_lost_reply(colab, tmp_path, monkeypatch, ran_before_drop):
    src, dst = tmp_path / "a.bin", tmp_path / "b.bin"
    src.write_bytes(bytes(range(47)))
    real, drops = colab.call, [1]

    def flaky(*args, **kw):
        if args[0] == "exec" and drops:
            drops.pop()
            if ran_before_drop:
                real(*args, **kw)
            return 1, "RuntimeError: Connection was lost."
        return real(*args, **kw)

    monkeypatch.setattr(colab, "call", flaky)
    colab.upload(src, str(dst))
    assert dst.read_bytes() == src.read_bytes()


@pytest.mark.parametrize("cut", ["", '{"code": null, "te', '{"code": "0", "text": "ok", "pos": 2'])
def test_poll_survives_a_reply_cut_off_mid_line(colab, tmp_path, monkeypatch, cut):
    monkeypatch.setattr(win, "REMOTE_ENV", tmp_path.as_posix())
    (tmp_path / "started").touch()
    (tmp_path / "exit_code").write_text("0\n")
    real, execs = colab.call, []

    def flaky(*args, **kw):
        if args[0] == "exec":
            execs.append(1)
            if len(execs) in (1, 3):  # once for the start command, once for a poll
                return 1, win.MARK + cut
        return real(*args, **kw)

    monkeypatch.setattr(colab, "call", flaky)
    win.run_job(colab, "vv", 10, lambda: None)
    assert len(execs) == 4


@pytest.mark.skipif(sys.platform != "win32", reason="Windows power API")
def test_keep_awake_is_registered_with_windows():
    import ctypes

    assert win.keep_awake()
    previous = ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # returns the state it replaces
    assert previous & 0x00000001


def test_no_gpu_is_75(colab):
    colab.has_gpu = False
    with pytest.raises(win.Fail) as err:
        win.boot(colab, ["T4"])
    assert err.value.code == 75


def test_remote_failure_shows_the_log(colab, tmp_path, monkeypatch):
    monkeypatch.setattr(win, "REMOTE_ENV", tmp_path.as_posix())
    (tmp_path / "started").touch()
    (tmp_path / "run.log").write_text("[colab_asr_remote] vv part 1/2 done: 9 segments\nRuntimeError: boom\n", encoding="utf-8")
    (tmp_path / "exit_code").write_text("1\n")
    saved = []
    with pytest.raises(win.Fail, match="boom"):
        win.run_job(colab, "vv", 10, lambda: saved.append(1))
    assert saved == [1]


@pytest.mark.parametrize("raised,stoppable,expected", [(None, True, 0), (75, True, 75), (None, False, 1), (75, False, 1)])
def test_exit_code_and_teardown(colab, tmp_path, monkeypatch, raised, stoppable, expected):
    media = tmp_path / "a.wav"
    media.touch()
    colab.stoppable = stoppable

    def fake_transcribe(*_a):
        colab.up = True
        if raised:
            raise win.Fail("x", raised)

    monkeypatch.setattr(win, "find_colab", lambda: "colab")
    monkeypatch.setattr(win, "Colab", lambda *_a: colab)
    monkeypatch.setattr(win.shutil, "which", lambda _n: "x")
    monkeypatch.setattr(win, "transcribe", fake_transcribe)
    assert win.main([str(media), str(tmp_path / "out"), "b", "zh", "--breeze"]) == expected
    assert colab.up is not stoppable


def test_terms_and_missing_ranges(tmp_path):
    terms = tmp_path / "t.txt"
    terms.write_text("# c\n甲\n\n乙\n丙\n", encoding="utf-8")
    assert win.read_terms(terms, 2) == "甲, 乙"
    report = {"failed_parts": [{"offset": 1800, "dur": 60, "missing": True}, {"offset": 0, "dur": 9, "missing": False}]}
    assert win.missing_ranges(report) == "00:30:00-00:31:00"
