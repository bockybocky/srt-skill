import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import srt_ocr_ane as ane

CHARS = ["", *"abcd"]


@pytest.fixture
def fake_rapidocr(monkeypatch):
    rec = types.ModuleType("rapidocr.ch_ppocr_rec")
    rec.TextRecOutput = lambda imgs, txts, scores, words, elapse: types.SimpleNamespace(txts=txts, scores=scores)
    monkeypatch.setitem(sys.modules, "rapidocr", types.ModuleType("rapidocr"))
    monkeypatch.setitem(sys.modules, "rapidocr.ch_ppocr_rec", rec)


def logits(ids):
    full = np.zeros((len(ids), 5), np.float16)
    full[range(len(ids)), ids] = 20
    return full[:, :3], full[:, 3:]


def test_decode_collapses_repeats_and_reads_second_head():
    text, score = ane.decode(*logits([1, 1, 0, 1, 3, 4, 4]), CHARS)
    assert text == "aacd"
    assert score > 0.99


def test_decode_blank_line_scores_zero():
    assert ane.decode(*logits([0, 0]), CHARS) == ("", 0.0)


def test_decode_uncertain_line_scores_low():
    assert ane.decode(np.array([[0, 0.1, 0]]), np.zeros((1, 2)), CHARS)[1] < 0.5


def test_decode_rejects_bad_values():
    a, b = logits([1])
    a[0, 0] = np.nan
    with pytest.raises(RuntimeError):
        ane.decode(a, b, CHARS)


def test_not_configured_keeps_cpu(monkeypatch):
    monkeypatch.delenv("SRT_OCR_ANE_MODEL", raising=False)
    engine = types.SimpleNamespace(text_rec="cpu")
    assert ane.use_ane(engine) is False
    assert engine.text_rec == "cpu"


def test_missing_model_keeps_cpu(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SRT_OCR_ANE_MODEL", str(tmp_path / "none"))
    engine = types.SimpleNamespace(text_rec="cpu")
    assert ane.use_ane(engine) is False
    assert engine.text_rec == "cpu"
    assert "改用 CPU" in capsys.readouterr().err


def test_enabled_then_failure_switches_back_to_cpu(monkeypatch, fake_rapidocr, capsys):
    monkeypatch.setenv("SRT_OCR_ANE_MODEL", "x")

    class Fake:
        def __init__(self, _dir):
            pass

        def read(self, img):
            if img == "bad":
                raise RuntimeError("boom")
            return img, 0.9

    monkeypatch.setattr(ane, "AneRecognizer", Fake)
    cpu = lambda args: "cpu result"
    engine = types.SimpleNamespace(text_rec=cpu)
    assert ane.use_ane(engine) is True
    assert engine.text_rec(types.SimpleNamespace(img=["a", "b"])).txts == ("a", "b")
    assert engine.text_rec(types.SimpleNamespace(img=["a", "bad"])) == "cpu result"
    assert engine.text_rec is cpu
    assert "改用 CPU" in capsys.readouterr().err
