"""ollama_llm.py must read and write UTF-8 whatever the system code page is."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "srt_correct"))
import ollama_llm  # noqa: E402


def test_cli_round_trips_utf8(tmp_path, monkeypatch):
    system, user, output = (tmp_path / n for n in ("system.txt", "user.txt", "out.txt"))
    system.write_text("校正字幕", encoding="utf-8")
    user.write_text("還有它裡面的한국어", encoding="utf-8")
    seen = {}

    def fake_chat(**kw):
        seen.update(kw)
        return {"error": None, "text": kw["user"], "eval_count": 1, "wall_s": 1, "eval_tps": 1}

    monkeypatch.setattr(ollama_llm, "ollama_chat", fake_chat)
    monkeypatch.setattr(sys, "argv", ["ollama_llm.py", "--system", str(system), "--user", str(user), "--output", str(output)])
    ollama_llm.main()
    assert (seen["system"], seen["user"]) == ("校正字幕", "還有它裡面的한국어")
    assert output.read_text(encoding="utf-8") == "還有它裡面的한국어"
