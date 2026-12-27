"""The model rotation, with a stand-in for the Gemini client (no network)."""
import os
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors

from study_agent.llm import EMBED_WAIT, Gemini, LLMBusy, LLMError, _api_key, load_env


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("STUDY_MODELS", "slow,good")
    monkeypatch.setattr("study_agent.llm.RETRY_AFTER", 0)
    return Gemini()


def use(gemini, function):
    gemini._client = SimpleNamespace(models=SimpleNamespace(generate_content=function))


def test_slow_model_is_skipped_and_tried_last_next_time(gemini):
    used = []

    def generate(model, **_):
        used.append(model)
        if model == "slow":
            raise httpx.ReadTimeout("too slow")
        return SimpleNamespace(text='{"ok": true}')

    use(gemini, generate)
    assert gemini.json("", "", {}) == gemini.json("", "", {}) == {"ok": True}
    assert used == ["slow", "good", "good"]


def test_short_spike_is_retried_on_the_same_model(gemini):
    used = []

    def generate(model, **_):
        used.append(model)
        if len(used) == 1:
            raise errors.ServerError(503, {"error": {"message": "high demand"}})
        return SimpleNamespace(text="{}")

    use(gemini, generate)
    assert gemini.json("", "", {}) == {} and used == ["slow", "slow"]


def test_quota_error_says_what_to_do(gemini):
    def generate(**_):
        raise errors.ClientError(429, {"error": {"message": "quota"}})

    use(gemini, generate)
    with pytest.raises(LLMBusy, match="Wait a minute"):
        gemini.json("", "", {})


def test_all_models_busy_or_broken(gemini):
    def fail(**_):
        raise httpx.ConnectError("offline")

    use(gemini, fail)
    with pytest.raises(LLMBusy):
        gemini.json("", "", {})
    use(gemini, lambda **_: SimpleNamespace(text="not json"))
    with pytest.raises(LLMError, match="valid JSON"):
        gemini.json("", "", {})


def test_missing_key_has_a_clear_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("STUDY_KEY_FILE", raising=False)
    with pytest.raises(LLMError, match=r"\.env"):
        Gemini()


def test_env_file_does_not_override(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDY_A", "kept")
    monkeypatch.delenv("STUDY_B", raising=False)
    (tmp_path / ".env").write_text('# note\nSTUDY_A=new\nSTUDY_B="value"\nSTUDY_C=\n', encoding="utf-8")
    load_env(tmp_path / ".env")
    import os
    assert (os.environ["STUDY_A"], os.environ.pop("STUDY_B"), os.environ.get("STUDY_C")) == ("kept", "value", None)


def test_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("STUDY_KEY_FILE", str(tmp_path / "keys.env"))
    with pytest.raises(LLMError, match="STUDY_KEY_FILE"):
        _api_key()
    (tmp_path / "keys.env").write_text("OTHER=1\nGEMINI_API_KEY='abc'\n", encoding="utf-8")
    assert _api_key() == "abc"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_env_file_in_any_windows_encoding(tmp_path, monkeypatch, encoding):
    monkeypatch.setenv("STUDY_TEST_VALUE", "x")  # so monkeypatch removes it again at the end
    monkeypatch.delenv("STUDY_TEST_VALUE")
    (tmp_path / ".env").write_bytes("STUDY_TEST_VALUE=hello\n".encode(encoding))
    load_env(tmp_path / ".env")
    assert os.environ["STUDY_TEST_VALUE"] == "hello"


def test_a_long_file_waits_for_the_quota_and_continues(gemini, monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr("study_agent.llm.time.sleep", waits.append)

    def embed_content(contents, **_):
        calls.append(len(contents))
        if len(calls) == 3:
            raise errors.ClientError(429, {"error": {"message": "quota"}})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])

    gemini._client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    assert gemini.embed(["text"] * 120).shape == (120, 2)
    assert calls == [50, 50, 20, 20] and waits == [EMBED_WAIT]
