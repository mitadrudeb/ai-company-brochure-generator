"""Offline tests for brochure.llm_client.

The openai library is replaced by small fake objects, so these tests need no
internet, no API key and no running Ollama.
"""

from types import SimpleNamespace
import httpx
from openai import APIConnectionError, APIStatusError
import pytest
from openai import OpenAIError

from brochure.llm_client import LLMClient, LLMError

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Remove real settings so the tests never depend on my own .env."""
    for name in ["OPENAI_API_KEY", "OPENAI_MODEL", "OLLAMA_BASE_URL",
                 "OLLAMA_MODEL", "HF_TOKEN", "HF_MODEL"]:
        monkeypatch.delenv(name, raising=False)


def fake_openai(create):
    """A stand-in for the OpenAI object: only chat.completions.create exists."""
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def reply(text, tokens=5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(total_tokens=tokens),
    )


def chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


def make_client(create):
    client = LLMClient("openai", model="m", api_key="k")
    client._client = fake_openai(create)
    return client


def raise_error(**kwargs):
    raise OpenAIError("boom")


# ---------- settings and keys ----------

def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError):
        LLMClient("banana")


def test_missing_model_gives_clear_error():
    with pytest.raises(LLMError, match="OPENAI_MODEL"):
        LLMClient("openai", api_key="k")


def test_missing_key_gives_clear_error():
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        LLMClient("openai", model="m")


def test_ollama_needs_no_key():
    client = LLMClient("ollama", model="m")
    assert client.provider == "ollama"


def test_explicit_key_beats_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-env")
    client = LLMClient("openai", model="m", api_key="key-from-user")
    assert client._client.api_key == "key-from-user"


def test_ollama_base_url_can_be_overridden(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example-host:9999/v1")
    client = LLMClient("ollama", model="m")
    assert str(client._client.base_url).rstrip("/") == "http://example-host:9999/v1"


def test_empty_base_url_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "")
    client = LLMClient("ollama", model="m")
    assert str(client._client.base_url).rstrip("/") == "http://localhost:11434/v1"


# ---------- chat ----------

def test_options_only_include_what_was_asked():
    assert LLMClient._options(False, None) == {}
    assert LLMClient._options(True, 0.2) == {
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
    }


def test_chat_returns_text_and_records_usage():
    client = make_client(lambda **kwargs: reply("hello", tokens=7))
    assert client.chat(MESSAGES) == "hello"
    assert client.last_usage.total_tokens == 7


def test_chat_sends_optional_settings_only_when_asked():
    seen = []

    def create(**kwargs):
        seen.append(kwargs)
        return reply("ok")

    client = make_client(create)
    client.chat(MESSAGES)
    client.chat(MESSAGES, json_mode=True, temperature=0.1)

    assert "response_format" not in seen[0] and "temperature" not in seen[0]
    assert seen[1]["response_format"] == {"type": "json_object"}
    assert seen[1]["temperature"] == 0.1


def test_chat_turns_provider_errors_into_llmerror():
    client = make_client(raise_error)
    with pytest.raises(LLMError, match="boom"):
        client.chat(MESSAGES)


# ---------- stream ----------

def test_stream_yields_pieces_and_skips_empty_chunks():
    chunks = [chunk("Hel"), SimpleNamespace(choices=[]), chunk(None), chunk("lo")]
    client = make_client(lambda **kwargs: iter(chunks))
    assert list(client.stream(MESSAGES)) == ["Hel", "lo"]


def test_stream_turns_provider_errors_into_llmerror():
    client = make_client(raise_error)
    with pytest.raises(LLMError, match="boom"):
        list(client.stream(MESSAGES))


def test_payment_error_gets_a_friendly_message():
    def create(**kwargs):
        request = httpx.Request("POST", "https://example.com")
        raise APIStatusError("error", response=httpx.Response(402, request=request), body=None)

    client = make_client(create)
    with pytest.raises(LLMError, match="no credits"):
        client.chat(MESSAGES)


def test_connection_error_mentions_ollama():
    def create(**kwargs):
        raise APIConnectionError(request=httpx.Request("POST", "http://localhost"))

    client = LLMClient("ollama", model="m")
    client._client = fake_openai(create)
    with pytest.raises(LLMError, match="Is Ollama running"):
        client.chat(MESSAGES)