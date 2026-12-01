"""Offline tests for app.py, above all for the rule about keys on Hugging Face Spaces."""

import importlib
import sys

import pytest

from brochure.llm_client import LLMError
from brochure.pipeline import LinkSelection
from brochure.scraper import Page

STORED = "stored-key"
EMPTY_KEYS = ["", None, "   ", '""', "''", '" "', " ", "\t\n"]


def load_app(monkeypatch, on_spaces):
    """Import app.py again with chosen settings, and without reading .env."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    for name in ["OPENAI_API_KEY", "HF_TOKEN"]:
        monkeypatch.setenv(name, STORED)
    for name in ["OPENAI_MODEL", "HF_MODEL", "OLLAMA_MODEL"]:
        monkeypatch.setenv(name, "test-model")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    if on_spaces:
        monkeypatch.setenv("SPACE_ID", "someone/space")
    else:
        monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delitem(sys.modules, "app", raising=False)
    return importlib.import_module("app")


@pytest.fixture
def spaces_app(monkeypatch):
    return load_app(monkeypatch, on_spaces=True)


@pytest.fixture
def local_app(monkeypatch):
    return load_app(monkeypatch, on_spaces=False)


# ---------- keys ----------

@pytest.mark.parametrize("provider", ["openai", "hf"])
@pytest.mark.parametrize("key", EMPTY_KEYS + ["​"])
def test_spaces_never_uses_a_stored_key(spaces_app, provider, key):
    with pytest.raises(LLMError):
        spaces_app.make_client(provider, key, "")


@pytest.mark.parametrize("label", ["OpenAI", "Hugging Face (Inference Providers)"])
@pytest.mark.parametrize("key", EMPTY_KEYS)
def test_spaces_stops_before_reading_a_website(spaces_app, monkeypatch, label, key):
    monkeypatch.setattr(spaces_app, "fetch_page", lambda url: pytest.fail("a website was read"))
    results = list(spaces_app.generate("https://a.com", label, key, "", "professional", ""))
    assert len(results) == 1
    assert "your own API key" in results[0][0]


@pytest.mark.parametrize("provider", ["openai", "hf"])
def test_spaces_uses_the_visitors_key(spaces_app, provider):
    client = spaces_app.make_client(provider, "visitor-key", "")
    assert client._client.api_key == "visitor-key"


def test_spaces_does_not_offer_ollama(spaces_app):
    assert "ollama" not in spaces_app.PROVIDER_LABELS.values()


@pytest.mark.parametrize("provider", ["openai", "hf"])
def test_local_app_may_use_the_stored_key(local_app, provider):
    assert local_app.make_client(provider, "", "")._client.api_key == STORED


def test_copied_spaces_and_quotes_are_removed(local_app):
    assert local_app.clean_key('  "my-key" ') == "my-key"


def test_model_field_beats_the_default(local_app):
    assert local_app.make_client("openai", "k", " other ").model == "other"
    assert local_app.make_client("openai", "k", "  ").model == "test-model"


# ---------- the whole run, with fake steps ----------

class FakeClient:
    model = "test-model"
    answer_was_cut = False


@pytest.fixture
def run(local_app, monkeypatch):
    """Run generate() with fakes. Returns a function that gives all (status, brochure, report)."""
    home = Page(url="https://a.com/", title="Acme", text="Welcome to Acme tools")
    state = {"home": home, "pieces": ["# Acme", "\n\nText"], "client": FakeClient()}

    def fake_stream(*args):
        for piece in state["pieces"]:
            if isinstance(piece, Exception):
                raise piece
            yield piece

    monkeypatch.setattr(local_app, "make_client", lambda *args: state["client"])
    monkeypatch.setattr(local_app, "fetch_page", lambda url: state["home"])
    monkeypatch.setattr(local_app, "select_links", lambda *args: LinkSelection([], "none"))
    monkeypatch.setattr(local_app, "stream_brochure", fake_stream)

    def start(url="a.com", label="OpenAI"):
        return list(local_app.generate(url, label, "k", "", "professional", ""))

    start.state = state
    return start


def test_successful_run(run):
    results = run()
    status, brochure, report = results[-1]
    assert "Done" in status
    assert brochure == "# Acme\n\nText"
    assert "https://a.com/" in report
    assert "# Acme" in [r[1] for r in results]  # the text appears piece by piece


def test_failed_homepage_is_reported(run):
    run.state["home"] = Page(url="https://a.com/", error="404")
    assert "Could not read the homepage. 404" in run()[-1][0]


def test_private_address_is_refused(run):
    assert "not allowed" in run(url="http://127.0.0.1")[-1][0]


def test_unknown_provider_is_reported(run):
    assert "provider" in run(label="Something else")[-1][0]


def test_text_stays_when_writing_fails(run):
    run.state["pieces"] = ["# Acme", LLMError("broke off")]
    status, brochure, _ = run()[-1]
    assert "broke off" in status and brochure == "# Acme"


def test_cut_answer_is_not_called_done(run):
    run.state["client"].answer_was_cut = True
    status = run()[-1][0]
    assert "cut off" in status and "Done" not in status


# ---------- nothing from a website may load images or HTML ----------

EVIL = "![x](http://evil.com/a)<img src='http://evil.com/b'>"


@pytest.mark.parametrize("page", [
    Page(url="https://a.com/", title=EVIL, text="Welcome to Acme"),
    Page(url="https://a.com/" + EVIL, title="Acme", text="Welcome to Acme"),
    Page(url="https://a.com/", error=EVIL),
])
def test_website_text_is_disarmed_everywhere(run, page):
    run.state["home"] = page
    run.state["pieces"] = ["# Acme ", "!", "[x](http://evil.com/c)", "<img src=x>"]
    for output in run():
        for text in output:
            assert "![" not in text and "<" not in text
