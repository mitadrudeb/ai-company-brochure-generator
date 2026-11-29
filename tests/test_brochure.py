"""Offline tests for the brochure step: prompt building, company name and streaming."""

import pytest
from fakes import FakeLLMClient

from brochure.pipeline import (
    BrochureContext,
    estimate_prompt_tokens,
    guess_company_name,
    stream_brochure,
)
from brochure.prompts import BROCHURE_REMINDER, build_brochure_messages
from brochure.scraper import Page


def words(text):
    return len(text.split())


# ---------- company name ----------

@pytest.mark.parametrize("title, expected", [
    ("Home - Edward Donner", "Edward Donner"),
    ("Blue Bottle Coffee | Specialty Coffee", "Blue Bottle Coffee"),
    ("Microsoft – AI, Cloud, Productivity", "Microsoft"),
    ("Coca-Cola Company", "Coca-Cola Company"),  # a hyphen without spaces is part of the name
    ("Welcome | Acme Tools", "Acme Tools"),
])
def test_company_name_from_title(title, expected):
    assert guess_company_name(Page(url="https://x.com", title=title)) == expected


def test_company_name_falls_back_to_the_domain():
    page = Page(url="https://www.acme-tools.com/", title="No title found")
    assert guess_company_name(page) == "Acme-Tools"


# ---------- prompt building ----------

def test_brochure_messages_wrap_the_website_text_and_end_with_the_reminder():
    messages = build_brochure_messages("Acme", "We make hammers.", "investors")
    system, user = messages[0]["content"], messages[1]["content"]

    assert "Do not invent facts" in system
    assert "<website_content>\nWe make hammers.\n</website_content>" in user
    assert "Potential investors" in user
    assert user.endswith(BROCHURE_REMINDER)


def test_unknown_audience_is_rejected():
    with pytest.raises(ValueError):
        build_brochure_messages("Acme", "text", "aliens")


def test_estimate_prompt_tokens_adds_up_all_messages():
    messages = [{"role": "system", "content": "a b c"}, {"role": "user", "content": "d e"}]
    assert estimate_prompt_tokens(messages, count=words) == 5


# ---------- streaming ----------

def test_stream_brochure_passes_the_context_and_yields_the_pieces():
    client = FakeLLMClient(stream_pieces=["# Acme", "\n\n", "Acme makes hammers."])
    ctx = BrochureContext(text="## Page: Home\nAcme makes hammers.", tokens=6)

    result = "".join(stream_brochure(ctx, client, "Acme"))

    assert result == "# Acme\n\nAcme makes hammers."
    sent_user_message = client.calls[0]["messages"][1]["content"]
    assert "Acme makes hammers." in sent_user_message