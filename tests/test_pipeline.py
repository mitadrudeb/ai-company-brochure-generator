"""Offline tests for the link selection step in brochure.pipeline.

FakeLLMClient (tests/fakes.py) stands in for the real model, so these tests
need no API key and no running Ollama.
"""

import json

import pytest
from fakes import FakeLLMClient

from brochure import pipeline
from brochure.llm_client import LLMError
from brochure.pipeline import (
    keyword_select,
    normalize_url,
    parse_link_selection,
    prepare_candidates,
    select_links,
)
from brochure.scraper import Link, Page

HOME = "https://www.acme-tools.com/"

ABOUT = Link("About us", "https://www.acme-tools.com/about/")
PRODUCTS = Link("Our products", "https://www.acme-tools.com/products/")
CAREERS = Link("Careers", "https://careers.acme-tools.com/jobs")
BLOG = Link("Spring news", "https://www.acme-tools.com/2026/03/spring-news/")
CANDIDATES = [ABOUT, PRODUCTS, CAREERS, BLOG]

GOOD_ANSWER = json.dumps({"links": [ABOUT.url, PRODUCTS.url, CAREERS.url]})
BAD_ANSWER = '{"links": ["https://www.acme-tools.com/made-up"]}'


def make_page(links):
    return Page(url=HOME, links=links)


# ---------- preparing candidates ----------

def test_prepare_candidates_drops_link_to_homepage():
    page = make_page([Link("Home", "https://www.acme-tools.com"), ABOUT])
    assert prepare_candidates(page) == [ABOUT]


def test_prepare_candidates_keeps_likely_links_when_capping(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_CANDIDATE_LINKS", 3)
    noise = [Link(f"Item {i}", f"https://www.acme-tools.com/item-{i}") for i in range(10)]
    result = prepare_candidates(make_page(noise + [ABOUT]))
    assert len(result) == 3
    assert result[0] == ABOUT  # the About link at the very end survives the cut


def test_prepare_candidates_drops_extremely_long_addresses():
    long = Link("About", HOME + "about?" + "x" * 5000)
    assert prepare_candidates(make_page([long, ABOUT])) == [ABOUT]


# ---------- keyword fallback ----------

def test_keyword_select_orders_by_group():
    assert keyword_select([CAREERS, BLOG, PRODUCTS, ABOUT]) == [ABOUT, PRODUCTS, CAREERS]


def test_keywords_ignore_the_domain_name():
    assert keyword_select([Link("Shop", "https://aboutyou.com/shoes")]) == []


# ---------- parsing the model's answer ----------

@pytest.mark.parametrize("answer", [
    '{"links": ["https://www.acme-tools.com/about/", "https://careers.acme-tools.com/jobs"]}',
    '["https://www.acme-tools.com/about", "https://careers.acme-tools.com/jobs"]',
    '{"links": [{"url": "https://www.acme-tools.com/about/"}, {"url": "https://careers.acme-tools.com/jobs"}]}',
    'Sure! Here you go:\n```json\n{"links": ["https://www.acme-tools.com/about/", "https://careers.acme-tools.com/jobs"]}\n```',
])
def test_parse_accepts_common_answer_shapes(answer):
    assert parse_link_selection(answer, CANDIDATES) == [ABOUT, CAREERS]


def test_parse_ignores_invented_urls_and_duplicates():
    answer = json.dumps({"links": [
        "https://www.acme-tools.com/made-up",
        "https://www.acme-tools.com/about",
        "https://www.acme-tools.com/about/",
    ]})
    assert parse_link_selection(answer, CANDIDATES) == [ABOUT]


@pytest.mark.parametrize("answer", [
    "", "not json at all", '{"pages": "about"}', "42", '{"links": [1, null]}',
])
def test_parse_returns_empty_list_for_unusable_answers(answer):
    assert parse_link_selection(answer, CANDIDATES) == []


def test_parse_caps_number_of_links():
    many = [Link(f"About {i}", f"https://www.acme-tools.com/about-{i}") for i in range(8)]
    answer = json.dumps({"links": [link.url for link in many]})
    assert len(parse_link_selection(answer, many)) == pipeline.MAX_SELECTED_LINKS


# ---------- the full select_links step ----------

def test_select_links_uses_the_llm_answer():
    client = FakeLLMClient(answers=[GOOD_ANSWER])
    result = select_links(make_page(CANDIDATES), client)
    assert result.method == "llm"
    assert result.links == [ABOUT, PRODUCTS, CAREERS]
    assert result.attempts == 1
    assert client.calls[0]["json_mode"] is True


def test_select_links_retries_once_after_an_unusable_answer():
    client = FakeLLMClient(answers=[BAD_ANSWER, GOOD_ANSWER])
    result = select_links(make_page(CANDIDATES), client)
    assert result.method == "llm"
    assert result.attempts == 2
    assert result.links == [ABOUT, PRODUCTS, CAREERS]


def test_select_links_falls_back_after_two_unusable_answers():
    client = FakeLLMClient(answers=[BAD_ANSWER, BAD_ANSWER])
    result = select_links(make_page(CANDIDATES), client)
    assert result.method == "keywords"
    assert result.attempts == 2
    assert result.links == [ABOUT, PRODUCTS, CAREERS]
    assert result.raw_answer == BAD_ANSWER
    assert "no usable links" in result.error


def test_select_links_does_not_retry_when_the_call_fails():
    client = FakeLLMClient(answers=[LLMError("wrong key")])
    result = select_links(make_page(CANDIDATES), client)
    assert result.method == "keywords"
    assert result.attempts == 1
    assert result.error == "wrong key"
    assert len(client.calls) == 1


def test_select_links_without_candidates_skips_the_model():
    client = FakeLLMClient()
    result = select_links(make_page([]), client)
    assert result.method == "none"
    assert result.links == []
    assert client.calls == []

def test_prepare_candidates_drops_buttons_and_promotions():
    useful_button = Link("Learn more", "https://www.acme-tools.com/about/")
    page = make_page([
        Link("Learn more", "https://www.acme-tools.com/new-hammer/"),
        Link("Shop 15% Off", "https://www.acme-tools.com/product/box"),
        Link("Black Friday Sale", "https://www.acme-tools.com/friday"),
        useful_button,  # a button, but the URL says "about", so it stays
        PRODUCTS,
    ])
    assert prepare_candidates(page) == [useful_button, PRODUCTS]


def test_select_links_tops_up_when_the_model_chooses_too_few():
    one_link = json.dumps({"links": [CAREERS.url]})
    result = select_links(make_page(CANDIDATES), FakeLLMClient(answers=[one_link]))
    assert result.method == "llm+keywords"
    assert result.links == [CAREERS, ABOUT, PRODUCTS]


# ---------- input checks ----------

@pytest.mark.parametrize("raw, expected", [
    ("example.com", "https://example.com"),
    ("  https://www.acme.com/about  ", "https://www.acme.com/about"),
    ("http://acme.com", "http://acme.com"),
])
def test_normalize_url_adds_https_and_strips_spaces(raw, expected):
    assert normalize_url(raw) == expected


@pytest.mark.parametrize("raw", ["HTTPS://acme.com", "Http://acme.com"])
def test_normalize_url_accepts_capitals_in_the_scheme(raw):
    assert normalize_url(raw) == raw


@pytest.mark.parametrize("raw", [
    "", "   ", "not a url", "http://localhost:8000",
    "http://127.0.0.1", "http://192.168.1.10/admin", "ftp://acme.com",
])
def test_normalize_url_rejects_bad_or_private_addresses(raw):
    with pytest.raises(ValueError):
        normalize_url(raw)