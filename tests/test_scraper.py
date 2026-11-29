"""Offline tests for brochure.scraper.

They use a saved HTML file and a fake requests.get, so they need no internet
and no API key.
"""

from pathlib import Path

import pytest
import requests

from brochure import scraper
from brochure.scraper import fetch_page, parse_html

FIXTURE = Path(__file__).parent / "fixtures" / "sample_company.html"
BASE_URL = "https://www.acme-tools.com"


@pytest.fixture
def sample_html():
    return FIXTURE.read_text(encoding="utf-8")


@pytest.fixture
def page(sample_html):
    return parse_html(sample_html, BASE_URL)


class FakeResponse:
    """A tiny stand-in for requests.Response, with only what fetch_page uses."""

    def __init__(self, text="", status_code=200,
                 content_type="text/html; charset=utf-8", url=BASE_URL):
        self.content = text.encode("utf-8")
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error")


# ---------- parse_html ----------

def test_title_is_stripped(page):
    assert page.title == "Acme Tools - Quality Hand Tools"


def test_text_keeps_content_and_drops_noise(page):
    assert "We make hand tools for professional builders" in page.text
    assert "Acme Tools Ltd, 12 Market Road" in page.text  # footer is kept on purpose
    assert "Products" not in page.text  # the menu is removed
    assert "window.track" not in page.text  # scripts are removed


def test_links_are_full_internal_and_unique(page):
    assert page.link_urls == [
        "https://www.acme-tools.com/about",
        "https://www.acme-tools.com/products/",
        "https://careers.acme-tools.com/jobs",
        "https://www.acme-tools.com/contact",
    ]


def test_unwanted_links_are_removed(page):
    all_urls = " ".join(page.link_urls)
    for unwanted in ["twitter.com", "mailto:", "#", "catalogue.pdf", "evilacme-tools.com"]:
        assert unwanted not in all_urls


def test_link_text_rules(page):
    texts = {link.url: link.text for link in page.links}
    # The first non-empty text wins, so "Meet the team" does not replace it.
    assert texts["https://www.acme-tools.com/about"] == "About us"
    # An image-only link gets its text from a later link with an aria-label.
    assert texts["https://www.acme-tools.com/contact"] == "Contact page"


def test_subdomain_is_internal_but_lookalike_domain_is_not():
    links = scraper.clean_links(
        BASE_URL,
        [
            ("https://shop.acme-tools.com/", "Shop"),
            ("https://acme-tools.com.evil.io/", "Fake"),
        ],
    )
    assert [link.url for link in links] == ["https://shop.acme-tools.com/"]


def test_page_without_title_or_body():
    page = parse_html("<p>Hello</p>", BASE_URL)
    assert page.title == "No title found"
    assert page.text == "Hello"
    assert page.links == []


# ---------- fetch_page (requests.get is replaced by a fake) ----------

def test_fetch_page_success(monkeypatch, sample_html):
    monkeypatch.setattr(scraper.requests, "get", lambda *a, **kw: FakeResponse(sample_html))
    page = fetch_page(BASE_URL)
    assert page.ok
    assert page.title == "Acme Tools - Quality Hand Tools"


def test_fetch_page_uses_final_url_after_redirect(monkeypatch):
    fake = FakeResponse('<a href="/about">About</a>', url="https://www.example.org/")
    monkeypatch.setattr(scraper.requests, "get", lambda *a, **kw: fake)
    page = fetch_page("https://example.org")  # we asked for the address without www
    assert page.link_urls == ["https://www.example.org/about"]


def test_fetch_page_reports_http_error(monkeypatch):
    monkeypatch.setattr(scraper.requests, "get", lambda *a, **kw: FakeResponse(status_code=404))
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert "404" in page.error


def test_fetch_page_reports_timeout(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise requests.Timeout("took too long")

    monkeypatch.setattr(scraper.requests, "get", raise_timeout)
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert "took too long" in page.error


def test_fetch_page_rejects_non_html(monkeypatch):
    monkeypatch.setattr(
        scraper.requests, "get",
        lambda *a, **kw: FakeResponse(content_type="application/pdf"),
    )
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert "Not an HTML page" in page.error

def test_tracking_parameters_are_removed_and_duplicates_merged():
    links = scraper.clean_links(
        BASE_URL,
        [
            ("/product/mug", "Mug"),
            ("/product/mug?a_oID=winter&utm_source=email", "Mug again"),
            ("/search?q=tools&ocid=abc", "Search"),
        ],
    )
    assert [link.url for link in links] == [
        "https://www.acme-tools.com/product/mug",
        "https://www.acme-tools.com/search?q=tools",
    ]