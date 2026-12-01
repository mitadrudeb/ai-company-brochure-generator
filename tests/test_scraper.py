"""Offline tests for brochure.scraper.

They use a saved HTML file, a fake web session and a fake DNS, so they need no
internet and no API key.
"""

import io
import socket
from pathlib import Path

import pytest
import requests
import urllib3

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


class FakeRaw(io.BytesIO):
    """The unread body. It can hand out small pieces, like a slow server."""

    def __init__(self, body, piece=None, on_read=None):
        super().__init__(body)
        self.piece, self.on_read = piece, on_read

    def read1(self, amt=-1, decode_content=None):
        assert decode_content, "compressed pages must be unpacked"
        if self.on_read:
            self.on_read()
        return super().read1(min(amt, self.piece) if self.piece else amt)


class FakeResponse:
    """A tiny stand-in for requests.Response, with only what fetch_page uses."""

    def __init__(self, text="", status_code=200, content_type="text/html; charset=utf-8",
                 location=None, raw=None):
        self.raw = raw or FakeRaw(text.encode("utf-8"))
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}
        if location is not None:
            self.headers["Location"] = location
        self.closed = False

    def close(self):
        self.closed = True

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error")


class FakeWeb:
    """Maps URLs to responses (or exceptions), and hosts to IP addresses."""

    def __init__(self):
        self.pages, self.hosts, self.requested, self.options = {}, {}, [], []

    def get(self, _session, url, **kwargs):
        self.requested.append(url)
        self.options.append(kwargs)
        answer = self.pages[url]
        if isinstance(answer, Exception):
            raise answer
        # Like requests, report the address with a "/" after a bare host name.
        answer.url = url + "/" if url.count("/") == 2 else url
        return answer

    def getaddrinfo(self, host, port, *args, **kwargs):
        ip = self.hosts.get(host, "93.184.215.14")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]


@pytest.fixture
def web(monkeypatch):
    fake = FakeWeb()
    monkeypatch.setattr(scraper._Session, "get", lambda s, url, **kw: fake.get(s, url, **kw))
    monkeypatch.setattr("brochure.safety.socket.getaddrinfo", fake.getaddrinfo)
    return fake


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


# ---------- fetch_page (with the fake web) ----------

def test_fetch_page_success(web, sample_html):
    web.pages[BASE_URL] = FakeResponse(sample_html)
    page = fetch_page(BASE_URL)
    assert page.ok
    assert page.title == "Acme Tools - Quality Hand Tools"
    assert page.url == BASE_URL + "/"  # the address requests really used
    assert web.pages[BASE_URL].closed


def test_fetch_page_uses_final_url_after_redirect(web):
    web.pages["https://example.org"] = FakeResponse(status_code=301, location="https://www.example.org/")
    web.pages["https://www.example.org/"] = FakeResponse('<a href="/about">About</a>')
    page = fetch_page("https://example.org")  # we asked for the address without www
    assert page.url == "https://www.example.org/"
    assert page.link_urls == ["https://www.example.org/about"]


def test_fetch_page_reports_http_error(web):
    web.pages[BASE_URL] = FakeResponse(status_code=404)
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert "404" in page.error
    assert web.pages[BASE_URL].closed


def test_fetch_page_reports_timeout(web):
    web.pages[BASE_URL] = requests.Timeout("took too long")
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert "took too long" in page.error


def test_fetch_page_rejects_non_html(web):
    web.pages[BASE_URL] = FakeResponse(content_type="application/pdf")
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert "Not an HTML page" in page.error


# ---------- fetch_page: private addresses and redirects ----------

@pytest.mark.parametrize("url", ["http://127.1/", "http://intranet.acme-tools.com/", "ftp://acme-tools.com"])
def test_private_address_is_never_requested(web, url):
    # Linked pages come through fetch_page too, so this covers private subdomains.
    web.hosts.update({"127.1": "127.0.0.1", "intranet.acme-tools.com": "10.0.0.5"})
    page = fetch_page(url)
    assert not page.ok
    assert web.requested == []


@pytest.mark.parametrize("location", [
    "http://169.254.169.254/latest/meta-data", "//169.254.169.254/", "http://acme-tools.com:8080/",
    "file:///etc/passwd", "http://[broken",
])
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_to_unsafe_address_is_not_followed(web, location, status):
    web.hosts["169.254.169.254"] = "169.254.169.254"
    web.pages[BASE_URL] = FakeResponse(status_code=status, location=location)
    page = fetch_page(BASE_URL)
    assert not page.ok
    assert web.requested == [BASE_URL]
    assert web.pages[BASE_URL].closed


def test_every_redirect_is_checked(web):
    web.hosts["inside.example.org"] = "10.0.0.5"
    web.pages[BASE_URL] = FakeResponse(status_code=302, location="https://example.org/")
    web.pages["https://example.org/"] = FakeResponse(status_code=302, location="http://inside.example.org/")
    assert not fetch_page(BASE_URL).ok
    assert web.requested == [BASE_URL, "https://example.org/"]


def test_relative_redirect(web):
    web.pages["https://acme.com/a"] = FakeResponse(status_code=302, location="/b c")
    web.pages["https://acme.com/b%20c"] = FakeResponse("<title>B</title>")
    assert fetch_page("https://acme.com/a").title == "B"


def test_redirect_loop_stops(web):
    web.pages[BASE_URL] = FakeResponse(status_code=302, location=BASE_URL)
    page = fetch_page(BASE_URL)
    assert "redirects" in page.error
    assert len(web.requested) == scraper.MAX_REDIRECTS + 1


def test_the_last_allowed_redirect_still_works(web):
    last = scraper.MAX_REDIRECTS
    for i in range(last):
        web.pages[f"https://acme.com/{i}"] = FakeResponse(status_code=302, location=f"/{i + 1}")
    web.pages[f"https://acme.com/{last}"] = FakeResponse("<title>Done</title>")
    assert fetch_page("https://acme.com/0").title == "Done"


def test_requests_never_follows_redirects_on_its_own(web):
    web.pages[BASE_URL] = FakeResponse("x")
    fetch_page(BASE_URL)
    assert web.options[0]["allow_redirects"] is False
    assert web.options[0]["stream"] is True


def test_session_ignores_proxy_settings_and_redirect_targets():
    session = scraper._Session()
    assert session.trust_env is False
    # requests reads a whole redirect body if it finds a target, so it must find none.
    assert session.get_redirect_target(FakeResponse(status_code=302, location="https://a.com")) is None


def test_redirect_body_is_not_read(web):
    def fail():
        raise AssertionError("the body of a redirect was read")

    web.pages[BASE_URL] = FakeResponse(status_code=302, location="https://a.com/", raw=FakeRaw(b"x", on_read=fail))
    web.pages["https://a.com/"] = FakeResponse("<title>A</title>")
    assert fetch_page(BASE_URL).title == "A"


# ---------- fetch_page: size and time ----------

def test_page_of_exactly_the_limit_is_read(web, monkeypatch):
    monkeypatch.setattr(scraper, "MAX_PAGE_BYTES", 100)
    web.pages[BASE_URL] = FakeResponse("x" * 100)
    assert fetch_page(BASE_URL).text == "x" * 100


def test_too_large_page_is_reported_without_reading_it_all(web, monkeypatch):
    monkeypatch.setattr(scraper, "MAX_PAGE_BYTES", 100)
    raw = FakeRaw(b"x" * 100_000, piece=60)
    web.pages[BASE_URL] = FakeResponse(raw=raw)
    assert "too large" in fetch_page(BASE_URL).error
    assert raw.tell() <= 120
    assert web.pages[BASE_URL].closed


def test_slow_page_is_stopped(web, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(scraper, "monotonic", lambda: clock[0])

    def one_second_passes():
        clock[0] += 1

    raw = FakeRaw(b"x" * 1000, piece=1, on_read=one_second_passes)
    web.pages[BASE_URL] = FakeResponse(raw=raw)
    assert "too long" in fetch_page(BASE_URL).error
    assert clock[0] <= scraper.MAX_FETCH_SECONDS + 1


def test_time_limit_covers_all_redirects_together(web, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(scraper, "monotonic", lambda: clock[0])

    def slow_get(_session, url, **kwargs):
        clock[0] += 15
        return FakeResponse(status_code=302, location=BASE_URL)

    monkeypatch.setattr(web, "get", slow_get)
    assert "too long" in fetch_page(BASE_URL).error
    assert clock[0] == 30


def test_broken_download_is_reported(web):
    def drop():
        raise urllib3.exceptions.ProtocolError("connection broken")

    web.pages[BASE_URL] = FakeResponse(raw=FakeRaw(b"x", on_read=drop))
    assert "connection broken" in fetch_page(BASE_URL).error


# ---------- links ----------

@pytest.mark.parametrize("bad", ["http://[bad", "//[bad/x", "https://a.com]/"])
def test_a_malformed_link_does_not_lose_the_page(bad):
    page = parse_html(f'<a href="{bad}">x</a><a href="/about">About</a>', BASE_URL)
    assert "https://www.acme-tools.com/about" in page.link_urls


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