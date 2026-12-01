"""Scraping helpers for the brochure generator.

fetch_page() downloads a page and parse_html() turns the HTML into clean
text and links. I keep parsing separate from downloading, so I can test the
parsing with saved HTML files and without internet.

Each link keeps its visible text next to its address, because a label like
"Our Story" helps the LLM choose pages better than a URL like /p/48213.
"""

from dataclasses import dataclass, field
from time import monotonic
from urllib.parse import parse_qsl, urldefrag, urlencode, urljoin, urlparse, urlunparse

import requests
import urllib3
from bs4 import BeautifulSoup
from requests.utils import requote_uri

from brochure.safety import UnsafeURLError, check_public_url

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; BrochureBot/0.1; learning project)"
}
REQUEST_TIMEOUT = 10  # seconds without any data from the server
MAX_FETCH_SECONDS = 20  # for one page, all redirects included
MAX_REDIRECTS = 5
MAX_PAGE_BYTES = 10_000_000  # unpacked; the largest page in my tests had 6.8 MB
CHUNK_BYTES = 64 * 1024
REDIRECT_CODES = {301, 302, 303, 307, 308}
MAX_LINK_TEXT_LENGTH = 100  # very long link texts are usually whole cards, not labels

# Tags that hold no useful company text. "nav" removes the menus I saw in testing.
NOISE_TAGS = ["script", "style", "noscript", "svg", "img", "input", "nav"]

SKIP_PREFIXES = ("mailto:", "tel:", "javascript:", "#")
SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".mp4")
# Query parameters that only track where a visitor came from (lowercase names).
TRACKING_PARAMS = {"ocid", "icid", "gclid", "fbclid", "msclkid", "a_oid"}

@dataclass
class Link:
    """One internal link: the visible text and the full address."""

    text: str
    url: str


@dataclass
class Page:
    """The result of scraping one page. If something failed, error is set."""

    url: str
    title: str = "No title found"
    text: str = ""
    links: list[Link] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def link_urls(self) -> list[str]:
        """Only the addresses, handy when the text is not needed."""
        return [link.url for link in self.links]


def _same_site(url: str, base_url: str) -> bool:
    """True if url is on the same website as base_url.

    Subdomains count as the same site (careers.example.com belongs to
    example.com), and a leading 'www.' is ignored.
    """
    host = (urlparse(url).hostname or "").removeprefix("www.")
    base_host = (urlparse(base_url).hostname or "").removeprefix("www.")
    return host == base_host or host.endswith("." + base_host)


def _link_text(tag) -> str:
    """Best short label for a link: visible text, else aria-label, else title."""
    text = tag.get_text(" ", strip=True) or tag.get("aria-label") or tag.get("title") or ""
    text = " ".join(text.split())  # collapse extra spaces and line breaks
    return text[:MAX_LINK_TEXT_LENGTH]

def _strip_tracking(url: str) -> str:
    """Remove tracking parameters (utm_*, ocid, ...) so one page is not listed twice."""
    parts = urlparse(url)
    kept = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMS
    ]
    return urlunparse(parts._replace(query=urlencode(kept)))


def clean_links(base_url: str, raw_links: list[tuple[str, str]]) -> list[Link]:
    """Turn (href, text) pairs into unique, full, internal Link objects."""
    found: dict[str, Link] = {}  # dict keeps the original order and removes duplicates

    for href, text in raw_links:
        href = href.strip()
        if not href or href.startswith(SKIP_PREFIXES):
            continue

        try:
            full_url, _fragment = urldefrag(urljoin(base_url, href))
            full_url = _strip_tracking(full_url)
            if not full_url.startswith(("http://", "https://")):
                continue
            if not _same_site(full_url, base_url):
                continue
        except ValueError:  # one malformed link ("http://[bad") must not lose the whole page
            continue
        if urlparse(full_url).path.lower().endswith(SKIP_EXTENSIONS):
            continue

        if full_url in found:
            # The same page can be linked many times. Keep the first non-empty text.
            if not found[full_url].text and text:
                found[full_url].text = text
            continue

        found[full_url] = Link(text=text, url=full_url)

    return list(found.values())


def parse_html(html: str | bytes, url: str) -> Page:
    """Extract the title, clean text and internal links from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    page = Page(url=url)

    if soup.title and soup.title.string:
        page.title = soup.title.string.strip()

    # Collect links BEFORE removing <nav>, because menus contain the About/Products links.
    raw_links = [
        (a.get("href"), _link_text(a)) for a in soup.find_all("a") if a.get("href")
    ]
    page.links = clean_links(url, raw_links)

    body = soup.body or soup
    for tag in body(NOISE_TAGS):
        tag.decompose()
    page.text = body.get_text(separator="\n", strip=True)

    return page


class FetchError(Exception):
    """A page broke one of the download limits."""


class _Session(requests.Session):
    """A session that never redirects by itself and ignores proxy settings."""

    def __init__(self):
        super().__init__()
        self.trust_env = False  # a proxy would look up the host itself, after my check

    def get_redirect_target(self, resp):
        # Even with allow_redirects=False, requests reads the whole body of a
        # redirect to prepare the next request. Without a target it does not.
        return None


def _read_body(response, deadline: float) -> bytes:
    """Read the body in pieces, and stop when it is too large or takes too long."""
    body = bytearray()
    # read1 returns what has arrived. read would wait for a full chunk, and a slow
    # server could keep it waiting far past the deadline.
    while chunk := response.raw.read1(CHUNK_BYTES, decode_content=True):
        body += chunk
        if len(body) > MAX_PAGE_BYTES:
            raise FetchError("The page is too large.")
        if monotonic() > deadline:
            raise FetchError("The page took too long to load.")
    return bytes(body)


def _download(url: str) -> Page:
    """Follow redirects by hand, so that every address is checked before it is visited."""
    deadline = monotonic() + MAX_FETCH_SECONDS
    with _Session() as session:
        for _ in range(MAX_REDIRECTS + 1):
            if monotonic() > deadline:
                raise FetchError("The page took too long to load.")
            check_public_url(url)
            response = session.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT,
                                   allow_redirects=False, stream=True)
            try:
                location = response.headers.get("Location")
                if response.status_code in REDIRECT_CODES and location:
                    url = requote_uri(urljoin(url, location))
                    continue
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "")
                if "text/html" not in content_type:
                    return Page(url=url, error=f"Not an HTML page (Content-Type: {content_type})")
                body = _read_body(response, deadline)
            finally:
                response.close()
            # response.url is the final address after redirects, so relative links resolve correctly.
            return parse_html(body, response.url)
    raise FetchError("The page has too many redirects.")


def fetch_page(url: str) -> Page:
    """Download one page and parse it. Never raises; errors go into Page.error.

    Only public addresses are visited (see brochure.safety), also after a redirect.
    """
    try:
        return _download(url)
    # ValueError: an address that cannot be parsed, for example in a redirect.
    except (UnsafeURLError, FetchError, requests.RequestException,
            urllib3.exceptions.HTTPError, ValueError) as e:
        return Page(url=url, error=f"Could not download page: {e}")
