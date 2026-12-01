"""The end-to-end flow: pick the relevant links, build a token-budgeted
context and generate the Markdown brochure.

So far this file contains link selection and context building.
"""

import ipaddress
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlparse

import tiktoken

from brochure.llm_client import LLMError
from brochure.prompts import build_brochure_messages, build_link_selection_messages
from brochure.scraper import Link, Page, fetch_page

MAX_CANDIDATE_LINKS = 40  # how many links the LLM may see
MAX_SELECTED_LINKS = 5    # how many pages we will fetch in total
MIN_SELECTED_LINKS = 3    # if the model chooses fewer, keyword matches are added
MAX_URL_CHARS = 300       # 40 very long addresses would not fit a small model's context
MAX_LLM_ATTEMPTS = 2      # a small model sometimes gives an unusable answer; one retry is cheap

# Words that suggest a useful page. Earlier groups matter more for a brochure.
KEYWORD_GROUPS = [
    ("about", "story", "company", "who-we-are", "who we are", "mission"),
    ("product", "service", "solution", "what-we-do", "what we do", "offering"),
    ("team", "leadership", "people", "management"),
    ("career", "job", "culture", "join"),
    ("contact",),
]

# Link texts that are only buttons. They say nothing about the page behind them.
GENERIC_LINK_TEXTS = {
    "learn more", "shop", "shop now", "buy", "buy now", "read more",
    "see more", "view all", "explore", "get started", "order now",
}
# Text that marks a time-limited promotion.
PROMO_PATTERN = re.compile(r"%\s*off|\bsale\b|black friday|cyber monday", re.IGNORECASE)


@dataclass
class LinkSelection:
    """The chosen links plus how they were chosen."""

    links: list[Link]
    method: str  # "llm", "llm+keywords" (topped up), "keywords" (fallback) or "none"
    error: str | None = None       # why the LLM step was not used, if it failed
    attempts: int = 0              # how many times the model was asked
    raw_answer: str | None = None  # the last model answer, kept for debugging


def _normalize(url: str) -> str:
    """Compare addresses without caring about a trailing slash."""
    return url.strip().rstrip("/")


def _keyword_rank(link: Link) -> int | None:
    """Index of the first keyword group that matches, or None.

    I only look at the link text and the URL path, not the domain name,
    so "aboutyou.com" does not match "about" by accident.
    """
    haystack = f"{link.text} {urlparse(link.url).path}".lower()
    for rank, words in enumerate(KEYWORD_GROUPS):
        if any(word in haystack for word in words):
            return rank
    return None


def _is_promotion_or_button(link: Link) -> bool:
    """True for promotion links and for button-only links without a useful URL."""
    if PROMO_PATTERN.search(link.text):
        return True
    is_button = link.text.strip().lower() in GENERIC_LINK_TEXTS
    return is_button and _keyword_rank(link) is None


def prepare_candidates(page: Page) -> list[Link]:
    """Clean the link list for the model and cap it, keeping likely links first."""
    home = _normalize(page.url)
    links = [
        link for link in page.links
        if _normalize(link.url) != home and not _is_promotion_or_button(link)
        and len(link.url) <= MAX_URL_CHARS
    ]

    likely = [link for link in links if _keyword_rank(link) is not None]
    others = [link for link in links if _keyword_rank(link) is None]
    return (likely + others)[:MAX_CANDIDATE_LINKS]


def _load_json(text: str):
    """Parse JSON, also when the model wraps it in extra text or code fences."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def parse_link_selection(answer: str, candidates: list[Link]) -> list[Link]:
    """Turn the model's answer into real Link objects.

    Only URLs that exist in the candidate list are accepted, so a made-up
    URL from the model is ignored.
    """
    data = _load_json(answer)
    items = data.get("links", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []

    known = {_normalize(link.url): link for link in candidates}
    chosen = []
    for item in items:
        url = item.get("url") if isinstance(item, dict) else item
        if not isinstance(url, str):
            continue
        link = known.get(_normalize(url))
        if link is not None and link not in chosen:
            chosen.append(link)
    return chosen[:MAX_SELECTED_LINKS]


def keyword_select(candidates: list[Link]) -> list[Link]:
    """Fallback without an LLM: pick links by keyword group, best groups first."""
    ranked = []
    for position, link in enumerate(candidates):
        rank = _keyword_rank(link)
        if rank is not None:
            ranked.append((rank, position, link))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [link for _rank, _position, link in ranked[:MAX_SELECTED_LINKS]]


def _top_up(chosen: list[Link], candidates: list[Link]) -> tuple[list[Link], bool]:
    """If the model chose very few links, add keyword matches up to the minimum.

    Returns the new list and whether anything was added.
    """
    if len(chosen) >= MIN_SELECTED_LINKS:
        return chosen, False
    extra = [link for link in keyword_select(candidates) if link not in chosen]
    topped = (chosen + extra)[:MIN_SELECTED_LINKS]
    return topped, len(topped) > len(chosen)


def select_links(page: Page, client) -> LinkSelection:
    """Choose the most useful internal pages for the brochure."""
    candidates = prepare_candidates(page)
    if not candidates:
        return LinkSelection(links=[], method="none")

    messages = build_link_selection_messages(page.url, candidates)
    answer = None

    for attempt in range(1, MAX_LLM_ATTEMPTS + 1):
        try:
            answer = client.chat(messages, json_mode=True)
        except LLMError as e:
            # A failed call (wrong key, unknown model, server down) will not fix itself
            # on a second try, and the openai library already retries network errors.
            return LinkSelection(
                links=keyword_select(candidates), method="keywords",
                error=str(e), attempts=attempt,
            )

        chosen = parse_link_selection(answer, candidates)
        if chosen:
            chosen, topped_up = _top_up(chosen, candidates)
            return LinkSelection(
                links=chosen,
                method="llm+keywords" if topped_up else "llm",
                attempts=attempt,
                raw_answer=answer,
            )

    return LinkSelection(
        links=keyword_select(candidates), method="keywords",
        error="The model returned no usable links.",
        attempts=MAX_LLM_ATTEMPTS, raw_answer=answer,
    )


# ---------------------------------------------------------------------------
# Context building
# ---------------------------------------------------------------------------

CONTEXT_TOKEN_BUDGET = 5000  # page text that fits an 8k local model with room for prompt and answer
PAGE_HEADER_TOKENS = 30      # reserved for the "## Page: ..." header of each page, more if it is longer
MAX_TITLE_CHARS = 200        # a longer title would eat the budget for the text
MIN_LINE_CHARS = 3  # shorter lines ("01", "us") are slider labels or menu codes, not content

@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Estimate the number of tokens. Exact for recent OpenAI models, only close for Llama."""
    # By default tiktoken raises an error for text like "<|endoftext|>". A website
    # may contain it, so it is counted as normal text.
    return len(_encoding().encode(text, disallowed_special=()))


@dataclass
class PageInContext:
    """How one page ended up in the context."""

    url: str
    title: str
    tokens: int
    truncated: bool


@dataclass
class BrochureContext:
    """The text sent to the model, plus a report on what went into it."""

    text: str
    tokens: int
    pages: list[PageInContext] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)   # (url, error): download failed
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (url, reason): downloaded, not used


def fetch_selected_pages(
    links: list[Link], fetch: Callable[[str], Page] = fetch_page
) -> tuple[list[Page], list[tuple[str, str]]]:
    """Download the chosen pages. Failed pages are reported, not raised."""
    pages, failed = [], []
    for link in links:
        page = fetch(link.url)
        if page.ok:
            pages.append(page)
        else:
            failed.append((link.url, page.error))
    return pages, failed


def remove_repeated_lines(pages: list[Page]) -> list[list[str]]:
    """Return each page's lines without lines already seen earlier.

    Earlier pages win, so the homepage keeps its lines and later pages lose
    repeated menus, footers and banners.
    """
    seen: set[str] = set()
    result = []
    for page in pages:
        kept = []
        for line in page.text.splitlines():
            line = line.strip()
            key = line.lower()
            if len(key) < MIN_LINE_CHARS or key in seen:
                continue
            seen.add(key)
            kept.append(line)
        result.append(kept)
    return result


def _allocate(sizes: list[int], budget: int) -> list[int]:
    """Share the budget: small pages take what they need, big pages split the rest."""
    allowances = [0] * len(sizes)
    remaining = budget
    smallest_first = sorted(range(len(sizes)), key=lambda i: sizes[i])
    for position, i in enumerate(smallest_first):
        fair_share = remaining // (len(sizes) - position)
        allowances[i] = min(sizes[i], fair_share)
        remaining -= allowances[i]
    return allowances


def _fit_lines(lines: list[str], max_tokens: int,
               count: Callable[[str], int]) -> tuple[list[str], int]:
    """Keep whole lines from the start until the token allowance is used.

    A line that is too long even for an empty page is skipped. If nothing else
    is left, the first line is cut instead.
    """
    kept, used = [], 0
    for line in lines:
        cost = count(line) + 1  # +1 for the line break
        if cost > max_tokens:
            continue
        if used + cost > max_tokens:
            break
        kept.append(line)
        used += cost

    if not kept and lines:
        text = _cut_to_fit(lines[0], max_tokens - 1, count)
        if text:
            return [text], count(text) + 1
    return kept, used


def _cut_to_fit(text: str, max_tokens: int, count: Callable[[str], int]) -> str:
    """The longest start of the text that fits. Halves the search range in each step."""
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if count(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low].strip()


def _page_header(page: Page) -> str:
    """The lines above a page's text, with limited length."""
    return f"## Page: {page.title[:MAX_TITLE_CHARS]}\nURL: {page.url[:MAX_URL_CHARS]}\n\n"


def build_context(
    homepage: Page,
    pages: list[Page],
    failed: list[tuple[str, str]] | None = None,
    budget: int = CONTEXT_TOKEN_BUDGET,
    count: Callable[[str], int] = count_tokens,
) -> BrochureContext:
    """Combine the homepage and the chosen pages into one text within the budget."""
    all_pages = [homepage] + pages
    line_lists = remove_repeated_lines(all_pages)
    sizes = [sum(count(line) + 1 for line in lines) for lines in line_lists]

    headers = [_page_header(page) for page in all_pages]
    header_cost = sum(max(PAGE_HEADER_TOKENS, count(header) + 1) for header in headers)
    text_budget = max(budget - header_cost, 0)
    allowances = _allocate(sizes, text_budget)

    sections, report, skipped = [], [], []
    for page, header, lines, size, allowance in zip(all_pages, headers, line_lists, sizes, allowances):
        if not page.text.strip():
            skipped.append((page.url, "Empty page (probably built with JavaScript, or blocked)"))
            continue
        if not lines:
            skipped.append((page.url, "No new text (every line already seen on earlier pages)"))
            continue
        kept, used = _fit_lines(lines, allowance, count)
        if not kept:
            skipped.append((page.url, "No token budget left"))
            continue
        sections.append(header + "\n".join(kept))
        report.append(PageInContext(page.url, page.title, used, truncated=used < size))

    text = "\n\n".join(sections)
    return BrochureContext(
        text=text, tokens=count(text), pages=report,
        failed=list(failed or []), skipped=skipped,
    )


# ---------------------------------------------------------------------------
# Brochure generation
# ---------------------------------------------------------------------------

# Title parts that are not a company name, like "Home" in "Home - Edward Donner".
GENERIC_TITLE_PARTS = {"home", "homepage", "welcome", "official site", "official website"}


def guess_company_name(page: Page) -> str:
    """Guess the company name from the page title, or from the domain as a last resort."""
    parts = re.split(r"\s+[|\-–—:]\s+", page.title or "")
    for part in parts:
        part = part.strip()
        if part and part.lower() not in GENERIC_TITLE_PARTS and part != "No title found":
            return part
    host = (urlparse(page.url).hostname or "").removeprefix("www.")
    return host.split(".")[0].title() or "The company"


def estimate_prompt_tokens(messages: list[dict], count: Callable[[str], int] = count_tokens) -> int:
    """Rough size of a prompt, to check it fits the model's context window."""
    return sum(count(message["content"]) for message in messages)


def stream_brochure(context: BrochureContext, client, company_name: str,
                    audience: str = "professional") -> Iterator[str]:
    """Generate the brochure and yield it piece by piece."""
    messages = build_brochure_messages(company_name, context.text, audience)
    yield from client.stream(messages)


# ---------------------------------------------------------------------------
# Input checks for the web app
# ---------------------------------------------------------------------------

def _is_private_host(host: str) -> bool:
    """True for localhost and for IP addresses in private or reserved ranges."""
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False  # a normal domain name
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved


def normalize_url(raw: str) -> str:
    """Clean the address a user typed, and refuse addresses the app should not visit.

    This blocks localhost and private IP addresses, so a visitor cannot make the
    server read pages from its own network (SSRF). It does not catch a domain
    name that points to a private address; that would need a DNS check.
    """
    url = (raw or "").strip()
    if not url:
        raise ValueError("Please enter a website address.")
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    host = urlparse(url).hostname or ""
    if "." not in host or " " in host:
        raise ValueError("That does not look like a website address.")
    if _is_private_host(host):
        raise ValueError("Local and private network addresses are not allowed.")
    return url
