"""The end-to-end flow: pick the relevant links, build a token-budgeted
context and generate the Markdown brochure.

So far this file only contains the link selection step.
"""

import json
import re
from dataclasses import dataclass
from urllib.parse import urlparse

from brochure.llm_client import LLMError
from brochure.prompts import build_link_selection_messages
from brochure.scraper import Link, Page

MAX_CANDIDATE_LINKS = 40  # how many links the LLM may see
MAX_SELECTED_LINKS = 5    # how many pages we will fetch in total
MIN_SELECTED_LINKS = 3    # if the model chooses fewer, keyword matches are added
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