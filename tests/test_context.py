"""Offline tests for context building in brochure.pipeline.

A simple word counter replaces tiktoken, so the numbers are easy to check by
hand, and a fake fetch function replaces the network.
"""

from brochure.pipeline import (
    CONTEXT_TOKEN_BUDGET,
    _allocate,
    _fit_lines,
    build_context,
    count_tokens,
    fetch_selected_pages,
    remove_repeated_lines,
)
from brochure.scraper import Link, Page


def words(text):
    return len(text.split())


def make_page(url, text, title="Page"):
    return Page(url=url, title=title, text=text)


# ---------- removing repeated and junk lines ----------

def test_earlier_pages_keep_lines_and_later_pages_lose_repeats():
    home = make_page("https://a.com/", "Welcome to Acme\nFree shipping")
    about = make_page("https://a.com/about", "FREE SHIPPING\nOur story began in 1985")
    assert remove_repeated_lines([home, about]) == [
        ["Welcome to Acme", "Free shipping"],
        ["Our story began in 1985"],  # the repeat is removed, ignoring case
    ]


def test_very_short_lines_are_dropped():
    page = make_page("https://a.com/", "us\nca\n01\n$48\nOur story began in 1985")
    assert remove_repeated_lines([page]) == [["$48", "Our story began in 1985"]]


# ---------- sharing the budget ----------

def test_small_pages_take_what_they_need_and_big_pages_share_the_rest():
    assert _allocate([10, 100, 100], 90) == [10, 40, 40]


def test_everything_fits_when_the_budget_is_large():
    assert _allocate([10, 20], 1000) == [10, 20]


def test_fit_lines_keeps_whole_lines_and_stops_at_the_limit():
    # costs with the +1 line break: "a b" = 3, "c d e" = 4, "f" = 2
    assert _fit_lines(["a b", "c d e", "f"], 7, words) == (["a b", "c d e"], 7)


# ---------- the full build_context step ----------

def test_context_stays_within_budget_and_reports_truncation():
    home = make_page("https://a.com/", "\n".join(f"home line {i} alpha beta" for i in range(10)), "Home")
    about = make_page("https://a.com/about", "\n".join(f"about line {i} gamma delta" for i in range(40)), "About")

    ctx = build_context(home, [about], budget=160, count=words)

    assert ctx.tokens <= 160
    assert [p.url for p in ctx.pages] == ["https://a.com/", "https://a.com/about"]
    assert all(p.truncated for p in ctx.pages)


def test_small_context_is_not_truncated_and_has_page_headers():
    home = make_page("https://a.com/", "Welcome to Acme tools", "Acme Home")
    ctx = build_context(home, [], count=words)

    assert ctx.pages[0].truncated is False
    assert "## Page: Acme Home" in ctx.text
    assert "URL: https://a.com/" in ctx.text


def test_page_with_only_repeated_text_is_reported_as_skipped():
    home = make_page("https://a.com/", "Welcome to Acme tools")
    copy = make_page("https://a.com/copy", "Welcome to Acme tools")
    ctx = build_context(home, [copy], count=words)

    assert [p.url for p in ctx.pages] == ["https://a.com/"]
    assert ctx.skipped[0][0] == "https://a.com/copy"
    assert "No new text" in ctx.skipped[0][1]


def test_failed_downloads_are_passed_through():
    home = make_page("https://a.com/", "Welcome to Acme tools")
    ctx = build_context(home, [], failed=[("https://a.com/x", "404")], count=words)
    assert ctx.failed == [("https://a.com/x", "404")]


# ---------- fetching the chosen pages ----------

def test_fetch_selected_pages_separates_good_and_failed_pages():
    def fake_fetch(url):
        if "good" in url:
            return Page(url=url, text="hello there")
        return Page(url=url, error="404 Not Found")

    links = [Link("Good", "https://a.com/good"), Link("Bad", "https://a.com/bad")]
    pages, failed = fetch_selected_pages(links, fetch=fake_fetch)

    assert [p.url for p in pages] == ["https://a.com/good"]
    assert failed == [("https://a.com/bad", "404 Not Found")]


def test_empty_page_is_reported_with_its_own_reason():
    home = make_page("https://a.com/", "Welcome to Acme tools")
    empty = make_page("https://a.com/careers", "")
    ctx = build_context(home, [empty], count=words)
    assert ctx.skipped == [("https://a.com/careers", "Empty page (probably built with JavaScript, or blocked)")]


# ---------- unusual pages must not break the budget ----------

def test_special_token_text_is_counted_like_normal_text():
    assert count_tokens("hello <|endoftext|> world") > 2


def test_long_title_is_shortened_and_the_budget_holds():
    page = make_page("https://a.com/", "Welcome to Acme tools", title="word " * 20_000)
    ctx = build_context(page, [])
    assert ctx.tokens < 200
    assert "Welcome to Acme tools" in ctx.text


def test_long_headers_are_paid_from_the_budget():
    pages = [make_page(f"https://a.com/{i}?" + "x%20" * 2000, "\n".join(f"{i} line {n} text" for n in range(900)),
                       title="標題" * 500) for i in range(6)]
    ctx = build_context(pages[0], pages[1:])
    assert ctx.tokens <= CONTEXT_TOKEN_BUDGET
    assert ctx.pages[0].url == pages[0].url  # the report keeps the full address


def test_a_line_that_can_never_fit_is_skipped():
    assert _fit_lines(["a b", "x " * 50, "c d"], 10, words) == (["a b", "c d"], 6)


def test_a_page_with_only_one_long_line_is_cut():
    kept, used = _fit_lines(["word " * 50], 10, words)
    assert len(kept) == 1 and kept[0].startswith("word word")
    assert 5 <= used <= 10


def test_a_long_line_without_spaces_is_cut():
    kept, used = _fit_lines(["字" * 5000], 50, count_tokens)
    assert kept and 25 <= used <= 50


def test_no_budget_keeps_nothing():
    assert _fit_lines(["a b"], 0, words) == ([], 0)
    assert _fit_lines(["a b"], 1, words) == ([], 0)
