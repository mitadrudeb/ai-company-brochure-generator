"""All prompts for the brochure generator in one place.
"""

from brochure.scraper import Link

LINK_SELECTION_SYSTEM_PROMPT = """\
You help write a company brochure. You receive the links found on a company's \
website. Choose the links that lead to the most useful pages for describing the \
company: about the company, its story or mission, products or services, team, \
customers and careers.

Do not choose: login or account pages, terms, privacy, cookies, help or support \
pages, shop or cart pages, single products, single blog posts or news items, \
social media and time-limited promotions.

Rules:
- Use only URLs from the list. Copy them exactly.
- Choose at most 5 links.
- Answer with JSON only, in this form:
{"links": ["https://example.com/about", "https://example.com/careers"]}
"""

MAX_LINK_TEXT_IN_PROMPT = 60  # characters, to save tokens


def build_link_selection_messages(homepage_url: str, candidates: list[Link]) -> list[dict]:
    """Build the chat messages for choosing relevant links."""
    lines = "\n".join(
        f"- {link.text[:MAX_LINK_TEXT_IN_PROMPT] or '(no text)'} | {link.url}"
        for link in candidates
    )
    user_prompt = f"Homepage: {homepage_url}\n\nLinks:\n{lines}"
    return [
        {"role": "system", "content": LINK_SELECTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]