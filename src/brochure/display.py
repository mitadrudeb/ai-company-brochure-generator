"""Make text safe to show as Markdown in the browser.

A brochure, a page title or an error message can contain text chosen by a
website. An image in it would make the visitor's browser contact a server that
the website chose, so images become plain links and HTML is shown as text.
"""

import re

# One or more "!" before "[". Removing only one would turn "!![x]" into "![x]".
IMAGE_START = re.compile(r"!+\[")


def safe_markdown(text: str) -> str:
    """Remove images and raw HTML from Markdown. Everything else stays the same."""
    return IMAGE_START.sub("[", text).replace("<", "&lt;")
