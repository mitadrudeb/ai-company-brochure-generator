"""Offline tests for brochure.display."""

import pytest

from brochure.display import safe_markdown


@pytest.mark.parametrize("text, expected", [
    ("![logo](http://evil.com/x.png)", "[logo](http://evil.com/x.png)"),  # an image becomes a link
    ("!![logo](http://evil.com/x)", "[logo](http://evil.com/x)"),
    ("![logo][ref]", "[logo][ref]"),
    ("[![a](http://evil.com/x)](http://b.com)", "[[a](http://evil.com/x)](http://b.com)"),
    ("<img src=x>", "&lt;img src=x>"),
    ("<!-- note --><style>", "&lt;!-- note -->&lt;style>"),
])
def test_images_and_html_are_disarmed(text, expected):
    assert safe_markdown(text) == expected


@pytest.mark.parametrize("text", [
    "", "# Title\n\n*summary*\n\n- **Item**: text", "[site](https://a.com)",
    "> quote", "Great! [site](https://a.com)", "5 > 3", "AT&T",
])
def test_normal_markdown_is_unchanged(text):
    assert safe_markdown(text) == text


def test_no_moment_of_a_stream_shows_an_image():
    text = "Hi !![x](http://evil.com/a) <img src='http://evil.com/b'> bye"
    for end in range(len(text) + 1):
        shown = safe_markdown(text[:end])
        assert "![" not in shown and "<" not in shown
