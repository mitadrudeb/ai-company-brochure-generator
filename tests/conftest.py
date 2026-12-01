"""Settings for all tests."""

import pytest

from brochure import pipeline


class FakeEncoding:
    """Counts like tiktoken in simple cases: 4 ASCII characters or 1 other character per token.

    The real encoding downloads its vocabulary file on first use, and tests must stay offline.
    """

    def encode(self, text, *, disallowed_special="all"):
        if disallowed_special == "all" and "<|endoftext|>" in text:
            raise ValueError("disallowed special token")  # the same behaviour as tiktoken
        ascii_count = sum(c.isascii() for c in text)
        return [0] * ((ascii_count + 3) // 4 + len(text) - ascii_count)


@pytest.fixture(autouse=True)
def offline_encoding(monkeypatch):
    monkeypatch.setattr(pipeline, "_encoding", lambda: FakeEncoding())
