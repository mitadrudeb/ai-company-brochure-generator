"""Test helpers: a fake LLM client that never touches the network.

The pipeline only needs chat(), stream() and last_usage, so a test can pass
this object instead of the real LLMClient.
"""


class FakeLLMClient:
    """Returns prepared answers and remembers what it was asked."""

    def __init__(self, answers=None, stream_pieces=None):
        self.answers = list(answers or [])
        self.stream_pieces = list(stream_pieces or [])
        self.calls = []  # every request the code under test made
        self.last_usage = None

    def chat(self, messages, *, json_mode=False, temperature=None):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        if not self.answers:
            raise AssertionError("FakeLLMClient has no prepared answer left")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer  # lets a test simulate a failing model
        return answer

    def stream(self, messages, *, temperature=None):
        self.calls.append({"messages": messages, "json_mode": False})
        yield from self.stream_pieces