

import os
from collections.abc import Iterator
from dataclasses import dataclass

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError


@dataclass(frozen=True)
class ProviderConfig:
    default_base_url: str | None  # None means the official OpenAI address
    base_url_env: str | None      # env variable that can override the base URL
    key_env: str | None           # None means no key is needed (Ollama)
    model_env: str
    timeout: float                # seconds


PROVIDERS = {
    "openai": ProviderConfig(None, None, "OPENAI_API_KEY", "OPENAI_MODEL", 60),
    "ollama": ProviderConfig(
        "http://localhost:11434/v1", "OLLAMA_BASE_URL", None, "OLLAMA_MODEL", 600
    ),
    "hf": ProviderConfig(
        "https://router.huggingface.co/v1", None, "HF_TOKEN", "HF_MODEL", 120
    ),
}

# Clear messages for the HTTP errors a visitor is most likely to see.
FRIENDLY_STATUS_MESSAGES = {
    401: "The API key or token was rejected. Please check that it is correct.",
    402: "The account has no credits left for this provider. Add credits, or choose another provider.",
    403: "This key has no access to the model. For Hugging Face, accept the model licence and check the token permissions.",
    404: "The model was not found. Please check the model name.",
    429: "Too many requests, or the quota is used up. Please wait a moment and try again.",
}


# What a strange answer can raise: no choices, broken JSON, or an HTML page instead of JSON.
BAD_ANSWER_ERRORS = (AttributeError, IndexError, TypeError, ValueError)
CALL_ERRORS = (OpenAIError, httpx.HTTPError, *BAD_ANSWER_ERRORS)


class LLMError(Exception):
    """A model call failed. The message is safe to show to users."""


def _friendly_error(provider: str, error: Exception) -> str:
    """Turn a library error into a short message a visitor can act on."""
    if isinstance(error, APIStatusError):
        message = FRIENDLY_STATUS_MESSAGES.get(error.status_code)
        if message:
            return f"{provider}: {message} (HTTP {error.status_code})"
    if isinstance(error, APITimeoutError):  # a kind of APIConnectionError, so it comes first
        return f"{provider} did not answer in time. Please try again."
    if isinstance(error, (APIConnectionError, httpx.HTTPError)):
        hint = " Is Ollama running?" if provider == "ollama" else ""
        return f"Could not connect to {provider}.{hint}"
    if isinstance(error, BAD_ANSWER_ERRORS):
        return f"{provider} gave an unusable answer. Please check the model name and the server address."
    return f"The {provider} call failed: {error}"


class LLMClient:
    """Chat with one provider and one model."""

    def __init__(self, provider: str, model: str | None = None, api_key: str | None = None):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}")
        config = PROVIDERS[provider]

        self.provider = provider
        self.model = model or os.getenv(config.model_env)
        if not self.model:
            raise LLMError(f"No model set for {provider}. Pass model=... or set {config.model_env}.")

        # A provider without a key setting (Ollama) gets no key at all, so a key typed
        # for another provider is never sent to it.
        key = (api_key or os.getenv(config.key_env)) if config.key_env else None
        if key and not (key.isascii() and key.isprintable() and " " not in key):
            raise LLMError("The API key or token contains characters that keys never have. Please copy it again.")
        if config.key_env and not key:
            raise LLMError(f"No API key for {provider}. Enter your own key or set {config.key_env}.")

        base_url = config.default_base_url
        if config.base_url_env:
            base_url = os.getenv(config.base_url_env) or base_url

        # Ollama ignores the key, but the openai library needs some text there.
        self._client = OpenAI(
            base_url=base_url, api_key=key or "not-needed",
            timeout=config.timeout, max_retries=2,
        )
        self.last_usage = None
        self.answer_was_cut = False  # True if the last streamed answer hit the length limit

    @staticmethod
    def _options(json_mode: bool, temperature: float | None) -> dict:
        """Only send optional settings that were asked for."""
        options = {}
        if json_mode:
            options["response_format"] = {"type": "json_object"}
        if temperature is not None:
            options["temperature"] = temperature
        return options

    def chat(self, messages: list[dict], *, json_mode: bool = False,
             temperature: float | None = None) -> str:
        """Send messages and return the full answer as text."""
        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, **self._options(json_mode, temperature)
            )
            self.last_usage = response.usage
            return response.choices[0].message.content or ""
        except CALL_ERRORS as e:
            raise LLMError(_friendly_error(self.provider, e)) from e

    def stream(self, messages: list[dict], *, temperature: float | None = None) -> Iterator[str]:
        """Send messages and yield the answer piece by piece as it arrives."""
        self.answer_was_cut = False
        started = False
        try:
            chunks = iter(self._client.chat.completions.create(
                model=self.model, messages=messages, stream=True,
                **self._options(False, temperature),
            ))
        except CALL_ERRORS as e:
            raise LLMError(_friendly_error(self.provider, e)) from e

        while True:
            # The yield stays outside the try block, so an error in the calling
            # code is not reported as a problem with the provider.
            try:
                chunk = next(chunks, None)
                if chunk is None:
                    return
                choice = chunk.choices[0] if chunk.choices else None
                text = choice.delta.content if choice else None
                if getattr(choice, "finish_reason", None) == "length":
                    self.answer_was_cut = True
            except CALL_ERRORS as e:
                if started:
                    raise LLMError(f"The answer from {self.provider} broke off. The text so far is incomplete.") from e
                raise LLMError(_friendly_error(self.provider, e)) from e
            if text:
                started = True
                yield text
