"""One small client for all LLM providers used in this project.

OpenAI, Ollama and Hugging Face Inference Providers all accept the OpenAI chat
format, so I use the openai library for all three and only change the base
URL, the key and the model. API keys are passed in by the caller (the web app)
or read from environment variables. This module never loads .env by itself.
"""

import os
from collections.abc import Iterator
from dataclasses import dataclass

from openai import OpenAI, OpenAIError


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


class LLMError(Exception):
    """A model call failed. The message is safe to show to users."""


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

        key = api_key or (os.getenv(config.key_env) if config.key_env else None)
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
        except OpenAIError as e:
            raise LLMError(f"The {self.provider} call failed: {e}") from e

        self.last_usage = response.usage
        return response.choices[0].message.content or ""

    def stream(self, messages: list[dict], *, temperature: float | None = None) -> Iterator[str]:
        """Send messages and yield the answer piece by piece as it arrives."""
        try:
            chunks = self._client.chat.completions.create(
                model=self.model, messages=messages, stream=True,
                **self._options(False, temperature),
            )
            for chunk in chunks:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except OpenAIError as e:
            raise LLMError(f"The {self.provider} call failed: {e}") from e