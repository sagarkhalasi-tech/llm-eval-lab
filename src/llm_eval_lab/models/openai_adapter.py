"""Optional OpenAI adapter; never required for CI."""

from __future__ import annotations

import os
import time
from typing import Any

from llm_eval_lab.models.base import GenerationResult, ModelAdapter
from llm_eval_lab.models.mock import MockModel


class OpenAIModel(ModelAdapter):
    """Thin OpenAI Chat Completions wrapper.

    Instantiation requires the ``openai`` extra and ``OPENAI_API_KEY``.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        name: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIModel")

        # Optional dependency: import only when a live provider is requested.
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only when extra missing
            raise ImportError(
                "OpenAI support requires the 'openai' extra: pip install 'llm-eval-lab[openai]'"
            ) from exc

        self.name = name or model
        self.model = model
        self._client = OpenAI(api_key=key)

    def generate(self, prompt: str, *, temperature: float = 0.0) -> GenerationResult:
        started = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        choice = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = int(usage.prompt_tokens) if usage else 0
        completion_tokens = int(usage.completion_tokens) if usage else 0
        return GenerationResult(
            text=choice,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_name=self.name,
            metadata={"provider": "openai", "model": self.model},
        )


def build_model(
    provider: str = "mock",
    *,
    seed: int = 42,
    expected_answers: dict[str, str] | None = None,
    openai_model: str = "gpt-4o-mini",
    **kwargs: Any,
) -> ModelAdapter:
    """Factory used by the CLI and tests.

    ``provider='openai'`` is only selected when explicitly requested; CI always
    uses the deterministic mock.
    """
    normalized = provider.strip().lower()
    if normalized == "mock":
        return MockModel(seed=seed, expected_answers=expected_answers, **kwargs)
    if normalized == "openai":
        return OpenAIModel(model=openai_model, **kwargs)
    raise ValueError(f"Unknown model provider: {provider!r}")
