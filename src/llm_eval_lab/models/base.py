"""Model adapter interface shared by mock and live providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GenerationResult:
    """Single model generation with optional usage metadata."""

    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ModelAdapter(ABC):
    """Minimal interface every eval model must implement."""

    name: str

    @abstractmethod
    def generate(self, prompt: str, *, temperature: float = 0.0) -> GenerationResult:
        """Generate a completion for ``prompt``."""

    def generate_batch(
        self,
        prompts: list[str],
        *,
        temperature: float = 0.0,
        n: int = 1,
    ) -> list[list[GenerationResult]]:
        """Generate ``n`` samples for each prompt (default: sequential)."""
        results: list[list[GenerationResult]] = []
        for prompt in prompts:
            samples = [self.generate(prompt, temperature=temperature) for _ in range(n)]
            results.append(samples)
        return results
