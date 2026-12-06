"""Deterministic seeded mock model for offline CI."""

from __future__ import annotations

import hashlib
import random
import re
import time
from typing import Any

from llm_eval_lab.models.base import GenerationResult, ModelAdapter


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


class MockModel(ModelAdapter):
    """Seeded mock that returns deterministic, task-aware completions.

    Behavior is driven by optional expected answers and a RNG seed so CI runs
    are fully reproducible without network access.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        name: str = "mock-v1",
        expected_answers: dict[str, str] | None = None,
        latency_ms: float = 1.0,
        noise: float = 0.0,
    ) -> None:
        self.name = name
        self.seed = seed
        self.expected_answers = expected_answers or {}
        self.latency_ms = latency_ms
        self.noise = noise
        self._rng = random.Random(seed)
        self._call_count = 0

    def reset(self, seed: int | None = None) -> None:
        """Reset RNG state (useful between eval runs)."""
        self.seed = self.seed if seed is None else seed
        self._rng = random.Random(self.seed)
        self._call_count = 0

    def generate(self, prompt: str, *, temperature: float = 0.0) -> GenerationResult:
        started = time.perf_counter()
        self._call_count += 1

        # Prefer exact expected answer keyed by prompt hash or raw prompt.
        answer = self._lookup_expected(prompt)
        if answer is None:
            answer = self._synthesize(prompt)

        if self.noise > 0 and temperature > 0:
            answer = self._apply_noise(answer, temperature)

        # Keep wall-clock tiny but report configured latency for cost/latency tracking.
        elapsed_ms = max(self.latency_ms, (time.perf_counter() - started) * 1000.0)
        prompt_tokens = max(1, len(_tokenize(prompt)))
        completion_tokens = max(1, len(_tokenize(answer)))

        return GenerationResult(
            text=answer,
            latency_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_name=self.name,
            metadata={"seed": self.seed, "call_index": self._call_count},
        )

    def _lookup_expected(self, prompt: str) -> str | None:
        if prompt in self.expected_answers:
            return self.expected_answers[prompt]
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        return self.expected_answers.get(digest)

    def _synthesize(self, prompt: str) -> str:
        lowered = prompt.lower()
        if "summar" in lowered:
            sentences = re.split(r"(?<=[.!?])\s+", prompt.strip())
            body = " ".join(sentences[-2:]) if len(sentences) > 1 else prompt.strip()
            words = _tokenize(body)[:24]
            return "Summary: " + " ".join(words)

        # Customer-support style: echo the most informative trailing sentence.
        parts = [p.strip() for p in re.split(r"[\n\r]+", prompt) if p.strip()]
        question = parts[-1] if parts else prompt
        tokens = _tokenize(question)
        if not tokens:
            return "I can help with that request."
        # Deterministic pseudo-answer from hashed token order.
        digest = hashlib.sha256(("|".join(tokens) + str(self.seed)).encode()).hexdigest()
        pick = int(digest[:8], 16) % max(1, len(tokens))
        focus = tokens[pick]
        return f"Based on your request about {focus}, here is a helpful response."

    def _apply_noise(self, answer: str, temperature: float) -> str:
        tokens = _tokenize(answer)
        if len(tokens) < 2:
            return answer
        swap_prob = min(0.5, self.noise * temperature)
        out = list(tokens)
        for i in range(len(out) - 1):
            if self._rng.random() < swap_prob:
                out[i], out[i + 1] = out[i + 1], out[i]
        return " ".join(out)

    def register_expected(self, prompt: str, answer: str) -> None:
        """Register a golden answer for a prompt (used by the runner)."""
        self.expected_answers[prompt] = answer

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "latency_ms": self.latency_ms,
            "noise": self.noise,
            "expected_count": len(self.expected_answers),
        }
