"""Unit tests for model adapters."""

from __future__ import annotations

import pytest

from llm_eval_lab.models.base import GenerationResult
from llm_eval_lab.models.mock import MockModel
from llm_eval_lab.models.openai_adapter import build_model


def test_mock_is_deterministic_for_same_seed() -> None:
    a = MockModel(seed=7)
    b = MockModel(seed=7)
    prompt = "Customer: How do I reset my password?\nAgent:"
    assert a.generate(prompt).text == b.generate(prompt).text


def test_mock_uses_registered_expected_answer() -> None:
    model = MockModel(seed=1)
    prompt = "hello world"
    model.register_expected(prompt, "exact golden reply")
    result = model.generate(prompt)
    assert result.text == "exact golden reply"
    assert result.model_name == "mock-v1"
    assert result.prompt_tokens >= 1
    assert result.completion_tokens >= 1


def test_mock_summarization_path() -> None:
    model = MockModel(seed=2)
    result = model.generate("Summarize: Alpha beta gamma. Delta epsilon zeta.")
    assert result.text.startswith("Summary:")


def test_mock_noise_can_reorder_tokens() -> None:
    noisy = MockModel(seed=3, noise=1.0)
    prompt = "Customer: track my package please with extra detail words here\nAgent:"
    model = MockModel(seed=3, noise=0.0)
    model.register_expected(prompt, "alpha beta gamma delta epsilon")
    noisy.register_expected(prompt, "alpha beta gamma delta epsilon")
    clean_text = model.generate(prompt, temperature=0.0).text
    noisy_text = noisy.generate(prompt, temperature=1.0).text
    assert clean_text == "alpha beta gamma delta epsilon"
    assert isinstance(noisy_text, str)
    assert set(noisy_text.split()) == set(clean_text.split())


def test_mock_reset_and_as_dict() -> None:
    model = MockModel(seed=5, latency_ms=2.0)
    model.generate("ping")
    model.reset(seed=99)
    assert model.seed == 99
    assert model.as_dict()["name"] == "mock-v1"
    assert (
        GenerationResult(
            text="x", latency_ms=1.0, prompt_tokens=2, completion_tokens=3
        ).total_tokens
        == 5
    )


def test_mock_generate_batch() -> None:
    model = MockModel(seed=4)
    batches = model.generate_batch(["one", "two"], n=2)
    assert len(batches) == 2
    assert all(len(samples) == 2 for samples in batches)
    assert all(isinstance(sample, GenerationResult) for samples in batches for sample in samples)


def test_build_model_mock_and_unknown() -> None:
    model = build_model("mock", seed=9)
    assert isinstance(model, MockModel)
    with pytest.raises(ValueError, match="Unknown model provider"):
        build_model("anthropic")


def test_openai_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_model("openai")
