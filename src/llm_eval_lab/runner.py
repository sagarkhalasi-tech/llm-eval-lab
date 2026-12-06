"""Core evaluation runner: execute N samples per golden item."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from llm_eval_lab.datasets.loader import GoldenDataset, load_dataset
from llm_eval_lab.models.base import ModelAdapter
from llm_eval_lab.models.mock import MockModel
from llm_eval_lab.models.openai_adapter import build_model
from llm_eval_lab.results import EvalRunResult, ItemResult, SampleResult


def run_eval(
    dataset: GoldenDataset,
    model: ModelAdapter,
    *,
    samples_per_item: int = 1,
    temperature: float = 0.0,
    run_id: str | None = None,
    config: dict[str, Any] | None = None,
    prime_mock: bool = True,
) -> EvalRunResult:
    """Execute the model against every golden item.

    When ``prime_mock`` is true and the model is a ``MockModel``, expected
    answers are registered so offline CI scores stay high and deterministic.
    """
    if samples_per_item < 1:
        raise ValueError("samples_per_item must be >= 1")

    if prime_mock and isinstance(model, MockModel):
        for prompt, expected in dataset.expected_map().items():
            model.register_expected(prompt, expected)

    item_results: list[ItemResult] = []
    for item in dataset:
        samples: list[SampleResult] = []
        for idx in range(samples_per_item):
            generation = model.generate(item.prompt, temperature=temperature)
            samples.append(
                SampleResult(
                    sample_index=idx,
                    output=generation.text,
                    latency_ms=generation.latency_ms,
                    prompt_tokens=generation.prompt_tokens,
                    completion_tokens=generation.completion_tokens,
                    model_name=generation.model_name,
                    metadata=dict(generation.metadata),
                )
            )
        item_results.append(
            ItemResult(
                item_id=item.id,
                task=item.task,
                prompt=item.prompt,
                expected=item.expected,
                context=item.context,
                metadata=dict(item.metadata),
                samples=samples,
            )
        )

    return EvalRunResult(
        run_id=run_id or str(uuid.uuid4()),
        dataset_name=dataset.name,
        model_name=model.name,
        samples_per_item=samples_per_item,
        items=item_results,
        config=config or {},
    )


def run_eval_from_path(
    dataset_path: str | Path,
    *,
    provider: str = "mock",
    samples_per_item: int = 1,
    temperature: float = 0.0,
    seed: int = 42,
    output_path: str | Path | None = None,
    openai_model: str = "gpt-4o-mini",
) -> EvalRunResult:
    """Convenience entry used by the CLI."""
    dataset = load_dataset(dataset_path)
    model = build_model(
        provider,
        seed=seed,
        expected_answers=dataset.expected_map() if provider == "mock" else None,
        openai_model=openai_model,
    )
    result = run_eval(
        dataset,
        model,
        samples_per_item=samples_per_item,
        temperature=temperature,
        config={
            "provider": provider,
            "seed": seed,
            "temperature": temperature,
            "dataset_path": str(dataset_path),
        },
        # Already primed via expected_answers for mock.
        prime_mock=False,
    )
    if output_path is not None:
        result.save(output_path)
    return result
