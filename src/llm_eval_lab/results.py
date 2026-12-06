"""Eval result containers and JSON serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class SampleResult:
    """One generation sample for an eval item."""

    sample_index: int
    output: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    model_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ItemResult:
    """All samples for a single golden item."""

    item_id: str
    task: str
    prompt: str
    expected: str
    samples: list[SampleResult]
    context: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_output(self) -> str:
        return self.samples[0].output if self.samples else ""


@dataclass
class EvalRunResult:
    """Full evaluation run payload written to JSON."""

    run_id: str
    dataset_name: str
    model_name: str
    samples_per_item: int
    items: list[ItemResult]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def total_items(self) -> int:
        return len(self.items)

    @property
    def total_samples(self) -> int:
        return sum(len(item.samples) for item in self.items)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        return out

    @classmethod
    def load(cls, path: str | Path) -> EvalRunResult:
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        items = [
            ItemResult(
                item_id=item["item_id"],
                task=item["task"],
                prompt=item["prompt"],
                expected=item["expected"],
                context=item.get("context"),
                metadata=item.get("metadata") or {},
                samples=[SampleResult(**sample) for sample in item["samples"]],
            )
            for item in raw["items"]
        ]
        return cls(
            run_id=raw["run_id"],
            dataset_name=raw["dataset_name"],
            model_name=raw["model_name"],
            samples_per_item=raw["samples_per_item"],
            items=items,
            created_at=raw.get("created_at", ""),
            config=raw.get("config") or {},
            metrics=raw.get("metrics") or {},
        )
