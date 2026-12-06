"""Load golden evaluation items from JSONL or YAML."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EvalItem:
    """One golden evaluation example."""

    id: str
    task: str
    prompt: str
    expected: str
    context: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, default_task: str = "qa") -> EvalItem:
        missing = [k for k in ("id", "prompt", "expected") if k not in raw or raw[k] is None]
        if missing:
            raise ValueError(f"Eval item missing required fields: {missing}")
        return cls(
            id=str(raw["id"]),
            task=str(raw.get("task", default_task)),
            prompt=str(raw["prompt"]),
            expected=str(raw["expected"]),
            context=None if raw.get("context") is None else str(raw["context"]),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass
class GoldenDataset:
    """In-memory golden dataset with lightweight helpers."""

    name: str
    items: list[EvalItem]
    source: str = ""

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[EvalItem]:
        return iter(self.items)

    def by_task(self, task: str) -> list[EvalItem]:
        return [item for item in self.items if item.task == task]

    def expected_map(self) -> dict[str, str]:
        """Map prompt -> expected for mock model priming."""
        return {item.prompt: item.expected for item in self.items}


def load_dataset(path: str | Path, *, name: str | None = None) -> GoldenDataset:
    """Load a JSONL or YAML golden dataset from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        items = _load_jsonl(file_path)
    elif suffix in {".yaml", ".yml"}:
        items = _load_yaml(file_path)
    else:
        raise ValueError(f"Unsupported dataset format: {suffix}")

    return GoldenDataset(
        name=name or file_path.stem,
        items=items,
        source=str(file_path),
    )


def _load_jsonl(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"JSONL row must be an object at {path}:{line_no}")
            items.append(EvalItem.from_dict(raw))
    if not items:
        raise ValueError(f"Dataset is empty: {path}")
    return items


def _load_yaml(path: Path) -> list[EvalItem]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if isinstance(payload, dict) and "items" in payload:
        rows = payload["items"]
        default_task = str(payload.get("task", "qa"))
    elif isinstance(payload, list):
        rows = payload
        default_task = "qa"
    else:
        raise ValueError(f"YAML dataset must be a list or {{items: [...]}}: {path}")

    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Dataset is empty: {path}")

    items: list[EvalItem] = []
    for idx, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError(f"YAML item {idx} must be a mapping")
        items.append(EvalItem.from_dict(raw, default_task=default_task))
    return items
