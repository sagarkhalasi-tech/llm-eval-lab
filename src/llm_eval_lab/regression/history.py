"""Eval trend history persisted as JSONL."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def append_history(
    path: str | Path,
    *,
    run_id: str,
    model_name: str,
    metrics: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> None:
    """Append one eval summary row to a JSONL history file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    row: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "model_name": model_name,
        "metrics": metrics,
    }
    if extra:
        row["extra"] = extra
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_history(path: str | Path) -> list[dict[str, Any]]:
    """Load eval history rows from JSONL."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows
