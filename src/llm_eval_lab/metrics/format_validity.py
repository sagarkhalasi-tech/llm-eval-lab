"""JSON and JSON-schema format validity checks."""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator


def json_validity(text: str) -> float:
    """Return 1.0 if ``text`` parses as JSON, else 0.0."""
    try:
        json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return 0.0
    return 1.0


def json_schema_validity(text: str, schema: dict[str, Any]) -> float:
    """Return 1.0 if ``text`` is JSON conforming to ``schema``, else 0.0."""
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return 0.0
    validator = Draft202012Validator(schema)
    return 1.0 if validator.is_valid(payload) else 0.0
