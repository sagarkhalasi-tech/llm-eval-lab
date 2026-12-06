"""Shared tokenization helpers for offline metrics."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used across metrics."""
    return _TOKEN_RE.findall(text.lower())


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase for exact-match variants."""
    return " ".join(text.lower().split())
