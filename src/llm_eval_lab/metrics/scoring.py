"""Score eval runs with the offline metrics library."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any

from llm_eval_lab.metrics.cost import estimate_cost
from llm_eval_lab.metrics.exact_match import exact_match
from llm_eval_lab.metrics.f1 import token_f1
from llm_eval_lab.metrics.format_validity import json_schema_validity, json_validity
from llm_eval_lab.metrics.latency import summarize_latency
from llm_eval_lab.metrics.rouge import rouge_l
from llm_eval_lab.metrics.semantic import tfidf_cosine_similarity
from llm_eval_lab.results import EvalRunResult, ItemResult


@dataclass
class MetricScore:
    """Per-item metric values (primary sample) plus optional extras."""

    item_id: str
    exact_match: float
    token_f1: float
    rouge_l: float
    semantic_similarity: float
    json_valid: float | None = None
    schema_valid: float | None = None
    extras: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "item_id": self.item_id,
            "exact_match": self.exact_match,
            "token_f1": self.token_f1,
            "rouge_l": self.rouge_l,
            "semantic_similarity": self.semantic_similarity,
        }
        if self.json_valid is not None:
            payload["json_valid"] = self.json_valid
        if self.schema_valid is not None:
            payload["schema_valid"] = self.schema_valid
        if self.extras:
            payload["extras"] = self.extras
        return payload


def score_item(
    item: ItemResult,
    *,
    json_schema: dict[str, Any] | None = None,
    require_json: bool = False,
) -> MetricScore:
    """Score the primary sample of an item against its expected answer."""
    prediction = item.primary_output
    reference = item.expected
    json_valid: float | None = None
    schema_valid: float | None = None
    if require_json or json_schema is not None:
        json_valid = json_validity(prediction)
    if json_schema is not None:
        schema_valid = json_schema_validity(prediction, json_schema)

    return MetricScore(
        item_id=item.item_id,
        exact_match=exact_match(prediction, reference),
        token_f1=token_f1(prediction, reference),
        rouge_l=rouge_l(prediction, reference),
        semantic_similarity=tfidf_cosine_similarity(prediction, reference),
        json_valid=json_valid,
        schema_valid=schema_valid,
    )


def score_run(
    result: EvalRunResult,
    *,
    json_schema: dict[str, Any] | None = None,
    require_json: bool = False,
) -> dict[str, Any]:
    """Aggregate metrics across an eval run and attach cost/latency summaries."""
    item_scores = [
        score_item(item, json_schema=json_schema, require_json=require_json)
        for item in result.items
    ]

    def _avg(attr: str) -> float:
        values = [getattr(score, attr) for score in item_scores]
        return float(mean(values)) if values else 0.0

    latencies = [sample.latency_ms for item in result.items for sample in item.samples]
    prompt_tokens = sum(sample.prompt_tokens for item in result.items for sample in item.samples)
    completion_tokens = sum(
        sample.completion_tokens for item in result.items for sample in item.samples
    )
    cost = estimate_cost(prompt_tokens, completion_tokens)
    latency = summarize_latency(latencies)

    summary: dict[str, Any] = {
        "aggregates": {
            "exact_match": _avg("exact_match"),
            "token_f1": _avg("token_f1"),
            "rouge_l": _avg("rouge_l"),
            "semantic_similarity": _avg("semantic_similarity"),
        },
        "latency": latency.to_dict(),
        "cost": cost.to_dict(),
        "items": [score.to_dict() for score in item_scores],
    }
    if any(score.json_valid is not None for score in item_scores):
        vals = [score.json_valid for score in item_scores if score.json_valid is not None]
        summary["aggregates"]["json_valid"] = float(mean(vals)) if vals else 0.0
    if any(score.schema_valid is not None for score in item_scores):
        vals = [score.schema_valid for score in item_scores if score.schema_valid is not None]
        summary["aggregates"]["schema_valid"] = float(mean(vals)) if vals else 0.0
    return summary
