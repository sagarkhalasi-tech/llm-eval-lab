"""Unit and property-based tests for the metrics library."""

from __future__ import annotations

import json
from statistics import mean

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_eval_lab.metrics.cost import estimate_cost
from llm_eval_lab.metrics.exact_match import exact_match
from llm_eval_lab.metrics.f1 import token_f1
from llm_eval_lab.metrics.format_validity import json_schema_validity, json_validity
from llm_eval_lab.metrics.latency import summarize_latency
from llm_eval_lab.metrics.rouge import rouge_l
from llm_eval_lab.metrics.scoring import score_run
from llm_eval_lab.metrics.semantic import tfidf_cosine_similarity
from llm_eval_lab.results import EvalRunResult, ItemResult, SampleResult

text_st = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters=" "),
    min_size=0,
    max_size=60,
)


def test_exact_match_normalized() -> None:
    assert exact_match("Hello World", "hello   world") == 1.0
    assert exact_match("a", "b") == 0.0
    assert exact_match("A", "a", normalize=False) == 0.0


def test_token_f1_known_values() -> None:
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert token_f1("", "") == 1.0
    assert token_f1("cat", "") == 0.0
    score = token_f1("a b c", "a b d")
    assert 0.0 < score < 1.0


def test_rouge_l_identical_and_empty() -> None:
    assert rouge_l("alpha beta gamma", "alpha beta gamma") == 1.0
    assert rouge_l("", "") == 1.0
    assert rouge_l("only", "") == 0.0


def test_semantic_similarity_bounds() -> None:
    assert tfidf_cosine_similarity("refund shipping delay", "shipping delay refund") > 0.5
    assert tfidf_cosine_similarity("alpha", "zzzz") == 0.0
    assert tfidf_cosine_similarity("", "") == 1.0


def test_json_and_schema_validity() -> None:
    schema = {
        "type": "object",
        "properties": {"status": {"type": "string"}},
        "required": ["status"],
    }
    assert json_validity('{"status":"ok"}') == 1.0
    assert json_validity("not-json") == 0.0
    assert json_schema_validity('{"status":"ok"}', schema) == 1.0
    assert json_schema_validity('{"nope":1}', schema) == 0.0


def test_latency_and_cost() -> None:
    stats = summarize_latency([10.0, 20.0, 30.0, 40.0])
    assert stats.count == 4
    assert stats.mean_ms == mean([10.0, 20.0, 30.0, 40.0])
    assert stats.p95_ms >= stats.median_ms
    assert summarize_latency([]).count == 0

    cost = estimate_cost(1000, 500, prompt_rate_per_1k=1.0, completion_rate_per_1k=2.0)
    assert cost.total_tokens == 1500
    assert cost.cost_usd == pytest.approx(2.0)
    with pytest.raises(ValueError):
        estimate_cost(-1, 0)


def test_score_run_attaches_aggregates() -> None:
    result = EvalRunResult(
        run_id="r1",
        dataset_name="demo",
        model_name="mock",
        samples_per_item=1,
        items=[
            ItemResult(
                item_id="1",
                task="qa",
                prompt="p",
                expected="hello world",
                samples=[
                    SampleResult(
                        sample_index=0,
                        output="hello world",
                        latency_ms=5.0,
                        prompt_tokens=2,
                        completion_tokens=2,
                        model_name="mock",
                    )
                ],
            )
        ],
    )
    metrics = score_run(result)
    assert metrics["aggregates"]["exact_match"] == 1.0
    assert metrics["aggregates"]["token_f1"] == 1.0
    assert metrics["cost"]["total_tokens"] == 4


@given(text_st, text_st)
@settings(max_examples=80, deadline=None)
def test_metric_scores_are_bounded(prediction: str, reference: str) -> None:
    for score in (
        exact_match(prediction, reference),
        token_f1(prediction, reference),
        rouge_l(prediction, reference),
        tfidf_cosine_similarity(prediction, reference),
    ):
        assert 0.0 <= score <= 1.0


@given(text_st)
@settings(max_examples=50, deadline=None)
def test_identical_inputs_score_one(text: str) -> None:
    assert exact_match(text, text) == 1.0
    assert token_f1(text, text) == 1.0
    assert rouge_l(text, text) == 1.0
    assert tfidf_cosine_similarity(text, text) == 1.0


@given(st.integers(min_value=0, max_value=10_000), st.integers(min_value=0, max_value=10_000))
@settings(max_examples=40, deadline=None)
def test_cost_is_non_negative_and_linear(prompt_tokens: int, completion_tokens: int) -> None:
    cost = estimate_cost(prompt_tokens, completion_tokens)
    assert cost.cost_usd >= 0.0
    assert cost.total_tokens == prompt_tokens + completion_tokens
    doubled = estimate_cost(prompt_tokens * 2, completion_tokens * 2)
    assert doubled.cost_usd == pytest.approx(cost.cost_usd * 2)


@given(
    st.lists(
        st.floats(min_value=0.0, max_value=10_000, allow_nan=False, allow_infinity=False),
        max_size=30,
    )
)
@settings(max_examples=40, deadline=None)
def test_latency_stats_ordered(values: list[float]) -> None:
    stats = summarize_latency(values)
    if not values:
        assert stats.count == 0
        return
    assert stats.max_ms >= stats.median_ms
    assert stats.p95_ms <= stats.max_ms + 1e-9
    assert stats.count == len(values)


def test_json_validity_accepts_lists() -> None:
    assert json_validity(json.dumps([1, 2, 3])) == 1.0
