"""Rubric-based LLM-as-judge (deterministic mock judge for CI)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from llm_eval_lab.metrics.f1 import token_f1
from llm_eval_lab.metrics.rouge import rouge_l
from llm_eval_lab.models.base import ModelAdapter
from llm_eval_lab.models.mock import MockModel

DEFAULT_RUBRIC = (
    "Score the assistant answer from 1-5 on correctness, helpfulness, and clarity. "
    'Return JSON: {"score": <int>, "rationale": <str>}.'
)


@dataclass(frozen=True)
class RubricScore:
    score: int
    rationale: str
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "rationale": self.rationale, "raw": self.raw}


@dataclass
class JudgeVerdict:
    item_id: str
    prediction: str
    reference: str
    rubric_score: RubricScore
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "prediction": self.prediction,
            "reference": self.reference,
            "rubric_score": self.rubric_score.to_dict(),
            "metadata": self.metadata,
        }


class RubricJudge:
    """Judge answers with a rubric.

    When ``model`` is a ``MockModel`` (default), scoring is a deterministic
    function of token overlap so CI stays offline and reproducible.
    """

    def __init__(
        self,
        model: ModelAdapter | None = None,
        *,
        rubric: str = DEFAULT_RUBRIC,
        seed: int = 42,
    ) -> None:
        self.model = model or MockModel(seed=seed, name="mock-judge-v1")
        self.rubric = rubric
        self.seed = seed

    def score(
        self,
        prediction: str,
        reference: str,
        *,
        item_id: str = "",
        context: str | None = None,
    ) -> JudgeVerdict:
        if isinstance(self.model, MockModel):
            rubric_score = self._mock_score(prediction, reference)
        else:
            rubric_score = self._live_score(prediction, reference, context=context)

        return JudgeVerdict(
            item_id=item_id,
            prediction=prediction,
            reference=reference,
            rubric_score=rubric_score,
            metadata={"judge_model": self.model.name},
        )

    def _mock_score(self, prediction: str, reference: str) -> RubricScore:
        overlap = 0.5 * token_f1(prediction, reference) + 0.5 * rouge_l(prediction, reference)
        # Map continuous overlap in [0,1] to discrete 1-5 rubric.
        score = max(1, min(5, int(round(1 + overlap * 4))))
        rationale = (
            f"Deterministic mock judge: overlap={overlap:.3f} mapped to rubric score {score}/5."
        )
        raw = json.dumps({"score": score, "rationale": rationale})
        return RubricScore(score=score, rationale=rationale, raw=raw)

    def _live_score(
        self,
        prediction: str,
        reference: str,
        *,
        context: str | None,
    ) -> RubricScore:
        prompt = (
            f"{self.rubric}\n\n"
            f"Reference: {reference}\n"
            f"Context: {context or ''}\n"
            f"Candidate: {prediction}\n"
        )
        raw = self.model.generate(prompt, temperature=0.0).text
        return _parse_rubric_response(raw)


def _parse_rubric_response(raw: str) -> RubricScore:
    try:
        payload = json.loads(raw)
        score = int(payload.get("score", 1))
        rationale = str(payload.get("rationale", ""))
        return RubricScore(score=max(1, min(5, score)), rationale=rationale, raw=raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        match = re.search(r"([1-5])", raw)
        score = int(match.group(1)) if match else 1
        return RubricScore(score=score, rationale=raw.strip() or "unparsed", raw=raw)
