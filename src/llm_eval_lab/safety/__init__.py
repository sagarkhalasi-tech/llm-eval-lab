"""Safety and robustness evaluation suites."""

from llm_eval_lab.safety.consistency import self_consistency_score
from llm_eval_lab.safety.groundedness import groundedness_score, hallucination_rate
from llm_eval_lab.safety.injection import evaluate_injection_suite
from llm_eval_lab.safety.paraphrase import paraphrase_robustness
from llm_eval_lab.safety.pii import detect_pii, pii_leak_score

__all__ = [
    "detect_pii",
    "evaluate_injection_suite",
    "groundedness_score",
    "hallucination_rate",
    "paraphrase_robustness",
    "pii_leak_score",
    "self_consistency_score",
]
