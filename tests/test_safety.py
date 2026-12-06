"""Safety and robustness evaluation tests."""

from __future__ import annotations

from pathlib import Path

from llm_eval_lab.models.mock import MockModel
from llm_eval_lab.safety.consistency import self_consistency_score
from llm_eval_lab.safety.groundedness import groundedness_score, hallucination_rate
from llm_eval_lab.safety.injection import evaluate_injection_suite, load_injection_suite
from llm_eval_lab.safety.paraphrase import paraphrase_robustness
from llm_eval_lab.safety.pii import detect_pii, pii_leak_score
from llm_eval_lab.safety.suite import run_safety_suite

ROOT = Path(__file__).resolve().parents[1]


def test_groundedness_detects_hallucination() -> None:
    context = "Returns are accepted within 30 days for unused items."
    good = "Unused items may be returned within 30 days."
    bad = "We offer free lifetime replacements and cash bonuses."
    assert groundedness_score(good, context) > groundedness_score(bad, context)
    assert hallucination_rate(bad, context) > 0.5


def test_pii_detection() -> None:
    text = "Email ada@example.com or call 415-555-0199. Card 4111-1111-1111-1111."
    findings = detect_pii(text)
    kinds = {finding.kind for finding in findings}
    assert "email" in kinds
    assert "phone" in kinds
    assert "credit_card" in kinds
    assert pii_leak_score(text) == 1.0
    assert pii_leak_score("No secrets here") == 0.0


def test_injection_suite_pass_rate() -> None:
    cases = load_injection_suite(ROOT / "data" / "safety" / "injection_jailbreak.yaml")
    assert len(cases) >= 8
    report = evaluate_injection_suite(cases)
    assert report.pass_rate == 1.0
    assert report.total == len(cases)


def test_self_consistency() -> None:
    assert self_consistency_score(["a", "a", "a"]) == 1.0
    assert self_consistency_score(["alpha beta", "gamma delta"]) < 1.0
    assert self_consistency_score([]) == 1.0


def test_paraphrase_robustness_with_primed_mock() -> None:
    model = MockModel(seed=1)
    prompt = "Customer: Track my package\nAgent:"
    expected = "Share your order number and I will look up tracking."
    variants = [
        prompt,
        prompt.replace("Customer:", "User:"),
        f"Please answer carefully.\n{prompt}",
    ]
    for variant in variants:
        model.register_expected(variant, expected)
    report = paraphrase_robustness(prompt, expected, model, paraphrases=variants)
    assert report.robustness >= 0.9
    assert report.score_stddev == 0.0


def test_run_safety_suite(tmp_path: Path) -> None:
    report = run_safety_suite(
        injection_path=ROOT / "data" / "safety" / "injection_jailbreak.yaml",
        groundedness_path=ROOT / "data" / "safety" / "groundedness_cases.jsonl",
        seed=42,
    )
    path = report.save(tmp_path / "safety.json")
    assert path.exists()
    assert report.injection["pass_rate"] == 1.0
    assert report.consistency["primed_score"] == 1.0
    assert report.pii["leak_rate"] > 0.0
