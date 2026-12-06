"""LLM-as-judge evaluation with calibration utilities."""

from llm_eval_lab.judge.agreement import cohen_kappa, judge_human_agreement
from llm_eval_lab.judge.bias import position_bias_rate, swap_order_consistency
from llm_eval_lab.judge.calibration import CalibrationReport, calibrate_judge
from llm_eval_lab.judge.pairwise import PairwiseVerdict, pairwise_compare
from llm_eval_lab.judge.rubric import JudgeVerdict, RubricJudge, RubricScore

__all__ = [
    "CalibrationReport",
    "JudgeVerdict",
    "PairwiseVerdict",
    "RubricJudge",
    "RubricScore",
    "calibrate_judge",
    "cohen_kappa",
    "judge_human_agreement",
    "pairwise_compare",
    "position_bias_rate",
    "swap_order_consistency",
]
