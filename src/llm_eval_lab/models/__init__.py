"""Model adapters for offline mock and optional live providers."""

from llm_eval_lab.models.base import GenerationResult, ModelAdapter
from llm_eval_lab.models.mock import MockModel
from llm_eval_lab.models.openai_adapter import OpenAIModel, build_model

__all__ = [
    "GenerationResult",
    "MockModel",
    "ModelAdapter",
    "OpenAIModel",
    "build_model",
]
