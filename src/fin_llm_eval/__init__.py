"""Deterministic RLVR benchmark and failure-mode grader for financial LLMs."""

from fin_llm_eval.graders import grade_response
from fin_llm_eval.providers import (
    LLMProvider,
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from fin_llm_eval.runner import (
    evaluate_provider,
    load_tasks,
    render_markdown_report,
)
from fin_llm_eval.schema import (
    EvalSummary,
    EvalTask,
    FailureMode,
    TaskGrade,
)

__all__ = [
    "EvalSummary",
    "EvalTask",
    "FailureMode",
    "LLMProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "TaskGrade",
    "evaluate_provider",
    "grade_response",
    "load_tasks",
    "render_markdown_report",
]
