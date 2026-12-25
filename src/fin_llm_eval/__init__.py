"""Deterministic RLVR benchmark, async harness, and statistical grader for financial LLMs."""

from fin_llm_eval.async_runner import (
    AsyncEvalConfig,
    evaluate_provider_async,
    render_advanced_markdown_report,
)
from fin_llm_eval.graders import grade_response
from fin_llm_eval.metamorphic import (
    generate_metamorphic_suite,
    quant_val_oracle_available,
    save_tasks_jsonl,
)
from fin_llm_eval.providers import (
    LLMProvider,
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    StochasticMockProvider,
    invoke_provider,
)
from fin_llm_eval.runner import (
    evaluate_provider,
    load_tasks,
    render_markdown_report,
)
from fin_llm_eval.schema import (
    ComparisonStats,
    EvalSummary,
    EvalTask,
    FailureMode,
    MultiTrialSummary,
    TaskGrade,
    TaskTrialStats,
)
from fin_llm_eval.stats import (
    cluster_bootstrap_ci,
    compare_models,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_p_value,
    pass_at_k,
    pass_pow_k,
    wilson_score_interval,
)
from fin_llm_eval.storage import EvalStore

__all__ = [
    "AsyncEvalConfig",
    "ComparisonStats",
    "EvalStore",
    "EvalSummary",
    "EvalTask",
    "FailureMode",
    "LLMProvider",
    "MockProvider",
    "MultiTrialSummary",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "StochasticMockProvider",
    "TaskGrade",
    "TaskTrialStats",
    "cluster_bootstrap_ci",
    "compare_models",
    "evaluate_provider",
    "evaluate_provider_async",
    "generate_metamorphic_suite",
    "grade_response",
    "invoke_provider",
    "load_tasks",
    "mcnemar_test",
    "paired_bootstrap_ci",
    "paired_permutation_p_value",
    "pass_at_k",
    "pass_pow_k",
    "quant_val_oracle_available",
    "render_advanced_markdown_report",
    "render_markdown_report",
    "save_tasks_jsonl",
    "wilson_score_interval",
]
