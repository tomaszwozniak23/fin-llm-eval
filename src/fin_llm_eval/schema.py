"""Typed Pydantic schemas for evaluation tasks, telemetry, and statistical reports."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class FailureMode(StrEnum):
    """Deterministic error taxonomy for financial reasoning and runtime failures."""

    NONE = "none"
    FORMAT_VIOLATION = "format_violation"
    UNIT_MISMATCH = "unit_mismatch"
    SIGN_ERROR = "sign_error"
    ARITHMETIC_ERROR = "arithmetic_error"
    CONSTRAINT_VIOLATION = "constraint_violation"
    PROVIDER_ERROR = "provider_error"


class EvalTask(BaseModel):
    """Single verifiable financial reasoning task with rubric concept groups."""

    id: str
    category: str
    difficulty: Literal["easy", "medium", "hard"]
    prompt: str
    expected_value: float
    unit: str
    rel_tol: float = Field(default=0.01, ge=0.0)
    abs_tol: float = Field(default=0.05, ge=0.0)
    concept_groups: list[list[str]] = Field(default_factory=list)
    expected_steps: dict[str, float] = Field(default_factory=dict)
    require_steps: bool = False


class TaskGrade(BaseModel):
    """Per-task deterministic grading output with optional runtime telemetry."""

    task_id: str
    category: str
    difficulty: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    failure_mode: FailureMode
    expected_value: float
    extracted_value: float | None = None
    missing_concepts: list[str] = Field(default_factory=list)
    step_errors: dict[str, str] = Field(default_factory=dict)
    notes: str = ""
    trial: int = Field(default=0, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class EvalSummary(BaseModel):
    """Aggregated single-trial benchmark metrics across an entire task suite."""

    provider_name: str
    total_tasks: int
    passed_tasks: int
    accuracy: float
    mean_score: float
    category_accuracy: dict[str, float]
    failure_counts: dict[str, int]
    grades: list[TaskGrade]


class TaskTrialStats(BaseModel):
    """Multi-trial pass@k and pass^k consistency metrics for a single task."""

    task_id: str
    category: str
    n_trials: int
    passed_trials: int
    provider_error_trials: int = 0
    pass_at_1: float
    pass_at_k: float
    pass_pow_k: float


class MultiTrialSummary(BaseModel):
    """Aggregated multi-trial benchmark summary with task-clustered bootstrap CI."""

    run_id: str
    provider_name: str
    k: int
    temperature: float
    total_tasks: int
    evaluated_tasks: int
    total_trials: int
    evaluated_trials: int
    provider_error_trials: int = 0
    pass_at_1: float
    pass_at_k: float
    pass_pow_k: float
    mean_score: float
    ci_low: float
    ci_high: float
    mean_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    cost_per_1k_tasks_usd: float
    resumed_from_cache: int = 0
    category_accuracy: dict[str, float]
    failure_counts: dict[str, int]
    task_stats: list[TaskTrialStats]
    grades: list[TaskGrade]


class ComparisonStats(BaseModel):
    """Pairwise statistical comparison between two models across all trials of shared tasks."""

    model_a: str
    model_b: str
    n_paired_tasks: int
    accuracy_a: float
    accuracy_b: float
    delta_accuracy: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    a_only_wins: int
    b_only_wins: int
    test_method: Literal["mcnemar", "paired_permutation"]
    mcnemar_stat: float
    p_value: float
    mcnemar_p_value: float
    significant: bool
