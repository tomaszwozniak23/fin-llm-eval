"""Typed Pydantic schemas for evaluation tasks, rubrics, and failure-mode grading."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class FailureMode(StrEnum):
    """Deterministic error taxonomy for financial reasoning failures."""

    NONE = "none"
    FORMAT_VIOLATION = "format_violation"
    UNIT_MISMATCH = "unit_mismatch"
    SIGN_ERROR = "sign_error"
    ARITHMETIC_ERROR = "arithmetic_error"
    CONSTRAINT_VIOLATION = "constraint_violation"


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


class TaskGrade(BaseModel):
    """Per-task deterministic grading output."""

    task_id: str
    category: str
    difficulty: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    failure_mode: FailureMode
    expected_value: float
    extracted_value: float | None = None
    missing_concepts: list[str] = Field(default_factory=list)
    notes: str = ""


class EvalSummary(BaseModel):
    """Aggregated benchmark metrics across an entire task suite."""

    provider_name: str
    total_tasks: int
    passed_tasks: int
    accuracy: float
    mean_score: float
    category_accuracy: dict[str, float]
    failure_counts: dict[str, int]
    grades: list[TaskGrade]
