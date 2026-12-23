"""Deterministic JSON extraction, tolerance checks, and failure-mode classification."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from fin_llm_eval.schema import EvalTask, FailureMode, TaskGrade

_SCALE_FACTORS: tuple[float, ...] = (100.0, 0.01, 1000.0, 0.001, 1_000_000.0, 1e-6)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_payload(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw model output or fenced blocks."""
    text = raw_text.strip()
    candidates: list[str] = []

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        candidates.append(fence_match.group(1))
    candidates.append(text)

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed: Any = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items()}
    return None


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("$", "").replace("%", "")
        try:
            num = float(cleaned)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _is_within_tolerance(actual: float, expected: float, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)


def _is_unit_scale_mismatch(actual: float, expected: float) -> bool:
    if expected == 0.0:
        return False
    for factor in _SCALE_FACTORS:
        if math.isclose(actual, expected * factor, rel_tol=0.02, abs_tol=1e-6):
            return True
    return False


def _find_missing_concepts(reasoning: str, concept_groups: list[list[str]]) -> list[str]:
    lowered = reasoning.lower()
    missing: list[str] = []
    for group in concept_groups:
        if not any(term.lower() in lowered for term in group):
            missing.append("/".join(group))
    return missing


def grade_response(task: EvalTask, raw_output: str) -> TaskGrade:
    """Deterministically grade an LLM response against numeric and rubric checks."""
    payload = extract_json_payload(raw_output)
    if payload is None or "final_answer" not in payload:
        return TaskGrade(
            task_id=task.id,
            category=task.category,
            difficulty=task.difficulty,
            passed=False,
            score=0.0,
            failure_mode=FailureMode.FORMAT_VIOLATION,
            expected_value=task.expected_value,
            notes="Missing valid JSON object or 'final_answer' key.",
        )

    actual = _coerce_float(payload.get("final_answer"))
    if actual is None:
        return TaskGrade(
            task_id=task.id,
            category=task.category,
            difficulty=task.difficulty,
            passed=False,
            score=0.0,
            failure_mode=FailureMode.FORMAT_VIOLATION,
            expected_value=task.expected_value,
            notes="Field 'final_answer' could not be parsed as a finite number.",
        )

    reasoning_raw = payload.get("reasoning", "")
    reasoning = reasoning_raw if isinstance(reasoning_raw, str) else str(reasoning_raw)
    missing_concepts = _find_missing_concepts(reasoning, task.concept_groups)
    num_ok = _is_within_tolerance(actual, task.expected_value, task.rel_tol, task.abs_tol)

    if num_ok and not missing_concepts:
        return TaskGrade(
            task_id=task.id,
            category=task.category,
            difficulty=task.difficulty,
            passed=True,
            score=1.0,
            failure_mode=FailureMode.NONE,
            expected_value=task.expected_value,
            extracted_value=actual,
            notes="Exact numeric match and full rubric concept coverage.",
        )

    if num_ok and missing_concepts:
        return TaskGrade(
            task_id=task.id,
            category=task.category,
            difficulty=task.difficulty,
            passed=False,
            score=0.5,
            failure_mode=FailureMode.CONSTRAINT_VIOLATION,
            expected_value=task.expected_value,
            extracted_value=actual,
            missing_concepts=missing_concepts,
            notes="Numeric answer passed, but required reasoning rubric concepts were missing.",
        )

    if task.expected_value != 0.0 and _is_within_tolerance(
        -actual, task.expected_value, task.rel_tol, task.abs_tol
    ):
        return TaskGrade(
            task_id=task.id,
            category=task.category,
            difficulty=task.difficulty,
            passed=False,
            score=0.0,
            failure_mode=FailureMode.SIGN_ERROR,
            expected_value=task.expected_value,
            extracted_value=actual,
            missing_concepts=missing_concepts,
            notes="Correct magnitude with inverted sign.",
        )

    if _is_unit_scale_mismatch(actual, task.expected_value):
        return TaskGrade(
            task_id=task.id,
            category=task.category,
            difficulty=task.difficulty,
            passed=False,
            score=0.0,
            failure_mode=FailureMode.UNIT_MISMATCH,
            expected_value=task.expected_value,
            extracted_value=actual,
            missing_concepts=missing_concepts,
            notes="Numeric output is off by a decimal/unit scale factor.",
        )

    return TaskGrade(
        task_id=task.id,
        category=task.category,
        difficulty=task.difficulty,
        passed=False,
        score=0.0,
        failure_mode=FailureMode.ARITHMETIC_ERROR,
        expected_value=task.expected_value,
        extracted_value=actual,
        missing_concepts=missing_concepts,
        notes="Numeric value outside tolerance threshold.",
    )
