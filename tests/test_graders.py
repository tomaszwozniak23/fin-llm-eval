from __future__ import annotations

import json
from pathlib import Path

from fin_llm_eval.graders import extract_json_payload, grade_response
from fin_llm_eval.runner import load_tasks
from fin_llm_eval.schema import EvalTask, FailureMode


def _sample_task() -> EvalTask:
    return EvalTask(
        id="TEST-001",
        category="accounting",
        difficulty="medium",
        prompt="Compute net income impact.",
        expected_value=-30.0,
        unit="USD_millions",
        rel_tol=0.005,
        abs_tol=0.1,
        concept_groups=[["tax", "shield"]],
    )


def test_extract_json_from_markdown_fence() -> None:
    raw = 'Here is the answer:\n```json\n{"reasoning": "tax shield", "final_answer": -30}\n```'
    parsed = extract_json_payload(raw)
    assert parsed is not None
    assert parsed["final_answer"] == -30


def test_grader_passes_exact_match_with_concepts() -> None:
    task = _sample_task()
    raw = json.dumps({"reasoning": "Applied 25% tax shield.", "final_answer": -30.0})
    grade = grade_response(task, raw)
    assert grade.passed is True
    assert grade.score == 1.0
    assert grade.failure_mode == FailureMode.NONE


def test_grader_detects_format_violation() -> None:
    grade = grade_response(_sample_task(), "The answer is -30 million.")
    assert grade.passed is False
    assert grade.failure_mode == FailureMode.FORMAT_VIOLATION


def test_grader_detects_sign_error() -> None:
    raw = json.dumps({"reasoning": "Applied tax shield.", "final_answer": 30.0})
    grade = grade_response(_sample_task(), raw)
    assert grade.passed is False
    assert grade.failure_mode == FailureMode.SIGN_ERROR


def test_grader_detects_unit_mismatch() -> None:
    task = EvalTask(
        id="TEST-002",
        category="corporate_finance",
        difficulty="hard",
        prompt="Compute TV in millions.",
        expected_value=42916.67,
        unit="USD_millions",
        concept_groups=[["gordon"]],
    )
    raw = json.dumps({"reasoning": "Used gordon growth.", "final_answer": 42.92})
    grade = grade_response(task, raw)
    assert grade.passed is False
    assert grade.failure_mode == FailureMode.UNIT_MISMATCH


def test_grader_detects_constraint_violation_on_missing_rubric() -> None:
    raw = json.dumps({"reasoning": "Subtracted 30 directly.", "final_answer": -30.0})
    grade = grade_response(_sample_task(), raw)
    assert grade.passed is False
    assert grade.score == 0.5
    assert grade.failure_mode == FailureMode.CONSTRAINT_VIOLATION
    assert grade.missing_concepts == ["tax/shield"]


def test_grader_detects_arithmetic_error() -> None:
    raw = json.dumps({"reasoning": "Applied tax shield.", "final_answer": -40.0})
    grade = grade_response(_sample_task(), raw)
    assert grade.passed is False
    assert grade.failure_mode == FailureMode.ARITHMETIC_ERROR


def test_dataset_file_loads_and_has_unique_ids() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    assert len(tasks) >= 15
    ids = [t.id for t in tasks]
    assert len(ids) == len(set(ids))
