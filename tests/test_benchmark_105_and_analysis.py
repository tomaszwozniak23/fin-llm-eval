from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

from fin_llm_eval import (
    AsyncEvalConfig,
    EvalTask,
    FailureMode,
    MockProvider,
    build_benchmark_105,
    evaluate_provider_async,
    grade_response,
    load_tasks,
    render_error_analysis_markdown,
    save_tasks_jsonl,
)
from fin_llm_eval.cli import main


def test_benchmark_105_structure_domains_and_zero_keyword_rubrics(tmp_path: Path) -> None:
    tasks = build_benchmark_105(seed=2026)
    assert len(tasks) == 105
    assert len({t.id for t in tasks}) == 105
    assert all(math.isfinite(t.expected_value) for t in tasks)
    assert all(t.concept_groups == [] for t in tasks)

    categories = {t.category for t in tasks}
    assert categories == {
        "corporate_finance",
        "dcf_valuation",
        "residual_income",
        "fixed_income",
        "derivatives",
        "accounting",
        "portfolio_risk",
    }

    out = tmp_path / "fin_tasks_105.jsonl"
    save_tasks_jsonl(tasks, out)
    reloaded = load_tasks(out)
    assert len(reloaded) == 105


def test_numeric_step_verification_catches_bad_intermediate_math() -> None:
    task = EvalTask(
        id="STEP-001",
        category="corporate_finance",
        difficulty="hard",
        prompt="Compute WACC",
        expected_value=8.40,
        unit="percent",
        rel_tol=0.01,
        abs_tol=0.05,
        expected_steps={"after_tax_kd_pct": 4.5},
        require_steps=False,
    )

    # Pure numeric match without English keywords passes cleanly
    clean = json.dumps({"reasoning": "0.6*11 + 0.4*4.5 = 8.4", "final_answer": 8.4})
    assert grade_response(task, clean).passed is True

    # Right final answer + valid intermediate step passes
    with_good_step = json.dumps(
        {"reasoning": "ok", "steps": {"after_tax_kd_pct": 4.5}, "final_answer": 8.4}
    )
    assert grade_response(task, with_good_step).passed is True

    # Right final answer by coincidence but wrong intermediate step is flagged!
    with_bad_step = json.dumps(
        {"reasoning": "ok", "steps": {"after_tax_kd_pct": 6.0}, "final_answer": 8.4}
    )
    res_bad = grade_response(task, with_bad_step)
    assert res_bad.passed is False
    assert res_bad.failure_mode == FailureMode.CONSTRAINT_VIOLATION
    assert "after_tax_kd_pct" in res_bad.step_errors


def test_error_analysis_report_and_cli_generate_105(tmp_path: Path) -> None:
    ds = tmp_path / "fin_tasks_105.jsonl"
    rc = main(["generate", "--preset", "benchmark-105", "--seed", "2026", "--output", str(ds)])
    assert rc == 0
    tasks = load_tasks(ds)
    assert len(tasks) == 105

    weak = asyncio.run(
        evaluate_provider_async(MockProvider(tasks, profile="weak"), tasks, AsyncEvalConfig(k=1))
    )
    strong = asyncio.run(
        evaluate_provider_async(MockProvider(tasks, profile="strong"), tasks, AsyncEvalConfig(k=1))
    )
    md = render_error_analysis_markdown([weak, strong])
    assert "### Accuracy by Difficulty" in md
    assert "### Accuracy by Financial Domain" in md
    assert "### Hardest Tasks Across Models" in md
    assert "### Representative Failure Cases" in md
