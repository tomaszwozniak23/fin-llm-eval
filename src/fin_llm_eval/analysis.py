"""Error-analysis and diagnostic reporting across difficulty, domain, and failure modes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from fin_llm_eval.schema import FailureMode, MultiTrialSummary, TaskGrade


def render_error_analysis_markdown(
    summaries: Sequence[MultiTrialSummary],
    *,
    max_examples_per_model: int = 5,
) -> str:
    """Build a structured Markdown error-analysis section for real-model evaluation."""
    if not summaries:
        return ""

    lines: list[str] = ["## Detailed Error Analysis"]

    # 1. Accuracy by Difficulty
    lines.extend(
        [
            "",
            "### Accuracy by Difficulty",
            "",
            "| Model | Easy | Medium | Hard |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for s in summaries:
        by_diff: dict[str, list[bool]] = defaultdict(list)
        for g in s.grades:
            if g.failure_mode == FailureMode.PROVIDER_ERROR:
                continue
            by_diff[g.difficulty].append(g.passed)

        def _fmt(diff_key: str, _buckets: Any = by_diff) -> str:
            vals = _buckets.get(diff_key, [])
            if not vals:
                return "—"
            return f"{sum(vals) / len(vals):.1%} ({sum(vals)}/{len(vals)})"

        lines.append(
            f"| `{s.provider_name}` | {_fmt('easy')} | {_fmt('medium')} | {_fmt('hard')} |"
        )

    # 2. Accuracy by Domain Category
    categories = sorted({cat for s in summaries for cat in s.category_accuracy})
    if categories:
        header = "| Model | " + " | ".join(categories) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in categories) + " |"
        lines.extend(["", "### Accuracy by Financial Domain", "", header, sep])
        for s in summaries:
            row = " | ".join(f"{s.category_accuracy.get(c, 0.0):.0%}" for c in categories)
            lines.append(f"| `{s.provider_name}` | {row} |")

    # 3. Hardest Tasks across models
    task_hits: dict[str, int] = defaultdict(int)
    task_evals: dict[str, int] = defaultdict(int)
    task_cat: dict[str, str] = {}
    for s in summaries:
        for ts in s.task_stats:
            if ts.n_trials == 0:
                continue
            task_hits[ts.task_id] += ts.passed_trials
            task_evals[ts.task_id] += ts.n_trials
            task_cat[ts.task_id] = ts.category

    ranked_hard = sorted(
        task_evals.keys(),
        key=lambda tid: (task_hits[tid] / task_evals[tid], tid),
    )
    hardest = [tid for tid in ranked_hard if task_hits[tid] < task_evals[tid]][:10]
    if hardest:
        lines.extend(
            [
                "",
                "### Hardest Tasks Across Models",
                "",
                "| Task ID | Domain | Pooled Pass Rate |",
                "| :--- | :--- | :---: |",
            ]
        )
        for tid in hardest:
            rate = task_hits[tid] / task_evals[tid]
            lines.append(
                f"| `{tid}` | `{task_cat[tid]}` | {rate:.1%} ({task_hits[tid]}/{task_evals[tid]}) |"
            )

    # 4. Concrete failure examples per model
    lines.extend(["", "### Representative Failure Cases"])
    for s in summaries:
        failures: list[TaskGrade] = [
            g
            for g in s.grades
            if not g.passed and g.failure_mode != FailureMode.PROVIDER_ERROR
        ]
        # Deduplicate by task_id for readability
        seen: set[str] = set()
        unique_failures: list[TaskGrade] = []
        for f in failures:
            if f.task_id not in seen:
                seen.add(f.task_id)
                unique_failures.append(f)
            if len(unique_failures) >= max_examples_per_model:
                break

        lines.append("")
        lines.append(f"#### `{s.provider_name}`")
        if not unique_failures:
            lines.append("No grading failures recorded.")
            continue

        lines.extend(
            [
                "",
                "| Task ID | Domain | Failure Mode | Expected | Extracted | Notes |",
                "| :--- | :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        for f in unique_failures:
            ext = f"{f.extracted_value:.4g}" if f.extracted_value is not None else "—"
            note = f.notes.replace("|", "/")[:90]
            lines.append(
                f"| `{f.task_id}` | `{f.category}` | `{f.failure_mode.value}` | "
                f"{f.expected_value:.4g} | {ext} | {note} |"
            )

    lines.append("")
    return "\n".join(lines)
