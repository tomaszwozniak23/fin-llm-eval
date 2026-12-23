"""Dataset loader, benchmark runner, and Markdown leaderboard generator."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from fin_llm_eval.graders import grade_response
from fin_llm_eval.providers import LLMProvider
from fin_llm_eval.schema import EvalSummary, EvalTask, FailureMode, TaskGrade


def load_tasks(dataset_path: Path) -> list[EvalTask]:
    """Load and validate JSONL evaluation tasks via Pydantic."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    tasks: list[EvalTask] = []
    for line_no, raw_line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            tasks.append(EvalTask.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid task at line {line_no}: {exc}") from exc

    if not tasks:
        raise ValueError(f"Dataset contains no tasks: {dataset_path}")
    return tasks


def evaluate_provider(
    provider: LLMProvider,
    tasks: Sequence[EvalTask],
) -> EvalSummary:
    """Run a provider across all tasks and aggregate accuracy and failure modes."""
    if not tasks:
        raise ValueError("Cannot evaluate an empty task sequence.")

    grades: list[TaskGrade] = []
    cat_passed: dict[str, int] = defaultdict(int)
    cat_total: dict[str, int] = defaultdict(int)
    failure_counts: dict[str, int] = {
        mode.value: 0 for mode in FailureMode if mode != FailureMode.NONE
    }

    for task in tasks:
        raw_output = provider.generate(task.prompt, task.id)
        grade = grade_response(task, raw_output)
        grades.append(grade)

        cat_total[task.category] += 1
        if grade.passed:
            cat_passed[task.category] += 1
        elif grade.failure_mode != FailureMode.NONE:
            failure_counts[grade.failure_mode.value] += 1

    total = len(grades)
    passed = sum(1 for g in grades if g.passed)
    mean_score = sum(g.score for g in grades) / total
    category_accuracy = {
        cat: round(cat_passed[cat] / count, 4) for cat, count in sorted(cat_total.items())
    }

    return EvalSummary(
        provider_name=provider.name,
        total_tasks=total,
        passed_tasks=passed,
        accuracy=round(passed / total, 4),
        mean_score=round(mean_score, 4),
        category_accuracy=category_accuracy,
        failure_counts=failure_counts,
        grades=grades,
    )


def render_markdown_report(summaries: Sequence[EvalSummary]) -> str:
    """Generate a clean Markdown benchmark leaderboard and failure taxonomy table."""
    lines: list[str] = [
        "# Financial LLM Benchmark Report",
        "",
        "## Overall Accuracy & Failure-Mode Breakdown",
        "",
        "| Model | Pass | Accuracy | Mean Score | Format | Unit | Sign | Arithmetic | Rubric |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in summaries:
        fc = s.failure_counts
        lines.append(
            f"| `{s.provider_name}` | {s.passed_tasks}/{s.total_tasks} | "
            f"{s.accuracy:.1%} | {s.mean_score:.2f} | "
            f"{fc.get('format_violation', 0)} | {fc.get('unit_mismatch', 0)} | "
            f"{fc.get('sign_error', 0)} | {fc.get('arithmetic_error', 0)} | "
            f"{fc.get('constraint_violation', 0)} |"
        )

    if summaries:
        categories = sorted(summaries[0].category_accuracy.keys())
        header = "| Model | " + " | ".join(categories) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in categories) + " |"
        lines.extend(["", "## Accuracy by Domain Category", "", header, sep])
        for s in summaries:
            vals = " | ".join(f"{s.category_accuracy.get(c, 0.0):.0%}" for c in categories)
            lines.append(f"| `{s.provider_name}` | {vals} |")

    lines.append("")
    return "\n".join(lines)
