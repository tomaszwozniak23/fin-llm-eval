from __future__ import annotations

from pathlib import Path

from fin_llm_eval.cli import main as cli_main
from fin_llm_eval.providers import MockProvider
from fin_llm_eval.runner import (
    evaluate_provider,
    load_tasks,
    render_markdown_report,
)


def test_perfect_mock_achieves_100_percent() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    summary = evaluate_provider(MockProvider(tasks, profile="perfect"), tasks)
    assert summary.passed_tasks == len(tasks)
    assert summary.accuracy == 1.0
    assert all(count == 0 for count in summary.failure_counts.values())


def test_mock_profiles_rank_monotonically() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    weak = evaluate_provider(MockProvider(tasks, profile="weak"), tasks)
    mid = evaluate_provider(MockProvider(tasks, profile="mid"), tasks)
    strong = evaluate_provider(MockProvider(tasks, profile="strong"), tasks)

    assert weak.accuracy < mid.accuracy < strong.accuracy
    report = render_markdown_report([weak, mid, strong])
    assert "mock-strong" in report
    assert "Accuracy by Domain Category" in report


def test_cli_compare_writes_markdown_report(tmp_path: Path) -> None:
    out_file = tmp_path / "report.md"
    code = cli_main(["compare", "--output", str(out_file)])
    assert code == 0
    assert out_file.exists()
    text = out_file.read_text(encoding="utf-8")
    assert "# Financial LLM Benchmark Report" in text
