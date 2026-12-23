"""Command-line interface for fin-llm-eval."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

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
from fin_llm_eval.schema import EvalSummary

DEFAULT_DATASET = Path("datasets/fin_tasks.jsonl")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser with run and compare subcommands."""
    parser = argparse.ArgumentParser(
        prog="fin-eval",
        description="Deterministic RLVR benchmark and grader for financial LLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Evaluate a single provider on the dataset")
    run_cmd.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run_cmd.add_argument(
        "--provider",
        choices=["mock-perfect", "mock-strong", "mock-mid", "mock-weak", "ollama", "openai"],
        default="mock-strong",
    )
    run_cmd.add_argument("--model", type=str, default="qwen3:4b")
    run_cmd.add_argument("--base-url", type=str, default=None)

    cmp_cmd = sub.add_parser("compare", help="Compare profiles and write Markdown report")
    cmp_cmd.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    cmp_cmd.add_argument(
        "--ollama-models",
        type=str,
        nargs="*",
        default=None,
        help="Optional local Ollama models to benchmark instead of mock baselines",
    )
    cmp_cmd.add_argument("--output", type=Path, default=Path("results/benchmark_summary.md"))

    return parser


def _resolve_provider(
    provider_key: str,
    model: str,
    base_url: str | None,
    dataset_path: Path,
) -> LLMProvider:
    tasks = load_tasks(dataset_path)
    if provider_key == "mock-perfect":
        return MockProvider(tasks, profile="perfect")
    if provider_key == "mock-strong":
        return MockProvider(tasks, profile="strong")
    if provider_key == "mock-mid":
        return MockProvider(tasks, profile="mid")
    if provider_key == "mock-weak":
        return MockProvider(tasks, profile="weak")
    if provider_key == "ollama":
        url = base_url or "http://127.0.0.1:11434"
        return OllamaProvider(model=model, base_url=url)
    url = base_url or "https://api.openai.com/v1"
    return OpenAICompatibleProvider(model=model, base_url=url)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI evaluation workflow."""
    args = build_parser().parse_args(argv)
    tasks = load_tasks(args.dataset)

    if args.command == "run":
        provider = _resolve_provider(args.provider, args.model, args.base_url, args.dataset)
        summary = evaluate_provider(provider, tasks)
        print(render_markdown_report([summary]))
        return 0

    if args.command == "compare":
        providers: list[LLMProvider]
        if args.ollama_models:
            providers = [OllamaProvider(model=m) for m in args.ollama_models]
        else:
            providers = [
                MockProvider(tasks, profile="weak"),
                MockProvider(tasks, profile="mid"),
                MockProvider(tasks, profile="strong"),
            ]
        summaries: list[EvalSummary] = [evaluate_provider(p, tasks) for p in providers]
        report = render_markdown_report(summaries)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8", newline="\n")
        print(report)
        print(f"Saved benchmark report to {args.output}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
