"""Command-line interface for fin-llm-eval."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from fin_llm_eval.analysis import render_error_analysis_markdown
from fin_llm_eval.async_runner import (
    AsyncEvalConfig,
    evaluate_provider_async,
    render_advanced_markdown_report,
)
from fin_llm_eval.benchmark_105 import build_benchmark_105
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
)
from fin_llm_eval.runner import (
    evaluate_provider,
    load_tasks,
    render_markdown_report,
)
from fin_llm_eval.schema import ComparisonStats, EvalSummary, MultiTrialSummary
from fin_llm_eval.stats import compare_models

DEFAULT_DATASET = Path("datasets/fin_tasks.jsonl")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser with run, compare, bench, and generate subcommands."""
    parser = argparse.ArgumentParser(
        prog="fin-eval",
        description="Deterministic RLVR benchmark and statistical harness for financial LLMs.",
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

    bench_cmd = sub.add_parser(
        "bench",
        help="Run async multi-trial benchmark (pass@k, pass^k, SQLite checkpoint, error analysis)",
    )
    bench_cmd.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    bench_cmd.add_argument("--run-id", type=str, default="bench-run")
    bench_cmd.add_argument("--k", type=int, default=3)
    bench_cmd.add_argument("--temperature", type=float, default=None)
    bench_cmd.add_argument("--seed", type=int, default=42)
    bench_cmd.add_argument("--concurrency", type=int, default=4)
    bench_cmd.add_argument("--checkpoint-db", type=Path, default=None)
    bench_cmd.add_argument("--no-resume", action="store_true")
    bench_cmd.add_argument("--ollama-models", type=str, nargs="*", default=None)
    bench_cmd.add_argument("--openai-models", type=str, nargs="*", default=None)
    bench_cmd.add_argument("--base-url", type=str, default=None)
    bench_cmd.add_argument("--output", type=Path, default=None)

    gen_cmd = sub.add_parser(
        "generate",
        help="Generate metamorphic or full 105-task multi-domain financial benchmark",
    )
    gen_cmd.add_argument(
        "--preset",
        choices=["metamorphic", "benchmark-105"],
        default="metamorphic",
    )
    gen_cmd.add_argument("--n-per-template", type=int, default=4)
    gen_cmd.add_argument("--seed", type=int, default=42)
    gen_cmd.add_argument("--output", type=Path, default=Path("datasets/metamorphic_tasks.jsonl"))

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

    if args.command == "generate":
        if args.preset == "benchmark-105":
            generated = build_benchmark_105(seed=args.seed)
        else:
            generated = generate_metamorphic_suite(
                n_per_template=args.n_per_template,
                seed=args.seed,
            )
        save_tasks_jsonl(generated, args.output)
        oracle_src = "quant-val-engine" if quant_val_oracle_available() else "built-in oracle"
        print(f"Generated {len(generated)} tasks ({args.preset}, {oracle_src}) -> {args.output}")
        return 0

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

    if args.command == "bench":
        bench_providers: list[LLMProvider] = []
        if args.ollama_models:
            ol_url = args.base_url or "http://127.0.0.1:11434"
            bench_providers.extend(
                OllamaProvider(model=m, base_url=ol_url) for m in args.ollama_models
            )
        if args.openai_models:
            oai_url = args.base_url or "https://api.openai.com/v1"
            bench_providers.extend(
                OpenAICompatibleProvider(model=m, base_url=oai_url) for m in args.openai_models
            )
        if not bench_providers:
            bench_providers = [
                MockProvider(tasks, profile="weak"),
                MockProvider(tasks, profile="mid"),
                MockProvider(tasks, profile="strong"),
            ]

        cfg = AsyncEvalConfig(
            run_id=args.run_id,
            k=args.k,
            temperature=args.temperature,
            base_seed=args.seed,
            max_concurrency=args.concurrency,
            checkpoint_db=args.checkpoint_db,
            resume=not args.no_resume,
        )

        async def _run_all() -> list[MultiTrialSummary]:
            out: list[MultiTrialSummary] = []
            for p in bench_providers:
                out.append(await evaluate_provider_async(p, tasks, cfg))
            return out

        multi_summaries = asyncio.run(_run_all())
        comparisons: list[ComparisonStats] = []
        if len(multi_summaries) >= 2:
            base = multi_summaries[0]
            for cand in multi_summaries[1:]:
                comparisons.append(compare_models(base, cand))

        adv_report = (
            render_advanced_markdown_report(multi_summaries, comparisons)
            + "\n"
            + render_error_analysis_markdown(multi_summaries)
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(adv_report, encoding="utf-8", newline="\n")
        print(adv_report)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
