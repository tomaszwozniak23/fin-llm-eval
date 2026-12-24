from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fin_llm_eval import (
    AsyncEvalConfig,
    EvalStore,
    EvalTask,
    MockProvider,
    StochasticMockProvider,
    compare_models,
    evaluate_provider_async,
    load_tasks,
    render_advanced_markdown_report,
)
from fin_llm_eval.cli import main


class _FlakyProvider:
    """Fails once per task_id before succeeding, verifying retry + checkpointing."""

    def __init__(self, tasks: list[EvalTask]) -> None:
        self.name = "flaky-test"
        self._by_id = {t.id: t for t in tasks}
        self.calls: dict[str, int] = {}

    def generate(self, prompt: str, task_id: str) -> str:
        count = self.calls.get(task_id, 0) + 1
        self.calls[task_id] = count
        if count == 1:
            raise RuntimeError("transient rate limit")
        task = self._by_id[task_id]
        concepts = " ".join(g[0] for g in task.concept_groups)
        return json.dumps({"reasoning": f"Used {concepts}.", "final_answer": task.expected_value})


def test_async_runner_retries_checkpoints_and_resumes_from_sqlite(tmp_path: Path) -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))[:5]
    db_path = tmp_path / "checkpoints.sqlite"
    provider = _FlakyProvider(tasks)

    cfg = AsyncEvalConfig(
        run_id="run-001",
        k=2,
        max_concurrency=3,
        max_retries=2,
        base_backoff_s=0.001,
        checkpoint_db=db_path,
        resume=True,
        price_per_1k_prompt_usd=0.005,
        price_per_1k_completion_usd=0.015,
    )
    first = asyncio.run(evaluate_provider_async(provider, tasks, cfg))
    assert first.pass_at_1 == 1.0
    assert first.pass_pow_k == 1.0
    assert first.resumed_from_cache == 0
    assert first.total_cost_usd > 0.0

    with EvalStore(db_path) as store:
        assert store.list_runs() == ["run-001"]
        assert len(store.load_results("run-001", provider.name)) == 10

    calls_before_resume = dict(provider.calls)
    resumed = asyncio.run(evaluate_provider_async(provider, tasks, cfg))
    assert resumed.resumed_from_cache == 10
    assert provider.calls == calls_before_resume


def test_stochastic_provider_pass_at_k_exceeds_pass_pow_k_and_cli_bench(tmp_path: Path) -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    stoch = StochasticMockProvider(tasks, name="stoch-70", pass_prob=0.70, seed=42)
    perfect = MockProvider(tasks, profile="perfect")

    cfg = AsyncEvalConfig(run_id="stoch-run", k=4, max_concurrency=4)
    s_stoch = asyncio.run(evaluate_provider_async(stoch, tasks, cfg))
    s_perf = asyncio.run(evaluate_provider_async(perfect, tasks, cfg))

    assert s_stoch.pass_at_k > s_stoch.pass_at_1 > s_stoch.pass_pow_k
    cmp_stats = compare_models(s_stoch, s_perf, n_resamples=500)
    md = render_advanced_markdown_report([s_stoch, s_perf], [cmp_stats])
    assert "pass^k" in md and "McNemar" in md

    out_md = tmp_path / "bench.md"
    db_file = tmp_path / "cli.sqlite"
    assert (
        main(
            [
                "bench",
                "--k",
                "2",
                "--concurrency",
                "4",
                "--checkpoint-db",
                str(db_file),
                "--output",
                str(out_md),
            ]
        )
        == 0
    )
    assert out_md.exists() and "Pairwise Statistical Significance" in out_md.read_text("utf-8")
