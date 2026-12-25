from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fin_llm_eval import (
    AsyncEvalConfig,
    EvalStore,
    EvalTask,
    FailureMode,
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    StochasticMockProvider,
    compare_models,
    evaluate_provider_async,
    load_tasks,
    render_advanced_markdown_report,
)
from fin_llm_eval.cli import main


class _FlakyProvider:
    """Fails once per task_id before succeeding, verifying transient retry + checkpointing."""

    def __init__(self, tasks: list[EvalTask]) -> None:
        self.name = "flaky-test"
        self._by_id = {t.id: t for t in tasks}
        self.calls: dict[str, int] = {}

    def generate(self, prompt: str, task_id: str) -> str:
        del prompt
        count = self.calls.get(task_id, 0) + 1
        self.calls[task_id] = count
        if count == 1:
            raise RuntimeError("transient rate limit")
        task = self._by_id[task_id]
        concepts = " ".join(g[0] for g in task.concept_groups)
        return json.dumps({"reasoning": f"Used {concepts}.", "final_answer": task.expected_value})


class _RecoverableOutageProvider:
    """Simulates an outage on a subset of tasks that later recovers before --resume."""

    def __init__(self, tasks: list[EvalTask], failing_ids: set[str]) -> None:
        self.name = "recoverable-provider"
        self._by_id = {t.id: t for t in tasks}
        self.failing_ids = set(failing_ids)
        self.calls: list[tuple[str, int | None, float]] = []

    def generate(
        self,
        prompt: str,
        task_id: str,
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        del prompt
        self.calls.append((task_id, seed, temperature))
        if task_id in self.failing_ids:
            raise ConnectionError("backend offline")
        task = self._by_id[task_id]
        concepts = " ".join(g[0] for g in task.concept_groups)
        return json.dumps({"reasoning": f"Used {concepts}.", "final_answer": task.expected_value})


def test_provider_errors_not_cached_excluded_from_accuracy_and_retried_on_resume(
    tmp_path: Path,
) -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))[:5]
    broken_ids = {tasks[0].id, tasks[1].id}
    db_path = tmp_path / "outage.sqlite"
    provider = _RecoverableOutageProvider(tasks, failing_ids=broken_ids)

    cfg = AsyncEvalConfig(
        run_id="outage-run",
        k=1,
        max_concurrency=2,
        max_retries=1,
        base_backoff_s=0.001,
        checkpoint_db=db_path,
        resume=True,
    )
    first = asyncio.run(evaluate_provider_async(provider, tasks, cfg))

    # 2 failing tasks must be marked PROVIDER_ERROR, NOT FORMAT_VIOLATION, and excluded from acc
    assert first.provider_error_trials == 2
    assert first.evaluated_trials == 3
    assert first.evaluated_tasks == 3
    assert first.pass_at_1 == 1.0
    assert first.failure_counts[FailureMode.FORMAT_VIOLATION.value] == 0
    assert first.failure_counts[FailureMode.PROVIDER_ERROR.value] == 2

    # SQLite must contain only the 3 valid results, never the 2 provider errors
    with EvalStore(db_path) as store:
        cached = store.load_results("outage-run", provider.name)
        assert len(cached) == 3
        assert all(tid not in broken_ids for tid, _ in cached)

    # Fix provider and resume: cached 3 tasks must not be re-called, broken 2 MUST be retried
    provider.failing_ids.clear()
    provider.calls.clear()
    resumed = asyncio.run(evaluate_provider_async(provider, tasks, cfg))
    assert resumed.resumed_from_cache == 3
    assert resumed.provider_error_trials == 0
    assert resumed.evaluated_tasks == 5
    assert resumed.pass_at_1 == 1.0
    assert {tid for tid, _, _ in provider.calls} == broken_ids


def test_multitrial_passes_temperature_and_distinct_seeds_per_trial() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))[:2]
    provider = _RecoverableOutageProvider(tasks, failing_ids=set())

    cfg = AsyncEvalConfig(run_id="seed-test", k=3, base_seed=100, max_concurrency=2)
    summary = asyncio.run(evaluate_provider_async(provider, tasks, cfg))
    assert summary.temperature == 0.7

    seeds_by_task: dict[str, set[int | None]] = {}
    for tid, seed, temp in provider.calls:
        assert temp == 0.7
        seeds_by_task.setdefault(tid, set()).add(seed)
    assert all(seeds == {100, 101, 102} for seeds in seeds_by_task.values())

    ollama = OllamaProvider(model="qwen3:4b")
    ol_payload = ollama.build_payload("hi", temperature=0.7, seed=101)
    assert ol_payload["options"] == {"temperature": 0.7, "seed": 101}

    oai = OpenAICompatibleProvider(model="gpt-4o-mini", api_key="test-key")
    oai_payload = oai.build_payload("hi", temperature=0.6, seed=102)
    assert oai_payload["temperature"] == 0.6
    assert oai_payload["seed"] == 102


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


def test_cluster_bootstrap_ci_does_not_shrink_on_repeated_deterministic_trials() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    mid = MockProvider(tasks, profile="mid")
    res_k1 = asyncio.run(evaluate_provider_async(mid, tasks, AsyncEvalConfig(k=1, base_seed=42)))
    res_k5 = asyncio.run(evaluate_provider_async(mid, tasks, AsyncEvalConfig(k=5, base_seed=42)))

    # Repeating identical task outcomes k=5 times must NOT artificially narrow task-level CI
    assert res_k1.ci_low == res_k5.ci_low
    assert res_k1.ci_high == res_k5.ci_high


def test_stochastic_provider_pass_at_k_exceeds_pass_pow_k_and_cli_bench(tmp_path: Path) -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    stoch = StochasticMockProvider(tasks, name="stoch-70", pass_prob=0.70, seed=42)
    perfect = MockProvider(tasks, profile="perfect")

    cfg = AsyncEvalConfig(run_id="stoch-run", k=4, temperature=0.7, max_concurrency=4)
    s_stoch = asyncio.run(evaluate_provider_async(stoch, tasks, cfg))
    s_perf = asyncio.run(evaluate_provider_async(perfect, tasks, cfg))

    assert s_stoch.pass_at_k > s_stoch.pass_at_1 > s_stoch.pass_pow_k
    cmp_stats = compare_models(s_stoch, s_perf, n_resamples=500)
    assert cmp_stats.test_method == "paired_permutation"
    md = render_advanced_markdown_report([s_stoch, s_perf], [cmp_stats])
    assert "pass^k" in md and "paired_permutation" in md

    out_md = tmp_path / "bench.md"
    db_file = tmp_path / "cli.sqlite"
    assert (
        main(
            [
                "bench",
                "--k",
                "2",
                "--temperature",
                "0.5",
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
