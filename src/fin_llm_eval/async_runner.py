"""Async RLVR evaluation harness with retries, SQLite checkpoints, and pass@k/pass^k."""

from __future__ import annotations

import asyncio
import math
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from fin_llm_eval.graders import grade_response
from fin_llm_eval.providers import LLMProvider
from fin_llm_eval.schema import (
    ComparisonStats,
    EvalTask,
    FailureMode,
    MultiTrialSummary,
    TaskGrade,
    TaskTrialStats,
)
from fin_llm_eval.stats import pass_at_k, pass_pow_k, wilson_score_interval
from fin_llm_eval.storage import EvalStore


class AsyncEvalConfig(BaseModel):
    """Execution parameters for concurrent multi-trial evaluation."""

    run_id: str = "default-run"
    k: int = Field(default=1, ge=1, le=50)
    max_concurrency: int = Field(default=4, ge=1, le=64)
    max_retries: int = Field(default=2, ge=0, le=10)
    base_backoff_s: float = Field(default=0.05, ge=0.0)
    checkpoint_db: Path | None = None
    resume: bool = True
    price_per_1k_prompt_usd: float = Field(default=0.0, ge=0.0)
    price_per_1k_completion_usd: float = Field(default=0.0, ge=0.0)


def _estimate_tokens(text: str) -> int:
    """Rough char/4 token estimate used when provider does not expose usage counts."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    weight = idx - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


async def _call_with_retry(
    provider: LLMProvider,
    task: EvalTask,
    *,
    max_retries: int,
    base_backoff_s: float,
) -> tuple[str, float]:
    """Execute provider.generate in a worker thread with exponential backoff + jitter."""
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            raw_output = await asyncio.to_thread(provider.generate, task.prompt, task.id)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return (raw_output, elapsed_ms)
        except Exception as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            delay = base_backoff_s * (2**attempt) + random.uniform(0.0, base_backoff_s * 0.5)
            await asyncio.sleep(delay)
    assert last_err is not None
    raise last_err


async def evaluate_provider_async(
    provider: LLMProvider,
    tasks: Sequence[EvalTask],
    config: AsyncEvalConfig | None = None,
) -> MultiTrialSummary:
    """Evaluate a provider concurrently across tasks x k trials with optional SQLite resume."""
    if not tasks:
        raise ValueError("Cannot evaluate an empty task sequence.")

    cfg = config or AsyncEvalConfig()
    store = EvalStore(cfg.checkpoint_db) if cfg.checkpoint_db is not None else None
    cached: dict[tuple[str, int], TaskGrade] = {}
    if store is not None and cfg.resume:
        cached = store.load_results(cfg.run_id, provider.name)

    sem = asyncio.Semaphore(cfg.max_concurrency)
    store_lock = asyncio.Lock()
    resumed_count = 0

    async def _run_one(task: EvalTask, trial: int) -> TaskGrade:
        nonlocal resumed_count
        key = (task.id, trial)
        if key in cached:
            resumed_count += 1
            return cached[key]

        async with sem:
            try:
                raw_output, latency_ms = await _call_with_retry(
                    provider,
                    task,
                    max_retries=cfg.max_retries,
                    base_backoff_s=cfg.base_backoff_s,
                )
                base_grade = grade_response(task, raw_output)
            except Exception as exc:
                raw_output = f"PROVIDER_ERROR: {exc}"
                latency_ms = 0.0
                base_grade = TaskGrade(
                    task_id=task.id,
                    category=task.category,
                    difficulty=task.difficulty,
                    passed=False,
                    score=0.0,
                    failure_mode=FailureMode.FORMAT_VIOLATION,
                    expected_value=task.expected_value,
                    notes=f"Provider call failed after retries: {exc}",
                )

            p_tok = _estimate_tokens(task.prompt)
            c_tok = _estimate_tokens(raw_output)
            cost = (
                (p_tok / 1000.0) * cfg.price_per_1k_prompt_usd
                + (c_tok / 1000.0) * cfg.price_per_1k_completion_usd
            )
            grade = base_grade.model_copy(
                update={
                    "trial": trial,
                    "latency_ms": round(latency_ms, 2),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "cost_usd": round(cost, 8),
                }
            )
            if store is not None:
                async with store_lock:
                    store.save_result(
                        run_id=cfg.run_id,
                        provider_name=provider.name,
                        task_id=task.id,
                        trial=trial,
                        raw_output=raw_output,
                        grade=grade,
                    )
            return grade

    try:
        coros = [_run_one(task, trial) for task in tasks for trial in range(cfg.k)]
        grades = list(await asyncio.gather(*coros))
    finally:
        if store is not None:
            store.close()

    by_task: dict[str, list[TaskGrade]] = defaultdict(list)
    cat_passed: dict[str, int] = defaultdict(int)
    cat_total: dict[str, int] = defaultdict(int)
    failure_counts: dict[str, int] = {
        mode.value: 0 for mode in FailureMode if mode != FailureMode.NONE
    }

    for g in grades:
        by_task[g.task_id].append(g)
        cat_total[g.category] += 1
        if g.passed:
            cat_passed[g.category] += 1
        elif g.failure_mode != FailureMode.NONE:
            failure_counts[g.failure_mode.value] += 1

    task_stats: list[TaskTrialStats] = []
    for task in tasks:
        t_grades = by_task[task.id]
        n = len(t_grades)
        c = sum(1 for g in t_grades if g.passed)
        task_stats.append(
            TaskTrialStats(
                task_id=task.id,
                category=task.category,
                n_trials=n,
                passed_trials=c,
                pass_at_1=round(pass_at_k(n, c, 1), 4),
                pass_at_k=round(pass_at_k(n, c, min(cfg.k, n)), 4),
                pass_pow_k=round(pass_pow_k(n, c, min(cfg.k, n)), 4),
            )
        )

    total_trials = len(grades)
    total_passed = sum(1 for g in grades if g.passed)
    ci_lo, ci_hi = wilson_score_interval(total_passed, total_trials)
    latencies = [g.latency_ms for g in grades if g.latency_ms is not None]
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p95_lat = _percentile(latencies, 95.0)
    total_cost = sum(g.cost_usd for g in grades)
    cost_1k = (total_cost / total_trials) * 1000.0 if total_trials else 0.0

    return MultiTrialSummary(
        run_id=cfg.run_id,
        provider_name=provider.name,
        k=cfg.k,
        total_tasks=len(tasks),
        total_trials=total_trials,
        pass_at_1=round(sum(ts.pass_at_1 for ts in task_stats) / len(task_stats), 4),
        pass_at_k=round(sum(ts.pass_at_k for ts in task_stats) / len(task_stats), 4),
        pass_pow_k=round(sum(ts.pass_pow_k for ts in task_stats) / len(task_stats), 4),
        mean_score=round(sum(g.score for g in grades) / total_trials, 4),
        wilson_ci_low=round(ci_lo, 4),
        wilson_ci_high=round(ci_hi, 4),
        mean_latency_ms=round(mean_lat, 2),
        p95_latency_ms=round(p95_lat, 2),
        total_cost_usd=round(total_cost, 6),
        cost_per_1k_tasks_usd=round(cost_1k, 4),
        resumed_from_cache=resumed_count,
        category_accuracy={
            cat: round(cat_passed[cat] / count, 4) for cat, count in sorted(cat_total.items())
        },
        failure_counts=failure_counts,
        task_stats=task_stats,
        grades=grades,
    )


def render_advanced_markdown_report(
    summaries: Sequence[MultiTrialSummary],
    comparisons: Sequence[ComparisonStats] = (),
) -> str:
    """Render leaderboard with pass@k, pass^k, Wilson CI, latency, cost, and significance tests."""
    lines = [
        "# Financial LLM RLVR Benchmark Report (v0.2)",
        "",
        "## Reliability, Consistency & Cost Frontier",
        "",
        (
            "| Model | k | pass@1 | pass@k | pass^k | 95% Wilson CI | "
            "Latency (mean/P95) | Cost/1k | Format | Unit | Sign | Arith | Rubric |"
        ),
        (
            "| :--- | :---: | :---: | :---: | :---: | :---: | "
            ":---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        ),
    ]
    for s in summaries:
        fc = s.failure_counts
        ci_str = f"[{s.wilson_ci_low:.1%}, {s.wilson_ci_high:.1%}]"
        lat_str = f"{s.mean_latency_ms:.1f} / {s.p95_latency_ms:.1f} ms"
        lines.append(
            f"| `{s.provider_name}` | {s.k} | {s.pass_at_1:.1%} | {s.pass_at_k:.1%} | "
            f"{s.pass_pow_k:.1%} | {ci_str} | {lat_str} | ${s.cost_per_1k_tasks_usd:.3f} | "
            f"{fc.get('format_violation', 0)} | {fc.get('unit_mismatch', 0)} | "
            f"{fc.get('sign_error', 0)} | {fc.get('arithmetic_error', 0)} | "
            f"{fc.get('constraint_violation', 0)} |"
        )

    if comparisons:
        lines.extend(
            [
                "",
                "## Pairwise Statistical Significance (McNemar & Paired Bootstrap)",
                "",
                (
                    "| Baseline (A) | Candidate (B) | Δ Acc (B−A) | "
                    "95% Bootstrap CI | A/B Discordant | McNemar p | Verdict |"
                ),
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for c in comparisons:
            verdict = "SIGNIFICANT" if c.significant else "not sig."
            lines.append(
                f"| `{c.model_a}` | `{c.model_b}` | {c.delta_accuracy:+.1%} | "
                f"[{c.bootstrap_ci_low:+.1%}, {c.bootstrap_ci_high:+.1%}] | "
                f"{c.a_only_wins} / {c.b_only_wins} | {c.mcnemar_p_value:.4f} | {verdict} |"
            )

    lines.append("")
    return "\n".join(lines)
