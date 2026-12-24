"""Statistical evaluation metrics: pass@k, pass^k, Wilson CI, McNemar, and paired bootstrap."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from fin_llm_eval.schema import ComparisonStats, EvalSummary, MultiTrialSummary


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased estimator of pass@k: 1 - C(n - c, k) / C(n, k)."""
    if n < 1 or k < 1 or k > n:
        raise ValueError("Require 1 <= k <= n for pass@k.")
    if c < 0 or c > n:
        raise ValueError("Require 0 <= c <= n for pass@k.")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Exact probability that k sampled trials all succeed: C(c, k) / C(n, k)."""
    if n < 1 or k < 1 or k > n:
        raise ValueError("Require 1 <= k <= n for pass^k.")
    if c < 0 or c > n:
        raise ValueError("Require 0 <= c <= n for pass^k.")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def wilson_score_interval(
    passed: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute two-sided Wilson score confidence interval for a binomial proportion."""
    if total < 1:
        raise ValueError("total must be >= 1.")
    if passed < 0 or passed > total:
        raise ValueError("passed must lie in [0, total].")

    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def mcnemar_test(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
) -> tuple[int, int, float, float]:
    """Run paired McNemar test on binary outcomes.

    Returns (a_only_wins, b_only_wins, statistic, two_sided_p_value).
    Uses exact two-sided binomial p-value for small discordant counts (b + c < 25)
    and Edwards continuity-corrected chi-squared test otherwise.
    """
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Outcome sequences must have identical length.")
    if not outcomes_a:
        raise ValueError("Outcome sequences must be non-empty.")

    a_only = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if not a and b)
    discordant = a_only + b_only

    if discordant == 0:
        return (0, 0, 0.0, 1.0)

    stat = ((abs(a_only - b_only) - 1.0) ** 2) / discordant if abs(a_only - b_only) >= 1 else 0.0

    if discordant < 25:
        k_min = min(a_only, b_only)
        tail = sum(math.comb(discordant, i) for i in range(k_min + 1)) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    else:
        p_value = float(math.erfc(math.sqrt(stat / 2.0)))

    return (a_only, b_only, stat, p_value)


def paired_bootstrap_ci(
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
    *,
    n_resamples: int = 2_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap confidence interval for accuracy_b - accuracy_a."""
    n = len(outcomes_a)
    if n != len(outcomes_b):
        raise ValueError("Outcome sequences must have identical length.")
    if n < 1:
        raise ValueError("Outcome sequences must be non-empty.")
    if n_resamples < 50:
        raise ValueError("n_resamples must be at least 50.")

    diffs = [
        (1.0 if b else 0.0) - (1.0 if a else 0.0)
        for a, b in zip(outcomes_a, outcomes_b, strict=True)
    ]
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_means.append(sample_sum / n)

    boot_means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_resamples - 1))))
    return (boot_means[lo_idx], boot_means[hi_idx])


def _extract_task_pass_map(summary: EvalSummary | MultiTrialSummary) -> dict[str, bool]:
    if isinstance(summary, EvalSummary):
        return {g.task_id: g.passed for g in summary.grades}
    # For multi-trial summaries, compare pass@1 majority / trial 0 paired deterministically
    trial0 = {g.task_id: g.passed for g in summary.grades if g.trial == 0}
    if trial0:
        return trial0
    return {ts.task_id: ts.pass_at_1 >= 0.5 for ts in summary.task_stats}


def compare_models(
    summary_a: EvalSummary | MultiTrialSummary,
    summary_b: EvalSummary | MultiTrialSummary,
    *,
    n_resamples: int = 2_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ComparisonStats:
    """Statistically compare Model B against baseline Model A across shared tasks."""
    map_a = _extract_task_pass_map(summary_a)
    map_b = _extract_task_pass_map(summary_b)
    shared = sorted(set(map_a).intersection(map_b))
    if not shared:
        raise ValueError("No overlapping task IDs between the two summaries.")

    out_a = [map_a[tid] for tid in shared]
    out_b = [map_b[tid] for tid in shared]

    acc_a = sum(out_a) / len(shared)
    acc_b = sum(out_b) / len(shared)
    a_only, b_only, stat, p_val = mcnemar_test(out_a, out_b)
    ci_lo, ci_hi = paired_bootstrap_ci(
        out_a, out_b, n_resamples=n_resamples, alpha=alpha, seed=seed
    )

    return ComparisonStats(
        model_a=summary_a.provider_name,
        model_b=summary_b.provider_name,
        n_paired_tasks=len(shared),
        accuracy_a=round(acc_a, 4),
        accuracy_b=round(acc_b, 4),
        delta_accuracy=round(acc_b - acc_a, 4),
        bootstrap_ci_low=round(ci_lo, 4),
        bootstrap_ci_high=round(ci_hi, 4),
        a_only_wins=a_only,
        b_only_wins=b_only,
        mcnemar_stat=round(stat, 4),
        mcnemar_p_value=round(p_val, 4),
        significant=p_val < alpha,
    )
