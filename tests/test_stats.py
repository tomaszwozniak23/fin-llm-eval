from __future__ import annotations

import math
from pathlib import Path

from fin_llm_eval import (
    MockProvider,
    compare_models,
    evaluate_provider,
    load_tasks,
    mcnemar_test,
    paired_bootstrap_ci,
    pass_at_k,
    pass_pow_k,
    wilson_score_interval,
)


def test_pass_at_k_and_pass_pow_k_exact_identities() -> None:
    assert math.isclose(pass_at_k(5, 0, 3), 0.0)
    assert math.isclose(pass_at_k(5, 5, 3), 1.0)
    assert math.isclose(pass_at_k(4, 2, 2), 1.0 - (1.0 / 6.0))

    assert math.isclose(pass_pow_k(5, 5, 3), 1.0)
    assert math.isclose(pass_pow_k(5, 2, 3), 0.0)
    assert math.isclose(pass_pow_k(4, 3, 2), 0.5)
    assert pass_at_k(5, 3, 3) > pass_pow_k(5, 3, 3)


def test_wilson_mcnemar_and_paired_bootstrap_significance() -> None:
    lo, hi = wilson_score_interval(8, 10)
    assert 0.45 < lo < 0.80 < hi < 0.98

    # Strong clear improvement: B solves 12 tasks A missed, A solves 0 tasks B missed
    out_a = [True] * 8 + [False] * 12
    out_b = [True] * 20
    a_only, b_only, _stat, p_val = mcnemar_test(out_a, out_b)
    assert (a_only, b_only) == (0, 12)
    assert p_val < 0.001

    ci_lo, ci_hi = paired_bootstrap_ci(out_a, out_b, n_resamples=1_000, seed=42)
    assert ci_lo >= 0.35 and ci_hi <= 1.0


def test_compare_models_on_builtin_dataset() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))
    weak = evaluate_provider(MockProvider(tasks, profile="weak"), tasks)
    strong = evaluate_provider(MockProvider(tasks, profile="strong"), tasks)

    cmp_res = compare_models(weak, strong, n_resamples=1_000, seed=7)
    assert cmp_res.n_paired_tasks == len(tasks)
    assert cmp_res.delta_accuracy > 0.40
    assert cmp_res.significant is True
    assert cmp_res.bootstrap_ci_low > 0.0
