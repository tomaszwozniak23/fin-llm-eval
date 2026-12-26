from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

from fin_llm_eval import (
    AsyncEvalConfig,
    EvalTask,
    MockProvider,
    cluster_bootstrap_ci,
    compare_models,
    evaluate_provider,
    evaluate_provider_async,
    load_tasks,
    mcnemar_test,
    paired_bootstrap_ci,
    paired_permutation_p_value,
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


def test_wilson_cluster_bootstrap_mcnemar_and_permutation() -> None:
    lo, hi = wilson_score_interval(8, 10)
    assert 0.45 < lo < 0.80 < hi < 0.98

    c_lo, c_hi = cluster_bootstrap_ci([1.0] * 8 + [0.0] * 2, n_resamples=1_000, seed=42)
    assert 0.40 <= c_lo < 0.80 < c_hi <= 1.0

    out_a = [True] * 8 + [False] * 12
    out_b = [True] * 20
    a_only, b_only, _stat, p_val = mcnemar_test(out_a, out_b)
    assert (a_only, b_only) == (0, 12)
    assert p_val < 0.001

    ci_lo, ci_hi = paired_bootstrap_ci(out_a, out_b, n_resamples=1_000, seed=42)
    assert ci_lo >= 0.35 and ci_hi <= 1.0

    perm_p = paired_permutation_p_value([0.25] * 10, [1.0] * 10)
    assert perm_p < 0.005


def test_compare_models_uses_all_trials_not_only_trial_zero() -> None:
    tasks = load_tasks(Path("datasets/fin_tasks.jsonl"))[:10]

    class _TrialDependentProvider:
        def __init__(self, name: str, pass_after_trial0: bool) -> None:
            self.name = name
            self._by_id = {t.id: t for t in tasks}
            self._pass_after = pass_after_trial0

        def generate(
            self,
            prompt: str,
            task_id: str,
            *,
            temperature: float = 0.0,
            seed: int | None = None,
        ) -> str:
            del prompt, temperature
            task = self._by_id[task_id]
            concepts = " ".join(g[0] for g in task.concept_groups)
            good = json.dumps(
                {"reasoning": f"Used {concepts}.", "final_answer": task.expected_value}
            )
            bad = json.dumps(
                {"reasoning": "wrong", "final_answer": task.expected_value * 3.0 + 7.0}
            )
            # Both models pass trial 0 (seed == 42); they diverge on trials 1..3
            if seed == 42:
                return good
            return good if self._pass_after else bad

    cfg = AsyncEvalConfig(k=4, base_seed=42, temperature=0.7, max_concurrency=4)
    sum_a = asyncio.run(evaluate_provider_async(_TrialDependentProvider("m-a", False), tasks, cfg))
    sum_b = asyncio.run(evaluate_provider_async(_TrialDependentProvider("m-b", True), tasks, cfg))

    cmp_res = compare_models(sum_a, sum_b, n_resamples=1_000, seed=42)
    assert cmp_res.test_method == "paired_permutation"
    assert math.isclose(cmp_res.accuracy_a, 0.25, abs_tol=1e-4)
    assert math.isclose(cmp_res.accuracy_b, 1.0, abs_tol=1e-4)
    assert math.isclose(cmp_res.delta_accuracy, 0.75, abs_tol=1e-4)
    assert cmp_res.significant is True


def test_compare_models_on_builtin_dataset() -> None:
    tasks: list[EvalTask] = load_tasks(Path("datasets/fin_tasks.jsonl"))
    weak = evaluate_provider(MockProvider(tasks, profile="weak"), tasks)
    strong = evaluate_provider(MockProvider(tasks, profile="strong"), tasks)

    cmp_res = compare_models(weak, strong, n_resamples=1_000, seed=7)
    assert cmp_res.test_method == "mcnemar"
    assert cmp_res.n_paired_tasks == len(tasks)
    assert cmp_res.delta_accuracy > 0.40
    assert cmp_res.significant is True
    assert cmp_res.bootstrap_ci_low > 0.0
