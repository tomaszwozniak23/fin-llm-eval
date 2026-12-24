from __future__ import annotations

from pathlib import Path

from fin_llm_eval import (
    MockProvider,
    evaluate_provider,
    generate_metamorphic_suite,
    load_tasks,
    save_tasks_jsonl,
)
from fin_llm_eval.cli import main


def test_metamorphic_generator_is_reproducible_and_separates_mock_profiles(tmp_path: Path) -> None:
    suite_a = generate_metamorphic_suite(n_per_template=3, seed=123)
    suite_b = generate_metamorphic_suite(n_per_template=3, seed=123)
    suite_c = generate_metamorphic_suite(n_per_template=3, seed=999)

    assert len(suite_a) == 15
    assert [t.expected_value for t in suite_a] == [t.expected_value for t in suite_b]
    assert [t.expected_value for t in suite_a] != [t.expected_value for t in suite_c]

    out_jsonl = tmp_path / "meta.jsonl"
    save_tasks_jsonl(suite_a, out_jsonl)
    reloaded = load_tasks(out_jsonl)
    assert len(reloaded) == 15

    perfect = evaluate_provider(MockProvider(reloaded, profile="perfect"), reloaded)
    strong = evaluate_provider(MockProvider(reloaded, profile="strong"), reloaded)
    weak = evaluate_provider(MockProvider(reloaded, profile="weak"), reloaded)
    assert perfect.accuracy == 1.0
    assert strong.accuracy > weak.accuracy

    cli_out = tmp_path / "cli_meta.jsonl"
    assert main(["generate", "--n-per-template", "2", "--seed", "7", "--output", str(cli_out)]) == 0
    assert len(load_tasks(cli_out)) == 10
