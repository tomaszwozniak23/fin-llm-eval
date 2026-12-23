# fin-llm-eval

![Python](https://img.shields.io/badge/Python-3.11%2B-111111?style=flat-square)
![Quality](https://img.shields.io/badge/Quality-Pytest%20%7C%20Mypy%20Strict%20%7C%20Ruff-111111?style=flat-square)
![Schema](https://img.shields.io/badge/Validation-Pydantic%20v2-111111?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-111111?style=flat-square)

Deterministic **RLVR (Reinforcement Learning with Verifiable Rewards)** evaluation harness and failure-mode grader for testing LLMs on adversarial quantitative finance tasks.

## Why This Exists

Standard LLM-as-a-Judge setups frequently miss subtle financial errors: confusing billions with millions, flipping working-capital cash flow signs, applying markup formulas instead of gross margin, or omitting tax shields. `fin-llm-eval` replaces subjective judging with **strict Pydantic schemas**, **tolerance-aware numeric verifiers**, **synonym-group reasoning rubrics**, and **automated error taxonomy classification**.

## Architecture

```mermaid
flowchart LR
    D[datasets/fin_tasks.jsonl] --> R[runner.py]
    P[Providers: Ollama / OpenAI / Mock] --> R
    R --> G[graders.py]
    G --> C1[JSON Schema Check]
    G --> C2[Tolerance & Scale Verifier]
    G --> C3[Rubric Concept Groups]
    C1 & C2 & C3 --> T[Failure-Mode Taxonomy]
    T --> M[results/benchmark_summary.md]
```

## Failure-Mode Taxonomy

| Failure Mode | Trigger Condition |
| :--- | :--- |
| `format_violation` | Unparseable JSON, missing `final_answer`, or non-finite numeric output. |
| `unit_mismatch` | Output is off by an exact decimal/unit factor (`100x`, `1000x`, `1e6`, etc.). |
| `sign_error` | Exact magnitude match with inverted positive/negative sign. |
| `arithmetic_error` | Finite numeric answer outside `rel_tol` and `abs_tol` thresholds. |
| `constraint_violation` | Numeric answer passed, but required domain rubric concepts were omitted from reasoning. |

## Dataset Coverage (`datasets/fin_tasks.jsonl`)

15 adversarial, analytically verified tasks across 5 domains:
- **Corporate Finance** — Enterprise Value (cash & minority interest), after-tax WACC, Gordon Growth unit-scale trap, Treasury Stock Method diluted EPS.
- **Accounting** — FCFF working-capital sign trap, gross margin vs. markup, tax-shielded inventory write-downs.
- **Quant & Risk** — Compounded volatility drag, $\sqrt{12}$ Sharpe annualization, negative-correlation 2-asset volatility, drawdown recovery asymmetry.
- **Fixed Income** — Duration + convexity price approximation, semi-annual zero-coupon discounting.
- **Derivatives & FX** — Unhedged cross-currency equity return, discrete put-call parity.

## Quickstart

```bash
git clone [https://github.com/tomaszwozniak23/fin-llm-eval.git](https://github.com/tomaszwozniak23/fin-llm-eval.git)
cd fin-llm-eval
python -m venv .venv
pip install -e ".[dev]"

# Generate offline baseline comparison report (zero API cost)
fin-eval compare --output results/benchmark_summary.md

# Run against a local Ollama model
fin-eval run --provider ollama --model qwen3:4b

# Compare multiple local Ollama models
fin-eval compare --ollama-models qwen3:4b llama3.1:8b --output results/benchmark_summary.md
```

## Quality Checks

```bash
ruff check src tests
mypy src
pytest -v
```
