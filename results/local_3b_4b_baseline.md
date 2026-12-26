# Local Small-Model Baseline (Ollama 3B-4B, Partial Checkpoint)

Evaluated on `datasets/fin_tasks_105.jsonl` (zero tool use / no calculator). Overlapping tasks across both models: **55**.

## Overall & Format Compliance

| Model | Evaluated | Exact Pass | Pass Rate | JSON Compliance | Top Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `ollama/gemma3:4b` | 55/105 | 4 | 7.3% | 100.0% | `arithmetic_error` (51) |
| `ollama/llama3.2:3b` | 104/105 | 2 | 1.9% | 97.1% | `arithmetic_error` (96) |

## Head-to-Head on Overlapping 55 Tasks

| Model | Pass Rate | `arithmetic_error` | `unit_mismatch` | `sign_error` | `format_violation` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ollama/gemma3:4b` | 7.3% (4/55) | 51 | 0 | 0 | 0 |
| `ollama/llama3.2:3b` | 0.0% (0/55) | 52 | 3 | 0 | 0 |

## Overlapping Tasks by Domain

| Domain | Tasks | `ollama/gemma3:4b` | `ollama/llama3.2:3b` |
| :--- | :---: | :---: | :---: |
| `corporate_finance` | 15 | 2/15 (13%) | 0/15 (0%) |
| `dcf_valuation` | 11 | 0/11 (0%) | 0/11 (0%) |
| `derivatives` | 1 | 1/1 (100%) | 0/1 (0%) |
| `fixed_income` | 14 | 0/14 (0%) | 0/14 (0%) |
| `residual_income` | 14 | 1/14 (7%) | 0/14 (0%) |
