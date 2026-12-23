# Financial LLM Benchmark Report

## Overall Accuracy & Failure-Mode Breakdown

| Model | Pass | Accuracy | Mean Score | Format | Unit | Sign | Arithmetic | Rubric |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mock-weak` | 4/15 | 26.7% | 0.27 | 1 | 3 | 2 | 5 | 0 |
| `mock-mid` | 9/15 | 60.0% | 0.63 | 0 | 2 | 1 | 2 | 1 |
| `mock-strong` | 13/15 | 86.7% | 0.87 | 0 | 1 | 0 | 1 | 0 |

## Accuracy by Domain Category

| Model | accounting | corporate_finance | derivatives_fx | fixed_income | quant_risk |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mock-weak` | 0% | 0% | 50% | 50% | 50% |
| `mock-mid` | 67% | 50% | 50% | 100% | 50% |
| `mock-strong` | 100% | 50% | 100% | 100% | 100% |
