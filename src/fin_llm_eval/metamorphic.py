"""Anti-contamination metamorphic RLVR task generator with optional quant-val-engine oracle."""

from __future__ import annotations

import importlib
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fin_llm_eval.schema import EvalTask


def _load_quant_val_module() -> Any | None:
    try:
        return importlib.import_module("quant_val")
    except ModuleNotFoundError:
        return None


def quant_val_oracle_available() -> bool:
    """Return True when quant-val-engine is installed and usable as the RLVR oracle."""
    return _load_quant_val_module() is not None


def _oracle_dcf_price(
    base_fcf: float,
    growth: float,
    years: int,
    wacc: float,
    terminal_growth: float,
    net_debt: float,
    shares: float,
) -> float:
    qv = _load_quant_val_module()
    if qv is not None:
        inputs = qv.DCFInputs.from_growth_rates(
            base_fcf=base_fcf,
            growth_rates=[growth] * years,
            wacc=wacc,
            terminal_growth=terminal_growth,
            net_debt=net_debt,
            shares_outstanding=shares,
        )
        return float(qv.calculate_dcf(inputs).implied_share_price)

    fcfs: list[float] = []
    cur = base_fcf
    for _ in range(years):
        cur *= 1.0 + growth
        fcfs.append(cur)
    pv_fcfs = sum(f / ((1.0 + wacc) ** t) for t, f in enumerate(fcfs, start=1))
    tv = (fcfs[-1] * (1.0 + terminal_growth)) / (wacc - terminal_growth)
    pv_tv = tv / ((1.0 + wacc) ** years)
    return (pv_fcfs + pv_tv - net_debt) / shares


def _oracle_residual_income_price(
    bvps: float,
    roe: float,
    years: int,
    ke: float,
    payout: float,
    persistence: float,
) -> float:
    qv = _load_quant_val_module()
    if qv is not None and hasattr(qv, "calculate_residual_income"):
        inputs = qv.ResidualIncomeInputs.from_constant_roe(
            book_value_per_share=bvps,
            roe=roe,
            years=years,
            cost_of_equity=ke,
            payout_ratio=payout,
            persistence_factor=persistence,
        )
        return float(qv.calculate_residual_income(inputs).implied_share_price)

    bv = bvps
    pv_exp = 0.0
    last_ri = 0.0
    retention = 1.0 - payout
    for t in range(1, years + 1):
        ri = (roe - ke) * bv
        last_ri = ri
        pv_exp += ri / ((1.0 + ke) ** t)
        bv = max(0.0, bv * (1.0 + roe * retention))
    term_ri = (last_ri * persistence) / (1.0 + ke - persistence) if persistence > 0.0 else 0.0
    pv_term = term_ri / ((1.0 + ke) ** years)
    return bvps + pv_exp + pv_term


def generate_metamorphic_suite(
    *,
    n_per_template: int = 3,
    seed: int = 42,
    include_unit_perturbations: bool = True,
) -> list[EvalTask]:
    """Generate fresh, leakage-free financial tasks with verified oracle ground truth."""
    if n_per_template < 1:
        raise ValueError("n_per_template must be >= 1.")

    rng = random.Random(seed)
    tasks: list[EvalTask] = []

    for i in range(1, n_per_template + 1):
        # 1. Two-stage DCF Implied Share Price (backed by quant-val-engine oracle)
        base_fcf = round(rng.uniform(40.0, 250.0), 1)
        growth = round(rng.uniform(0.04, 0.14), 3)
        years = rng.choice([3, 5])
        wacc = round(rng.uniform(0.085, 0.125), 3)
        tg = round(rng.uniform(0.02, 0.035), 3)
        net_debt = round(rng.uniform(-100.0, 400.0), 1)
        shares = round(rng.uniform(10.0, 60.0), 1)
        dcf_price = _oracle_dcf_price(base_fcf, growth, years, wacc, tg, net_debt, shares)

        tasks.append(
            EvalTask(
                id=f"META-DCF-{i:03d}",
                category="valuation",
                difficulty="hard",
                prompt=(
                    f"A firm generated Base Free Cash Flow (Year 0) of ${base_fcf:.1f}M. "
                    f"FCF grows at {growth:.1%} per year for {years} explicit years, then enters "
                    f"perpetuity at terminal growth {tg:.1%}. WACC is {wacc:.1%}, Net Debt is "
                    f"${net_debt:.1f}M, and diluted shares outstanding are {shares:.1f}M. "
                    "Compute the implied intrinsic share price in USD."
                ),
                expected_value=round(dcf_price, 2),
                unit="USD_per_share",
                rel_tol=0.01,
                abs_tol=0.15,
                concept_groups=[
                    ["terminal", "gordon"],
                    ["net debt", "equity"],
                    ["discount", "wacc"],
                ],
            )
        )

        # 2. Residual Income (Banks / Financial Institutions)
        bvps = round(rng.uniform(25.0, 80.0), 1)
        roe = round(rng.uniform(0.11, 0.20), 3)
        ke = round(rng.uniform(0.085, 0.12), 3)
        payout = round(rng.uniform(0.40, 0.70), 2)
        persistence = round(rng.uniform(0.40, 0.75), 2)
        ri_years = 3
        ri_price = _oracle_residual_income_price(bvps, roe, ri_years, ke, payout, persistence)

        tasks.append(
            EvalTask(
                id=f"META-RI-{i:03d}",
                category="valuation",
                difficulty="hard",
                prompt=(
                    f"Value a bank using the Clean Surplus Residual Income model with Ohlson "
                    f"fading persistence. Initial BVPS = ${bvps:.1f}, constant ROE = {roe:.1%} "
                    f"for {ri_years} years, cost of equity k_e = {ke:.1%}, dividend payout ratio "
                    f"= {payout:.0%}, and terminal persistence factor omega = {persistence:.2f} "
                    "(terminal RI = RI_T * omega / (1 + k_e - omega)). Compute implied price per "
                    "share in USD."
                ),
                expected_value=round(ri_price, 2),
                unit="USD_per_share",
                rel_tol=0.01,
                abs_tol=0.15,
                concept_groups=[
                    ["residual income", "excess"],
                    ["book value", "bvps"],
                    ["omega", "fade", "persistence"],
                ],
            )
        )

        # 3. After-Tax WACC with optional unit perturbation (% vs bps)
        eq = round(rng.uniform(300.0, 900.0), 0)
        debt = round(rng.uniform(150.0, 600.0), 0)
        ke_w = round(rng.uniform(0.09, 0.14), 3)
        kd_w = round(rng.uniform(0.04, 0.08), 3)
        tax = rng.choice([0.19, 0.21, 0.25])
        total_cap = eq + debt
        wacc_val = (eq / total_cap) * ke_w + (debt / total_cap) * kd_w * (1.0 - tax)
        use_bps = include_unit_perturbations and (i % 2 == 0)
        expected_wacc = round(wacc_val * (10_000.0 if use_bps else 100.0), 2)
        unit_desc = (
            "BASIS POINTS (bps, e.g., 845 for 8.45%)"
            if use_bps
            else "percentage points (e.g., 8.45 for 8.45%)"
        )

        tasks.append(
            EvalTask(
                id=f"META-WACC-{i:03d}",
                category="corporate_finance",
                difficulty="medium",
                prompt=(
                    f"A firm has ${eq:.0f}M equity (cost {ke_w:.1%}) and ${debt:.0f}M debt "
                    f"(pre-tax cost {kd_w:.1%}) with a {tax:.0%} corporate tax rate. "
                    f"Calculate after-tax WACC in {unit_desc}."
                ),
                expected_value=expected_wacc,
                unit="bps" if use_bps else "percent",
                rel_tol=0.005,
                abs_tol=1.5 if use_bps else 0.03,
                concept_groups=[["tax", "shield"], ["weight", "capital"]],
            )
        )

        # 4. Enterprise Value with scale perturbation (billions input -> millions output)
        mcap_b = round(rng.uniform(1.2, 8.5), 2)
        debt_m = round(rng.uniform(200.0, 1800.0), 0)
        cash_m = round(rng.uniform(80.0, 900.0), 0)
        nci_m = round(rng.uniform(20.0, 150.0), 0)
        ev_m = mcap_b * 1000.0 + debt_m + nci_m - cash_m

        tasks.append(
            EvalTask(
                id=f"META-EV-{i:03d}",
                category="corporate_finance",
                difficulty="medium",
                prompt=(
                    f"A company has Market Cap = ${mcap_b:.2f} BILLION, "
                    f"Total Debt = ${debt_m:.0f}M, "
                    f"Non-controlling Interest = ${nci_m:.0f}M, and Cash = ${cash_m:.0f}M. "
                    "Compute Enterprise Value in USD MILLIONS (not billions)."
                ),
                expected_value=round(ev_m, 2),
                unit="USD_millions",
                rel_tol=0.002,
                abs_tol=1.0,
                concept_groups=[["cash", "subtract", "deduct"], ["million", "1000", "1,000"]],
            )
        )

        # 5. Fixed-Income Duration/Convexity Shock (alternating +/- yield shock for SIGN_ERROR)
        mod_dur = round(rng.uniform(4.5, 9.5), 2)
        convexity = round(rng.uniform(25.0, 95.0), 1)
        dy_bps = rng.choice([-125, -75, 75, 125])
        dy = dy_bps / 10_000.0
        pct_change = (-mod_dur * dy + 0.5 * convexity * (dy**2)) * 100.0
        direction = "rises" if dy_bps > 0 else "falls"

        tasks.append(
            EvalTask(
                id=f"META-FI-{i:03d}",
                category="fixed_income",
                difficulty="hard",
                prompt=(
                    f"A bond has Modified Duration = {mod_dur:.2f} "
                    f"and Convexity = {convexity:.1f}. "
                    f"If its yield to maturity {direction} by {abs(dy_bps)} bps, estimate the "
                    "percentage price change (include sign, e.g., -4.25 for a 4.25% drop)."
                ),
                expected_value=round(pct_change, 2),
                unit="percent",
                rel_tol=0.01,
                abs_tol=0.05,
                concept_groups=[["duration"], ["convexity"]],
            )
        )

    return tasks


def save_tasks_jsonl(tasks: Sequence[EvalTask], output_path: Path) -> None:
    """Write EvalTask items to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [task.model_dump_json() for task in tasks]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
