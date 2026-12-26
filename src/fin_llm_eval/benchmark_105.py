"""Deterministic 105-task multi-domain financial RLVR benchmark generator (7 domains x 15 tasks).

Uses pure mathematical ground-truth verification (final answer + verifiable intermediate steps)
rather than brittle English keyword matching.
"""

from __future__ import annotations

import math
import random
from typing import Literal

from fin_llm_eval.metamorphic import _oracle_dcf_price, _oracle_residual_income_price
from fin_llm_eval.schema import EvalTask


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bsm_price(
    spot: float,
    strike: float,
    years: float,
    rate: float,
    div: float,
    vol: float,
    is_call: bool,
) -> tuple[float, float, float]:
    sqrt_t = math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate - div + 0.5 * vol * vol) * years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_q = math.exp(-div * years)
    disc_r = math.exp(-rate * years)
    if is_call:
        px = spot * disc_q * _norm_cdf(d1) - strike * disc_r * _norm_cdf(d2)
    else:
        px = strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)
    return px, d1, d2


def _diff_for_index(idx: int) -> Literal["easy", "medium", "hard"]:
    if idx <= 5:
        return "easy"
    if idx <= 10:
        return "medium"
    return "hard"


def build_benchmark_105(seed: int = 2026) -> list[EvalTask]:
    """Generate a reproducible 105-task financial reasoning benchmark across 7 domains."""
    rng = random.Random(seed)
    tasks: list[EvalTask] = []

    # 1. Corporate Finance (15 tasks: EV unit traps, After-Tax WACC %/bps, Hamada Beta)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        if i <= 5:
            mcap_b = round(rng.uniform(1.1, 9.5), 2)
            debt_m = round(rng.uniform(150.0, 2200.0), 0)
            nci_m = round(rng.uniform(0.0, 200.0), 0)
            cash_m = round(rng.uniform(50.0, 950.0), 0)
            mcap_m = mcap_b * 1000.0
            ev_m = mcap_m + debt_m + nci_m - cash_m
            tasks.append(
                EvalTask(
                    id=f"CF-{i:03d}",
                    category="corporate_finance",
                    difficulty=diff,
                    prompt=(
                        f"A firm has Market Cap = ${mcap_b:.2f} BILLION, Total Debt = "
                        f"${debt_m:.0f}M, Non-controlling Interest = ${nci_m:.0f}M, and Cash = "
                        f"${cash_m:.0f}M. Compute Enterprise Value in USD MILLIONS."
                    ),
                    expected_value=round(ev_m, 2),
                    unit="USD_millions",
                    rel_tol=0.002,
                    abs_tol=1.0,
                    expected_steps={"market_cap_m": round(mcap_m, 2)},
                )
            )
        elif i <= 10:
            eq = round(rng.uniform(250.0, 950.0), 0)
            debt = round(rng.uniform(100.0, 650.0), 0)
            ke = round(rng.uniform(0.085, 0.145), 3)
            kd = round(rng.uniform(0.04, 0.085), 3)
            tax = rng.choice([0.19, 0.21, 0.25])
            kd_after = kd * (1.0 - tax)
            wacc = (eq / (eq + debt)) * ke + (debt / (eq + debt)) * kd_after
            use_bps = i % 2 == 0
            expected = round(wacc * (10_000.0 if use_bps else 100.0), 2)
            unit_txt = "BASIS POINTS (bps)" if use_bps else "percentage points (e.g. 8.45)"
            tasks.append(
                EvalTask(
                    id=f"CF-{i:03d}",
                    category="corporate_finance",
                    difficulty=diff,
                    prompt=(
                        f"A company has ${eq:.0f}M equity (cost {ke:.1%}) and ${debt:.0f}M debt "
                        f"(pre-tax cost {kd:.1%}) with corporate tax rate {tax:.0%}. "
                        f"Calculate after-tax WACC in {unit_txt}."
                    ),
                    expected_value=expected,
                    unit="bps" if use_bps else "percent",
                    rel_tol=0.005,
                    abs_tol=1.5 if use_bps else 0.03,
                    expected_steps={"after_tax_kd_pct": round(kd_after * 100.0, 3)},
                )
            )
        else:
            beta_u = round(rng.uniform(0.65, 1.35), 2)
            d_to_e = round(rng.uniform(0.25, 1.60), 2)
            tax = rng.choice([0.19, 0.21, 0.25])
            rf = round(rng.uniform(0.035, 0.055), 3)
            erp = round(rng.uniform(0.045, 0.065), 3)
            beta_l = beta_u * (1.0 + (1.0 - tax) * d_to_e)
            ke_pct = (rf + beta_l * erp) * 100.0
            tasks.append(
                EvalTask(
                    id=f"CF-{i:03d}",
                    category="corporate_finance",
                    difficulty=diff,
                    prompt=(
                        f"Using the Hamada equation and CAPM: unlevered beta = {beta_u:.2f}, "
                        f"Debt/Equity = {d_to_e:.2f}, tax rate = {tax:.0%}, risk-free rate = "
                        f"{rf:.1%}, equity risk premium = {erp:.1%}. Compute levered cost of "
                        "equity in percentage points (e.g. 11.42 for 11.42%)."
                    ),
                    expected_value=round(ke_pct, 2),
                    unit="percent",
                    rel_tol=0.005,
                    abs_tol=0.04,
                    expected_steps={"levered_beta": round(beta_l, 4)},
                )
            )

    # 2. Equity Valuation — DCF (15 tasks backed by quant-val-engine oracle)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        years: float = 3 if i <= 5 else (4 if i <= 10 else 5)
        base_fcf = round(rng.uniform(50.0, 320.0), 1)
        growth = round(rng.uniform(0.04, 0.14), 3)
        wacc = round(rng.uniform(0.085, 0.125), 3)
        tg = round(rng.uniform(0.02, 0.035), 3)
        net_debt = round(rng.uniform(-150.0, 450.0), 1)
        shares = round(rng.uniform(10.0, 80.0), 1)
        price = _oracle_dcf_price(base_fcf, growth, int(years), wacc, tg, net_debt, shares)
        fcf_last = base_fcf * ((1.0 + growth) ** years)
        tv = (fcf_last * (1.0 + tg)) / (wacc - tg)
        tasks.append(
            EvalTask(
                id=f"DCF-{i:03d}",
                category="dcf_valuation",
                difficulty=diff,
                prompt=(
                    f"Base FCF (Year 0) is ${base_fcf:.1f}M, growing at {growth:.1%}/yr for "
                    f"{years} years, then perpetually at {tg:.1%}. WACC = {wacc:.1%}, Net Debt = "
                    f"${net_debt:.1f}M, shares = {shares:.1f}M. Compute implied share price in USD."
                ),
                expected_value=round(price, 2),
                unit="USD_per_share",
                rel_tol=0.01,
                abs_tol=0.15,
                expected_steps={"terminal_value": round(tv, 2)},
            )
        )

    # 3. Bank Valuation — Clean Surplus Residual Income (15 tasks)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        years = 2 if i <= 5 else (3 if i <= 10 else 4)
        bvps = round(rng.uniform(20.0, 90.0), 1)
        roe = round(rng.uniform(0.09, 0.21), 3)
        ke = round(rng.uniform(0.085, 0.125), 3)
        payout = round(rng.uniform(0.35, 0.80), 2)
        omega = 0.0 if i <= 3 else round(rng.uniform(0.35, 0.75), 2)
        ri_px = _oracle_residual_income_price(bvps, roe, years, ke, payout, omega)
        ri_y1 = (roe - ke) * bvps
        tasks.append(
            EvalTask(
                id=f"RI-{i:03d}",
                category="residual_income",
                difficulty=diff,
                prompt=(
                    f"Value a bank via Clean Surplus Residual Income with Ohlson persistence. "
                    f"Initial BVPS = ${bvps:.1f}, constant ROE = {roe:.1%} for {years} years, "
                    f"cost of equity k_e = {ke:.1%}, payout ratio = {payout:.0%}, terminal "
                    f"persistence omega = {omega:.2f} (TV_RI = RI_T*omega/(1+k_e-omega)). "
                    "Compute implied share price in USD."
                ),
                expected_value=round(ri_px, 2),
                unit="USD_per_share",
                rel_tol=0.01,
                abs_tol=0.15,
                expected_steps={"ri_year_1": round(ri_y1, 3)},
            )
        )

    # 4. Fixed Income (15 tasks: Duration/Convexity shock, Zero-Coupon/Coupon Bond, ModDur)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        if i <= 8:
            mod_dur = round(rng.uniform(3.5, 11.0), 2)
            conv = round(rng.uniform(18.0, 120.0), 1)
            dy_bps = rng.choice([-150, -100, -50, 50, 100, 150])
            dy = dy_bps / 10_000.0
            dur_eff = -mod_dur * dy * 100.0
            conv_eff = 0.5 * conv * (dy**2) * 100.0
            pct_chg = dur_eff + conv_eff
            direction = "rises" if dy_bps > 0 else "falls"
            tasks.append(
                EvalTask(
                    id=f"FI-{i:03d}",
                    category="fixed_income",
                    difficulty=diff,
                    prompt=(
                        f"A bond has Modified Duration = {mod_dur:.2f} and Convexity = "
                        f"{conv:.1f}. If YTM {direction} by {abs(dy_bps)} bps, compute the "
                        "estimated percentage price change (include sign, e.g. -5.12)."
                    ),
                    expected_value=round(pct_chg, 2),
                    unit="percent",
                    rel_tol=0.01,
                    abs_tol=0.05,
                    expected_steps={"duration_effect_pct": round(dur_eff, 3)},
                )
            )
        else:
            face = 1000.0
            coupon_rate = round(rng.uniform(0.03, 0.08), 3)
            ytm = round(rng.uniform(0.035, 0.085), 3)
            years = rng.choice([3, 4, 5])
            coupon = face * coupon_rate
            pv_coupons = sum(coupon / ((1.0 + ytm) ** t) for t in range(1, years + 1))
            pv_face = face / ((1.0 + ytm) ** years)
            price = pv_coupons + pv_face
            tasks.append(
                EvalTask(
                    id=f"FI-{i:03d}",
                    category="fixed_income",
                    difficulty=diff,
                    prompt=(
                        f"Price an annual-pay bond with Face Value = $1,000, Coupon Rate = "
                        f"{coupon_rate:.1%}, Maturity = {years} years, and YTM = {ytm:.1%}. "
                        "Compute the bond's fair price in USD."
                    ),
                    expected_value=round(price, 2),
                    unit="USD",
                    rel_tol=0.005,
                    abs_tol=0.5,
                    expected_steps={"pv_face": round(pv_face, 2)},
                )
            )

    # 5. Derivatives & Risk (15 tasks: Put-Call Parity, BSM Call/Put, Parametric VaR)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        if i <= 6:
            spot = round(rng.uniform(80.0, 240.0), 1)
            strike = round(spot * rng.uniform(0.92, 1.08), 1)
            years = rng.choice([0.5, 1.0])
            rate = round(rng.uniform(0.03, 0.06), 3)
            div = round(rng.uniform(0.0, 0.03), 3)
            call_px = round(max(spot - strike, 0.0) + rng.uniform(5.0, 18.0), 2)
            pv_k = strike * math.exp(-rate * years)
            pv_s = spot * math.exp(-div * years)
            put_px = call_px + pv_k - pv_s
            tasks.append(
                EvalTask(
                    id=f"DRV-{i:03d}",
                    category="derivatives",
                    difficulty=diff,
                    prompt=(
                        f"Using continuous Put-Call Parity: Spot S = ${spot:.1f}, Strike K = "
                        f"${strike:.1f}, T = {years:.1f} yr, r = {rate:.1%}, dividend yield q = "
                        f"{div:.1%}, European Call = ${call_px:.2f}. Compute the no-arbitrage "
                        "European Put price in USD."
                    ),
                    expected_value=round(put_px, 2),
                    unit="USD",
                    rel_tol=0.01,
                    abs_tol=0.10,
                    expected_steps={"pv_strike": round(pv_k, 2)},
                )
            )
        elif i <= 11:
            spot = round(rng.uniform(90.0, 160.0), 1)
            strike = round(spot * rng.uniform(0.95, 1.05), 1)
            years = rng.choice([0.5, 1.0])
            rate = round(rng.uniform(0.03, 0.055), 3)
            vol = round(rng.uniform(0.18, 0.35), 2)
            is_call = i % 2 == 1
            opt_px, d1, _d2 = _bsm_price(spot, strike, years, rate, 0.0, vol, is_call)
            kind = "Call" if is_call else "Put"
            tasks.append(
                EvalTask(
                    id=f"DRV-{i:03d}",
                    category="derivatives",
                    difficulty=diff,
                    prompt=(
                        f"Using Black-Scholes-Merton (q = 0): S = ${spot:.1f}, K = ${strike:.1f}, "
                        f"T = {years:.1f} yr, r = {rate:.1%}, sigma = {vol:.0%}. Compute the "
                        f"European {kind} price in USD."
                    ),
                    expected_value=round(opt_px, 2),
                    unit="USD",
                    rel_tol=0.015,
                    abs_tol=0.15,
                    expected_steps={"d1": round(d1, 4)},
                )
            )
        else:
            port_m = round(rng.uniform(2.0, 25.0), 1)
            daily_vol = round(rng.uniform(0.008, 0.025), 4)
            days = rng.choice([1, 10])
            z = 1.6448536269514722 if i % 2 == 0 else 2.3263478740408408
            conf = "95%" if i % 2 == 0 else "99%"
            var_usd_k = port_m * 1000.0 * daily_vol * math.sqrt(days) * z
            tasks.append(
                EvalTask(
                    id=f"DRV-{i:03d}",
                    category="derivatives",
                    difficulty=diff,
                    prompt=(
                        f"A ${port_m:.1f}M portfolio has zero mean daily return and daily "
                        f"volatility {daily_vol:.2%}. Compute the {days}-day {conf} parametric "
                        "Normal VaR (positive loss magnitude) in USD THOUSANDS."
                    ),
                    expected_value=round(var_usd_k, 2),
                    unit="USD_thousands",
                    rel_tol=0.01,
                    abs_tol=2.0,
                    expected_steps={"horizon_vol_pct": round(daily_vol * math.sqrt(days) * 100, 3)},
                )
            )

    # 6. Financial Accounting (15 tasks: FCFF, Treasury Stock Diluted EPS, DuPont ROE)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        if i <= 6:
            ebit = round(rng.uniform(120.0, 600.0), 1)
            tax = rng.choice([0.19, 0.21, 0.25])
            da = round(rng.uniform(20.0, 95.0), 1)
            capex = round(rng.uniform(25.0, 120.0), 1)
            dnwc = round(rng.uniform(-25.0, 45.0), 1)
            nopat = ebit * (1.0 - tax)
            fcff = nopat + da - capex - dnwc
            tasks.append(
                EvalTask(
                    id=f"ACC-{i:03d}",
                    category="accounting",
                    difficulty=diff,
                    prompt=(
                        f"EBIT = ${ebit:.1f}M, Tax Rate = {tax:.0%}, D&A = ${da:.1f}M, "
                        f"CapEx = ${capex:.1f}M, Change in Net Working Capital (dNWC) = "
                        f"${dnwc:+.1f}M. Compute Free Cash Flow to Firm (FCFF) in USD millions."
                    ),
                    expected_value=round(fcff, 2),
                    unit="USD_millions",
                    rel_tol=0.005,
                    abs_tol=0.2,
                    expected_steps={"nopat": round(nopat, 2)},
                )
            )
        elif i <= 11:
            ni = round(rng.uniform(40.0, 220.0), 1)
            basic_sh = round(rng.uniform(15.0, 60.0), 1)
            opts = round(rng.uniform(1.0, 6.0), 1)
            strike = round(rng.uniform(18.0, 45.0), 1)
            mkt_px = round(strike * rng.uniform(1.25, 2.2), 1)
            net_add = opts * (1.0 - strike / mkt_px)
            dil_sh = basic_sh + net_add
            dil_eps = ni / dil_sh
            tasks.append(
                EvalTask(
                    id=f"ACC-{i:03d}",
                    category="accounting",
                    difficulty=diff,
                    prompt=(
                        f"Net Income = ${ni:.1f}M, basic shares = {basic_sh:.1f}M. There are "
                        f"{opts:.1f}M in-the-money employee options with strike ${strike:.1f} "
                        f"and average share price ${mkt_px:.1f}. Using the Treasury Stock "
                        "Method, compute Diluted EPS in USD."
                    ),
                    expected_value=round(dil_eps, 2),
                    unit="USD_per_share",
                    rel_tol=0.005,
                    abs_tol=0.02,
                    expected_steps={"diluted_shares_m": round(dil_sh, 3)},
                )
            )
        else:
            margin = round(rng.uniform(0.06, 0.22), 3)
            turnover = round(rng.uniform(0.6, 1.8), 2)
            leverage = round(rng.uniform(1.3, 3.2), 2)
            roe_pct = margin * turnover * leverage * 100.0
            tasks.append(
                EvalTask(
                    id=f"ACC-{i:03d}",
                    category="accounting",
                    difficulty=diff,
                    prompt=(
                        f"A firm has Net Profit Margin = {margin:.1%}, Asset Turnover = "
                        f"{turnover:.2f}x, and Equity Multiplier (Assets/Equity) = "
                        f"{leverage:.2f}x. Compute DuPont ROE in percentage points."
                    ),
                    expected_value=round(roe_pct, 2),
                    unit="percent",
                    rel_tol=0.005,
                    abs_tol=0.05,
                    expected_steps={"roa_pct": round(margin * turnover * 100.0, 3)},
                )
            )

    # 7. Portfolio & Risk (15 tasks: 2-asset volatility, Sharpe ratio, Real Fisher return)
    for i in range(1, 16):
        diff = _diff_for_index(i)
        if i <= 6:
            w1 = round(rng.uniform(0.30, 0.75), 2)
            w2 = round(1.0 - w1, 2)
            s1 = round(rng.uniform(0.12, 0.28), 2)
            s2 = round(rng.uniform(0.06, 0.22), 2)
            rho = round(rng.uniform(-0.40, 0.70), 2)
            var_p = (w1 * s1) ** 2 + (w2 * s2) ** 2 + 2.0 * w1 * w2 * s1 * s2 * rho
            vol_pct = math.sqrt(var_p) * 100.0
            tasks.append(
                EvalTask(
                    id=f"PORT-{i:03d}",
                    category="portfolio_risk",
                    difficulty=diff,
                    prompt=(
                        f"A two-asset portfolio holds {w1:.0%} Asset A (vol {s1:.0%}) and "
                        f"{w2:.0%} Asset B (vol {s2:.0%}) with correlation rho = {rho:.2f}. "
                        "Compute annualized portfolio volatility in percentage points."
                    ),
                    expected_value=round(vol_pct, 2),
                    unit="percent",
                    rel_tol=0.005,
                    abs_tol=0.05,
                    expected_steps={"portfolio_variance": round(var_p, 6)},
                )
            )
        elif i <= 11:
            r_nom = round(rng.uniform(0.06, 0.16), 3)
            infl = round(rng.uniform(0.02, 0.07), 3)
            real_pct = ((1.0 + r_nom) / (1.0 + infl) - 1.0) * 100.0
            tasks.append(
                EvalTask(
                    id=f"PORT-{i:03d}",
                    category="portfolio_risk",
                    difficulty=diff,
                    prompt=(
                        f"Nominal portfolio return is {r_nom:.1%} and inflation is {infl:.1%}. "
                        "Using the exact Fisher equation (not linear approximation), compute "
                        "the real return in percentage points."
                    ),
                    expected_value=round(real_pct, 2),
                    unit="percent",
                    rel_tol=0.005,
                    abs_tol=0.03,
                )
            )
        else:
            r_p = round(rng.uniform(0.08, 0.18), 3)
            rf = round(rng.uniform(0.03, 0.055), 3)
            vol_p = round(rng.uniform(0.10, 0.26), 3)
            sharpe = (r_p - rf) / vol_p
            tasks.append(
                EvalTask(
                    id=f"PORT-{i:03d}",
                    category="portfolio_risk",
                    difficulty=diff,
                    prompt=(
                        f"Portfolio annualized return = {r_p:.1%}, risk-free rate = {rf:.1%}, "
                        f"annualized volatility = {vol_p:.1%}. Compute the Sharpe ratio."
                    ),
                    expected_value=round(sharpe, 3),
                    unit="ratio",
                    rel_tol=0.005,
                    abs_tol=0.01,
                    expected_steps={"excess_return_pct": round((r_p - rf) * 100.0, 3)},
                )
            )

    return tasks
