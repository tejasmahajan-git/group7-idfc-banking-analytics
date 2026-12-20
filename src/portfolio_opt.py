"""Part 2A: Markowitz Portfolio Optimisation & Monte Carlo Efficient Frontier.

Supports 1-Year, 2-Year, and 5-Year daily stock price horizons for the 4 Group 7 banks:
IDFC First Bank, HDFC Bank, Axis Bank, ICICI Bank.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import DEFAULT_RISK_FREE_RATE, GROUP_INFO, TRADING_DAYS_PER_YEAR

BANK_COLS = GROUP_INFO["all_4_banks"]


def compute_asset_stats(prices: pd.DataFrame, rf: float = DEFAULT_RISK_FREE_RATE) -> pd.DataFrame:
    """Compute annualized return, volatility, Sharpe, Sortino, Max Drawdown, VaR/CVaR per bank."""
    bank_prices = prices[BANK_COLS].dropna()
    rets = bank_prices.pct_change().dropna()
    rows = []
    for col in BANK_COLS:
        r = rets[col]
        p = bank_prices[col]
        ann_ret = float(r.mean() * TRADING_DAYS_PER_YEAR)
        cagr = float((p.iloc[-1] / p.iloc[0]) ** (TRADING_DAYS_PER_YEAR / max(len(r), 1)) - 1.0)
        ann_vol = float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0.0
        downside = r[r < 0]
        down_std = float(downside.std() * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside) > 1 else ann_vol
        sortino = (ann_ret - rf) / down_std if down_std > 0 else 0.0
        cum = (1.0 + r).cumprod()
        peak = cum.cummax()
        dd = cum / peak - 1.0
        max_dd = float(dd.min())
        var_95 = float(np.percentile(r, 5))
        cvar_95 = float(r[r <= var_95].mean()) if (r <= var_95).any() else var_95
        rows.append({
            "Bank": col,
            "Start_Price": round(float(p.iloc[0]), 2),
            "End_Price": round(float(p.iloc[-1]), 2),
            "Total_Return_Pct": round(float((p.iloc[-1] / p.iloc[0] - 1.0) * 100.0), 2),
            "CAGR_Pct": round(cagr * 100.0, 2),
            "Ann_Mean_Return_Pct": round(ann_ret * 100.0, 2),
            "Ann_Volatility_Pct": round(ann_vol * 100.0, 2),
            "Sharpe_Ratio": round(sharpe, 3),
            "Sortino_Ratio": round(sortino, 3),
            "Max_Drawdown_Pct": round(max_dd * 100.0, 2),
            "Daily_VaR_95_Pct": round(var_95 * 100.0, 2),
            "Daily_CVaR_95_Pct": round(cvar_95 * 100.0, 2),
        })
    return pd.DataFrame(rows)


def _portfolio_perf(weights: np.ndarray, mean_ret: np.ndarray, cov: np.ndarray, rf: float) -> Tuple[float, float, float]:
    p_ret = float(np.dot(weights, mean_ret))
    p_vol = float(np.sqrt(np.dot(weights.T, np.dot(cov, weights))))
    sharpe = (p_ret - rf) / p_vol if p_vol > 0 else 0.0
    return p_ret, p_vol, sharpe


def optimize_portfolio(
    prices: pd.DataFrame,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    n_mc: int = 5000,
    seed: int = 42,
) -> dict:
    """Run full Markowitz optimization + Monte Carlo frontier for a given price horizon."""
    bank_prices = prices[BANK_COLS].dropna()
    rets = bank_prices.pct_change().dropna()
    n_assets = len(BANK_COLS)

    mean_ret = rets.mean().values * TRADING_DAYS_PER_YEAR
    cov = rets.cov().values * TRADING_DAYS_PER_YEAR
    corr_df = rets.corr().round(4)

    bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    init_w = np.array([1.0 / n_assets] * n_assets)
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    # 1. Minimum Volatility (GMV)
    res_gmv = minimize(
        lambda w: _portfolio_perf(w, mean_ret, cov, rf)[1],
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    w_gmv = res_gmv.x / np.sum(res_gmv.x)

    # 2. Maximum Sharpe Ratio (Tangency)
    res_msr = minimize(
        lambda w: -_portfolio_perf(w, mean_ret, cov, rf)[2],
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    w_msr = res_msr.x / np.sum(res_msr.x)

    # 3. Equal Weight (1/N)
    w_eq = init_w.copy()

    # 4. Inverse-Volatility (Risk Parity Proxy)
    vols = np.sqrt(np.diag(cov))
    w_rp = (1.0 / vols) / np.sum(1.0 / vols)

    portfolios = {
        "Max Sharpe (Tangency)": w_msr,
        "Min Volatility (GMV)": w_gmv,
        "Equal Weight (1/N)": w_eq,
        "Inverse-Vol (Risk Parity)": w_rp,
    }

    summary_rows = []
    weights_rows = []
    wealth_df = pd.DataFrame(index=rets.index)

    for pname, w in portfolios.items():
        p_ret, p_vol, p_sharpe = _portfolio_perf(w, mean_ret, cov, rf)
        p_daily = rets.values @ w
        p_cum = pd.Series((1.0 + p_daily).cumprod() * 100.0, index=rets.index)
        dd = p_cum / p_cum.cummax() - 1.0
        wealth_df[pname] = p_cum
        summary_rows.append({
            "Portfolio": pname,
            "Exp_Return_Pct": round(p_ret * 100.0, 2),
            "Ann_Volatility_Pct": round(p_vol * 100.0, 2),
            "Sharpe_Ratio": round(p_sharpe, 3),
            "Cumulative_Value_100": round(float(p_cum.iloc[-1]), 2),
            "Max_Drawdown_Pct": round(float(dd.min() * 100.0), 2),
        })
        w_dict = {"Portfolio": pname}
        for i, b in enumerate(BANK_COLS):
            w_dict[b] = round(float(w[i] * 100.0), 2)
        weights_rows.append(w_dict)

    # Also include NIFTY Bank benchmark in wealth curves if present
    if "NIFTY Bank" in prices.columns:
        nb_ret = prices["NIFTY Bank"].loc[rets.index].pct_change().fillna(0.0)
        wealth_df["NIFTY Bank (Benchmark)"] = (1.0 + nb_ret).cumprod() * 100.0

    # 5. Efficient Frontier curve
    ret_gmv = _portfolio_perf(w_gmv, mean_ret, cov, rf)[0]
    ret_max = float(np.max(mean_ret)) * max_weight + float(np.min(mean_ret)) * (1.0 - max_weight)
    ret_max = max(ret_max, ret_gmv + 1e-4)
    target_rets = np.linspace(ret_gmv, ret_max * 0.995, 45)
    ef_vols, ef_rets, ef_sharpes = [], [], []
    for tr in target_rets:
        cons = [
            sum_constraint,
            {"type": "eq", "fun": lambda w, tr=tr: _portfolio_perf(w, mean_ret, cov, rf)[0] - tr},
        ]
        r_ef = minimize(
            lambda w: _portfolio_perf(w, mean_ret, cov, rf)[1],
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
        )
        if r_ef.success:
            pr, pv, ps = _portfolio_perf(r_ef.x, mean_ret, cov, rf)
            ef_rets.append(pr * 100.0)
            ef_vols.append(pv * 100.0)
            ef_sharpes.append(ps)

    ef_df = pd.DataFrame({
        "Return_Pct": ef_rets,
        "Volatility_Pct": ef_vols,
        "Sharpe": ef_sharpes,
    })

    # 6. Monte Carlo random portfolios
    rng = np.random.default_rng(seed)
    mc_weights = rng.dirichlet(np.ones(n_assets), size=n_mc)
    if max_weight < 1.0:
        # Filter or clip-and-renormalize to respect max_weight
        mc_weights = np.clip(mc_weights, min_weight, max_weight)
        mc_weights = mc_weights / mc_weights.sum(axis=1, keepdims=True)
    mc_rets = (mc_weights @ mean_ret) * 100.0
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", mc_weights, cov, mc_weights)) * 100.0
    mc_sharpes = (mc_rets / 100.0 - rf) / (mc_vols / 100.0)
    mc_df = pd.DataFrame({
        "Return_Pct": mc_rets,
        "Volatility_Pct": mc_vols,
        "Sharpe": mc_sharpes,
    })

    return {
        "n_days": len(rets),
        "start_date": str(bank_prices.index.min().date()),
        "end_date": str(bank_prices.index.max().date()),
        "asset_stats": compute_asset_stats(prices, rf=rf),
        "correlation": corr_df,
        "cov_annual": pd.DataFrame(cov, index=BANK_COLS, columns=BANK_COLS).round(6),
        "summary": pd.DataFrame(summary_rows),
        "weights": pd.DataFrame(weights_rows),
        "efficient_frontier": ef_df,
        "monte_carlo": mc_df,
        "wealth_curves": wealth_df,
        "raw_weights": portfolios,
    }


if __name__ == "__main__":
    from data_loader import load_stock_prices

    for h in ["1Y", "5Y"]:
        px = load_stock_prices(h)
        res = optimize_portfolio(px)
        print(f"\n=== PORTFOLIO OPTIMISATION ({h}: {res['start_date']} to {res['end_date']}, {res['n_days']} days) ===")
        print(res["asset_stats"][["Bank", "Total_Return_Pct", "CAGR_Pct", "Ann_Volatility_Pct", "Sharpe_Ratio", "Max_Drawdown_Pct"]].to_string(index=False))
        print("\nOptimal Portfolios:")
        print(res["summary"].to_string(index=False))
        print("\nPortfolio Weights (%):")
        print(res["weights"].to_string(index=False))
