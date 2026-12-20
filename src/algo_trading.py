"""Part 2C: Algorithmic Trading Strategies, Backtesting & Parameter Optimization.

Applies SMA Crossover, RSI Mean Reversion, Bollinger Bands, and MACD Momentum
across all 4 Group 7 banks for 1-Year, 2-Year, and 5-Year horizons.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_RISK_FREE_RATE, GROUP_INFO, TRADING_DAYS_PER_YEAR

BANK_COLS = GROUP_INFO["all_4_banks"]


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def generate_signals(
    price: pd.Series,
    strategy: str,
    sma_fast: int = 20,
    sma_slow: int = 50,
    rsi_window: int = 14,
    rsi_low: float = 30.0,
    rsi_high: float = 70.0,
    bb_window: int = 20,
    bb_std: float = 2.0,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
) -> pd.DataFrame:
    """Return DataFrame with Price, indicator columns, Position (0 or 1), and Trade_Event (+1/-1/0)."""
    df = pd.DataFrame({"Price": price.dropna()})

    if strategy == "SMA Crossover":
        df["SMA_Fast"] = df["Price"].rolling(sma_fast).mean()
        df["SMA_Slow"] = df["Price"].rolling(sma_slow).mean()
        df["Position"] = np.where(df["SMA_Fast"] > df["SMA_Slow"], 1.0, 0.0)
        df.loc[df["SMA_Slow"].isna(), "Position"] = 0.0

    elif strategy == "RSI Mean Reversion":
        df["RSI"] = compute_rsi(df["Price"], window=rsi_window)
        pos = np.zeros(len(df))
        in_pos = 0.0
        rsi_vals = df["RSI"].values
        for i in range(len(df)):
            if np.isnan(rsi_vals[i]):
                pos[i] = 0.0
                continue
            if rsi_vals[i] < rsi_low:
                in_pos = 1.0
            elif rsi_vals[i] > rsi_high:
                in_pos = 0.0
            pos[i] = in_pos
        df["Position"] = pos

    elif strategy == "Bollinger Bands":
        mid = df["Price"].rolling(bb_window).mean()
        sd = df["Price"].rolling(bb_window).std()
        df["BB_Mid"] = mid
        df["BB_Upper"] = mid + bb_std * sd
        df["BB_Lower"] = mid - bb_std * sd
        pos = np.zeros(len(df))
        in_pos = 0.0
        px_v = df["Price"].values
        lo_v = df["BB_Lower"].values
        hi_v = df["BB_Upper"].values
        for i in range(len(df)):
            if np.isnan(lo_v[i]):
                pos[i] = 0.0
                continue
            if px_v[i] < lo_v[i]:
                in_pos = 1.0
            elif px_v[i] > hi_v[i]:
                in_pos = 0.0
            pos[i] = in_pos
        df["Position"] = pos

    elif strategy == "MACD Momentum":
        ema_f = df["Price"].ewm(span=macd_fast, adjust=False).mean()
        ema_s = df["Price"].ewm(span=macd_slow, adjust=False).mean()
        df["MACD"] = ema_f - ema_s
        df["MACD_Signal"] = df["MACD"].ewm(span=macd_signal, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
        df["Position"] = np.where(df["MACD"] > df["MACD_Signal"], 1.0, 0.0)
        # Warmup
        df.iloc[:macd_slow, df.columns.get_loc("Position")] = 0.0

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    df["Trade_Event"] = df["Position"].diff().fillna(0.0)
    return df


def backtest_strategy(
    price: pd.Series,
    strategy: str,
    tc_bps: float = 10.0,
    rf: float = DEFAULT_RISK_FREE_RATE,
    **params,
) -> dict:
    """Backtest a single strategy on a single price series with zero look-ahead bias."""
    sig = generate_signals(price, strategy=strategy, **params)
    sig["Asset_Return"] = sig["Price"].pct_change().fillna(0.0)
    # Execute at t+1 using signal observed at close t
    sig["Exec_Pos"] = sig["Position"].shift(1).fillna(0.0)
    sig["Turnover"] = sig["Exec_Pos"].diff().abs().fillna(0.0)
    tc_rate = tc_bps / 10000.0
    sig["Strategy_Return"] = sig["Exec_Pos"] * sig["Asset_Return"] - sig["Turnover"] * tc_rate

    sig["BuyHold_Equity"] = (1.0 + sig["Asset_Return"]).cumprod() * 100.0
    sig["Strategy_Equity"] = (1.0 + sig["Strategy_Return"]).cumprod() * 100.0

    n_days = max(len(sig) - 1, 1)
    strat_tot = float(sig["Strategy_Equity"].iloc[-1] / 100.0 - 1.0)
    bh_tot = float(sig["BuyHold_Equity"].iloc[-1] / 100.0 - 1.0)
    strat_cagr = float((sig["Strategy_Equity"].iloc[-1] / 100.0) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    bh_cagr = float((sig["BuyHold_Equity"].iloc[-1] / 100.0) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)

    r_s = sig["Strategy_Return"]
    ann_vol = float(r_s.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    ann_mean = float(r_s.mean() * TRADING_DAYS_PER_YEAR)
    sharpe = (ann_mean - rf) / ann_vol if ann_vol > 0 else 0.0

    down = r_s[r_s < 0]
    down_std = float(down.std() * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(down) > 1 else ann_vol
    sortino = (ann_mean - rf) / down_std if down_std > 0 else 0.0

    dd_s = sig["Strategy_Equity"] / sig["Strategy_Equity"].cummax() - 1.0
    dd_bh = sig["BuyHold_Equity"] / sig["BuyHold_Equity"].cummax() - 1.0
    max_dd = float(dd_s.min())
    bh_max_dd = float(dd_bh.min())
    calmar = strat_cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Trade-level win rate
    entries = sig.index[sig["Trade_Event"] == 1.0].tolist()
    exits = sig.index[sig["Trade_Event"] == -1.0].tolist()
    n_trades = int((sig["Trade_Event"].abs() > 0).sum() // 2)
    wins = 0
    closed_trades = 0
    for idx_in in entries:
        later_exits = [e for e in exits if e > idx_in]
        if later_exits:
            idx_out = later_exits[0]
            tr_ret = sig.loc[idx_out, "Price"] / sig.loc[idx_in, "Price"] - 1.0 - 2 * tc_rate
            closed_trades += 1
            if tr_ret > 0:
                wins += 1
    win_rate = (wins / closed_trades * 100.0) if closed_trades > 0 else np.nan
    exposure_pct = float(sig["Exec_Pos"].mean() * 100.0)

    metrics = {
        "Strategy": strategy,
        "Strategy_Return_Pct": round(strat_tot * 100.0, 2),
        "BuyHold_Return_Pct": round(bh_tot * 100.0, 2),
        "Excess_Return_Pct": round((strat_tot - bh_tot) * 100.0, 2),
        "Strategy_CAGR_Pct": round(strat_cagr * 100.0, 2),
        "BuyHold_CAGR_Pct": round(bh_cagr * 100.0, 2),
        "Ann_Volatility_Pct": round(ann_vol * 100.0, 2),
        "Sharpe_Ratio": round(sharpe, 3),
        "Sortino_Ratio": round(sortino, 3),
        "Max_Drawdown_Pct": round(max_dd * 100.0, 2),
        "BuyHold_Max_DD_Pct": round(bh_max_dd * 100.0, 2),
        "Calmar_Ratio": round(calmar, 3),
        "Completed_Trades": closed_trades,
        "Win_Rate_Pct": round(win_rate, 1) if pd.notna(win_rate) else np.nan,
        "Time_In_Market_Pct": round(exposure_pct, 1),
    }

    return {"metrics": metrics, "signals": sig}


def run_all_algo_strategies(
    prices: pd.DataFrame,
    tc_bps: float = 10.0,
    rf: float = DEFAULT_RISK_FREE_RATE,
) -> dict:
    """Run all 4 strategies across all 4 Group 7 banks."""
    strategies = ["SMA Crossover", "RSI Mean Reversion", "Bollinger Bands", "MACD Momentum"]
    rows = []
    details: Dict[Tuple[str, str], pd.DataFrame] = {}

    for bank in BANK_COLS:
        series = prices[bank].dropna()
        for strat in strategies:
            bt = backtest_strategy(series, strategy=strat, tc_bps=tc_bps, rf=rf)
            row = {"Bank": bank, **bt["metrics"]}
            rows.append(row)
            details[(bank, strat)] = bt["signals"]

    summary_df = pd.DataFrame(rows)
    return {"summary": summary_df, "details": details}


def optimize_sma_grid(
    price: pd.Series,
    fast_grid: List[int] = [5, 10, 15, 20, 30],
    slow_grid: List[int] = [30, 50, 75, 100, 150],
    tc_bps: float = 10.0,
) -> pd.DataFrame:
    """Automated grid search over SMA fast/slow windows ranked by Sharpe Ratio."""
    results = []
    for f in fast_grid:
        for s in slow_grid:
            if f >= s or s >= len(price) - 10:
                continue
            bt = backtest_strategy(price, strategy="SMA Crossover", tc_bps=tc_bps, sma_fast=f, sma_slow=s)
            m = bt["metrics"]
            results.append({
                "SMA_Fast": f,
                "SMA_Slow": s,
                "Strategy_Return_Pct": m["Strategy_Return_Pct"],
                "BuyHold_Return_Pct": m["BuyHold_Return_Pct"],
                "Sharpe_Ratio": m["Sharpe_Ratio"],
                "Max_Drawdown_Pct": m["Max_Drawdown_Pct"],
                "Completed_Trades": m["Completed_Trades"],
                "Win_Rate_Pct": m["Win_Rate_Pct"],
            })
    return pd.DataFrame(results).sort_values(["Sharpe_Ratio", "Strategy_Return_Pct"], ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from data_loader import load_stock_prices

    for h in ["1Y", "5Y"]:
        px = load_stock_prices(h)
        res = run_all_algo_strategies(px)
        print(f"\n================ ALGO TRADING ({h}) ================")
        print(res["summary"][[
            "Bank", "Strategy", "Strategy_Return_Pct", "BuyHold_Return_Pct",
            "Sharpe_Ratio", "Max_Drawdown_Pct", "BuyHold_Max_DD_Pct", "Completed_Trades", "Win_Rate_Pct"
        ]].to_string(index=False))
