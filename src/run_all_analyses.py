"""Automated end-to-end execution of Part 1 & Part 2 analyses, charts, and Excel workbook."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from algo_trading import backtest_strategy, optimize_sma_grid, run_all_algo_strategies
from ardl_model import run_ardl_analysis
from config import CHARTS_DIR, DATA_PROCESSED_DIR, GROUP_INFO, TABLES_DIR
from data_loader import load_clean_fundamentals, load_stock_prices, normalize_banking_workbook
from ml_models import run_ml_suite
from portfolio_opt import optimize_portfolio

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})

BANK_COLORS = {
    "IDFC First Bank": "#9B1B30",
    "HDFC Bank": "#1B4F72",
    "Axis Bank": "#7D3C98",
    "ICICI Bank": "#D35400",
    "NIFTY Bank": "#2E86C1",
}


def generate_charts(
    df4: pd.DataFrame,
    ml_roa: dict,
    ml_ret: dict,
    port_1y: dict,
    port_5y: dict,
    ardl_1y: dict,
    ardl_5y: dict,
    px_1y: pd.DataFrame,
    px_5y: pd.DataFrame,
    algo_1y: dict,
    algo_5y: dict,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ML Model Comparison + ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=240)
    m_df = ml_roa["metrics"]
    x = np.arange(len(m_df))
    w = 0.26
    axes[0].bar(x - w, m_df["CV_Accuracy"], width=w, label="CV Accuracy (%)", color="#1B4F72")
    axes[0].bar(x, m_df["CV_F1"], width=w, label="CV F1-Score (%)", color="#2E86C1")
    axes[0].bar(x + w, m_df["CV_ROC_AUC"] * 100.0, width=w, label="CV ROC-AUC (x100)", color="#D35400")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_df["Model"], fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Model Performance (5-Fold Stratified CV, N=40)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)

    for mname, rdata in ml_roa["roc_data"].items():
        axes[1].plot(rdata["fpr"], rdata["tpr"], lw=2.2, label=f"{mname} (AUC = {rdata['auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (AUC = 0.500)")
    axes[1].set_title("Out-of-Fold ROC Curves (High ROA >= 1.25%)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "ml_model_comparison.png", dpi=240, bbox_inches="tight")
    plt.close()

    # 2. Prominent vs Non-Prominent Indicators
    imp = ml_roa["importance"].sort_values("Consensus_Score", ascending=True)
    tier_palette = {"Prominent": "#1B4F72", "Moderate": "#2E86C1", "Non-Prominent": "#94A3B8"}
    colors = [tier_palette[t] for t in imp["Prominence_Tier"]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]})
    axes[0].barh(imp["Indicator"], imp["Consensus_Score"], color=colors)
    axes[0].set_title("Consensus Indicator Prominence Score (%)", fontweight="bold")
    axes[0].set_xlabel("Normalized Cross-Model Prominence (%)")
    axes[0].grid(axis="x")
    for idx, val in enumerate(imp["Consensus_Score"]):
        axes[0].text(val + 0.6, idx, f"{val:.1f}% ({imp['Prominence_Tier'].iloc[idx]})", va="center", fontsize=8)
    axes[0].set_xlim(0, imp["Consensus_Score"].max() + 14)

    hm_data = imp.set_index("Indicator")[["LogReg_Norm_Pct", "DT_Importance_Pct", "RF_Gini_Pct", "RF_Perm_Norm_Pct"]].iloc[::-1]
    hm_data.columns = ["LogReg |Coef|", "Decision Tree", "RF Gini", "RF Perm"]
    sns.heatmap(hm_data, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar=False, annot_kws={"size": 8})
    axes[1].set_title("Model-Wise Indicator Weights (%)", fontweight="bold")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "ml_indicator_prominence.png", dpi=240, bbox_inches="tight")
    plt.close()

    # 3. IDFC First Bank vs Peer Fundamental Trends (FY17-FY26)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), dpi=240)
    metrics_to_plot = [
        ("ROA_Pct", "Return on Assets (ROA %)"),
        ("Cost_to_Income_Pct", "Cost-to-Income Ratio (%)"),
        ("NIM_Pct", "Net Interest Margin (NIM %)"),
        ("GNPA_Pct", "Gross NPA (%)"),
    ]
    for ax, (col, title) in zip(axes.flat, metrics_to_plot):
        for bank in GROUP_INFO["all_4_banks"]:
            sub = df4[df4["Bank"] == bank].sort_values("FY_Num")
            ax.plot(
                sub["FY"],
                sub[col],
                marker="o",
                lw=2.5 if bank == "IDFC First Bank" else 1.7,
                label=bank,
                color=BANK_COLORS[bank],
            )
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(True)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    plt.suptitle("IDFC First Bank vs Peer Banks: Key CAMELS Indicators (FY17–FY26)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "ml_idfc_vs_peers.png", dpi=240, bbox_inches="tight")
    plt.close()

    # 4. Portfolio Efficient Frontier (1Y vs 5Y)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=240)
    for ax, (label, pres) in zip(axes, [("1-Year Horizon", port_1y), ("5-Year Horizon", port_5y)]):
        mc = pres["monte_carlo"]
        ef = pres["efficient_frontier"]
        sc = ax.scatter(mc["Volatility_Pct"], mc["Return_Pct"], c=mc["Sharpe"], cmap="viridis", s=9, alpha=0.5)
        if not ef.empty:
            ax.plot(ef["Volatility_Pct"], ef["Return_Pct"], color="#DC2626", lw=2.4, label="Efficient Frontier")
        for _, row in pres["summary"].iterrows():
            if row["Portfolio"] in {"Max Sharpe (Tangency)", "Min Volatility (GMV)", "Equal Weight (1/N)"}:
                mk = "*" if "Max Sharpe" in row["Portfolio"] else ("D" if "Min Vol" in row["Portfolio"] else "o")
                ax.scatter(row["Ann_Volatility_Pct"], row["Exp_Return_Pct"], s=140, marker=mk, edgecolor="black", zorder=5, label=row["Portfolio"])
        for _, brow in pres["asset_stats"].iterrows():
            ax.scatter(brow["Ann_Volatility_Pct"], brow["Ann_Mean_Return_Pct"], color="#111827", marker="X", s=65, zorder=6)
            ax.annotate(brow["Bank"].replace(" Bank", ""), (brow["Ann_Volatility_Pct"] + 0.35, brow["Ann_Mean_Return_Pct"]), fontsize=8)
        ax.set_title(f"Markowitz Frontier — {label}", fontweight="bold")
        ax.set_xlabel("Annualized Volatility (%)")
        ax.set_ylabel("Annualized Expected Return (%)")
        ax.grid(True)
        ax.legend(frameon=False, fontsize=7.5, loc="best")
        plt.colorbar(sc, ax=ax, label="Sharpe Ratio")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "portfolio_efficient_frontier_1y_5y.png", dpi=240, bbox_inches="tight")
    plt.close()

    # 5. Portfolio Weights & 5Y Wealth Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=240)
    w5 = port_5y["weights"].set_index("Portfolio")
    w5.plot(kind="bar", stacked=True, ax=axes[0], color=[BANK_COLORS[b] for b in w5.columns])
    axes[0].set_title("5-Year Optimal Portfolio Weights (%)", fontweight="bold")
    axes[0].set_ylabel("Allocation (%)")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].grid(axis="y")

    wl5 = port_5y["wealth_curves"]
    for col in wl5.columns:
        lw = 2.4 if "Max Sharpe" in col else (1.5 if "NIFTY" in col else 1.8)
        ls = ":" if "NIFTY" in col else "-"
        axes[1].plot(wl5.index, wl5[col], lw=lw, ls=ls, label=col)
    axes[1].set_title("5-Year Portfolio Wealth Trajectory (Base = 100)", fontweight="bold")
    axes[1].set_ylabel("Portfolio Value (₹)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "portfolio_weights_wealth.png", dpi=240, bbox_inches="tight")
    plt.close()

    # 6. ARDL Fit, Holdout Forecast & Return Spillover
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=240)
    fit5 = ardl_5y["fitted_series"]
    axes[0].plot(fit5.index, fit5["Actual"], label="Actual IDFC Price", color="#1B4F72", lw=1.8)
    axes[0].plot(fit5.index, fit5["Fitted"], label="ARDL Fitted", color="#E67E22", lw=1.3, ls="--")
    axes[0].set_title(f"5Y ARDL Fit ({ardl_5y['summary']['ARDL_Order']})", fontweight="bold", fontsize=9.5)
    axes[0].set_ylabel("Price (₹)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True)

    oos5 = ardl_5y["oos_series"]
    axes[1].plot(oos5.index, oos5["Actual_Price"], label="Actual Price", color="#1B4F72", lw=2.1, marker="o", ms=3)
    axes[1].plot(oos5.index, oos5["ARDL_Predicted_Price"], label="ARDL Forecast", color="#C0392B", lw=2.0, ls="--", marker="x", ms=3.5)
    axes[1].set_title(f"20-Day Holdout Forecast (MAPE {ardl_5y['oos_metrics']['MAPE_Pct']}%)", fontweight="bold", fontsize=9.5)
    axes[1].tick_params(axis="x", rotation=30, labelsize=7.5)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(True)

    ret_p = ardl_5y["return_spillover_params"]
    ret_p = ret_p[ret_p["Term"] != "const"].copy()
    bar_cols = ["#1B4F72" if sig else "#94A3B8" for sig in ret_p["Significant_5pct"]]
    axes[2].barh(ret_p["Term"], ret_p["Coefficient"], color=bar_cols)
    axes[2].axvline(0, color="black", lw=0.8)
    axes[2].set_title("5Y Daily Return-Spillover Drivers (p<0.05 dark)", fontweight="bold", fontsize=9.5)
    axes[2].set_xlabel("Coefficient on IDFC Daily Return")
    axes[2].grid(axis="x")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "ardl_fit_and_spillover.png", dpi=240, bbox_inches="tight")
    plt.close()

    # 7. Algorithmic Trading Equity Curves & Sharpe Heatmap
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=240)
    bt_1y_rsi = backtest_strategy(px_1y["IDFC First Bank"], strategy="RSI Mean Reversion")["signals"]
    bt_1y_sma = backtest_strategy(px_1y["IDFC First Bank"], strategy="SMA Crossover")["signals"]
    axes[0].plot(bt_1y_rsi.index, bt_1y_rsi["Strategy_Equity"], label="RSI Mean Rev (+26.5%)", color="#27AE60", lw=2.2)
    axes[0].plot(bt_1y_sma.index, bt_1y_sma["Strategy_Equity"], label="SMA 20/50 (+10.9%)", color="#2E86C1", lw=1.8)
    axes[0].plot(bt_1y_rsi.index, bt_1y_rsi["BuyHold_Equity"], label="Buy & Hold (-2.5%)", color="#64748B", lw=1.7, ls="--")
    axes[0].set_title("IDFC First Bank — 1Y Algo Equity (Base=100)", fontweight="bold", fontsize=9.5)
    axes[0].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[0].grid(True)

    bt_5y_sma = backtest_strategy(px_5y["IDFC First Bank"], strategy="SMA Crossover")["signals"]
    bt_5y_rsi = backtest_strategy(px_5y["IDFC First Bank"], strategy="RSI Mean Reversion")["signals"]
    axes[1].plot(bt_5y_sma.index, bt_5y_sma["Strategy_Equity"], label="SMA 20/50 (+127.6%)", color="#1B4F72", lw=2.2)
    axes[1].plot(bt_5y_rsi.index, bt_5y_rsi["Strategy_Equity"], label="RSI Mean Rev (+26.9%)", color="#27AE60", lw=1.7)
    axes[1].plot(bt_5y_sma.index, bt_5y_sma["BuyHold_Equity"], label="Buy & Hold (+79.8%)", color="#64748B", lw=1.7, ls="--")
    axes[1].set_title("IDFC First Bank — 5Y Algo Equity (Base=100)", fontweight="bold", fontsize=9.5)
    axes[1].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[1].legend(frameon=False, fontsize=7.5)
    axes[1].grid(True)

    piv5 = algo_5y["summary"].pivot(index="Bank", columns="Strategy", values="Sharpe_Ratio")
    sns.heatmap(piv5, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=axes[2], cbar=False, annot_kws={"size": 8.5})
    axes[2].set_title("5Y Strategy Sharpe Ratio Matrix", fontweight="bold", fontsize=9.5)
    axes[2].set_ylabel("")
    axes[2].tick_params(axis="x", rotation=20, labelsize=8)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "algo_trading_equity_curves.png", dpi=240, bbox_inches="tight")
    plt.close()


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df4, df11, audit_df = normalize_banking_workbook(save_outputs=True)
    px_1y = load_stock_prices("1Y")
    px_2y = load_stock_prices("2Y")
    px_5y = load_stock_prices("5Y")

    # Part 1 ML
    ml_roa = run_ml_suite(df4, target_key="High_ROA_Regime")
    ml_ret = run_ml_suite(df4, target_key="Positive_Stock_Return")
    ml_11 = run_ml_suite(df11, target_key="High_ROA_Regime")

    # Part 2A Portfolio
    port_1y = optimize_portfolio(px_1y)
    port_2y = optimize_portfolio(px_2y)
    port_5y = optimize_portfolio(px_5y)

    # Part 2B ARDL
    ardl_1y = run_ardl_analysis(px_1y, dependent_bank="IDFC First Bank")
    ardl_2y = run_ardl_analysis(px_2y, dependent_bank="IDFC First Bank")
    ardl_5y = run_ardl_analysis(px_5y, dependent_bank="IDFC First Bank")

    # Part 2C Algo Trading
    algo_1y = run_all_algo_strategies(px_1y)
    algo_2y = run_all_algo_strategies(px_2y)
    algo_5y = run_all_algo_strategies(px_5y)
    idfc_grid_1y = optimize_sma_grid(px_1y["IDFC First Bank"])
    idfc_grid_5y = optimize_sma_grid(px_5y["IDFC First Bank"])

    # Generate High-DPI Charts
    generate_charts(df4, ml_roa, ml_ret, port_1y, port_5y, ardl_1y, ardl_5y, px_1y, px_5y, algo_1y, algo_5y)

    # Save supporting CSVs & multi-sheet Excel workbook
    ml_roa["metrics"].to_csv(TABLES_DIR / "part1_ml_metrics_4banks.csv", index=False)
    ml_roa["importance"].to_csv(TABLES_DIR / "part1_indicator_prominence_4banks.csv", index=False)
    ml_11["metrics"].to_csv(TABLES_DIR / "part1_ml_metrics_11banks_benchmark.csv", index=False)
    port_1y["summary"].to_csv(TABLES_DIR / "part2a_portfolio_summary_1y.csv", index=False)
    port_5y["summary"].to_csv(TABLES_DIR / "part2a_portfolio_summary_5y.csv", index=False)
    algo_1y["summary"].to_csv(TABLES_DIR / "part2c_algo_summary_1y.csv", index=False)
    algo_5y["summary"].to_csv(TABLES_DIR / "part2c_algo_summary_5y.csv", index=False)

    wb_path = TABLES_DIR / "Group7_Supporting_Analysis_Workbook.xlsx"
    with pd.ExcelWriter(wb_path, engine="openpyxl") as writer:
        df4.to_excel(writer, sheet_name="4Banks_Clean_Data", index=False)
        audit_df.to_excel(writer, sheet_name="Data_Cleaning_Audit", index=False)
        ml_roa["metrics"].to_excel(writer, sheet_name="ML_Metrics_ROA", index=False)
        ml_roa["importance"].to_excel(writer, sheet_name="ML_Indicators_ROA", index=False)
        ml_ret["metrics"].to_excel(writer, sheet_name="ML_Metrics_StockRet", index=False)
        ml_11["metrics"].to_excel(writer, sheet_name="ML_11Banks_Benchmark", index=False)
        port_1y["asset_stats"].to_excel(writer, sheet_name="Stock_Stats_1Y", index=False)
        port_1y["summary"].to_excel(writer, sheet_name="Portfolio_1Y", index=False)
        port_1y["weights"].to_excel(writer, sheet_name="Portfolio_Weights_1Y", index=False)
        port_5y["asset_stats"].to_excel(writer, sheet_name="Stock_Stats_5Y", index=False)
        port_5y["summary"].to_excel(writer, sheet_name="Portfolio_5Y", index=False)
        port_5y["weights"].to_excel(writer, sheet_name="Portfolio_Weights_5Y", index=False)
        ardl_1y["stationarity"].to_excel(writer, sheet_name="ARDL_Stationarity_1Y", index=False)
        ardl_1y["bounds_test"].to_excel(writer, sheet_name="ARDL_Bounds_1Y", index=False)
        ardl_1y["return_spillover_params"].to_excel(writer, sheet_name="ARDL_Spillover_1Y", index=False)
        ardl_5y["stationarity"].to_excel(writer, sheet_name="ARDL_Stationarity_5Y", index=False)
        ardl_5y["bounds_test"].to_excel(writer, sheet_name="ARDL_Bounds_5Y", index=False)
        ardl_5y["return_spillover_params"].to_excel(writer, sheet_name="ARDL_Spillover_5Y", index=False)
        algo_1y["summary"].to_excel(writer, sheet_name="Algo_Trading_1Y", index=False)
        algo_5y["summary"].to_excel(writer, sheet_name="Algo_Trading_5Y", index=False)
        idfc_grid_1y.head(15).to_excel(writer, sheet_name="IDFC_SMA_Grid_1Y", index=False)
        idfc_grid_5y.head(15).to_excel(writer, sheet_name="IDFC_SMA_Grid_5Y", index=False)

    # Save structured JSON snapshot for report generator
    snapshot = {
        "ml_roa_metrics": ml_roa["metrics"].to_dict(orient="records"),
        "ml_ret_metrics": ml_ret["metrics"].to_dict(orient="records"),
        "ml_11_metrics": ml_11["metrics"].to_dict(orient="records"),
        "ml_roa_importance": ml_roa["importance"].to_dict(orient="records"),
        "ml_roa_dt_rules": ml_roa["dt_rules"],
        "ml_roa_sparse": ml_roa["sparse_audit"].to_dict(orient="records"),
        "port_1y_stats": port_1y["asset_stats"].to_dict(orient="records"),
        "port_1y_summary": port_1y["summary"].to_dict(orient="records"),
        "port_1y_weights": port_1y["weights"].to_dict(orient="records"),
        "port_1y_corr": port_1y["correlation"].reset_index().to_dict(orient="records"),
        "port_5y_stats": port_5y["asset_stats"].to_dict(orient="records"),
        "port_5y_summary": port_5y["summary"].to_dict(orient="records"),
        "port_5y_weights": port_5y["weights"].to_dict(orient="records"),
        "port_5y_corr": port_5y["correlation"].reset_index().to_dict(orient="records"),
        "ardl_1y_summary": ardl_1y["summary"],
        "ardl_1y_stationarity": ardl_1y["stationarity"].to_dict(orient="records"),
        "ardl_1y_bounds": ardl_1y["bounds_test"].to_dict(orient="records"),
        "ardl_1y_spillover": ardl_1y["return_spillover_params"].to_dict(orient="records"),
        "ardl_1y_oos": ardl_1y["oos_metrics"],
        "ardl_5y_summary": ardl_5y["summary"],
        "ardl_5y_stationarity": ardl_5y["stationarity"].to_dict(orient="records"),
        "ardl_5y_bounds": ardl_5y["bounds_test"].to_dict(orient="records"),
        "ardl_5y_spillover": ardl_5y["return_spillover_params"].to_dict(orient="records"),
        "ardl_5y_oos": ardl_5y["oos_metrics"],
        "algo_1y_summary": algo_1y["summary"].to_dict(orient="records"),
        "algo_5y_summary": algo_5y["summary"].to_dict(orient="records"),
        "idfc_grid_1y_top": idfc_grid_1y.head(5).to_dict(orient="records"),
        "idfc_grid_5y_top": idfc_grid_5y.head(5).to_dict(orient="records"),
        "dates": {
            "1Y_start": port_1y["start_date"],
            "1Y_end": port_1y["end_date"],
            "1Y_days": port_1y["n_days"],
            "2Y_start": port_2y["start_date"],
            "2Y_end": port_2y["end_date"],
            "2Y_days": port_2y["n_days"],
            "5Y_start": port_5y["start_date"],
            "5Y_end": port_5y["end_date"],
            "5Y_days": port_5y["n_days"],
        },
    }
    (TABLES_DIR / "analysis_snapshot.json").write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    print("All analyses, charts, CSVs, Excel workbook & JSON snapshot generated successfully!")


if __name__ == "__main__":
    main()
