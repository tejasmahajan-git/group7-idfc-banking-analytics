"""Automated data loading, normalization, and live Yahoo Finance integration."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openpyxl
import pandas as pd

from config import (
    BANK_TICKERS,
    BENCHMARK_TICKERS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    GROUP_INFO,
)

# Canonical metric mapping from Excel row labels to clean column names
METRIC_RENAME = {
    "Total Assets (₹ Cr)": "Total_Assets_Cr",
    "Total Deposits (₹ Cr)": "Total_Deposits_Cr",
    "Gross Advances (₹ Cr)": "Gross_Advances_Cr",
    "Net Profit (₹ Cr)": "Net_Profit_Cr",
    "ROA (%)": "ROA_Pct",
    "ROE (%)": "ROE_Pct",
    "NIM (%)": "NIM_Pct",
    "Cost-to-Income (%)": "Cost_to_Income_Pct",
    "GNPA (%)": "GNPA_Pct",
    "NNPA (%)": "NNPA_Pct",
    "CRAR (%)": "CRAR_Pct",
    "CET1 (%)": "CET1_Pct",
    "Loan-to-Deposit (%)": "Loan_to_Deposit_Pct",
    "LCR (%)": "LCR_Pct",
    "Market Cap (₹ Cr)": "Market_Cap_Cr",
    "Annual Stock Return (%)": "Annual_Stock_Return_Pct",
    "Stock Volatility (%)": "Stock_Volatility_Pct",
    "P/B (x)": "PB_Ratio",
    "Customer Complaints": "Customer_Complaints",
    "Fraud Cases": "Fraud_Cases",
    "Fraud Amount": "Fraud_Amount_Cr",
}

MONETARY_METRICS_CR = {
    "Total_Assets_Cr",
    "Total_Deposits_Cr",
    "Gross_Advances_Cr",
    "Net_Profit_Cr",
    "Market_Cap_Cr",
}

# Expected typical percentage ranges (in %) to auto-detect decimal-encoded percentages
PCT_SCALE_RULES = {
    "ROA_Pct": 0.15,              # |val| < 0.15 means decimal (e.g. 0.019 -> 1.9%)
    "ROE_Pct": 0.60,              # |val| < 0.60 (except rare ~0.72% Bandhan FY22)
    "NIM_Pct": 0.25,              # |val| < 0.25 means decimal (e.g. 0.045 -> 4.5%)
    "Cost_to_Income_Pct": 1.5,    # < 1.5 means decimal (e.g. 0.434 -> 43.4%)
    "GNPA_Pct": 0.30,             # < 0.30 when bank series median < 0.25
    "NNPA_Pct": 0.15,             # < 0.15 when bank series median < 0.15
    "CRAR_Pct": 1.0,              # < 1.0 means decimal (e.g. 0.188 -> 18.8%)
    "CET1_Pct": 1.0,              # < 1.0 means decimal (e.g. 0.165 -> 16.5%)
    "Loan_to_Deposit_Pct": 3.0,   # < 3.0 means decimal (e.g. 0.903 -> 90.3%)
    "LCR_Pct": 5.0,               # < 5.0 means decimal (e.g. 1.25 -> 125%)
    "Annual_Stock_Return_Pct": 2.5,  # series max |val| < 2.5 means decimal
    "Stock_Volatility_Pct": 2.5,     # series max |val| < 2.5 means decimal
}


def _parse_numeric(val) -> float:
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s in {"", "NA", "N/A", "na", "n/a", "-", "–", "—", "None", "null"}:
        return np.nan
    # Strip footnote daggers, commas, percent/x suffixes
    is_pct_str = s.endswith("%")
    s_clean = re.sub(r"[†*,%xX\s]", "", s)
    if s_clean in {"", "-", "–"}:
        return np.nan
    try:
        num = float(s_clean)
        # Note: openpyxl reads Excel '0.00%' formatted cells as floats already,
        # only text strings like '2.25%' have '%'
        return num
    except ValueError:
        return np.nan


def normalize_banking_workbook(
    xlsx_path: Path | None = None,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read and normalize all 11 bank sheets from the Excel workbook.

    Returns:
        df_4: Cleaned panel for Group 7's 4 banks (IDFC First, HDFC, Axis, ICICI)
        df_11: Cleaned panel for all 11 banks
        audit_df: Log of every normalization rule / anomaly correction applied
    """
    if xlsx_path is None:
        xlsx_path = DATA_RAW_DIR / "banking_fundamentals_11_banks.xlsx"

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    records: List[dict] = []
    audit_logs: List[dict] = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        fy_cols = [(c, str(h).strip()) for c, h in enumerate(headers, start=1) if h and str(h).strip().startswith("FY")]

        # Extract raw table per sheet: metric -> {FY: val}
        raw_series: Dict[str, Dict[str, float]] = {}
        for r in range(2, ws.max_row + 1):
            metric_raw = ws.cell(r, 2).value
            if not metric_raw:
                continue
            metric_raw_str = str(metric_raw).strip()
            col_name = METRIC_RENAME.get(metric_raw_str)
            if not col_name:
                continue
            raw_series[col_name] = {}
            for col_idx, fy in fy_cols:
                raw_series[col_name][fy] = _parse_numeric(ws.cell(r, col_idx).value)

        # Bank-level unit & scale normalization
        # 1. HDFC Bank monetary metrics were stored in INR Millions (10x INR Crores)
        if sheet_name == "HDFC Bank":
            for m in MONETARY_METRICS_CR:
                if m in raw_series:
                    raw_series[m] = {fy: (v / 10.0 if pd.notna(v) else np.nan) for fy, v in raw_series[m].items()}
            audit_logs.append({
                "Bank": sheet_name,
                "Metric": "Monetary Columns (Assets, Deposits, Advances, Profit, MCap)",
                "Rule": "Divided by 10 to convert INR Millions -> INR Crores (matching Divisor=10 in peer sheets)",
            })
            # Fix HDFC FY17-FY21 Net Profit copy-paste bug (equal to Total Assets)
            for fy in ["FY17", "FY18", "FY19", "FY20", "FY21"]:
                np_val = raw_series["Net_Profit_Cr"].get(fy, np.nan)
                ta_val = raw_series["Total_Assets_Cr"].get(fy, np.nan)
                roa_val = raw_series["ROA_Pct"].get(fy, np.nan)
                if pd.notna(np_val) and pd.notna(ta_val) and abs(np_val - ta_val) < 1e-2 and pd.notna(roa_val):
                    est_np = round(ta_val * (roa_val / 100.0), 2)
                    raw_series["Net_Profit_Cr"][fy] = est_np
                    audit_logs.append({
                        "Bank": sheet_name,
                        "Metric": f"Net_Profit_Cr ({fy})",
                        "Rule": f"Replaced duplicated Total Assets value ({np_val:,.1f}) with ROA*Assets proxy ({est_np:,.1f} Cr)",
                    })

        # 2. Auto-detect decimal-stored percentages at the bank-metric series level
        for col_name, threshold in PCT_SCALE_RULES.items():
            if col_name not in raw_series:
                continue
            vals = pd.Series(list(raw_series[col_name].values()), dtype=float).dropna()
            if vals.empty:
                continue
            # Special care for ROE_Pct (Bandhan FY22 is 0.72% while rest are 10-28%) & GNPA/NNPA
            if col_name in {"ROA_Pct", "ROE_Pct", "NIM_Pct", "GNPA_Pct", "NNPA_Pct"}:
                check_stat = vals.abs().median()
            else:
                check_stat = vals.abs().max()

            if check_stat < threshold:
                raw_series[col_name] = {
                    fy: (v * 100.0 if pd.notna(v) else np.nan)
                    for fy, v in raw_series[col_name].items()
                }
                audit_logs.append({
                    "Bank": sheet_name,
                    "Metric": col_name,
                    "Rule": f"Multiplied decimal-encoded ratios by 100 -> percentage points (pre-fix stat={check_stat:.4f})",
                })

        # Special fix: HDFC NNPA FY20-FY21 are tiny negative numbers (-0.0067 -> -0.68%); after *100, clip negative NNPA?
        # Keep note in audit and clip NNPA at 0 only if negative due to excess provisions, or leave exact and document.
        if sheet_name == "HDFC Bank":
            for fy, v in raw_series.get("NNPA_Pct", {}).items():
                if pd.notna(v) and v < 0:
                    raw_series["NNPA_Pct"][fy] = 0.0
                    audit_logs.append({
                        "Bank": sheet_name,
                        "Metric": f"NNPA_Pct ({fy})",
                        "Rule": f"Floored negative NNPA ({v:.2f}%) to 0.00% (provision coverage > 100%)",
                    })

        # Assemble panel rows
        for _, fy in fy_cols:
            row = {
                "Bank": sheet_name,
                "FY": fy,
                "FY_Num": int(fy.replace("FY", "")) + 2000,
                "Is_Group7_Bank": sheet_name in GROUP_INFO["all_4_banks"],
                "Is_Assigned_Bank": sheet_name == GROUP_INFO["assigned_bank"],
            }
            for col_name in METRIC_RENAME.values():
                row[col_name] = raw_series.get(col_name, {}).get(fy, np.nan)

            # Derived standardized financial indicators
            ta = row.get("Total_Assets_Cr", np.nan)
            td = row.get("Total_Deposits_Cr", np.nan)
            np_cr = row.get("Net_Profit_Cr", np.nan)
            mc = row.get("Market_Cap_Cr", np.nan)
            row["Log_Total_Assets"] = float(np.log10(ta)) if pd.notna(ta) and ta > 0 else np.nan
            row["Log_Market_Cap"] = float(np.log10(mc)) if pd.notna(mc) and mc > 0 else np.nan
            row["Profit_to_Assets_Pct"] = float((np_cr / ta) * 100.0) if pd.notna(np_cr) and pd.notna(ta) and ta > 0 else np.nan
            row["MCap_to_Assets"] = float(mc / ta) if pd.notna(mc) and pd.notna(ta) and ta > 0 else np.nan
            row["Deposit_to_Assets_Pct"] = float((td / ta) * 100.0) if pd.notna(td) and pd.notna(ta) and ta > 0 else np.nan
            row["NPA_Spread_Pct"] = (
                float(row["GNPA_Pct"] - row["NNPA_Pct"])
                if pd.notna(row.get("GNPA_Pct")) and pd.notna(row.get("NNPA_Pct"))
                else np.nan
            )
            records.append(row)

    df_11 = pd.DataFrame(records).sort_values(["Bank", "FY_Num"]).reset_index(drop=True)
    df_4 = df_11[df_11["Is_Group7_Bank"]].copy().reset_index(drop=True)
    audit_df = pd.DataFrame(audit_logs)

    if save_outputs:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df_4.to_csv(DATA_PROCESSED_DIR / "banks_fundamentals_4banks_clean.csv", index=False)
        df_11.to_csv(DATA_PROCESSED_DIR / "banks_fundamentals_11banks_clean.csv", index=False)
        audit_df.to_csv(DATA_PROCESSED_DIR / "data_cleaning_audit.csv", index=False)

    return df_4, df_11, audit_df


def load_clean_fundamentals(four_banks_only: bool = True) -> pd.DataFrame:
    fname = "banks_fundamentals_4banks_clean.csv" if four_banks_only else "banks_fundamentals_11banks_clean.csv"
    fpath = DATA_PROCESSED_DIR / fname
    if fpath.exists():
        return pd.read_csv(fpath)
    df_4, df_11, _ = normalize_banking_workbook(save_outputs=True)
    return df_4 if four_banks_only else df_11


def load_stock_prices(horizon: str = "5Y") -> pd.DataFrame:
    """Load persisted daily close prices for 1Y, 2Y, or 5Y horizon."""
    h = horizon.upper().strip()
    fname_map = {
        "5Y": "stock_prices_5y_close.csv",
        "2Y": "stock_prices_2y_close.csv",
        "1Y": "stock_prices_1y_close.csv",
    }
    fpath = DATA_PROCESSED_DIR / fname_map.get(h, "stock_prices_5y_close.csv")
    df = pd.read_csv(fpath, parse_dates=["Date"]).set_index("Date").sort_index()
    return df


def load_ohlcv(horizon: str = "5Y") -> pd.DataFrame:
    fpath = DATA_PROCESSED_DIR / "stock_ohlcv_5y.csv"
    df = pd.read_csv(fpath, parse_dates=["Date"])
    end_dt = df["Date"].max()
    if horizon.upper() == "1Y":
        df = df[df["Date"] >= end_dt - pd.DateOffset(years=1)]
    elif horizon.upper() == "2Y":
        df = df[df["Date"] >= end_dt - pd.DateOffset(years=2)]
    return df.sort_values(["Asset", "Date"]).reset_index(drop=True)


def refresh_live_stock_data() -> dict:
    """Live Yahoo Finance refresh for Streamlit automation button.
    Tries yfinance first (works cleanly on Streamlit Cloud / Linux), and falls back to
    Windows Schannel PowerShell Invoke-RestMethod if local corporate/Windows CA intercepts SSL.
    """
    try:
        import yfinance as yf

        all_tickers = {**BANK_TICKERS, **BENCHMARK_TICKERS}
        inv_map = {v: k for k, v in all_tickers.items()}
        raw = yf.download(list(all_tickers.values()), period="5y", interval="1d", auto_adjust=True, progress=False)
        if not raw.empty:
            close = raw["Close"].copy()
            close.columns = [inv_map.get(c, c) for c in close.columns]
            close = close.dropna(how="all").ffill().dropna()
            close.index = pd.to_datetime(close.index).tz_localize(None)
            close.index.name = "Date"

            ohlcv_frames = []
            for name, ticker in all_tickers.items():
                sub = pd.DataFrame({
                    "Date": pd.to_datetime(raw.index).tz_localize(None),
                    "Asset": name,
                    "Ticker": ticker,
                    "Open": raw["Open"][ticker].values,
                    "High": raw["High"][ticker].values,
                    "Low": raw["Low"][ticker].values,
                    "Close": raw["Close"][ticker].values,
                    "AdjClose": raw["Close"][ticker].values,
                    "Volume": raw["Volume"][ticker].values,
                    "Price": raw["Close"][ticker].values,
                }).dropna(subset=["Close"])
                ohlcv_frames.append(sub)

            end_dt = close.index.max()
            close.to_csv(DATA_PROCESSED_DIR / "stock_prices_5y_close.csv")
            close.loc[close.index >= end_dt - pd.DateOffset(years=2)].to_csv(DATA_PROCESSED_DIR / "stock_prices_2y_close.csv")
            close.loc[close.index >= end_dt - pd.DateOffset(years=1)].to_csv(DATA_PROCESSED_DIR / "stock_prices_1y_close.csv")
            close.pct_change().dropna().to_csv(DATA_PROCESSED_DIR / "stock_returns_5y.csv")
            pd.concat(ohlcv_frames, ignore_index=True).to_csv(DATA_PROCESSED_DIR / "stock_ohlcv_5y.csv", index=False)
            return {
                "source": "yfinance",
                "start_5y": str(close.index.min().date()),
                "end_5y": str(close.index.max().date()),
                "rows_5y": len(close),
            }
    except Exception:
        pass

    # Fallback: Windows Schannel chart API
    from fetch_via_schannel import main as schannel_main
    schannel_main()
    df5 = load_stock_prices("5Y")
    return {
        "source": "yahoo_chart_api_schannel",
        "start_5y": str(df5.index.min().date()),
        "end_5y": str(df5.index.max().date()),
        "rows_5y": len(df5),
    }


if __name__ == "__main__":
    df4, df11, aud = normalize_banking_workbook(save_outputs=True)
    print(f"4-bank clean shape: {df4.shape}, 11-bank clean shape: {df11.shape}, audit rules: {len(aud)}")
    print(df4.groupby("Bank")[["Total_Assets_Cr", "Net_Profit_Cr", "ROA_Pct", "ROE_Pct", "NIM_Pct", "Cost_to_Income_Pct", "GNPA_Pct", "Annual_Stock_Return_Pct"]].mean().round(2))
