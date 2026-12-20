"""Download 5Y daily OHLCV + Adj Close from Yahoo Finance using Windows Schannel (via PowerShell)."""

import json
import subprocess
from pathlib import Path
import pandas as pd

from config import BANK_TICKERS, BENCHMARK_TICKERS, DATA_PROCESSED_DIR


def _fetch_chart_json(ticker: str, range_str: str = "5y", interval: str = "1d") -> dict:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={range_str}&interval={interval}&events=div%2Csplits"
    ps_cmd = (
        f"$ProgressPreference='SilentlyContinue'; "
        f"$r = Invoke-RestMethod -Uri '{url}' -Headers @{{'User-Agent'='Mozilla/5.0'}}; "
        f"$r | ConvertTo-Json -Depth 10 -Compress"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def parse_chart_to_df(payload: dict, asset_name: str, ticker: str) -> pd.DataFrame:
    result = payload["chart"]["result"][0]
    ts = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose", quote["close"])
    dates = pd.to_datetime(ts, unit="s").tz_localize("UTC").tz_convert("Asia/Kolkata").normalize().tz_localize(None)
    df = pd.DataFrame({
        "Date": dates,
        "Asset": asset_name,
        "Ticker": ticker,
        "Open": quote["open"],
        "High": quote["high"],
        "Low": quote["low"],
        "Close": quote["close"],
        "AdjClose": adj,
        "Volume": quote["volume"],
    })
    df = df.dropna(subset=["Close"]).drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    # Use AdjClose when available and positive, else Close
    df["Price"] = df["AdjClose"].where(df["AdjClose"].notna() & (df["AdjClose"] > 0), df["Close"])
    return df


def main():
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_tickers = {**BANK_TICKERS, **BENCHMARK_TICKERS}
    frames = []
    close_cols = {}

    for asset, ticker in all_tickers.items():
        print(f"Fetching {asset} ({ticker})...")
        payload = _fetch_chart_json(ticker)
        df = parse_chart_to_df(payload, asset, ticker)
        frames.append(df)
        close_cols[asset] = df.set_index("Date")["Price"]
        print(f"  -> {len(df)} rows from {df['Date'].min().date()} to {df['Date'].max().date()}, latest={df['Price'].iloc[-1]:.2f}")

    close_5y = pd.DataFrame(close_cols).sort_index().ffill().dropna()
    close_5y.index.name = "Date"

    end_dt = close_5y.index.max()
    close_2y = close_5y.loc[close_5y.index >= end_dt - pd.DateOffset(years=2)].copy()
    close_1y = close_5y.loc[close_5y.index >= end_dt - pd.DateOffset(years=1)].copy()
    returns_5y = close_5y.pct_change().dropna()
    ohlcv_5y = pd.concat(frames, ignore_index=True)

    close_5y.to_csv(DATA_PROCESSED_DIR / "stock_prices_5y_close.csv")
    close_2y.to_csv(DATA_PROCESSED_DIR / "stock_prices_2y_close.csv")
    close_1y.to_csv(DATA_PROCESSED_DIR / "stock_prices_1y_close.csv")
    returns_5y.to_csv(DATA_PROCESSED_DIR / "stock_returns_5y.csv")
    ohlcv_5y.to_csv(DATA_PROCESSED_DIR / "stock_ohlcv_5y.csv", index=False)

    print(
        f"\nSaved datasets successfully!\n"
        f"5Y: {len(close_5y)} trading days ({close_5y.index.min().date()} to {close_5y.index.max().date()})\n"
        f"2Y: {len(close_2y)} trading days ({close_2y.index.min().date()} to {close_2y.index.max().date()})\n"
        f"1Y: {len(close_1y)} trading days ({close_1y.index.min().date()} to {close_1y.index.max().date()})"
    )


if __name__ == "__main__":
    main()
