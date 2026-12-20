"""Fetch and persist 5-year, 2-year, and 1-year daily stock price datasets via yfinance."""

from datetime import timedelta
from pathlib import Path
import pandas as pd
import yfinance as yf

from config import BANK_TICKERS, BENCHMARK_TICKERS, DATA_PROCESSED_DIR


def fetch_and_save_stock_data(out_dir: Path = DATA_PROCESSED_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_tickers = {**BANK_TICKERS, **BENCHMARK_TICKERS}
    ticker_list = list(all_tickers.values())
    inv_map = {v: k for k, v in all_tickers.items()}

    raw = yf.download(
        ticker_list,
        period="5y",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("yfinance returned empty DataFrame.")

    # Handle MultiIndex columns (Price, Ticker)
    close = raw["Close"].copy()
    close.columns = [inv_map.get(c, c) for c in close.columns]
    close = close.dropna(how="all").ffill().dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "Date"

    # Also build long OHLCV table for all 4 banks + benchmarks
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
            "Volume": raw["Volume"][ticker].values,
        }).dropna(subset=["Close"])
        ohlcv_frames.append(sub)
    ohlcv_5y = pd.concat(ohlcv_frames, ignore_index=True)

    end_dt = close.index.max()
    dt_2y = end_dt - pd.DateOffset(years=2)
    dt_1y = end_dt - pd.DateOffset(years=1)

    close_5y = close.copy()
    close_2y = close.loc[close.index >= dt_2y].copy()
    close_1y = close.loc[close.index >= dt_1y].copy()

    returns_5y = close_5y.pct_change().dropna()

    close_5y.to_csv(out_dir / "stock_prices_5y_close.csv")
    close_2y.to_csv(out_dir / "stock_prices_2y_close.csv")
    close_1y.to_csv(out_dir / "stock_prices_1y_close.csv")
    ohlcv_5y.to_csv(out_dir / "stock_ohlcv_5y.csv", index=False)
    returns_5y.to_csv(out_dir / "stock_returns_5y.csv")

    return {
        "start_5y": str(close_5y.index.min().date()),
        "end_5y": str(close_5y.index.max().date()),
        "rows_5y": len(close_5y),
        "rows_2y": len(close_2y),
        "rows_1y": len(close_1y),
        "columns": list(close_5y.columns),
    }


if __name__ == "__main__":
    info = fetch_and_save_stock_data()
    print("Stock data downloaded:", info)
