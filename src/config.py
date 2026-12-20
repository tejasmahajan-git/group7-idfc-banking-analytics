"""Configuration and constants for Group 7 IDFC First Bank Financial Analytics."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
TABLES_DIR = OUTPUTS_DIR / "tables"
REPORTS_DIR = OUTPUTS_DIR / "reports"

GROUP_INFO = {
    "group_name": "Group 7",
    "assigned_bank": "IDFC First Bank",
    "peer_banks": ["HDFC Bank", "Axis Bank", "ICICI Bank"],
    "all_4_banks": ["IDFC First Bank", "HDFC Bank", "Axis Bank", "ICICI Bank"],
    "members": [
        {"name": "Shubham Bhangale"},
        {"name": "Anish Panikar"},
        {"name": "Tejas Mahajan"},
        {"name": "Ishika Padia"},
        {"name": "Karishma Narayanan"},
        {"name": "Harinee Ramesh"},
    ],
}

BANK_TICKERS = {
    "IDFC First Bank": "IDFCFIRSTB.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Axis Bank": "AXISBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
}

BENCHMARK_TICKERS = {
    "NIFTY Bank": "^NSEBANK",
    "NIFTY 50": "^NSEI",
}

# Indian 10-Year / 91-Day T-Bill proxy risk-free rate (annualized)
DEFAULT_RISK_FREE_RATE = 0.0675
TRADING_DAYS_PER_YEAR = 252
