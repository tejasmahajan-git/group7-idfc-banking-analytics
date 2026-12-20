# Group 7 — IDFC First Bank & Peer Banks Quantitative & Machine Learning Analytics Suite

**Assigned Bank:** IDFC First Bank (`IDFCFIRSTB.NS`)  
**Selected Peer Banks:** HDFC Bank (`HDFCBANK.NS`), Axis Bank (`AXISBANK.NS`), ICICI Bank (`ICICIBANK.NS`)

## Group 7 Members
| S.No | Roll No. | SAP ID | Name |
|---|---|---|---|
| 1 | E041 | 80012500470 | Shubham Bhangale |
| 2 | E003 | 80012500671 | Anish Panikar |
| 3 | D056 | 80012500037 | Tejas Mahajan |
| 4 | E019 | 80012500822 | Ishika Padia |
| 5 | F023 | 80012500446 | Karishma Narayanan |
| 6 | E016 | 80012500391 | Harinee Ramesh |

---

## Project Structure & Deliverables

```text
group7-idfc-banking-analytics/
├── app.py                                      # Unified Streamlit App (Point 1 + Point 2 + Automation)
├── requirements.txt                            # Dependencies for Streamlit Cloud deployment
├── data/
│   ├── raw/                                    # Original uploaded Excel workbooks & Group 7 sheet
│   └── processed/                              # Cleaned fundamentals + 5Y, 2Y, 1Y daily NSE stock CSVs
├── src/
│   ├── config.py                               # Group metadata, tickers & constants
│   ├── data_loader.py                          # Automated Excel normalizer + live Yahoo Finance fetcher
│   ├── ml_models.py                            # Point 1: Logistic Regression, Decision Tree, Random Forest
│   ├── portfolio_opt.py                        # Point 2A: Markowitz Efficient Frontier & Monte Carlo
│   ├── ardl_model.py                           # Point 2B: ADF/KPSS, ARDL, Bounds Test, ECM & Spillovers
│   ├── algo_trading.py                         # Point 2C: SMA, RSI, Bollinger, MACD + Grid Optimizer
│   ├── run_all_analyses.py                     # End-to-end automated pipeline & chart/Excel exporter
│   └── generate_reports.py                     # Comprehensive PDF report generator
└── outputs/
    ├── charts/                                 # Publication-grade 240 DPI PNG visualizations
    ├── tables/                                 # Supporting CSVs + Group7_Supporting_Analysis_Workbook.xlsx
    └── reports/
        ├── Part1_ML_Banking_Indicators_Report.pdf
        └── Part2_Stock_Portfolio_ARDL_AlgoTrading_Report.pdf
```

---

## Running Locally & Streamlit Cloud Deployment

### 1. Local Execution
```bash
pip install -r requirements.txt
python src/run_all_analyses.py      # Re-runs all ML, Portfolio, ARDL & Algo Trading pipelines
python src/generate_reports.py      # Regenerates PDF reports
streamlit run app.py                # Launches the interactive web application
```

### 2. Deploying to Streamlit Community Cloud (Point 3)
1. Push this entire folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select the repository, branch (`main`), and main file path: `app.py`.
4. Click **Deploy** — live Yahoo Finance market refresh and all interactive tabs work out-of-the-box.

---

## Automation Highlights
- **1-Click Live Data Refresh** in the Streamlit sidebar (`Refresh Live Market Data`) updates 5Y, 2Y, and 1Y NSE stock price slices directly from Yahoo Finance and clears caches for instant recomputation.
- **Automated Excel Normalization (`data_loader.py`)** automatically detects unit/divisor discrepancies (e.g., INR Millions vs Crores, decimal-encoded ratios, footnote symbols) and logs an auditable cleaning trail.
- **Automated SMA Grid-Search Optimizer (`algo_trading.py`)** scans fast/slow moving-average pairs to surface Sharpe-optimal trading parameters per bank and horizon.
- **Live What-If Bank Health Simulator (`app.py`)** pre-loads IDFC First Bank FY26 CAMELS ratios and evaluates Logistic Regression, Decision Tree, and Random Forest predictions interactively.
