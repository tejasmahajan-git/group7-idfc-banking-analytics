"""Generate comprehensive, publication-grade PDF reports for Part 1 & Part 2."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CHARTS_DIR, GROUP_INFO, REPORTS_DIR, TABLES_DIR


COMMON_CSS = """
@page {
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-size: 8.5pt;
        color: #64748B;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    @bottom-left {
        content: "Group 7 | IDFC First Bank Quantitative Analytics";
        font-size: 8.5pt;
        color: #64748B;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
}
body {
    font-family: 'Segoe UI', Arial, Helvetica, sans-serif;
    font-size: 9.6pt;
    line-height: 1.48;
    color: #1E293B;
    margin: 0;
}
.cover-header {
    background: linear-gradient(135deg, #0F2C59 0%, #1B4F72 100%);
    color: #FFFFFF;
    padding: 20px 24px;
    border-radius: 8px;
    margin-bottom: 14px;
}
.cover-header h1 {
    margin: 0 0 6px 0;
    font-size: 17pt;
    line-height: 1.25;
    color: #FFFFFF;
}
.cover-header .sub {
    font-size: 10pt;
    color: #E2E8F0;
    margin: 0;
}
.meta-grid {
    display: flex;
    gap: 14px;
    margin-bottom: 14px;
}
.meta-box {
    flex: 1;
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1B4F72;
    border-radius: 6px;
    padding: 9px 12px;
    font-size: 8.8pt;
}
h2 {
    color: #0F2C59;
    font-size: 12.2pt;
    border-bottom: 2px solid #1B4F72;
    padding-bottom: 3px;
    margin-top: 15px;
    margin-bottom: 8px;
    page-break-after: avoid;
}
h3 {
    color: #1B4F72;
    font-size: 10.4pt;
    margin-top: 11px;
    margin-bottom: 5px;
    page-break-after: avoid;
}
p { margin: 5px 0 7px 0; text-align: justify; }
ul, ol { margin: 4px 0 8px 18px; padding: 0; }
li { margin-bottom: 3px; }
table {
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.3pt;
    page-break-inside: avoid;
}
th {
    background: #1B4F72;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 5px 6px;
    border: 1px solid #1B4F72;
}
td {
    padding: 4px 6px;
    border: 1px solid #CBD5E1;
}
tr:nth-child(even) td { background: #F8FAFC; }
.callout {
    background: #EFF6FF;
    border-left: 4px solid #1D4ED8;
    padding: 8px 12px;
    border-radius: 4px;
    margin: 8px 0;
    font-size: 9.1pt;
}
.callout-warn {
    background: #FEF3C7;
    border-left: 4px solid #D97706;
    padding: 8px 12px;
    border-radius: 4px;
    margin: 8px 0;
    font-size: 9.1pt;
}
.chart-wrap {
    text-align: center;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
}
.chart-wrap img {
    max-width: 100%;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
}
.chart-cap {
    font-size: 8.2pt;
    color: #475569;
    margin-top: 3px;
    font-style: italic;
}
.page-break { page-break-before: always; }
code {
    background: #F1F5F9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.5pt;
}
pre {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 8px 10px;
    font-size: 8.0pt;
    line-height: 1.35;
    white-space: pre-wrap;
    page-break-inside: avoid;
}
"""


def _img_b64(fname: str) -> str:
    p = CHARTS_DIR / fname
    b = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b}"


def _df_to_html(rows: list, cols: list | None = None, headers: list | None = None) -> str:
    df = pd.DataFrame(rows)
    if cols:
        df = df[cols]
    if headers:
        df.columns = headers
    return df.to_html(index=False, border=0, escape=True)


def _group_roster_html() -> str:
    return _df_to_html(
        GROUP_INFO["members"],
        cols=["roll_no", "sap_id", "name"],
        headers=["Roll No.", "SAP ID", "Student Name"],
    )


def _html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    browser = str(chrome if chrome.exists() else edge)
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def build_part1_report(snap: dict, out_dir: Path) -> Path:
    ml11_lr = next(m for m in snap["ml_11_metrics"] if m["Model"] == "Logistic Regression")
    ml11_rf = next(m for m in snap["ml_11_metrics"] if m["Model"] == "Random Forest")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{COMMON_CSS}</style></head><body>

<div class="cover-header">
  <h1>Part 1 Comprehensive Report: Machine Learning Tools & Banking Indicator Analysis</h1>
  <p class="sub">Group 7 | Assigned Bank: IDFC First Bank | Peer Banks: HDFC Bank, Axis Bank, ICICI Bank (FY17–FY26)</p>
</div>

<div class="meta-grid">
  <div class="meta-box">
    <strong>Project Scope & Assignment</strong><br>
    • <strong>Assigned Bank:</strong> IDFC First Bank<br>
    • <strong>Peer Cohort:</strong> HDFC Bank, Axis Bank, ICICI Bank<br>
    • <strong>Panel Horizon:</strong> FY17–FY26 (40 bank-year observations)<br>
    • <strong>Models Applied:</strong> Logistic Regression, Decision Tree, Random Forest
  </div>
  <div class="meta-box">
    <strong>Group 7 Roster</strong>
    {_group_roster_html()}
  </div>
</div>

<h2>1. Executive Summary</h2>
<p>
This report evaluates the fundamental financial performance and predictive banking indicators of <strong>IDFC First Bank</strong> alongside three major private-sector peers—<strong>HDFC Bank, Axis Bank, and ICICI Bank</strong>—across ten fiscal years (FY17–FY26). Following strict data auditing and unit normalization across the raw financial workbooks, three supervised machine learning classifiers taught in class (<strong>Logistic Regression</strong>, <strong>Decision Tree</strong>, and <strong>Random Forest</strong>) were trained and validated using 5-fold stratified cross-validation and holdout testing.
</p>
<div class="callout">
  <strong>Headline Findings:</strong> On the primary classification task—identifying <em>High Profitability Regimes (ROA &ge; 1.25%)</em> from non-profitability CAMELS &amp; valuation indicators—<strong>Logistic Regression achieved 92.5% CV accuracy (ROC-AUC 0.930)</strong>, followed by <strong>Random Forest at 87.5% CV accuracy (ROC-AUC 0.950)</strong> and <strong>Decision Tree at 85.0% CV accuracy (ROC-AUC 0.889)</strong>. Across all three models, <strong>Bank Scale (Log Total Assets)</strong>, <strong>Cost-to-Income Ratio</strong>, <strong>Gross NPA (%)</strong>, and <strong>CET1 Capital Ratio</strong> emerge as the prominent indicators, whereas <strong>Net Interest Margin (NIM %)</strong>, <strong>CRAR (%)</strong>, <strong>Loan-to-Deposit (%)</strong>, and <strong>Annual Stock Return (%)</strong>—along with sparsely reported operational risk metrics—are non-prominent discriminators.
</div>

<h2>2. Data Collection, Auditing & Normalization</h2>
<p>
Raw financial statements from the class banking workbook covered 21 annual metrics across FY17–FY26. Prior to modelling, an automated normalization pipeline (<code>src/data_loader.py</code>) audited and resolved four structural inconsistencies in the raw sheets:
</p>
<ul>
  <li><strong>Monetary Scale Harmonization:</strong> ICICI Bank, Axis Bank, and IDFC First Bank reported Balance Sheet and Profit figures in ₹ Crore (Divisor = 10 applied to ₹ Millions), whereas HDFC Bank values remained in ₹ Millions (10&times; higher). Dividing HDFC Bank monetary rows by 10 aligned all four banks to uniform ₹ Crore.</li>
  <li><strong>HDFC FY17–FY21 Net Profit Duplication:</strong> In the raw HDFC sheet, FY17–FY21 Net Profit cells duplicated Total Assets. These five entries were reconstructed via <code>Total Assets &times; (ROA% / 100)</code> for analytical consistency.</li>
  <li><strong>Decimal vs. Percentage Encoding &amp; Footnote Symbols:</strong> Decimal-stored ratios in HDFC Bank (e.g., Cost-to-Income <code>0.434</code>, CRAR <code>0.146</code>, NNPA <code>0.0041</code>, Loan-to-Deposit <code>0.903</code>, Stock Return <code>0.343</code>) were converted to percentage points, and footnote daggers (<code>†</code>) and en-dashes (<code>–</code>) in IDFC First Bank were parsed cleanly.</li>
  <li><strong>Sparse Reporting Audit:</strong> Four indicators had &gt;50% missingness in the 4-bank cohort (<em>Stock Volatility</em> 77.5% missing, <em>Fraud Amount</em> 65.0%, <em>Customer Complaints</em> 55.0%, <em>Fraud Cases</em> 55.0%) and were audited separately rather than imputed into the core ML matrix.</li>
</ul>

<div class="chart-wrap">
  <img src="{_img_b64('ml_idfc_vs_peers.png')}" alt="IDFC vs Peers">
  <div class="chart-cap">Figure 1: Ten-year CAMELS trajectory (FY17–FY26) comparing IDFC First Bank against HDFC, Axis, and ICICI Bank.</div>
</div>

<h2>3. Machine Learning Methodology & Target Formulation</h2>
<p>
To ensure zero target leakage while preserving economic interpretability, the primary target classifies whether a bank-year achieved a <strong>High Profitability Regime (ROA &ge; 1.25%)</strong>—an industry benchmark separating mature high-return franchises (21 observations: HDFC, post-FY21 ICICI, post-FY24 Axis) from transition/turnaround years (19 observations: IDFC First Bank across FY17–FY26, and FY17–FY21 Axis/ICICI). Accounting profit ratios (ROA, ROE, Net Profit) were strictly excluded from the 12 predictors: <em>Log Total Assets, Cost-to-Income, GNPA, NNPA, CET1, CRAR, NIM, Loan-to-Deposit, LCR, Deposits/Assets, P/B Ratio, and Annual Stock Return</em>.
</p>
<p>
Missing values (&lt;13% on core features) were imputed using training-fold medians inside scikit-learn <code>Pipeline</code> objects, with <code>StandardScaler</code> applied for Logistic Regression. In addition, two sensitivity checks were conducted: (i) predicting <em>Positive Annual Stock Return (&gt; 0%)</em> on the 4-bank cohort (N=38), and (ii) validating the primary ROA model across the broader 11-bank workbook (N=110).
</p>

<h2>4. Empirical Results Across All Three Models</h2>
<h3>4.1 Primary Target: High Profitability Regime (Group 7 — 4 Banks, N = 40)</h3>
{_df_to_html(snap['ml_roa_metrics'])}

<div class="chart-wrap">
  <img src="{_img_b64('ml_model_comparison.png')}" alt="ML Model Comparison">
  <div class="chart-cap">Figure 2: Cross-validated Accuracy, F1-Score, and Out-of-Fold ROC Curves across Logistic Regression, Decision Tree, and Random Forest.</div>
</div>

<ul>
  <li><strong>Logistic Regression (92.5% CV Accuracy, AUC = 0.930):</strong> Performs best in accuracy and F1 (92.68%) because the linear decision boundary in standardized CAMELS space cleanly separates large-scale, low-cost banks from IDFC First Bank and stressed-asset years without overfitting on N=40.</li>
  <li><strong>Random Forest (87.5% CV Accuracy, AUC = 0.950):</strong> Achieves the highest ROC-AUC across both CV (0.950) and Holdout Test (0.960), capturing non-linear threshold interactions between asset quality (GNPA/NNPA) and cost efficiency.</li>
  <li><strong>Decision Tree (85.0% CV Accuracy, AUC = 0.889):</strong> Provides transparent banking rules while sacrificing minor generalization smoothness relative to the 200-tree ensemble.</li>
</ul>

<h3>4.2 Sensitivity Checks: Stock Return Target (N=38) &amp; 11-Bank Benchmark (N=110)</h3>
<p>
When predicting contemporaneous <strong>Positive Annual Stock Return (&gt; 0%)</strong> from annual balance-sheet ratios, CV accuracy drops to 57.9%–60.5% (AUC 0.38–0.54), demonstrating that annual equity returns are driven largely by forward-looking market cycles and valuation re-rating (<em>P/B Ratio</em> is #1) rather than lagging accounting ratios—motivating the daily stock-price econometric and algorithmic analyses in Part 2. Meanwhile, expanding the primary ROA model to all <strong>11 banks (N=110)</strong> confirms strong robustness (Logistic Regression {ml11_lr['CV_Accuracy']}% CV accuracy, Test AUC {ml11_lr['Test_ROC_AUC']}; Random Forest {ml11_rf['CV_Accuracy']}% CV accuracy, Test AUC {ml11_rf['Test_ROC_AUC']}).
</p>
{_df_to_html(snap['ml_11_metrics'])}

<div class="page-break"></div>
<h2>5. Prominent vs. Non-Prominent Indicators Analysis</h2>
<p>
To rigorously rank indicator importance without single-model bias, a <strong>Consensus Prominence Score</strong> was computed as the average normalized importance across four lenses: Logistic Regression standardized <code>|coef|</code>, Decision Tree Gini importance, Random Forest Gini (MDI), and Random Forest Permutation Importance (ROC-AUC drop).
</p>

<div class="chart-wrap">
  <img src="{_img_b64('ml_indicator_prominence.png')}" alt="Indicator Prominence">
  <div class="chart-cap">Figure 3: Consensus Indicator Prominence Ranking and Model-Wise Weight Breakdown (4-Bank Dataset, N=40).</div>
</div>

{_df_to_html(snap['ml_roa_importance'], cols=['Rank','Indicator','LogReg_Coef','DT_Importance_Pct','RF_Gini_Pct','RF_Perm_Norm_Pct','Consensus_Score','Prominence_Tier'], headers=['Rank','Banking Indicator','LogReg Coef','DT Gini %','RF Gini %','RF Perm %','Consensus %','Tier'])}

<h3>5.1 Prominent Indicators (Consistent Drivers Across Models)</h3>
<ol>
  <li><strong>Bank Scale — Log10 Total Assets (Consensus: 42.8%, LogReg +1.00, DT 87.0%, RF 26.6%):</strong> The single strongest discriminator. Mega-banks (HDFC ₹49.1L Cr, ICICI ₹23.7L Cr, Axis ₹19.5L Cr in FY26) amortize fixed branch/technology costs over massive balance sheets compared to IDFC First Bank (₹4.0L Cr).</li>
  <li><strong>Cost-to-Income Ratio (Consensus: 18.9%, LogReg &minus;1.17, RF 17.9%):</strong> Carries the largest negative linear weight. IDFC First Bank's high Cost-to-Income (72.5%–79.4% during retail branch build-out) directly compresses ROA below 1.25% despite strong asset growth, whereas HDFC (~38%–40%) and ICICI (~38%–40%) convert revenue cleanly to bottom-line ROA.</li>
  <li><strong>Gross NPA % (Consensus: 8.9%, LogReg &minus;1.01, RF 13.2%):</strong> Captures credit-cycle regime shifts. High GNPA spikes during FY18–FY20 pushed ICICI (8.84%) and Axis (6.77%) below 1.25% ROA; post-FY22 asset cleanup propelled both above 1.4%–2.4% ROA.</li>
  <li><strong>CET1 Capital Ratio (Consensus: 5.7%, LogReg +0.71, RF 6.1%):</strong> Higher core equity buffers reflect retained earnings strength and support lower funding risk.</li>
</ol>

<h3>5.2 Moderate &amp; Non-Prominent Indicators</h3>
<ul>
  <li><strong>Moderate Contributors:</strong> <em>P/B Multiple</em> (5.7%), <em>Deposits/Total Assets</em> (5.2%), <em>Net NPA %</em> (4.9%), and <em>Liquidity Coverage Ratio</em> (4.7%) add secondary signal in tree ensembles.</li>
  <li><strong>Non-Prominent Indicators:</strong>
    <ul>
      <li><strong>Net Interest Margin (NIM %, Consensus: 0.3%):</strong> Counterintuitively non-prominent! IDFC First Bank boasts the <em>highest</em> NIM among all four banks (5.75%–6.36% in FY22–FY26) vs. HDFC (3.34%–4.33%), yet delivers lower ROA because higher-yielding retail/micro-lending carries structurally higher operating costs (Cost-to-Income ~73%). Thus high NIM alone does not distinguish high-ROA banks.</li>
      <li><strong>CRAR % (0.8%):</strong> Redundant alongside CET1% due to high multicollinearity.</li>
      <li><strong>Loan-to-Deposit Ratio (1.1%) &amp; Annual Stock Return (1.0%):</strong> Stable across peers or noisy year-to-year, contributing minimal incremental classification lift.</li>
      <li><strong>Sparse Operational Metrics (Excluded):</strong> <em>Stock Volatility</em> (77.5% missing), <em>Fraud Amount</em> (65.0%), <em>Customer Complaints</em> (55.0%), and <em>Fraud Cases</em> (55.0%) lack standardized disclosures across the 4 banks.</li>
    </ul>
  </li>
</ul>

<h3>5.3 Decision Tree Interpretable Rules &amp; Strategic Takeaway for IDFC First Bank</h3>
<pre>{snap['ml_roa_dt_rules']}</pre>
<div class="callout-warn">
  <strong>Strategic Implication for IDFC First Bank:</strong> Having already improved GNPA from 4.15% (FY21) to 1.61% (FY26) and expanded NIM above 5.7%, IDFC First Bank's primary bottleneck preventing transition into the High-ROA (&ge;1.25%) tier is its <strong>Cost-to-Income Ratio (74.5% in FY26)</strong>. As operating leverage matures and Cost-to-Income moderates toward 55%–60% on growing asset scale, all three ML models project a decisive shift into the High-ROA peer cohort.
</div>

</body></html>"""
    html_path = out_dir / "part1_report.html"
    pdf_path = out_dir / "Part1_ML_Banking_Indicators_Report.pdf"
    html_path.write_text(html, encoding="utf-8")
    _html_to_pdf(html_path, pdf_path)
    html_path.unlink(missing_ok=True)
    return pdf_path


def build_part2_report(snap: dict, out_dir: Path) -> Path:
    dt = snap["dates"]
    a1 = snap["ardl_1y_summary"]
    a5 = snap["ardl_5y_summary"]
    g1 = snap["idfc_grid_1y_top"][0]
    g5 = snap["idfc_grid_5y_top"][0]

    ml11_lr = next(m for m in snap["ml_11_metrics"] if m["Model"] == "Logistic Regression")
    ml11_rf = next(m for m in snap["ml_11_metrics"] if m["Model"] == "Random Forest")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{COMMON_CSS}</style></head><body>

<div class="cover-header">
  <h1>Part 2 Comprehensive Report: Daily Stock Analysis — Portfolio Optimisation, ARDL &amp; Algorithmic Trading</h1>
  <p class="sub">Group 7 | Assigned Bank: IDFC First Bank (IDFCFIRSTB.NS) | Peers: HDFC Bank, Axis Bank, ICICI Bank</p>
</div>

<div class="meta-grid">
  <div class="meta-box">
    <strong>Historical Market Horizons (Yahoo Finance / NSE)</strong><br>
    • <strong>5-Year Window:</strong> {dt['5Y_start']} to {dt['5Y_end']} ({dt['5Y_days']} trading days)<br>
    • <strong>2-Year Window:</strong> {dt['2Y_start']} to {dt['2Y_end']} ({dt['2Y_days']} trading days)<br>
    • <strong>1-Year Window:</strong> {dt['1Y_start']} to {dt['1Y_end']} ({dt['1Y_days']} trading days)<br>
    • <strong>Risk-Free Proxy:</strong> 6.75% p.a. (Indian 91D T-Bill / G-Sec benchmark)
  </div>
  <div class="meta-box">
    <strong>Group 7 Roster</strong>
    {_group_roster_html()}
  </div>
</div>

<h2>1. Executive Summary &amp; Stock Risk-Return Profile</h2>
<p>
This report analyzes daily adjusted equity prices for <strong>IDFC First Bank</strong>, <strong>HDFC Bank</strong>, <strong>Axis Bank</strong>, and <strong>ICICI Bank</strong> across 1-year and 5-year horizons (with 2-year historical files also archived and selectable in the interactive Streamlit app). Three quantitative frameworks are evaluated: (1) <strong>Markowitz Mean-Variance Portfolio Optimisation</strong>, (2) <strong>Autoregressive Distributed Lag (ARDL) Econometric Modelling &amp; Bounds Testing</strong>, and (3) <strong>Rule-Based Algorithmic Trading Strategies with Transaction-Cost Backtesting</strong>.
</p>

<h3>1.1 Individual Bank Performance Comparison (1-Year vs. 5-Year)</h3>
<p><strong>1-Year Horizon ({dt['1Y_start']} to {dt['1Y_end']}):</strong></p>
{_df_to_html(snap['port_1y_stats'], cols=['Bank','Start_Price','End_Price','Total_Return_Pct','Ann_Volatility_Pct','Sharpe_Ratio','Max_Drawdown_Pct'])}
<p><strong>5-Year Horizon ({dt['5Y_start']} to {dt['5Y_end']}):</strong></p>
{_df_to_html(snap['port_5y_stats'], cols=['Bank','Start_Price','End_Price','Total_Return_Pct','CAGR_Pct','Ann_Volatility_Pct','Sharpe_Ratio','Max_Drawdown_Pct'])}

<p>
Over the full <strong>5-year cycle</strong>, all four private banks delivered positive cumulative returns led by <strong>ICICI Bank (+139.6%, CAGR 19.5%, Sharpe 0.656)</strong> and <strong>Axis Bank (+109.4%, CAGR 16.3%)</strong>, while <strong>IDFC First Bank (+79.8%, CAGR 12.7%)</strong> exhibited the highest annualized volatility (<strong>30.9%</strong>) and deepest drawdown (<strong>&minus;46.7%</strong>). Over the recent <strong>1-year window</strong>, divergence widened sharply: ICICI (+21.6%) and Axis (+14.4%) outperformed while IDFC First Bank (&minus;2.5%) and HDFC Bank (&minus;9.1%) consolidated—creating fertile ground for active portfolio allocation and mean-reversion trading.
</p>

<h2>2. Markowitz Portfolio Optimisation (1-Year &amp; 5-Year)</h2>
<p>
Using daily log/simple return covariance matrices (annualized at 252 trading days) and 4,000+ Monte Carlo Dirichlet simulations, four benchmark allocations were derived under long-only constraints: <strong>Maximum Sharpe (Tangency)</strong>, <strong>Minimum Volatility (GMV)</strong>, <strong>Equal Weight (1/N = 25% each)</strong>, and <strong>Inverse-Volatility (Risk Parity)</strong>.
</p>

<div class="chart-wrap">
  <img src="{_img_b64('portfolio_efficient_frontier_1y_5y.png')}" alt="Efficient Frontier 1Y and 5Y">
  <div class="chart-cap">Figure 1: Markowitz Efficient Frontier &amp; Monte Carlo Cloud for 1-Year (left) and 5-Year (right) Horizons.</div>
</div>

<h3>2.1 Optimal Portfolio Summary &amp; Asset Weights</h3>
<p><strong>1-Year Portfolio Summary &amp; Weights (%):</strong></p>
{_df_to_html(snap['port_1y_summary'])}
{_df_to_html(snap['port_1y_weights'])}

<p><strong>5-Year Portfolio Summary &amp; Weights (%):</strong></p>
{_df_to_html(snap['port_5y_summary'])}
{_df_to_html(snap['port_5y_weights'])}

<div class="chart-wrap">
  <img src="{_img_b64('portfolio_weights_wealth.png')}" alt="Weights and Wealth">
  <div class="chart-cap">Figure 2: 5-Year Optimal Asset Allocations and Cumulative Wealth Backtest vs. NIFTY Bank Benchmark.</div>
</div>

<div class="callout">
  <strong>Portfolio Key Takeaways:</strong> (1) In both horizons, <strong>ICICI Bank</strong> anchors the Tangency (Max Sharpe) portfolio (100% in 1Y due to negative excess returns in IDFC/HDFC; 80.7% in 5Y paired with 11.7% Axis and 7.6% IDFC First Bank), reaching a 5Y Sharpe of <strong>0.668</strong> and growing ₹100 to <strong>₹236.77</strong>. (2) The <strong>Minimum Volatility (GMV)</strong> portfolio lowers risk to <strong>17.40%</strong> (5Y) and <strong>19.99%</strong> (1Y) by allocating ~33%–35% to defensive <strong>HDFC Bank</strong> and ~44% to ICICI Bank, while retaining 10%–13% in IDFC First Bank for diversification benefit (5Y return correlation with HDFC is only ~0.27).
</div>

<div class="page-break"></div>
<h2>3. ARDL Econometric Model &amp; Bounds Testing (1-Year &amp; 5-Year)</h2>
<p>
To examine dynamic price linkages and short-run return spillovers from large-cap peers onto <strong>IDFC First Bank</strong>, we specify an Autoregressive Distributed Lag (ARDL) model in log-prices with optimal lags selected by AIC, accompanied by Augmented Dickey-Fuller (ADF) and KPSS stationarity tests, Pesaran-Shin-Smith (2001) Bounds Testing for cointegration, Error Correction (UECM), and a stationary Return-Spillover ARDL specification.
</p>

<h3>3.1 Unit Root &amp; Stationarity Diagnostics (5-Year Log-Levels vs. First Differences)</h3>
{_df_to_html(snap['ardl_5y_stationarity'], cols=['Bank','ADF_Level_Stat','ADF_Level_p','KPSS_Level_p','ADF_Diff_Stat','ADF_Diff_p','Integration_Order'])}
<p>
Across both 1Y and 5Y horizons, all four bank log-price series are non-stationary in levels (ADF p &gt; 0.07) and strictly stationary after first differencing (ADF p &lt; 0.02, KPSS p &gt; 0.04), confirming every series is <strong>I(1)</strong> and validating ARDL bounds methodology (no I(2) variables).
</p>

<h3>3.2 Model Fit, Pesaran Bounds Test &amp; Residual Diagnostics</h3>
<table>
  <thead><tr><th>Metric</th><th>1-Year ARDL</th><th>5-Year ARDL</th></tr></thead>
  <tbody>
    <tr><td>Selected Levels Order (AIC)</td><td>{a1['ARDL_Order']}</td><td>{a5['ARDL_Order']}</td></tr>
    <tr><td>Levels R&sup2; / Adj. R&sup2;</td><td>{a1['R_Squared']} / {a1['Adj_R_Squared']}</td><td>{a5['R_Squared']} / {a5['Adj_R_Squared']}</td></tr>
    <tr><td>Bounds Test F-Statistic (Case 3)</td><td>{snap['ardl_1y_bounds'][1]['F_Statistic']} (5% I(1)={snap['ardl_1y_bounds'][1]['I(1)_Upper_Bound']})</td><td>{snap['ardl_5y_bounds'][1]['F_Statistic']} (5% I(1)={snap['ardl_5y_bounds'][1]['I(1)_Upper_Bound']})</td></tr>
    <tr><td>Long-Run Cointegration Decision (5%)</td><td>No Cointegration</td><td>No Cointegration</td></tr>
    <tr><td>ECT Speed of Adjustment (p-val)</td><td>{a1['ECT_Speed_of_Adjustment']} (p={a1['ECT_p_Value']})</td><td>{a5['ECT_Speed_of_Adjustment']} (p={a5['ECT_p_Value']})</td></tr>
    <tr><td>Durbin-Watson / Ljung-Box p / ARCH-LM p</td><td>{a1['Durbin_Watson']} / {a1['LjungBox_p']} / {a1['ARCH_LM_p']}</td><td>{a5['Durbin_Watson']} / {a5['LjungBox_p']} / {a5['ARCH_LM_p']}</td></tr>
    <tr><td>Return-Spillover ARDL Order &amp; R&sup2;</td><td>{a1['Return_ARDL_Order']} (R&sup2;={a1['Return_ARDL_R2']*100:.2f}%)</td><td>{a5['Return_ARDL_Order']} (R&sup2;={a5['Return_ARDL_R2']*100:.2f}%)</td></tr>
    <tr><td>20-Day Holdout Forecast (MAPE / Dir. Acc.)</td><td>{snap['ardl_1y_oos'].get('MAPE_Pct','-')}% / {snap['ardl_1y_oos'].get('Directional_Accuracy_Pct','-')}%</td><td>{snap['ardl_5y_oos'].get('MAPE_Pct','-')}% / {snap['ardl_5y_oos'].get('Directional_Accuracy_Pct','-')}%</td></tr>
  </tbody>
</table>

<div class="chart-wrap">
  <img src="{_img_b64('ardl_fit_and_spillover.png')}" alt="ARDL Fit and Spillovers">
  <div class="chart-cap">Figure 3: 5-Year ARDL In-Sample Fit, 20-Day Out-of-Sample Forecast, and Stationary Return-Spillover Coefficients.</div>
</div>

<h3>3.3 Short-Run Return Spillover Drivers (5-Year Stationary ARDL)</h3>
{_df_to_html(snap['ardl_5y_spillover'])}
<p>
<strong>Econometric Interpretation:</strong> While stock price <em>levels</em> exhibit no long-run cointegration (Bounds F = 1.22 in 1Y and 0.85 in 5Y, both below the 5% lower bound 2.88)—consistent with weak-form market efficiency and IDFC First Bank's idiosyncratic mid-cap trajectory—the <strong>stationary Return-Spillover ARDL</strong> proves highly significant short-run co-movement (explaining <strong>25.4%</strong> of IDFC daily return variance in 1Y and <strong>20.6%</strong> in 5Y). Specifically, contemporaneous daily returns of <strong>Axis Bank (+0.370, p&lt;0.001)</strong>, <strong>HDFC Bank (+0.204, p&lt;0.001)</strong>, and <strong>ICICI Bank (+0.168, p=0.001)</strong> transmit positive sector beta shocks to IDFC First Bank, with 1-day and 2-day lagged spillovers from HDFC and ICICI also statistically significant (p&lt;0.05) in the 1Y window. Residual diagnostics confirm zero serial correlation (DW &approx; 2.05–2.11, Ljung-Box p &gt; 0.36) and no residual ARCH effects (p &gt; 0.97).
</p>

<div class="page-break"></div>
<h2>4. Algorithmic Trading Backtests &amp; Parameter Automation (1Y &amp; 5Y)</h2>
<p>
Four systematic rules were backtested across all four banks with <strong>strict next-day execution</strong> (zero look-ahead bias) and <strong>10 bps (0.10%) per-trade transaction cost</strong>: (1) <em>SMA Crossover (20/50)</em>, (2) <em>RSI Mean Reversion (14-day, Buy &lt;30 / Exit &gt;70)</em>, (3) <em>Bollinger Bands (20-day, 2&sigma;)</em>, and (4) <em>MACD Momentum (12/26/9)</em>.
</p>

<div class="chart-wrap">
  <img src="{_img_b64('algo_trading_equity_curves.png')}" alt="Algo Trading Equity Curves">
  <div class="chart-cap">Figure 4: IDFC First Bank 1Y &amp; 5Y Strategy Equity Curves vs. Buy-and-Hold and 5Y Sharpe Ratio Matrix Across All 4 Banks.</div>
</div>

<h3>4.1 Backtest Results Summary (1-Year Horizon)</h3>
{_df_to_html(snap['algo_1y_summary'], cols=['Bank','Strategy','Strategy_Return_Pct','BuyHold_Return_Pct','Excess_Return_Pct','Sharpe_Ratio','Max_Drawdown_Pct','Completed_Trades','Win_Rate_Pct'], headers=['Bank','Strategy','Strat Ret%','B&H Ret%','Alpha%','Sharpe','Max DD%','Trades','Win%'])}

<h3>4.2 Backtest Results Summary (5-Year Horizon)</h3>
{_df_to_html(snap['algo_5y_summary'], cols=['Bank','Strategy','Strategy_Return_Pct','BuyHold_Return_Pct','Excess_Return_Pct','Sharpe_Ratio','Max_Drawdown_Pct','Completed_Trades','Win_Rate_Pct'], headers=['Bank','Strategy','Strat Ret%','B&H Ret%','Alpha%','Sharpe','Max DD%','Trades','Win%'])}

<div class="callout">
  <strong>Algorithmic Trading Findings:</strong>
  <ul>
    <li><strong>1-Year Regime (Mean Reversion Dominates):</strong> Because IDFC First Bank (&minus;2.48%) and HDFC Bank (&minus;9.06%) experienced range-bound pullbacks over the past year, <strong>RSI Mean Reversion</strong> captured oversold bounces cleanly—delivering <strong>+26.47% on IDFC First Bank (Sharpe 0.917, 100% win rate, +28.95% alpha over Buy &amp; Hold)</strong> and <strong>+10.97% on HDFC Bank (+20.03% alpha)</strong> while cutting max drawdown from &minus;31.6% to &minus;19.9%.</li>
    <li><strong>5-Year Regime (Trend-Following Captures Multi-Year Expansion on IDFC):</strong> Over 5 years, <strong>SMA (20/50) Crossover on IDFC First Bank</strong> generated <strong>+127.61% total return (Sharpe 0.604) vs. +79.77% Buy &amp; Hold (+47.84% alpha)</strong>, reducing drawdown from &minus;46.7% to &minus;34.4% by sitting out the 2024–25 correction. Conversely, on secular compounder ICICI Bank (+139.6% B&amp;H), RSI Mean Reversion achieved the highest risk-adjusted Sharpe (<strong>0.733</strong>, Max DD only &minus;11.7%).</li>
    <li><strong>Automated Grid Search Optimization:</strong> Running the built-in SMA grid optimizer over (5–30) &times; (30–150) windows on IDFC First Bank identifies <strong>SMA({g5['SMA_Fast']}, {g5['SMA_Slow']})</strong> in 5Y (Sharpe {g5['Sharpe_Ratio']}, Return +{g5['Strategy_Return_Pct']}%, Max DD {g5['Max_Drawdown_Pct']}%) and <strong>SMA({g1['SMA_Fast']}, {g1['SMA_Slow']})</strong> in 1Y (Sharpe {g1['Sharpe_Ratio']}, Return +{g1['Strategy_Return_Pct']}%, Win Rate {g1['Win_Rate_Pct']}%) as top parameter pairs—demonstrated live in the Streamlit app.</li>
  </ul>
</div>

<h2>5. Integrated Streamlit &amp; GitHub Application (Point 3)</h2>
<p>
All analyses from Point 1 and Point 2 are fully integrated into <code>app.py</code> for GitHub + Streamlit Cloud deployment. Key interactive and automated capabilities for the live demonstration include: (1) <strong>1-Click Live Yahoo Finance Market Refresh</strong> updating 5Y/2Y/1Y datasets on demand, (2) <strong>Interactive Markowitz Efficient Frontier &amp; Weight Cap Sliders</strong>, (3) <strong>Dynamic ARDL Dependent-Bank &amp; Lag-Criterion Selector</strong> with Bounds Test &amp; OOS Forecasting, (4) <strong>Real-Time Algorithmic Trading Parameter Tuner &amp; Automated Grid Optimizer</strong>, and (5) <strong>Live ML What-If Bank Health Simulator</strong> pre-loaded with IDFC First Bank FY26 actuals.
</p>

</body></html>"""
    html_path = out_dir / "part2_report.html"
    pdf_path = out_dir / "Part2_Stock_Portfolio_ARDL_AlgoTrading_Report.pdf"
    html_path.write_text(html, encoding="utf-8")
    _html_to_pdf(html_path, pdf_path)
    html_path.unlink(missing_ok=True)
    return pdf_path


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    snap = json.loads((TABLES_DIR / "analysis_snapshot.json").read_text(encoding="utf-8"))
    p1 = build_part1_report(snap, REPORTS_DIR)
    p2 = build_part2_report(snap, REPORTS_DIR)
    print(f"Generated PDF reports:\n  1. {p1}\n  2. {p2}")


if __name__ == "__main__":
    main()
