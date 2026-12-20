"""Group 7 — IDFC First Bank & Peer Banks Quantitative Analytics Suite (Streamlit App)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from algo_trading import backtest_strategy, optimize_sma_grid, run_all_algo_strategies
from ardl_model import run_ardl_analysis
from config import (
    BANK_TICKERS,
    CHARTS_DIR,
    DATA_PROCESSED_DIR,
    DEFAULT_RISK_FREE_RATE,
    GROUP_INFO,
    REPORTS_DIR,
    TABLES_DIR,
)
from data_loader import (
    load_clean_fundamentals,
    load_stock_prices,
    refresh_live_stock_data,
)
from ml_models import FEATURE_LABELS, TARGET_DEFINITIONS, run_ml_suite
from portfolio_opt import optimize_portfolio

st.set_page_config(
    page_title="Group 7 · Banking Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Product-grade visual system: restrained navy, cool neutrals and accessible states.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
      --ink: #172033; --muted: #667085; --line: #e7ebf1;
      --surface: #ffffff; --canvas: #f6f8fb; --navy: #17365d;
      --blue: #2764a5; --radius: 14px;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stAppViewContainer"] > .main { background: var(--canvas); }
    [data-testid="stHeader"] { background: rgba(246,248,251,.88); }
    .block-container { max-width: 1600px; padding: 1.6rem 2.2rem 3rem; }
    h1, h2, h3, h4 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -.025em; }
    h1 { font-weight: 800; } h2, h3 { font-weight: 700; }
    p, .stCaption { color: var(--muted); }

    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { font-size: 1.05rem; }
    [data-testid="stSidebar"] [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }

    .hero-banner {
      position: relative; overflow: hidden;
      background: linear-gradient(115deg, #102b4e 0%, #17436d 58%, #23658e 100%);
      padding: 1.8rem 2rem; border: 1px solid rgba(255,255,255,.12);
      border-radius: 18px; color: #fff; margin: .15rem 0 1.4rem;
      box-shadow: 0 12px 30px rgba(18,48,79,.12);
    }
    .hero-banner:after { content: ''; position:absolute; width:280px; height:280px; right:-90px; top:-150px; border:1px solid rgba(255,255,255,.13); border-radius:50%; box-shadow:0 0 0 32px rgba(255,255,255,.035),0 0 0 64px rgba(255,255,255,.025); }
    .hero-banner h1 { margin:0; font-size:clamp(1.35rem,2.2vw,2rem); line-height:1.2; font-weight:800; color:#fff; max-width:1000px; }
    .hero-banner p { margin:.55rem 0 .25rem; font-size:.94rem; line-height:1.55; color:#d8e5f2; max-width:1050px; }
    .badge-pill { display:inline-flex; align-items:center; background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.2); padding:.28rem .7rem; border-radius:999px; font-size:.73rem; font-weight:600; margin:.55rem .35rem 0 0; color:#f4f8fc; }

    [data-testid="stMetric"] { background:var(--surface); border:1px solid var(--line); border-radius:13px; padding:1rem 1.05rem; box-shadow:0 2px 7px rgba(16,24,40,.025); transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease; }
    [data-testid="stMetric"]:hover { transform:translateY(-2px); border-color:#cbd7e5; box-shadow:0 8px 20px rgba(16,24,40,.06); }
    [data-testid="stMetricLabel"] { color:#667085; font-size:.78rem; font-weight:600; }
    [data-testid="stMetricValue"] { color:#172033; font-family:'Manrope',sans-serif; font-weight:700; letter-spacing:-.035em; }
    [data-testid="stMetricDelta"] { font-size:.76rem; }

    .stTabs [data-baseweb="tab-list"] { gap:.3rem; padding:.35rem; background:#edf1f6; border:1px solid #e4e9f0; border-radius:12px; }
    .stTabs [data-baseweb="tab"] { height:2.55rem; padding:0 .95rem; border-radius:9px; color:#536174; font-weight:600; font-size:.82rem; transition:background .18s ease,color .18s ease; }
    .stTabs [aria-selected="true"] { background:#fff !important; color:#17365d !important; box-shadow:0 1px 4px rgba(16,24,40,.09); }
    .stTabs [data-baseweb="tab-highlight"] { background:transparent; }
    .stTabs [data-baseweb="tab-border"] { background:transparent; }

    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stTable"] { background:#fff; border:1px solid var(--line); border-radius:13px; overflow:hidden; box-shadow:0 2px 7px rgba(16,24,40,.025); }
    [data-testid="stDataFrame"] { padding:.15rem; }
    [data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    [data-testid="stExpander"] summary { font-weight:600; color:#344054; }
    div[data-testid="stAlert"] { border-radius:12px; border-width:1px; }

    .stButton > button, .stDownloadButton > button { border-radius:9px; font-weight:600; min-height:2.55rem; transition:transform .16s ease,box-shadow .16s ease,background .16s ease; }
    .stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-1px); box-shadow:0 5px 13px rgba(16,24,40,.10); }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible, input:focus-visible { outline:3px solid rgba(39,100,165,.28); outline-offset:2px; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div { border-radius:9px; }
    [data-testid="stSlider"] [role="slider"] { border-color:#2764a5; }
    hr { border-color:var(--line); }

    @media (max-width: 900px) {
      .block-container { padding:1rem 1rem 2rem; }
      .hero-banner { padding:1.35rem; border-radius:14px; }
      .stTabs [data-baseweb="tab-list"] { overflow-x:auto; flex-wrap:nowrap; }
      .stTabs [data-baseweb="tab"] { white-space:nowrap; }
    }
    @media (max-width: 600px) {
      .block-container { padding:.75rem .7rem 1.5rem; }
      .hero-banner { padding:1.15rem; }
      .hero-banner p { font-size:.85rem; }
      .badge-pill { font-size:.68rem; }
      [data-testid="stMetric"] { padding:.75rem; }
    }
    @media (prefers-reduced-motion: reduce) { *, *:before, *:after { transition:none !important; scroll-behavior:auto !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)

# Consistent Plotly styling across every analytical view.
def render_chart(fig, **kwargs):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#ffffff",
        font=dict(family="DM Sans, sans-serif", color="#344054", size=11),
        title_font=dict(family="Manrope, sans-serif", size=14, color="#172033"),
        hoverlabel=dict(bgcolor="#172033", font_color="#ffffff", bordercolor="#172033"),
        legend=dict(font=dict(size=10), bgcolor="rgba(255,255,255,.78)", bordercolor="#edf0f4", borderwidth=0),
        xaxis=dict(showgrid=True, gridcolor="#eef1f5", zerolinecolor="#dfe5ec", automargin=True),
        yaxis=dict(showgrid=True, gridcolor="#eef1f5", zerolinecolor="#dfe5ec", automargin=True),
    )
    kwargs.setdefault("use_container_width", True)
    return st.plotly_chart(fig, **kwargs)


BANK_COLORS = {
    "IDFC First Bank": "#9B1B30",
    "HDFC Bank": "#1B4F72",
    "Axis Bank": "#7D3C98",
    "ICICI Bank": "#D35400",
    "NIFTY Bank": "#2E86C1",
}


@st.cache_data(show_spinner=False)
def get_fundamentals(four_only: bool) -> pd.DataFrame:
    return load_clean_fundamentals(four_banks_only=four_only)


@st.cache_data(show_spinner=False)
def get_prices(horizon: str) -> pd.DataFrame:
    return load_stock_prices(horizon)


@st.cache_data(show_spinner=False)
def get_ml_results(four_only: bool, target_key: str) -> dict:
    df = get_fundamentals(four_only)
    return run_ml_suite(df, target_key=target_key)


@st.cache_data(show_spinner=False)
def get_portfolio_results(horizon: str, rf: float, max_w: float, n_mc: int) -> dict:
    px = get_prices(horizon)
    return optimize_portfolio(px, rf=rf, max_weight=max_w, n_mc=n_mc)


@st.cache_data(show_spinner=False)
def get_ardl_results(horizon: str, dep_bank: str, maxlag: int, maxorder: int, ic: str) -> dict:
    px = get_prices(horizon)
    return run_ardl_analysis(px, dependent_bank=dep_bank, maxlag=maxlag, maxorder=maxorder, ic=ic)


@st.cache_data(show_spinner=False)
def get_algo_results(horizon: str, tc_bps: float, rf: float) -> dict:
    px = get_prices(horizon)
    return run_all_algo_strategies(px, tc_bps=tc_bps, rf=rf)


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### 🏦 Group 7 Analytics Hub")
    st.caption("**Assigned Bank:** IDFC First Bank (`IDFCFIRSTB.NS`)")
    st.caption("**Peer Banks:** HDFC Bank, Axis Bank, ICICI Bank")

    st.divider()
    st.markdown("#### ⚡ Live Automation")
    if st.button("🔄 Refresh Live Market Data (Yahoo Finance)", use_container_width=True, type="primary"):
        with st.spinner("Fetching latest 5Y/2Y/1Y NSE daily prices..."):
            try:
                info = refresh_live_stock_data()
                st.cache_data.clear()
                st.success(f"Updated {info['rows_5y']} days ({info['start_5y']} -> {info['end_5y']}) via {info['source']}")
            except Exception as exc:
                st.error(f"Live refresh failed: {exc}")

    px_5y_meta = get_prices("5Y")
    st.caption(f"Latest trading date: **{px_5y_meta.index.max().date()}** ({len(px_5y_meta)} days)")

    st.divider()
    global_horizon = st.radio(
        "📅 Primary Stock Horizon",
        options=["1Y", "5Y", "2Y"],
        index=1,
        horizontal=True,
        help="Applies across Portfolio Optimisation, ARDL & Algorithmic Trading tabs.",
    )
    rf_pct = st.slider("Risk-Free Rate (% p.a.)", min_value=4.0, max_value=9.0, value=6.75, step=0.25)
    rf_rate = rf_pct / 100.0

    st.divider()
    with st.expander("👥 Group 7 Team Members", expanded=False):
        st.dataframe(pd.DataFrame(GROUP_INFO["members"]), hide_index=True, use_container_width=True, height=248)


# ==================== HEADER ====================
st.markdown(
    """
    <div class="hero-banner">
        <h1>IDFC First Bank & Peer Banking Quantitative Analytics Platform</h1>
        <p>Group 7 Integrated Deliverable — Machine Learning Indicator Analysis, Markowitz Portfolio Optimisation, ARDL Cointegration & Algorithmic Trading</p>
        <span class="badge-pill">Primary: IDFC First Bank (IDFCFIRSTB.NS)</span>
        <span class="badge-pill">Peers: HDFC Bank • Axis Bank • ICICI Bank</span>
        <span class="badge-pill">Horizons: 1-Year, 2-Year & 5-Year Daily NSE Data</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_hub, tab_ml, tab_port, tab_ardl, tab_algo, tab_dl = st.tabs([
    "🏠 Overview & Live Market",
    "🤖 Part 1: ML Banking Models",
    "📊 Part 2A: Portfolio Optimisation",
    "📈 Part 2B: ARDL Econometrics",
    "⚡ Part 2C: Algorithmic Trading",
    "📁 Reports & Downloads",
])


# ==================== TAB 1: OVERVIEW & LIVE MARKET ====================
with tab_hub:
    px_h = get_prices(global_horizon)
    rets_h = px_h[GROUP_INFO["all_4_banks"]].pct_change().dropna()
    cum_h = (px_h[GROUP_INFO["all_4_banks"]] / px_h[GROUP_INFO["all_4_banks"]].iloc[0]) * 100.0

    st.subheader(f"Live NSE Snapshot — {global_horizon} Window ({px_h.index.min().date()} to {px_h.index.max().date()})")
    cols = st.columns(4)
    for idx, bank in enumerate(GROUP_INFO["all_4_banks"]):
        latest = float(px_h[bank].iloc[-1])
        prev = float(px_h[bank].iloc[-2])
        day_chg = (latest / prev - 1.0) * 100.0
        tot_ret = (latest / float(px_h[bank].iloc[0]) - 1.0) * 100.0
        with cols[idx]:
            st.metric(
                label=f"{'★ ' if bank == 'IDFC First Bank' else ''}{bank}",
                value=f"₹{latest:,.2f}",
                delta=f"{tot_ret:+.2f}% ({global_horizon}) | {day_chg:+.2f}% 1D",
            )

    c1, c2 = st.columns([2.1, 1.0])
    with c1:
        fig_norm = go.Figure()
        for bank in GROUP_INFO["all_4_banks"]:
            fig_norm.add_trace(go.Scatter(
                x=cum_h.index,
                y=cum_h[bank],
                name=bank,
                line=dict(width=3 if bank == "IDFC First Bank" else 2, color=BANK_COLORS[bank]),
            ))
        if "NIFTY Bank" in px_h.columns:
            nb_norm = (px_h["NIFTY Bank"] / px_h["NIFTY Bank"].iloc[0]) * 100.0
            fig_norm.add_trace(go.Scatter(
                x=nb_norm.index,
                y=nb_norm,
                name="NIFTY Bank (Benchmark)",
                line=dict(width=1.8, dash="dot", color=BANK_COLORS["NIFTY Bank"]),
            ))
        fig_norm.update_layout(
            title=f"Indexed Wealth Comparison (Base = 100, {global_horizon})",
            yaxis_title="Indexed Price (Base 100)",
            height=410,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        render_chart(fig_norm, use_container_width=True)

    with c2:
        st.markdown("#### Quick Executive Synthesis")
        port_1y = get_portfolio_results("1Y", rf_rate, 1.0, 2000)
        port_5y = get_portfolio_results("5Y", rf_rate, 1.0, 2000)
        ml_res_default = get_ml_results(True, "High_ROA_Regime")
        best_ml = ml_res_default["metrics"].sort_values("CV_Accuracy", ascending=False).iloc[0]

        st.info(
            f"**Part 1 ML Lead Model:** `{best_ml['Model']}` achieved **{best_ml['CV_Accuracy']:.1f}% CV Accuracy** "
            f"(ROC-AUC `{best_ml['CV_ROC_AUC']:.3f}`) on Group 7's 4 banks. Top drivers: **Bank Scale (Assets)**, "
            f"**Cost-to-Income Ratio**, **GNPA %**, and **CET1 %**."
        )
        msr_5y = port_5y["summary"].loc[port_5y["summary"]["Portfolio"] == "Max Sharpe (Tangency)"].iloc[0]
        msr_1y = port_1y["summary"].loc[port_1y["summary"]["Portfolio"] == "Max Sharpe (Tangency)"].iloc[0]
        st.success(
            f"**Part 2A Portfolio:** Max Sharpe reaches **{msr_5y['Sharpe_Ratio']:.3f}** (5Y, {msr_5y['Exp_Return_Pct']:.1f}% p.a.) "
            f"and **{msr_1y['Sharpe_Ratio']:.3f}** (1Y, {msr_1y['Exp_Return_Pct']:.1f}% p.a.)."
        )
        algo_1y = get_algo_results("1Y", 10.0, rf_rate)["summary"]
        idfc_best_1y = algo_1y[algo_1y["Bank"] == "IDFC First Bank"].sort_values("Strategy_Return_Pct", ascending=False).iloc[0]
        st.warning(
            f"**Part 2C Algo Alpha (IDFC 1Y):** `{idfc_best_1y['Strategy']}` returned **{idfc_best_1y['Strategy_Return_Pct']:+.2f}%** "
            f"vs Buy & Hold **{idfc_best_1y['BuyHold_Return_Pct']:+.2f}%** (Sharpe `{idfc_best_1y['Sharpe_Ratio']:.3f}`)."
        )

    with st.expander("🧹 Automated Data Cleaning & Normalization Audit (Excel -> Clean Panel)"):
        audit_path = DATA_PROCESSED_DIR / "data_cleaning_audit.csv"
        if audit_path.exists():
            st.dataframe(pd.read_csv(audit_path), use_container_width=True, hide_index=True)


# ==================== TAB 2: PART 1 ML MODELS ====================
with tab_ml:
    st.subheader("Part 1: Machine Learning Classification & Indicator Prominence")
    col_ctrl1, col_ctrl2 = st.columns([1.2, 1.8])
    with col_ctrl1:
        scope_choice = st.radio(
            "Dataset Scope",
            options=["Group 7 (4 Selected Banks, N=40)", "All 11 Banks Benchmark (N=110)"],
            index=0,
        )
        four_only = scope_choice.startswith("Group 7")
    with col_ctrl2:
        target_key = st.selectbox(
            "Classification Target Variable",
            options=list(TARGET_DEFINITIONS.keys()),
            format_func=lambda k: TARGET_DEFINITIONS[k]["label"],
            index=0,
        )
    st.caption(TARGET_DEFINITIONS[target_key]["description"])

    ml_res = get_ml_results(four_only, target_key)
    st.markdown("#### 1. Model Performance Comparison (Stratified K-Fold CV & Holdout Test)")
    st.dataframe(ml_res["metrics"], use_container_width=True, hide_index=True)

    c_roc, c_cm = st.columns([1.15, 1.35])
    with c_roc:
        fig_roc = go.Figure()
        for mname, rdata in ml_res["roc_data"].items():
            fig_roc.add_trace(go.Scatter(
                x=rdata["fpr"],
                y=rdata["tpr"],
                mode="lines",
                name=f"{mname} (AUC = {rdata['auc']:.3f})",
                line=dict(width=2.5),
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(
            title="Out-of-Fold ROC Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        render_chart(fig_roc, use_container_width=True)

    with c_cm:
        st.markdown("**Out-of-Fold Confusion Matrices**")
        cm_cols = st.columns(3)
        for idx, (mname, cm) in enumerate(ml_res["confusion_matrices"].items()):
            with cm_cols[idx]:
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Pred 0", "Pred 1"],
                    y=["Act 0", "Act 1"],
                    color_continuous_scale="Blues",
                    title=mname,
                )
                fig_cm.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
                render_chart(fig_cm, use_container_width=True)

    st.markdown("#### 2. Prominent vs Non-Prominent Banking Indicators")
    imp_df = ml_res["importance"]
    fig_imp = px.bar(
        imp_df.sort_values("Consensus_Score", ascending=True),
        x="Consensus_Score",
        y="Indicator",
        color="Prominence_Tier",
        orientation="h",
        color_discrete_map={"Prominent": "#1B4F72", "Moderate": "#2E86C1", "Non-Prominent": "#A0AEC0"},
        title="Consensus Indicator Prominence Score Across Logistic Regression, Decision Tree & Random Forest",
    )
    fig_imp.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20))
    render_chart(fig_imp, use_container_width=True)
    st.dataframe(imp_df, use_container_width=True, hide_index=True)

    col_dt, col_sp = st.columns([1.2, 1.0])
    with col_dt:
        with st.expander("🌳 Decision Tree Interpretable Split Rules", expanded=True):
            st.code(ml_res["dt_rules"], language="text")
    with col_sp:
        with st.expander("⚠️ Sparse / Non-Prominent Reporting Indicators Audit", expanded=True):
            st.dataframe(ml_res["sparse_audit"], use_container_width=True, hide_index=True)

    st.markdown("#### 3. Interactive What-If Bank Health Simulator (Live Inference)")
    st.caption("Pre-loaded with **IDFC First Bank FY26** actuals. Adjust indicators (e.g., lower Cost-to-Income from 74.5% to 52%) to see live predictions across all 3 models.")
    df_4_clean = get_fundamentals(True)
    idfc_fy26 = df_4_clean[(df_4_clean["Bank"] == "IDFC First Bank") & (df_4_clean["FY"] == "FY26")].iloc[0]

    sim_cols = st.columns(4)
    sim_input = {}
    for i, feat in enumerate(ml_res["features"]):
        default_v = float(idfc_fy26[feat]) if pd.notna(idfc_fy26.get(feat)) else float(ml_res["feature_medians"][feat])
        with sim_cols[i % 4]:
            sim_input[feat] = st.number_input(
                FEATURE_LABELS.get(feat, feat),
                value=round(default_v, 2),
                step=0.1,
                key=f"sim_{target_key}_{feat}",
            )

    sim_df = pd.DataFrame([sim_input])
    pred_cols = st.columns(3)
    for idx, (mname, model_pipe) in enumerate(ml_res["fitted_models"].items()):
        prob = float(model_pipe.predict_proba(sim_df)[0, 1]) * 100.0
        pred_cls = int(model_pipe.predict(sim_df)[0])
        with pred_cols[idx]:
            st.metric(
                label=mname,
                value=f"{'Class 1 (Strong/Pos)' if pred_cls == 1 else 'Class 0 (Mod/Neg)'}",
                delta=f"P(Class 1) = {prob:.1f}%",
            )


# ==================== TAB 3: PART 2A PORTFOLIO OPTIMISATION ====================
with tab_port:
    st.subheader("Part 2A: Markowitz Portfolio Optimisation & Monte Carlo Simulation")
    p_ctrl1, p_ctrl2, p_ctrl3 = st.columns(3)
    with p_ctrl1:
        port_horizon = st.selectbox("Horizon Mode", ["Compare 1Y vs 5Y", "1Y", "5Y", "2Y"], index=0)
    with p_ctrl2:
        max_w_pct = st.slider("Max Weight per Bank (%)", min_value=30, max_value=100, value=100, step=5)
    with p_ctrl3:
        n_mc = st.slider("Monte Carlo Random Portfolios", min_value=1000, max_value=8000, value=4000, step=1000)

    horizons_to_show = ["1Y", "5Y"] if port_horizon == "Compare 1Y vs 5Y" else [port_horizon]

    for h_item in horizons_to_show:
        st.markdown(f"### Horizon: {h_item}")
        pres = get_portfolio_results(h_item, rf_rate, max_w_pct / 100.0, n_mc)
        st.caption(f"Sample: **{pres['start_date']}** to **{pres['end_date']}** ({pres['n_days']} trading days)")

        col_ef, col_wt = st.columns([1.45, 1.0])
        with col_ef:
            mc = pres["monte_carlo"]
            ef = pres["efficient_frontier"]
            fig_ef = go.Figure()
            fig_ef.add_trace(go.Scattergl(
                x=mc["Volatility_Pct"],
                y=mc["Return_Pct"],
                mode="markers",
                name="Monte Carlo Portfolios",
                marker=dict(
                    size=4,
                    color=mc["Sharpe"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Sharpe"),
                    opacity=0.55,
                ),
            ))
            if not ef.empty:
                fig_ef.add_trace(go.Scatter(
                    x=ef["Volatility_Pct"],
                    y=ef["Return_Pct"],
                    mode="lines",
                    name="Efficient Frontier",
                    line=dict(color="#E74C3C", width=3),
                ))
            # Overlay optimal portfolios
            sum_df = pres["summary"]
            markers_map = {"Max Sharpe (Tangency)": "star", "Min Volatility (GMV)": "diamond", "Equal Weight (1/N)": "circle"}
            for _, row in sum_df.iterrows():
                if row["Portfolio"] in markers_map:
                    fig_ef.add_trace(go.Scatter(
                        x=[row["Ann_Volatility_Pct"]],
                        y=[row["Exp_Return_Pct"]],
                        mode="markers+text",
                        text=[row["Portfolio"].split(" (")[0]],
                        textposition="top center",
                        name=row["Portfolio"],
                        marker=dict(size=14, symbol=markers_map[row["Portfolio"]], line=dict(width=1.5, color="black")),
                    ))
            # Overlay individual banks
            ast = pres["asset_stats"]
            fig_ef.add_trace(go.Scatter(
                x=ast["Ann_Volatility_Pct"],
                y=ast["Ann_Mean_Return_Pct"],
                mode="markers+text",
                text=ast["Bank"],
                textposition="bottom right",
                name="Individual Banks",
                marker=dict(size=10, color="#1A202C", symbol="x"),
            ))
            fig_ef.update_layout(
                title=f"Markowitz Efficient Frontier ({h_item})",
                xaxis_title="Annualized Volatility (%)",
                yaxis_title="Annualized Expected Return (%)",
                height=420,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0),
            )
            render_chart(fig_ef, use_container_width=True)

        with col_wt:
            w_melt = pres["weights"].melt(id_vars="Portfolio", var_name="Bank", value_name="Weight_Pct")
            fig_w = px.bar(
                w_melt,
                x="Portfolio",
                y="Weight_Pct",
                color="Bank",
                color_discrete_map=BANK_COLORS,
                title=f"Optimal Asset Allocation Weights ({h_item})",
                text_auto=".1f",
            )
            fig_w.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20), yaxis_title="Weight (%)")
            render_chart(fig_w, use_container_width=True)

        c_t1, c_t2 = st.columns([1.15, 1.0])
        with c_t1:
            st.markdown("**Portfolio Summary Metrics**")
            st.dataframe(pres["summary"], use_container_width=True, hide_index=True)
            st.markdown("**Individual Bank Risk-Return Profile**")
            st.dataframe(
                pres["asset_stats"][["Bank", "Total_Return_Pct", "CAGR_Pct", "Ann_Volatility_Pct", "Sharpe_Ratio", "Sortino_Ratio", "Max_Drawdown_Pct"]],
                use_container_width=True,
                hide_index=True,
            )
        with c_t2:
            fig_wl = px.line(
                pres["wealth_curves"],
                title=f"Portfolio Cumulative Wealth Backtest (Base = 100, {h_item})",
            )
            fig_wl.update_layout(height=300, margin=dict(l=15, r=15, t=40, b=15), yaxis_title="Portfolio Value")
            render_chart(fig_wl, use_container_width=True)

            fig_corr = px.imshow(
                pres["correlation"],
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title=f"Daily Return Correlation ({h_item})",
            )
            fig_corr.update_layout(height=270, margin=dict(l=15, r=15, t=40, b=15))
            render_chart(fig_corr, use_container_width=True)
        st.divider()


# ==================== TAB 4: PART 2B ARDL ECONOMETRICS ====================
with tab_ardl:
    st.subheader("Part 2B: ARDL Model, Bounds Testing & Return Spillover Analysis")
    a_c1, a_c2, a_c3, a_c4 = st.columns(4)
    with a_c1:
        ardl_horizon = st.selectbox("ARDL Horizon", ["1Y", "5Y", "2Y"], index=1)
    with a_c2:
        dep_bank = st.selectbox("Dependent Bank (Y)", GROUP_INFO["all_4_banks"], index=0)
    with a_c3:
        ic_choice = st.radio("Lag Selection IC", ["aic", "bic"], horizontal=True)
    with a_c4:
        maxlag_val = st.slider("Max AR / Exog Lags", min_value=2, max_value=6, value=5)

    ares = get_ardl_results(ardl_horizon, dep_bank, maxlag_val, min(3, maxlag_val), ic_choice)
    asum = ardl_summary = ares["summary"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Selected Order", asum["ARDL_Order"])
    m2.metric("Levels Adj R²", f"{asum['Adj_R_Squared']:.4f}")
    m3.metric("Return-Spillover R²", f"{asum['Return_ARDL_R2']*100:.2f}%")
    m4.metric("Durbin-Watson", f"{asum['Durbin_Watson']:.3f}")
    m5.metric("Bounds 5% Decision", "Cointegrated" if asum["Cointegrated_5pct"] else "No Cointegration")

    c_fit, c_oos = st.columns([1.45, 1.0])
    with c_fit:
        fit_df = ares["fitted_series"]
        fig_fit = go.Figure()
        fig_fit.add_trace(go.Scatter(x=fit_df.index, y=fit_df["Actual"], name="Actual Price (₹)", line=dict(color="#1B4F72", width=2)))
        fig_fit.add_trace(go.Scatter(x=fit_df.index, y=fit_df["Fitted"], name="ARDL Fitted (₹)", line=dict(color="#E67E22", width=1.6, dash="dash")))
        fig_fit.update_layout(
            title=f"ARDL In-Sample Fit: {dep_bank} ({ardl_horizon})",
            yaxis_title="Price (₹)",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        render_chart(fig_fit, use_container_width=True)

    with c_oos:
        if not ares["oos_series"].empty:
            oos = ares["oos_series"]
            fig_oos = go.Figure()
            fig_oos.add_trace(go.Scatter(x=oos.index, y=oos["Actual_Price"], name="Actual", line=dict(color="#1B4F72", width=2.5)))
            fig_oos.add_trace(go.Scatter(x=oos.index, y=oos["ARDL_Predicted_Price"], name="ARDL Forecast", line=dict(color="#C0392B", width=2.2, dash="dot")))
            fig_oos.update_layout(
                title=f"20-Day Holdout Forecast (MAPE: {ares['oos_metrics'].get('MAPE_Pct', '-')}%)",
                yaxis_title="Price (₹)",
                height=360,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            render_chart(fig_oos, use_container_width=True)
            st.caption(f"OOS Metrics: {ares['oos_metrics']}")

    st.markdown("#### 1. Stationarity Tests (ADF & KPSS — Log Levels vs First Differences)")
    st.dataframe(ares["stationarity"], use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("#### 2. Pesaran-Shin-Smith Bounds Test for Cointegration")
        st.dataframe(ares["bounds_test"], use_container_width=True, hide_index=True)
        st.caption(f"ECT Speed of Adjustment: `{asum['ECT_Speed_of_Adjustment']}` (p = `{asum['ECT_p_Value']}`)")
    with b2:
        st.markdown("#### 3. Daily Return-Spillover ARDL (Short-Run Co-Movement)")
        st.dataframe(ares["return_spillover_params"], use_container_width=True, hide_index=True)

    with st.expander("📋 Full Log-Level ARDL Short-Run, Long-Run & Diagnostic Tables"):
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Log-Level ARDL Parameters**")
            st.dataframe(ares["short_run_params"], use_container_width=True, hide_index=True)
        with d2:
            st.markdown("**UECM Long-Run Equilibrium Multipliers**")
            st.dataframe(ares["long_run_params"], use_container_width=True, hide_index=True)
        st.json(asum)


# ==================== TAB 5: PART 2C ALGORITHMIC TRADING ====================
with tab_algo:
    st.subheader("Part 2C: Algorithmic Trading Backtester & Parameter Optimizer")
    t_c1, t_c2, t_c3, t_c4 = st.columns(4)
    with t_c1:
        algo_horizon = st.selectbox("Backtest Horizon", ["1Y", "5Y", "2Y"], index=0)
    with t_c2:
        algo_bank = st.selectbox("Focus Bank", GROUP_INFO["all_4_banks"], index=0)
    with t_c3:
        algo_strat = st.selectbox("Strategy", ["RSI Mean Reversion", "SMA Crossover", "Bollinger Bands", "MACD Momentum"], index=0)
    with t_c4:
        tc_bps = st.slider("Transaction Cost (bps/trade)", min_value=0, max_value=50, value=10, step=5)

    algo_all = get_algo_results(algo_horizon, float(tc_bps), rf_rate)
    st.markdown(f"#### 1. All 4 Banks × 4 Strategies Leaderboard ({algo_horizon})")
    st.dataframe(
        algo_all["summary"].sort_values(["Bank", "Sharpe_Ratio"], ascending=[True, False]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(f"#### 2. Interactive Strategy Tuning & Signal Inspector — {algo_bank} ({algo_strat})")
    p_cols = st.columns(3)
    custom_params = {}
    if algo_strat == "SMA Crossover":
        custom_params["sma_fast"] = p_cols[0].slider("Fast SMA Window", 5, 50, 20, 5)
        custom_params["sma_slow"] = p_cols[1].slider("Slow SMA Window", 30, 200, 50, 10)
    elif algo_strat == "RSI Mean Reversion":
        custom_params["rsi_window"] = p_cols[0].slider("RSI Period", 7, 28, 14, 1)
        custom_params["rsi_low"] = float(p_cols[1].slider("Oversold Buy (<)", 15, 45, 30, 5))
        custom_params["rsi_high"] = float(p_cols[2].slider("Overbought Exit (>)", 55, 85, 70, 5))
    elif algo_strat == "Bollinger Bands":
        custom_params["bb_window"] = p_cols[0].slider("Bollinger Window", 10, 40, 20, 5)
        custom_params["bb_std"] = p_cols[1].slider("Std Dev Multiplier", 1.5, 3.0, 2.0, 0.25)
    elif algo_strat == "MACD Momentum":
        custom_params["macd_fast"] = p_cols[0].slider("MACD Fast EMA", 6, 18, 12, 1)
        custom_params["macd_slow"] = p_cols[1].slider("MACD Slow EMA", 18, 40, 26, 2)
        custom_params["macd_signal"] = p_cols[2].slider("Signal EMA", 5, 15, 9, 1)

    px_algo = get_prices(algo_horizon)[algo_bank]
    bt_custom = backtest_strategy(px_algo, strategy=algo_strat, tc_bps=float(tc_bps), rf=rf_rate, **custom_params)
    bm = bt_custom["metrics"]
    sig_df = bt_custom["signals"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Strategy Return", f"{bm['Strategy_Return_Pct']:+.2f}%", delta=f"Alpha: {bm['Excess_Return_Pct']:+.2f}%")
    k2.metric("Buy & Hold Return", f"{bm['BuyHold_Return_Pct']:+.2f}%")
    k3.metric("Sharpe Ratio", f"{bm['Sharpe_Ratio']:.3f}")
    k4.metric("Max Drawdown", f"{bm['Max_Drawdown_Pct']:.2f}%", delta=f"B&H: {bm['BuyHold_Max_DD_Pct']:.2f}%")
    k5.metric("Trades / Win Rate", f"{bm['Completed_Trades']} | {bm['Win_Rate_Pct']}%")

    fig_bt = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.55, 0.45],
        subplot_titles=(f"{algo_bank} Price & Trading Signals ({algo_strat})", "Equity Curve: Strategy vs Buy & Hold (Base = 100)"),
    )
    fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["Price"], name="Close Price", line=dict(color="#1A202C", width=1.8)), row=1, col=1)
    if "SMA_Fast" in sig_df.columns:
        fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["SMA_Fast"], name="SMA Fast", line=dict(color="#2E86C1", width=1.3)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["SMA_Slow"], name="SMA Slow", line=dict(color="#E67E22", width=1.3)), row=1, col=1)
    if "BB_Upper" in sig_df.columns:
        fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["BB_Upper"], name="BB Upper", line=dict(color="gray", dash="dot", width=1)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["BB_Lower"], name="BB Lower", line=dict(color="gray", dash="dot", width=1)), row=1, col=1)

    buys = sig_df[sig_df["Trade_Event"] == 1.0]
    sells = sig_df[sig_df["Trade_Event"] == -1.0]
    fig_bt.add_trace(go.Scatter(x=buys.index, y=buys["Price"], mode="markers", name="BUY Signal", marker=dict(symbol="triangle-up", size=11, color="#27AE60")), row=1, col=1)
    fig_bt.add_trace(go.Scatter(x=sells.index, y=sells["Price"], mode="markers", name="EXIT Signal", marker=dict(symbol="triangle-down", size=11, color="#C0392B")), row=1, col=1)

    fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["Strategy_Equity"], name="Algo Strategy", line=dict(color="#1B4F72", width=2.5)), row=2, col=1)
    fig_bt.add_trace(go.Scatter(x=sig_df.index, y=sig_df["BuyHold_Equity"], name="Buy & Hold", line=dict(color="#95A5A6", width=2, dash="dash")), row=2, col=1)
    fig_bt.update_layout(height=600, margin=dict(l=20, r=20, t=45, b=20))
    render_chart(fig_bt, use_container_width=True)

    with st.expander("🚀 Automated SMA Parameter Grid Optimizer (Marks for Automation)", expanded=False):
        if st.button(f"Run Automated Grid Search on {algo_bank} ({algo_horizon})"):
            grid_df = optimize_sma_grid(px_algo, tc_bps=float(tc_bps))
            st.dataframe(grid_df.head(12), use_container_width=True, hide_index=True)
            piv = grid_df.pivot(index="SMA_Fast", columns="SMA_Slow", values="Sharpe_Ratio")
            fig_hm = px.imshow(piv, text_auto=".2f", color_continuous_scale="RdYlGn", title=f"SMA Sharpe Ratio Heatmap ({algo_bank}, {algo_horizon})")
            render_chart(fig_hm, use_container_width=True)


# ==================== TAB 6: REPORTS & DOWNLOADS ====================
with tab_dl:
    st.subheader("Project Deliverables & Supporting Documents")
    st.markdown("Download the comprehensive PDF reports, supporting Excel workbook, and cleaned CSV datasets directly from the app.")

    dl_items = [
        ("📄 Part 1 Comprehensive Report (PDF) — ML Models & Indicator Analysis", REPORTS_DIR / "Part1_ML_Banking_Indicators_Report.pdf", "application/pdf"),
        ("📄 Part 2 Comprehensive Report (PDF) — Portfolio, ARDL & Algorithmic Trading", REPORTS_DIR / "Part2_Stock_Portfolio_ARDL_AlgoTrading_Report.pdf", "application/pdf"),
        ("📊 Supporting Analysis Workbook (Multi-Sheet Excel)", TABLES_DIR / "Group7_Supporting_Analysis_Workbook.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("🧹 Cleaned 4-Bank Fundamentals (CSV)", DATA_PROCESSED_DIR / "banks_fundamentals_4banks_clean.csv", "text/csv"),
        ("📈 5-Year Daily Stock Prices (CSV)", DATA_PROCESSED_DIR / "stock_prices_5y_close.csv", "text/csv"),
        ("📈 2-Year Daily Stock Prices (CSV)", DATA_PROCESSED_DIR / "stock_prices_2y_close.csv", "text/csv"),
        ("📈 1-Year Daily Stock Prices (CSV)", DATA_PROCESSED_DIR / "stock_prices_1y_close.csv", "text/csv"),
    ]

    for label, fpath, mime in dl_items:
        c_l, c_r = st.columns([2.5, 1.0])
        c_l.markdown(f"**{label}**  \n`{fpath.name}`")
        if fpath.exists():
            c_r.download_button(
                label="⬇️ Download",
                data=fpath.read_bytes(),
                file_name=fpath.name,
                mime=mime,
                use_container_width=True,
                key=f"dl_{fpath.name}",
            )
        else:
            c_r.caption("Pending generation")
