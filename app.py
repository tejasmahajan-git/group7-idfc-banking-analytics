"""Group 7 — IDFC First Bank & Peer Banks Quantitative Analytics Suite (Streamlit App).

Redesigned research terminal. Backend modules in ``src/`` are untouched; every
data call keeps its original signature and return contract.
"""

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

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
PAPER = "#F1F3F0"
CARD = "#FFFFFF"
INK = "#0D1A19"
INK_2 = "#41504D"
MUTED = "#7B8885"
LINE = "#DDE3DF"
FOREST = "#0E2321"
FOREST_2 = "#153431"
MAROON = "#9B1B30"
TEAL = "#1F7A6D"
BRASS = "#B8893A"
UP = "#12805C"
DOWN = "#C23A4B"

BANK_COLORS = {
    "IDFC First Bank": MAROON,
    "HDFC Bank": "#1D4E89",
    "Axis Bank": "#7A3E8E",
    "ICICI Bank": "#D2691E",
    "NIFTY Bank": "#5C6B68",
}
SERIES_COLORS = [MAROON, "#1D4E89", "#7A3E8E", "#D2691E", TEAL, BRASS, "#5C6B68"]

# Streamlit renamed ``use_container_width`` to ``width="stretch"`` in 1.50.
_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
FILL = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');

:root{
  --paper:#F1F3F0; --card:#FFFFFF; --ink:#0D1A19; --ink2:#41504D; --mute:#7B8885; --line:#DDE3DF;
  --forest:#0E2321; --forest2:#153431; --maroon:#9B1B30; --teal:#1F7A6D; --brass:#B8893A;
  --up:#12805C; --down:#C23A4B; --r:14px;
}
html,body,[class*="css"],.stApp{font-family:'Hanken Grotesk',system-ui,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums;}
.stApp{background:var(--paper);}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1680px;padding:1.1rem 2.4rem 4rem;}
h1,h2,h3,h4{font-family:'Hanken Grotesk',sans-serif;color:var(--ink);letter-spacing:-.02em;font-weight:650;}
h4{font-size:1.05rem;margin-top:1.6rem;}
p,.stCaption,[data-testid="stCaptionContainer"]{color:var(--mute);}
:focus-visible{outline:2px solid var(--maroon)!important;outline-offset:2px;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:var(--forest);border-right:1px solid #1F4340;}
[data-testid="stSidebar"] > div:first-child{padding:1.1rem .95rem 1.5rem;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,
[data-testid="stSidebar"] li,[data-testid="stSidebar"] summary{color:#DCE8E5;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] small{color:#8FA8A3;}
[data-testid="stSidebar"] hr{border-color:#21443F;margin:1rem 0;}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:var(--forest2);border:1px solid #24504A;border-radius:12px;}
[data-testid="stSidebar"] .stButton > button{background:var(--maroon);border:1px solid #B52A41;color:#fff;border-radius:10px;font-weight:650;min-height:2.7rem;}
[data-testid="stSidebar"] .stButton > button:hover{background:#B2223A;border-color:#D14058;}
.brand{display:flex;align-items:center;gap:12px;padding:.2rem 0 1.2rem;}
.brand-mark{width:42px;height:42px;border-radius:11px;display:grid;place-items:center;background:var(--maroon);
  color:#fff;font:400 24px 'Instrument Serif',serif;letter-spacing:-.02em;box-shadow:inset 0 0 0 1px rgba(255,255,255,.18);}
.brand-name{font:400 22px 'Instrument Serif',serif;color:#F4F8F7;line-height:1.05;}
.brand-sub{color:#8FA8A3;font-size:11.5px;margin-top:3px;}
.side-label{color:#8FA8A3;font-size:12px;font-weight:600;margin:1.1rem 0 .45rem;}
.side-stat{display:flex;justify-content:space-between;align-items:baseline;padding:.45rem 0;border-bottom:1px solid #1F4340;font-size:13px;}
.side-stat b{color:#fff;font-weight:600;}
.side-stat span{color:#8FA8A3;}

[data-testid="stSidebar"] [data-testid="stExpander"] details,
[data-testid="stSidebar"] [data-testid="stExpander"] summary{background:transparent!important;border:0;}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p{color:#F1F7F5!important;font-size:15px;font-weight:650;}
[data-testid="stSidebar"] [data-testid="stExpander"] summary svg{color:#8FC7BC;}
.team{display:flex;flex-direction:column;gap:6px;padding:.1rem 0 .3rem;}
.member{display:flex;align-items:center;gap:12px;padding:.6rem .7rem;border-radius:10px;background:#0E2321;border:1px solid #24504A;}
.member.me{border-color:#B52A41;box-shadow:inset 3px 0 0 var(--maroon);}
.avatar{width:36px;height:36px;border-radius:50%;display:grid;place-items:center;flex:none;background:#1D4A45;color:#F1F7F5;font-weight:700;font-size:14px;}
.member.me .avatar{background:var(--maroon);}
.m-name{color:#F4F8F7;font-weight:650;font-size:15px;line-height:1.25;}
.m-meta{color:#9DB8B3;font-size:13px;margin-top:2px;}

/* ---------- ticker + hero ---------- */
.tape{overflow:hidden;white-space:nowrap;border:1px solid var(--line);border-radius:12px;background:var(--card);margin-bottom:.9rem;}
.tape-track{display:inline-block;padding:.55rem 0;animation:tape 70s linear infinite;}
.tape:hover .tape-track{animation-play-state:paused;}
.tape-item{display:inline-flex;gap:8px;align-items:baseline;padding:0 1.6rem;border-right:1px solid var(--line);font-size:13px;}
.tape-item b{font-weight:650;}
.tape-item .px{color:var(--ink2);}
@keyframes tape{from{transform:translateX(0)}to{transform:translateX(-50%)}}

.hero{display:grid;grid-template-columns:1.25fr 1fr;gap:0;border-radius:20px;overflow:hidden;margin-bottom:1.3rem;
  box-shadow:0 1px 0 rgba(13,26,25,.04),0 20px 44px -24px rgba(14,35,33,.45);}
.hero-l{background:var(--forest);padding:2.3rem 2.4rem 2rem;position:relative;}
.hero-l:before{content:'';position:absolute;inset:0;pointer-events:none;
  background:repeating-linear-gradient(90deg,rgba(255,255,255,.028) 0 1px,transparent 1px 96px);}
.hero-kicker{color:#8FC7BC;font-size:13px;font-weight:600;margin-bottom:1rem;position:relative;}
.hero-l h1{font:400 clamp(2.1rem,3.6vw,3.5rem)/1.04 'Instrument Serif',serif;color:#F5F9F8;margin:0;letter-spacing:-.015em;max-width:620px;position:relative;}
.hero-l p{color:#B5CBC6;font-size:.98rem;line-height:1.65;margin:1.1rem 0 1.4rem;max-width:560px;position:relative;}
.hero-chips{display:flex;flex-wrap:wrap;gap:8px;position:relative;}
.hero-chip{color:#E3F0ED;border:1px solid rgba(255,255,255,.2);border-radius:999px;padding:.32rem .8rem;font-size:12.5px;font-weight:500;}
.hero-r{background:#fff;padding:1.7rem 2rem 1.3rem;display:flex;flex-direction:column;justify-content:space-between;border-left:4px solid var(--maroon);}
.hero-r .lbl{color:var(--mute);font-size:13px;font-weight:600;}
.hero-r .big{font:400 clamp(2.6rem,4.6vw,4.4rem)/1 'Instrument Serif',serif;letter-spacing:-.02em;color:var(--ink);margin:.35rem 0 .5rem;}
.hero-r .row{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:.8rem;}
.hero-r svg{width:100%;height:92px;display:block;}
@media(max-width:1000px){.hero{grid-template-columns:1fr}}

/* ---------- nav ---------- */
.st-key-nav{margin:0 0 .4rem;}
.st-key-nav [data-testid="stRadio"] > label{display:none;}
.st-key-nav div[role="radiogroup"]{display:flex;flex-wrap:wrap;gap:2px;border-bottom:1px solid var(--line);}
.st-key-nav label[data-baseweb="radio"]{margin:0;padding:.7rem 1.05rem;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px;transition:color .15s,border-color .15s;}
.st-key-nav label[data-baseweb="radio"] > div:first-child{display:none;}
.st-key-nav label[data-baseweb="radio"] p{color:var(--ink2);font-weight:600;font-size:14.5px;margin:0;}
.st-key-nav label[data-baseweb="radio"]:hover p{color:var(--ink);}
.st-key-nav label[data-baseweb="radio"]:has(input:checked){border-bottom-color:var(--maroon);}
.st-key-nav label[data-baseweb="radio"]:has(input:checked) p{color:var(--maroon);}

/* ---------- headings, cards ---------- */
.view-head{margin:1.3rem 0 1.2rem;}
.view-head h2{font:400 clamp(1.9rem,2.8vw,2.6rem)/1.08 'Instrument Serif',serif;margin:0 0 .35rem;letter-spacing:-.01em;}
.view-head p{margin:0;max-width:760px;font-size:.98rem;line-height:1.6;color:var(--ink2);}
.sec{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;margin:2.1rem 0 .7rem;padding-top:1rem;border-top:1px solid var(--line);}
.sec b{font-size:1.12rem;font-weight:650;letter-spacing:-.01em;}
.sec span{color:var(--mute);font-size:13px;}

.kpi{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:1rem 1.1rem .8rem;height:100%;position:relative;overflow:hidden;}
.kpi.hot{border-color:#E3BDC4;box-shadow:inset 3px 0 0 var(--maroon);}
.kpi-top{display:flex;justify-content:space-between;align-items:center;gap:8px;}
.kpi-name{font-weight:650;font-size:13.5px;color:var(--ink2);display:flex;align-items:center;gap:8px;}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;}
.kpi-val{font:400 2.1rem/1.1 'Instrument Serif',serif;letter-spacing:-.01em;margin:.55rem 0 .15rem;}
.kpi-sub{color:var(--mute);font-size:12.5px;}
.kpi svg{width:100%;height:46px;display:block;margin-top:.5rem;}
.stat{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:.95rem 1.1rem;height:100%;}
.stat-l{color:var(--mute);font-size:12.5px;font-weight:600;margin-bottom:.3rem;}
.stat-v{font:400 1.85rem/1.1 'Instrument Serif',serif;letter-spacing:-.01em;}
.stat-s{color:var(--mute);font-size:12.5px;margin-top:.25rem;}
.stat.up .stat-v{color:var(--up);} .stat.down .stat-v{color:var(--down);} .stat.brand .stat-v{color:var(--maroon);}
.chip{display:inline-block;border-radius:999px;padding:.12rem .55rem;font-size:12px;font-weight:650;}
.chip.up{background:#E1F3EB;color:var(--up);} .chip.down{background:#FBE5E8;color:var(--down);} .chip.flat{background:#EDF0EE;color:var(--ink2);}
.signal{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--teal);border-radius:12px;padding:.9rem 1rem;margin-bottom:.65rem;}
.signal h5{margin:0 0 .3rem;font-size:13px;font-weight:650;color:var(--teal);letter-spacing:0;}
.signal div{font-size:13.5px;line-height:1.6;color:var(--ink2);}
.signal b{color:var(--ink);}
.meter{height:8px;border-radius:99px;background:#E8ECE9;overflow:hidden;margin:.6rem 0 .25rem;}
.meter i{display:block;height:100%;border-radius:99px;}
.file-row{display:flex;align-items:center;gap:14px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:.85rem 1.1rem;margin-bottom:.1rem;}
.file-ico{width:38px;height:38px;border-radius:9px;display:grid;place-items:center;background:#EDF1EF;font-size:17px;flex:none;}
.file-t{font-weight:650;font-size:14px;line-height:1.35;} .file-m{color:var(--mute);font-size:12.5px;}
.foot{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);color:var(--mute);font-size:12.5px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem;}

/* ---------- native widgets ---------- */
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stTable"]{background:var(--card);border:1px solid var(--line);border-radius:var(--r);overflow:hidden;}
[data-testid="stDataFrame"]{padding:2px;}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line);border-radius:12px;}
[data-testid="stExpander"] summary{font-weight:650;color:var(--ink);}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:.9rem 1.05rem;}
[data-testid="stMetricLabel"]{color:var(--mute);font-weight:600;}
[data-testid="stMetricValue"]{font-family:'Instrument Serif',serif;font-weight:400;letter-spacing:-.01em;}
div[data-testid="stAlert"]{border-radius:12px;}
.stButton > button,.stDownloadButton > button{border-radius:10px;font-weight:650;border:1px solid var(--line);min-height:2.5rem;transition:border-color .15s,box-shadow .15s;}
.stButton > button:hover,.stDownloadButton > button:hover{border-color:var(--maroon);color:var(--maroon);}
[data-baseweb="select"] > div,[data-baseweb="input"] > div{border-radius:10px!important;}
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:40px;padding:0 14px;font-weight:600;}
.stTabs [aria-selected="true"]{color:var(--maroon)!important;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--maroon)!important;}

@media(max-width:1100px){.block-container{padding:1rem 1.1rem 3rem}.hero-l,.hero-r{padding:1.5rem}}
@media(max-width:650px){.block-container{padding:.6rem .7rem 2rem}.kpi-val{font-size:1.7rem}}
@media(prefers-reduced-motion:reduce){.tape-track{animation:none}*{transition:none!important}}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Presentation helpers
# --------------------------------------------------------------------------- #
def html(markup: str) -> None:
    st.markdown(markup.replace("\n", ""), unsafe_allow_html=True)


def tone_of(v: float) -> str:
    return "up" if v > 0 else "down" if v < 0 else "flat"


def chip(v: float, suffix: str = "%", label: str = "") -> str:
    return f'<span class="chip {tone_of(v)}">{label}{v:+.2f}{suffix}</span>'


def sparkline(values, color: str, fill: bool = True, n: int = 90) -> str:
    v = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(v) < 2:
        return ""
    if len(v) > n:
        v = v[np.linspace(0, len(v) - 1, n).astype(int)]
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or 1.0
    xs = np.linspace(0, 200, len(v))
    ys = 46 - ((v - lo) / span) * 40 - 3
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f'<polygon points="0,46 {pts} 200,46" fill="{color}" opacity=".10"/>' if fill else ""
    return (
        f'<svg viewBox="0 0 200 46" preserveAspectRatio="none" aria-hidden="true">{area}'
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>'
    )


def stat_card(label: str, value: str, sub: str = "", tone: str = "") -> str:
    sub_html = f'<div class="stat-s">{sub}</div>' if sub else ""
    return f'<div class="stat {tone}"><div class="stat-l">{label}</div><div class="stat-v">{value}</div>{sub_html}</div>'


def view_header(title: str, description: str) -> None:
    html(f'<div class="view-head"><h2>{title}</h2><p>{description}</p></div>')


def section(title: str, note: str = "") -> None:
    note_html = f"<span>{note}</span>" if note else ""
    html(f'<div class="sec"><b>{title}</b>{note_html}</div>')


def render_chart(fig, hover: str | None = "x unified", **kwargs):
    """One Plotly look for every analytical view."""
    fig.update_layout(
        template="plotly_white",
        colorway=SERIES_COLORS,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Hanken Grotesk, sans-serif", color=INK_2, size=12),
        title=dict(font=dict(family="Hanken Grotesk, sans-serif", size=15, color=INK), x=0.01, xanchor="left"),
        hoverlabel=dict(bgcolor=FOREST, font_color="#FFFFFF", bordercolor=FOREST, font_family="Hanken Grotesk"),
        legend=dict(font=dict(size=11.5, color=INK_2), bgcolor="rgba(255,255,255,0)", borderwidth=0),
        hovermode=hover if hover else "closest",
        margin=dict(l=24, r=22, t=56, b=28),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, ticks="outside", tickcolor=LINE, automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#EBEFEC", zeroline=False, linecolor="rgba(0,0,0,0)", automargin=True)
    kwargs.setdefault("config", {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
    return st.plotly_chart(fig, **FILL, **kwargs)


def show_df(df: pd.DataFrame, key: str | None = None, height: int | None = None, download: bool = True) -> None:
    cfg = {
        c: st.column_config.NumberColumn(format="%.3f")
        for c in df.columns
        if isinstance(c, str) and pd.api.types.is_float_dtype(df[c])
    }
    extra = {"height": height} if height else {}
    st.dataframe(df, hide_index=True, column_config=cfg, **extra, **FILL)
    if download and key:
        st.download_button(
            "Download table (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{key}.csv",
            mime="text/csv",
            key=f"dlx_{key}",
        )


def team_html(members) -> str:
    """Readable member cards in place of a cramped table."""
    from html import escape
    rows = []
    for m in members:
        name = str(m.get("name") or m.get("Name") or "Member")
        roll = str(m.get("roll_no") or m.get("Roll") or "")
        sap = str(m.get("sap_id") or "")
        initials = "".join(w[0] for w in name.split()[:2]).upper() or "?"
        meta = " · ".join(p for p in (roll, sap) if p)
        me = ""
        rows.append(
            f'<div class="member{me}"><div class="avatar">{escape(initials)}</div>'
            f'<div><div class="m-name">{escape(name)}</div><div class="m-meta">{escape(meta)}</div></div></div>'
        )
    return f'<div class="team">{"".join(rows)}</div>'


def probability_meter(prob: float) -> str:
    color = UP if prob >= 50 else DOWN
    return (
        f'<div class="meter"><i style="width:{prob:.1f}%;background:{color}"></i></div>'
        f'<div class="stat-s">Probability of Class 1: <b style="color:{INK}">{prob:.1f}%</b></div>'
    )


# --------------------------------------------------------------------------- #
# Cached data access (signatures unchanged)
# --------------------------------------------------------------------------- #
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
    prices = get_prices(horizon)
    return optimize_portfolio(prices, rf=rf, max_weight=max_w, n_mc=n_mc)


@st.cache_data(show_spinner=False)
def get_ardl_results(horizon: str, dep_bank: str, maxlag: int, maxorder: int, ic: str) -> dict:
    prices = get_prices(horizon)
    return run_ardl_analysis(prices, dependent_bank=dep_bank, maxlag=maxlag, maxorder=maxorder, ic=ic)


@st.cache_data(show_spinner=False)
def get_algo_results(horizon: str, tc_bps: float, rf: float) -> dict:
    prices = get_prices(horizon)
    return run_all_algo_strategies(prices, tc_bps=tc_bps, rf=rf)


BANKS = list(GROUP_INFO["all_4_banks"])
PRIMARY = "IDFC First Bank"

try:
    px_5y_meta = get_prices("5Y")
except Exception as exc:  # pragma: no cover - guards a missing data pipeline
    st.error(
        f"Market data could not be loaded: {exc}. Run the data pipeline or use "
        "Refresh market data in the sidebar once prices are available."
    )
    st.stop()


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    html(
        '<div class="brand"><div class="brand-mark">G7</div>'
        '<div><div class="brand-name">Banking Intelligence</div>'
        '<div class="brand-sub">Quantitative research terminal</div></div></div>'
    )
    html('<div class="side-label">Research universe</div>')
    html(
        f'<div class="side-stat"><b>{PRIMARY}</b><span>IDFCFIRSTB.NS</span></div>'
        '<div class="side-stat"><b>Peers</b><span>HDFC · Axis · ICICI</span></div>'
        f'<div class="side-stat"><b>Latest session</b><span>{px_5y_meta.index.max().date()}</span></div>'
    )

    html('<div class="side-label">Market data</div>')
    if st.button("Refresh market data", **FILL, type="primary"):
        with st.spinner("Refreshing NSE market history…"):
            try:
                info = refresh_live_stock_data()
                st.cache_data.clear()
                st.success(f"Updated {info['rows_5y']} observations from {info['source']}.")
            except Exception as exc:
                st.error(f"Live refresh failed: {exc}. Check your connection and try again.")

    html('<div class="side-label">Global model settings</div>')
    global_horizon = st.radio(
        "Market horizon",
        options=["1Y", "2Y", "5Y"],
        index=2,
        horizontal=True,
        help="Applies to the Overview. Portfolio, ARDL and trading views have their own horizon controls.",
    )
    rf_pct = st.slider(
        "Risk-free rate (% p.a.)",
        min_value=4.0,
        max_value=9.0,
        value=float(round(DEFAULT_RISK_FREE_RATE * 100, 2)) if 4.0 <= DEFAULT_RISK_FREE_RATE * 100 <= 9.0 else 6.75,
        step=0.25,
        help="Used for every Sharpe and Sortino calculation in the app.",
    )
    rf_rate = rf_pct / 100.0

    st.divider()
    with st.expander("Research team", expanded=False):
        html(team_html(GROUP_INFO["members"]))
    html('<div class="brand-sub" style="padding-top:.8rem">Financial Analytics · Group 07</div>')


# --------------------------------------------------------------------------- #
# Hero + ticker (always visible)
# --------------------------------------------------------------------------- #
def ticker_html(prices: pd.DataFrame) -> str:
    items = []
    for name in BANKS + (["NIFTY Bank"] if "NIFTY Bank" in prices.columns else []):
        last, prev = float(prices[name].iloc[-1]), float(prices[name].iloc[-2])
        chg = (last / prev - 1.0) * 100.0
        items.append(
            f'<span class="tape-item"><b>{name}</b><span class="px">{last:,.2f}</span>{chip(chg)}</span>'
        )
    row = "".join(items)
    return f'<div class="tape" role="marquee" aria-label="Latest prices"><div class="tape-track">{row}{row}{row}{row}</div></div>'


def hero_html(prices: pd.DataFrame) -> str:
    s = prices[PRIMARY].dropna()
    last, prev = float(s.iloc[-1]), float(s.iloc[-2])
    day = (last / prev - 1.0) * 100.0
    yr = s.iloc[-252:] if len(s) > 252 else s
    yr_ret = (float(yr.iloc[-1]) / float(yr.iloc[0]) - 1.0) * 100.0
    return (
        '<div class="hero"><div class="hero-l">'
        '<div class="hero-kicker">Group 07 financial analytics research</div>'
        "<h1>IDFC First Bank, measured against its peers.</h1>"
        "<p>Machine-learned bank health, Markowitz portfolios, ARDL cointegration and rule-based trading "
        "strategies in one research workspace.</p>"
        '<div class="hero-chips"><span class="hero-chip">Primary: IDFC First Bank</span>'
        '<span class="hero-chip">Peers: HDFC, Axis, ICICI</span>'
        '<span class="hero-chip">NSE daily data</span></div></div>'
        '<div class="hero-r"><div>'
        f'<div class="lbl">{PRIMARY} · last close</div>'
        f'<div class="big">₹{last:,.2f}</div>'
        f'<div class="row">{chip(day, label="1D ")}{chip(yr_ret, label="1Y ")}</div></div>'
        f"{sparkline(yr, MAROON)}</div></div>"
    )


html(ticker_html(px_5y_meta))
html(hero_html(px_5y_meta))

VIEWS = [
    "Overview",
    "Machine learning",
    "Portfolio lab",
    "ARDL econometrics",
    "Algorithmic trading",
    "Research library",
]
with st.container(key="nav"):
    view = st.radio("Section", VIEWS, horizontal=True, label_visibility="collapsed", key="view")


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def drawdown_series(s: pd.Series) -> pd.Series:
    return (s / s.cummax() - 1.0) * 100.0


def render_overview() -> None:
    view_header(
        "Overview",
        "Price performance, risk and peer positioning for the selected horizon, with the headline "
        "finding from each research workstream.",
    )
    prices = get_prices(global_horizon)
    cols_all = BANKS + (["NIFTY Bank"] if "NIFTY Bank" in prices.columns else [])
    sub = prices[cols_all].dropna(how="all")
    window = f"{prices.index.min().date()} to {prices.index.max().date()}"
    section(f"Market snapshot · {global_horizon}", window)

    cols = st.columns(len(BANKS))
    for idx, bank in enumerate(BANKS):
        s = prices[bank].dropna()
        latest, prev = float(s.iloc[-1]), float(s.iloc[-2])
        day = (latest / prev - 1.0) * 100.0
        tot = (latest / float(s.iloc[0]) - 1.0) * 100.0
        hot = " hot" if bank == PRIMARY else ""
        with cols[idx]:
            html(
                f'<div class="kpi{hot}"><div class="kpi-top"><div class="kpi-name">'
                f'<span class="dot" style="background:{BANK_COLORS[bank]}"></span>{bank}</div>{chip(day, label="1D ")}</div>'
                f'<div class="kpi-val">₹{latest:,.2f}</div>'
                f'<div class="kpi-sub">{tot:+.2f}% over {global_horizon}</div>'
                f"{sparkline(s, BANK_COLORS[bank])}</div>"
            )

    left, right = st.columns([2.1, 1.0], gap="large")
    with left:
        fig = go.Figure()
        for bank in BANKS:
            base = sub[bank].dropna()
            idx_series = base / base.iloc[0] * 100.0
            fig.add_trace(go.Scatter(
                x=idx_series.index, y=idx_series, name=bank,
                line=dict(width=3.2 if bank == PRIMARY else 1.8, color=BANK_COLORS[bank]),
                hovertemplate="%{y:.1f}",
            ))
        if "NIFTY Bank" in sub.columns:
            nb = sub["NIFTY Bank"].dropna()
            nb = nb / nb.iloc[0] * 100.0
            fig.add_trace(go.Scatter(
                x=nb.index, y=nb, name="NIFTY Bank (benchmark)",
                line=dict(width=1.6, dash="dot", color=BANK_COLORS["NIFTY Bank"]), hovertemplate="%{y:.1f}",
            ))
        fig.add_hline(y=100, line=dict(color=LINE, width=1))
        fig.update_layout(
            title=f"₹100 invested at the start of the window ({global_horizon})",
            yaxis_title="Indexed value",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        render_chart(fig)

    with right:
        st.markdown("#### Headline findings")
        port_1y = get_portfolio_results("1Y", rf_rate, 1.0, 2000)
        port_5y = get_portfolio_results("5Y", rf_rate, 1.0, 2000)
        ml_default = get_ml_results(True, "High_ROA_Regime")
        best_ml = ml_default["metrics"].sort_values("CV_Accuracy", ascending=False).iloc[0]
        html(
            '<div class="signal"><h5>Machine learning</h5><div>'
            f'<b>{best_ml["Model"]}</b> leads with <b>{best_ml["CV_Accuracy"]:.1f}%</b> cross-validated accuracy '
            f'(ROC-AUC {best_ml["CV_ROC_AUC"]:.3f}). Bank scale, cost-to-income, GNPA and CET1 drive the result.</div></div>'
        )
        msr_5y = port_5y["summary"].loc[port_5y["summary"]["Portfolio"] == "Max Sharpe (Tangency)"].iloc[0]
        msr_1y = port_1y["summary"].loc[port_1y["summary"]["Portfolio"] == "Max Sharpe (Tangency)"].iloc[0]
        html(
            '<div class="signal"><h5>Portfolio</h5><div>'
            f'The max-Sharpe portfolio scores <b>{msr_5y["Sharpe_Ratio"]:.3f}</b> over 5Y '
            f'({msr_5y["Exp_Return_Pct"]:.1f}% p.a.) and <b>{msr_1y["Sharpe_Ratio"]:.3f}</b> over 1Y '
            f'({msr_1y["Exp_Return_Pct"]:.1f}% p.a.).</div></div>'
        )
        algo_1y = get_algo_results("1Y", 10.0, rf_rate)["summary"]
        best = algo_1y[algo_1y["Bank"] == PRIMARY].sort_values("Strategy_Return_Pct", ascending=False).iloc[0]
        html(
            '<div class="signal"><h5>Trading strategy</h5><div>'
            f'<b>{best["Strategy"]}</b> returned <b>{best["Strategy_Return_Pct"]:+.2f}%</b> against '
            f'{best["BuyHold_Return_Pct"]:+.2f}% for buy-and-hold (Sharpe {best["Sharpe_Ratio"]:.3f}).</div></div>'
        )

    # ---- risk panel ---------------------------------------------------------
    section("Risk and return", "Computed from daily closes in the selected window")
    rets = sub[BANKS].pct_change().dropna()
    years = max((prices.index.max() - prices.index.min()).days / 365.25, 1e-9)
    rows = []
    for bank in BANKS:
        s = sub[bank].dropna()
        total = s.iloc[-1] / s.iloc[0] - 1.0
        vol = rets[bank].std() * np.sqrt(252)
        cagr = (1 + total) ** (1 / years) - 1
        rows.append({
            "Bank": bank,
            "Total_Return_Pct": total * 100,
            "CAGR_Pct": cagr * 100,
            "Ann_Volatility_Pct": vol * 100,
            "Sharpe_Ratio": (cagr - rf_rate) / vol if vol else np.nan,
            "Max_Drawdown_Pct": float(drawdown_series(s).min()),
        })
    risk_df = pd.DataFrame(rows)

    d1, d2 = st.columns(2, gap="large")
    with d1:
        fig_dd = go.Figure()
        for bank in BANKS:
            dd = drawdown_series(sub[bank].dropna())
            fig_dd.add_trace(go.Scatter(
                x=dd.index, y=dd, name=bank, line=dict(width=2.6 if bank == PRIMARY else 1.4, color=BANK_COLORS[bank]),
                fill="tozeroy" if bank == PRIMARY else None,
                fillcolor="rgba(155,27,48,.08)" if bank == PRIMARY else None,
                hovertemplate="%{y:.1f}%",
            ))
        fig_dd.update_layout(title="Drawdown from peak", yaxis_title="Drawdown (%)", height=340,
                             legend=dict(orientation="h", y=-0.2))
        render_chart(fig_dd)
    with d2:
        roll = rets.rolling(30).std().dropna() * np.sqrt(252) * 100.0
        fig_rv = go.Figure()
        for bank in BANKS:
            if bank in roll.columns:
                fig_rv.add_trace(go.Scatter(
                    x=roll.index, y=roll[bank], name=bank,
                    line=dict(width=2.6 if bank == PRIMARY else 1.4, color=BANK_COLORS[bank]), hovertemplate="%{y:.1f}%",
                ))
        fig_rv.update_layout(title="30-day rolling volatility (annualised)", yaxis_title="Volatility (%)", height=340,
                             legend=dict(orientation="h", y=-0.2))
        render_chart(fig_rv)

    t1, t2 = st.columns([1.25, 1.0], gap="large")
    with t1:
        show_df(risk_df, key=f"risk_profile_{global_horizon}")
    with t2:
        try:
            mon = sub[PRIMARY].dropna().resample("ME").last().pct_change().dropna() * 100.0
        except ValueError:  # pandas < 2.2 uses "M"
            mon = sub[PRIMARY].dropna().resample("M").last().pct_change().dropna() * 100.0
        if len(mon) >= 2:
            mdf = pd.DataFrame({"Year": mon.index.year, "Month": mon.index.strftime("%b"), "Ret": mon.values})
            piv = mdf.pivot_table(index="Year", columns="Month", values="Ret", aggfunc="first")
            order = [m for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] if m in piv.columns]
            piv = piv[order]
            lim = float(np.nanmax(np.abs(piv.values))) or 1.0
            fig_m = px.imshow(piv, text_auto=".1f", aspect="auto", zmin=-lim, zmax=lim,
                              color_continuous_scale=[(0, DOWN), (0.5, "#F6F7F5"), (1, UP)],
                              title=f"{PRIMARY} monthly returns (%)")
            fig_m.update_layout(height=max(230, 70 + 46 * len(piv)), coloraxis_showscale=False)
            render_chart(fig_m, hover=None)

    with st.expander("Data cleaning audit (Excel to clean panel)"):
        audit_path = DATA_PROCESSED_DIR / "data_cleaning_audit.csv"
        if audit_path.exists():
            show_df(pd.read_csv(audit_path), key="data_cleaning_audit", download=False)
        else:
            st.caption("No audit file found yet. It is written when the cleaning pipeline runs.")


def render_ml() -> None:
    view_header(
        "Machine learning",
        "Compare classifiers on bank fundamentals, see which indicators matter, and stress-test a bank's "
        "health with live predictions.",
    )
    c1, c2 = st.columns([1.2, 1.8], gap="large")
    with c1:
        scope = st.radio(
            "Dataset scope",
            ["Group 7 (4 selected banks, N=40)", "All 11 banks benchmark (N=110)"],
            index=0,
        )
        four_only = scope.startswith("Group 7")
    with c2:
        target_key = st.selectbox(
            "Classification target",
            options=list(TARGET_DEFINITIONS.keys()),
            format_func=lambda k: TARGET_DEFINITIONS[k]["label"],
            index=0,
        )
        st.caption(TARGET_DEFINITIONS[target_key]["description"])

    with st.spinner("Training and cross-validating models…"):
        ml = get_ml_results(four_only, target_key)

    metrics = ml["metrics"]
    top = metrics.sort_values("CV_Accuracy", ascending=False).iloc[0]
    k = st.columns(4)
    k[0].markdown(stat_card("Best model", str(top["Model"]), "Highest CV accuracy", "brand"), unsafe_allow_html=True)
    k[1].markdown(stat_card("CV accuracy", f'{top["CV_Accuracy"]:.1f}%', "Stratified K-fold"), unsafe_allow_html=True)
    k[2].markdown(stat_card("ROC-AUC", f'{top["CV_ROC_AUC"]:.3f}', "Out-of-fold"), unsafe_allow_html=True)
    k[3].markdown(stat_card("Models compared", str(len(metrics)), f"{len(ml['features'])} indicators"), unsafe_allow_html=True)

    section("Model performance", "Stratified K-fold cross-validation and holdout test")
    show_df(metrics, key="ml_model_metrics")

    r1, r2 = st.columns([1.15, 1.35], gap="large")
    with r1:
        fig_roc = go.Figure()
        for i, (mname, rd) in enumerate(ml["roc_data"].items()):
            fig_roc.add_trace(go.Scatter(
                x=rd["fpr"], y=rd["tpr"], mode="lines", name=f"{mname} (AUC {rd['auc']:.3f})",
                line=dict(width=2.6, color=SERIES_COLORS[i % len(SERIES_COLORS)]),
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                                     line=dict(dash="dash", color=MUTED, width=1.2)))
        fig_roc.update_layout(title="Out-of-fold ROC curves", xaxis_title="False positive rate",
                              yaxis_title="True positive rate", height=380, legend=dict(orientation="h", y=-0.25))
        render_chart(fig_roc, hover="closest")
    with r2:
        cms = ml["confusion_matrices"]
        cm_cols = st.columns(max(len(cms), 1))
        for i, (mname, cm) in enumerate(cms.items()):
            with cm_cols[i]:
                fig_cm = px.imshow(cm, text_auto=True, x=["Pred 0", "Pred 1"], y=["Act 0", "Act 1"],
                                   color_continuous_scale=[(0, "#F3F6F5"), (1, MAROON)], title=mname)
                fig_cm.update_layout(height=380, coloraxis_showscale=False, title_font_size=13)
                render_chart(fig_cm, hover=None)

    section("Which indicators matter", "Consensus across logistic regression, decision tree and random forest")
    imp = ml["importance"]
    fig_imp = px.bar(
        imp.sort_values("Consensus_Score", ascending=True),
        x="Consensus_Score", y="Indicator", color="Prominence_Tier", orientation="h",
        color_discrete_map={"Prominent": MAROON, "Moderate": "#D9A0AA", "Non-Prominent": "#C9D1CE"},
        title="Consensus prominence score",
    )
    fig_imp.update_layout(height=440, legend=dict(orientation="h", y=1.08, x=0, title=None))
    render_chart(fig_imp, hover="closest")
    show_df(imp, key="ml_indicator_importance")

    e1, e2 = st.columns([1.2, 1.0], gap="large")
    with e1:
        with st.expander("Decision tree split rules", expanded=True):
            st.code(ml["dt_rules"], language="text")
    with e2:
        with st.expander("Sparse and non-prominent indicator audit", expanded=True):
            show_df(ml["sparse_audit"], key="ml_sparse_audit", download=False)

    section("What-if bank health simulator", "Starts from IDFC First Bank FY26 actuals; change any indicator")
    df4 = get_fundamentals(True)
    idfc = df4[(df4["Bank"] == PRIMARY) & (df4["FY"] == "FY26")].iloc[0]
    sim_cols = st.columns(4)
    sim = {}
    for i, feat in enumerate(ml["features"]):
        default = float(idfc[feat]) if pd.notna(idfc.get(feat)) else float(ml["feature_medians"][feat])
        with sim_cols[i % 4]:
            sim[feat] = st.number_input(
                FEATURE_LABELS.get(feat, feat),
                value=round(default, 2),
                step=0.1,
                key=f"sim_{'g7' if four_only else 'all'}_{target_key}_{feat}",
            )
    sim_df = pd.DataFrame([sim])
    models = list(ml["fitted_models"].items())
    pcols = st.columns(max(len(models), 1))
    for i, (mname, pipe) in enumerate(models):
        prob = float(pipe.predict_proba(sim_df)[0, 1]) * 100.0
        cls = int(pipe.predict(sim_df)[0])
        tone = "up" if cls == 1 else "down"
        label = "Class 1 · strong" if cls == 1 else "Class 0 · moderate"
        pcols[i].markdown(
            f'<div class="stat {tone}"><div class="stat-l">{mname}</div><div class="stat-v">{label}</div>'
            f"{probability_meter(prob)}</div>",
            unsafe_allow_html=True,
        )


def render_portfolio() -> None:
    view_header(
        "Portfolio lab",
        "Explore the Markowitz efficient frontier, compare risk and return across optimised allocations, "
        "and see how each would have grown wealth.",
    )
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        mode = st.selectbox("Horizon mode", ["Compare 1Y vs 5Y", "1Y", "2Y", "5Y"], index=0)
    with c2:
        max_w = st.slider("Max weight per bank (%)", 30, 100, 100, 5,
                          help="Caps how much any single bank can hold in the optimised portfolios.")
    with c3:
        n_mc = st.slider("Monte Carlo portfolios", 1000, 8000, 4000, 1000,
                         help="More portfolios give a denser cloud but take longer to compute.")

    horizons = ["1Y", "5Y"] if mode == "Compare 1Y vs 5Y" else [mode]
    tabs = st.tabs([f"{h} window" for h in horizons]) if len(horizons) > 1 else [st.container()]

    for h, host in zip(horizons, tabs):
        with host:
            with st.spinner(f"Optimising {h} portfolios…"):
                res = get_portfolio_results(h, rf_rate, max_w / 100.0, n_mc)
            st.caption(f"Sample from {res['start_date']} to {res['end_date']} · {res['n_days']} trading days")

            summ = res["summary"]
            picks = [("Max Sharpe (Tangency)", "Max Sharpe", "brand"), ("Min Volatility (GMV)", "Min volatility", ""),
                     ("Equal Weight (1/N)", "Equal weight", "")]
            pc = st.columns(len(picks))
            for col, (key, label, tone) in zip(pc, picks):
                row = summ[summ["Portfolio"] == key]
                if row.empty:
                    continue
                r = row.iloc[0]
                col.markdown(
                    stat_card(label, f'{r["Sharpe_Ratio"]:.3f}',
                              f'{r["Exp_Return_Pct"]:.1f}% return · {r["Ann_Volatility_Pct"]:.1f}% volatility', tone),
                    unsafe_allow_html=True,
                )

            ef_col, wt_col = st.columns([1.45, 1.0], gap="large")
            with ef_col:
                mc, ef = res["monte_carlo"], res["efficient_frontier"]
                fig = go.Figure()
                fig.add_trace(go.Scattergl(
                    x=mc["Volatility_Pct"], y=mc["Return_Pct"], mode="markers", name="Random portfolios",
                    marker=dict(size=4, color=mc["Sharpe"], colorscale=[(0, "#DCE7E4"), (0.5, "#4E9E91"), (1, MAROON)],
                                showscale=True, colorbar=dict(title="Sharpe", thickness=10), opacity=0.6),
                    hoverinfo="skip",
                ))
                if not ef.empty:
                    fig.add_trace(go.Scatter(x=ef["Volatility_Pct"], y=ef["Return_Pct"], mode="lines",
                                             name="Efficient frontier", line=dict(color=INK, width=3)))
                symbols = {"Max Sharpe (Tangency)": "star", "Min Volatility (GMV)": "diamond", "Equal Weight (1/N)": "circle"}
                for _, row in summ.iterrows():
                    if row["Portfolio"] in symbols:
                        fig.add_trace(go.Scatter(
                            x=[row["Ann_Volatility_Pct"]], y=[row["Exp_Return_Pct"]], mode="markers+text",
                            text=[row["Portfolio"].split(" (")[0]], textposition="top center", name=row["Portfolio"],
                            marker=dict(size=15, symbol=symbols[row["Portfolio"]], line=dict(width=1.5, color=INK)),
                        ))
                ast = res["asset_stats"]
                fig.add_trace(go.Scatter(
                    x=ast["Ann_Volatility_Pct"], y=ast["Ann_Mean_Return_Pct"], mode="markers+text", text=ast["Bank"],
                    textposition="bottom right", name="Individual banks", marker=dict(size=10, color=INK, symbol="x"),
                ))
                fig.update_layout(title=f"Efficient frontier ({h})", xaxis_title="Annualised volatility (%)",
                                  yaxis_title="Annualised expected return (%)", height=450,
                                  legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
                render_chart(fig, hover="closest")
            with wt_col:
                w = res["weights"].melt(id_vars="Portfolio", var_name="Bank", value_name="Weight_Pct")
                fig_w = px.bar(w, x="Portfolio", y="Weight_Pct", color="Bank", color_discrete_map=BANK_COLORS,
                               title=f"Optimal allocation ({h})", text_auto=".1f")
                fig_w.update_layout(height=450, yaxis_title="Weight (%)", xaxis_title=None,
                                    legend=dict(orientation="h", y=-0.22, title=None))
                render_chart(fig_w, hover="closest")

            t1, t2 = st.columns([1.15, 1.0], gap="large")
            with t1:
                st.markdown("#### Portfolio summary")
                show_df(summ, key=f"portfolio_summary_{h}")
                st.markdown("#### Individual bank risk and return")
                show_df(
                    res["asset_stats"][["Bank", "Total_Return_Pct", "CAGR_Pct", "Ann_Volatility_Pct",
                                        "Sharpe_Ratio", "Sortino_Ratio", "Max_Drawdown_Pct"]],
                    key=f"asset_stats_{h}",
                )
            with t2:
                fig_wl = px.line(res["wealth_curves"], title=f"Cumulative wealth backtest (base 100, {h})")
                fig_wl.update_layout(height=310, yaxis_title="Portfolio value", xaxis_title=None,
                                     legend=dict(orientation="h", y=-0.25, title=None))
                render_chart(fig_wl)
                fig_cr = px.imshow(res["correlation"], text_auto=".2f", zmin=-1, zmax=1,
                                   color_continuous_scale=[(0, "#1D4E89"), (0.5, "#F6F7F5"), (1, MAROON)],
                                   title=f"Daily return correlation ({h})")
                fig_cr.update_layout(height=300)
                render_chart(fig_cr, hover=None)


def render_ardl() -> None:
    view_header(
        "ARDL econometrics",
        "Test stationarity, find long-run relationships between the banks, and check how well the model "
        "forecasts out of sample.",
    )
    c1, c2, c3, c4 = st.columns(4, gap="large")
    with c1:
        horizon = st.selectbox("Horizon", ["1Y", "2Y", "5Y"], index=2)
    with c2:
        dep = st.selectbox("Dependent bank (Y)", BANKS, index=0)
    with c3:
        ic = st.radio("Lag selection criterion", ["aic", "bic"], horizontal=True)
    with c4:
        maxlag = st.slider("Max AR / exogenous lags", 2, 6, 5)

    with st.spinner("Fitting ARDL model…"):
        res = get_ardl_results(horizon, dep, maxlag, min(3, maxlag), ic)
    summ = res["summary"]

    coint = bool(summ["Cointegrated_5pct"])
    k = st.columns(5)
    k[0].markdown(stat_card("Selected order", str(summ["ARDL_Order"]), f"{ic.upper()} selection"), unsafe_allow_html=True)
    k[1].markdown(stat_card("Levels adj. R²", f"{summ['Adj_R_Squared']:.4f}"), unsafe_allow_html=True)
    k[2].markdown(stat_card("Return-spillover R²", f"{summ['Return_ARDL_R2'] * 100:.2f}%", "Daily returns"), unsafe_allow_html=True)
    k[3].markdown(stat_card("Durbin-Watson", f"{summ['Durbin_Watson']:.3f}", "Near 2 means no autocorrelation"), unsafe_allow_html=True)
    k[4].markdown(
        stat_card("Bounds test at 5%", "Cointegrated" if coint else "Not cointegrated",
                  "Long-run relationship found" if coint else "No long-run relationship", "up" if coint else "down"),
        unsafe_allow_html=True,
    )

    st.write("")
    f1, f2 = st.columns([1.45, 1.0], gap="large")
    with f1:
        fit = res["fitted_series"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fit.index, y=fit["Actual"], name="Actual price", line=dict(color=BANK_COLORS.get(dep, INK), width=2.4)))
        fig.add_trace(go.Scatter(x=fit.index, y=fit["Fitted"], name="ARDL fitted", line=dict(color=BRASS, width=1.8, dash="dash")))
        fig.update_layout(title=f"In-sample fit · {dep} ({horizon})", yaxis_title="Price (₹)", height=380,
                          legend=dict(orientation="h", y=1.1, x=0))
        render_chart(fig)
    with f2:
        if not res["oos_series"].empty:
            oos = res["oos_series"]
            fig_o = go.Figure()
            fig_o.add_trace(go.Scatter(x=oos.index, y=oos["Actual_Price"], name="Actual", line=dict(color=INK, width=2.6)))
            fig_o.add_trace(go.Scatter(x=oos.index, y=oos["ARDL_Predicted_Price"], name="ARDL forecast", line=dict(color=MAROON, width=2.4, dash="dot")))
            fig_o.update_layout(title=f"20-day holdout forecast · MAPE {res['oos_metrics'].get('MAPE_Pct', '-')}%",
                                yaxis_title="Price (₹)", height=380, legend=dict(orientation="h", y=1.1, x=0))
            render_chart(fig_o)
            chips = "".join(
                f'<span class="chip flat" style="margin:0 6px 6px 0">{k_}: {v:.3f}</span>' if isinstance(v, (int, float))
                else f'<span class="chip flat" style="margin:0 6px 6px 0">{k_}: {v}</span>'
                for k_, v in dict(res["oos_metrics"]).items()
            )
            html(f"<div>{chips}</div>")

    resid = (fit["Actual"] - fit["Fitted"])
    fig_r = go.Figure(go.Bar(x=resid.index, y=resid, marker_color=np.where(resid >= 0, UP, DOWN), name="Residual"))
    fig_r.update_layout(title="Residuals (actual minus fitted)", yaxis_title="₹", height=230, showlegend=False)
    render_chart(fig_r)

    section("Stationarity", "ADF and KPSS on log levels and first differences")
    show_df(res["stationarity"], key="ardl_stationarity")

    b1, b2 = st.columns(2, gap="large")
    with b1:
        section("Bounds test for cointegration", "Pesaran, Shin and Smith")
        show_df(res["bounds_test"], key="ardl_bounds", download=False)
        st.caption(f"Speed of adjustment (ECT): {summ['ECT_Speed_of_Adjustment']} · p-value {summ['ECT_p_Value']}")
    with b2:
        section("Return-spillover ARDL", "Short-run co-movement in daily returns")
        show_df(res["return_spillover_params"], key="ardl_spillover", download=False)

    with st.expander("Full log-level ARDL, long-run and diagnostic tables"):
        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.markdown("**Log-level ARDL parameters**")
            show_df(res["short_run_params"], key="ardl_short_run")
        with d2:
            st.markdown("**Long-run equilibrium multipliers**")
            show_df(res["long_run_params"], key="ardl_long_run")
        st.json(summ)


def render_algo() -> None:
    view_header(
        "Algorithmic trading",
        "Backtest four rule-based strategies on every bank, tune one of them, and see how it compares with "
        "simply holding the stock.",
    )
    c1, c2, c3, c4 = st.columns(4, gap="large")
    with c1:
        horizon = st.selectbox("Backtest horizon", ["1Y", "2Y", "5Y"], index=0)
    with c2:
        bank = st.selectbox("Focus bank", BANKS, index=0)
    with c3:
        strat = st.selectbox("Strategy", ["RSI Mean Reversion", "SMA Crossover", "Bollinger Bands", "MACD Momentum"], index=0)
    with c4:
        tc = st.slider("Transaction cost (bps per trade)", 0, 50, 10, 5)

    with st.spinner("Running all strategies…"):
        allres = get_algo_results(horizon, float(tc), rf_rate)
    board = allres["summary"]

    section(f"Leaderboard · {horizon}", "Sharpe ratio for every bank and strategy")
    heat = board.pivot_table(index="Bank", columns="Strategy", values="Sharpe_Ratio", aggfunc="first")
    lim = float(np.nanmax(np.abs(heat.values))) or 1.0
    fig_h = px.imshow(heat, text_auto=".2f", aspect="auto", zmin=-lim, zmax=lim,
                      color_continuous_scale=[(0, DOWN), (0.5, "#F6F7F5"), (1, UP)], title="Sharpe ratio by bank and strategy")
    fig_h.update_layout(height=300, coloraxis_showscale=False)
    render_chart(fig_h, hover=None)
    with st.expander("Full leaderboard table"):
        show_df(board.sort_values(["Bank", "Sharpe_Ratio"], ascending=[True, False]), key=f"algo_leaderboard_{horizon}")

    focus = board[board["Bank"] == bank].sort_values("Sharpe_Ratio", ascending=False).head(3)
    if not focus.empty:
        st.markdown(f"#### Best strategies for {bank}")
        pc = st.columns(len(focus))
        for i, (col, (_, r)) in enumerate(zip(pc, focus.iterrows())):
            col.markdown(
                stat_card(f"#{i + 1} · {r['Strategy']}", f"{r['Strategy_Return_Pct']:+.2f}%",
                          f"Sharpe {r['Sharpe_Ratio']:.3f} · buy-and-hold {r['BuyHold_Return_Pct']:+.2f}%",
                          "up" if r["Strategy_Return_Pct"] >= r["BuyHold_Return_Pct"] else "down"),
                unsafe_allow_html=True,
            )

    section(f"Strategy tuner · {bank} · {strat}", "Adjust parameters and the backtest re-runs")
    p = st.columns(3)
    params: dict = {}
    if strat == "SMA Crossover":
        params["sma_fast"] = p[0].slider("Fast SMA window", 5, 50, 20, 5)
        params["sma_slow"] = p[1].slider("Slow SMA window", 30, 200, 50, 10)
    elif strat == "RSI Mean Reversion":
        params["rsi_window"] = p[0].slider("RSI period", 7, 28, 14, 1)
        params["rsi_low"] = float(p[1].slider("Buy when RSI below", 15, 45, 30, 5))
        params["rsi_high"] = float(p[2].slider("Exit when RSI above", 55, 85, 70, 5))
    elif strat == "Bollinger Bands":
        params["bb_window"] = p[0].slider("Bollinger window", 10, 40, 20, 5)
        params["bb_std"] = p[1].slider("Standard deviation multiplier", 1.5, 3.0, 2.0, 0.25)
    elif strat == "MACD Momentum":
        params["macd_fast"] = p[0].slider("MACD fast EMA", 6, 18, 12, 1)
        params["macd_slow"] = p[1].slider("MACD slow EMA", 18, 40, 26, 2)
        params["macd_signal"] = p[2].slider("Signal EMA", 5, 15, 9, 1)

    series = get_prices(horizon)[bank]
    bt = backtest_strategy(series, strategy=strat, tc_bps=float(tc), rf=rf_rate, **params)
    m, sig = bt["metrics"], bt["signals"]

    beat = m["Excess_Return_Pct"] >= 0
    k = st.columns(5)
    k[0].markdown(stat_card("Strategy return", f"{m['Strategy_Return_Pct']:+.2f}%", f"Alpha {m['Excess_Return_Pct']:+.2f}%",
                            "up" if beat else "down"), unsafe_allow_html=True)
    k[1].markdown(stat_card("Buy and hold", f"{m['BuyHold_Return_Pct']:+.2f}%"), unsafe_allow_html=True)
    k[2].markdown(stat_card("Sharpe ratio", f"{m['Sharpe_Ratio']:.3f}"), unsafe_allow_html=True)
    k[3].markdown(stat_card("Max drawdown", f"{m['Max_Drawdown_Pct']:.2f}%", f"Buy and hold {m['BuyHold_Max_DD_Pct']:.2f}%"),
                  unsafe_allow_html=True)
    k[4].markdown(stat_card("Trades · win rate", f"{m['Completed_Trades']} · {m['Win_Rate_Pct']}%"), unsafe_allow_html=True)
    st.write("")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.55, 0.45],
                        subplot_titles=(f"{bank} price and signals", "Equity curve: strategy vs buy and hold (base 100)"))
    fig.add_trace(go.Scatter(x=sig.index, y=sig["Price"], name="Close", line=dict(color=INK, width=1.8)), row=1, col=1)
    if "SMA_Fast" in sig.columns:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["SMA_Fast"], name="SMA fast", line=dict(color="#1D4E89", width=1.3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sig.index, y=sig["SMA_Slow"], name="SMA slow", line=dict(color=BRASS, width=1.3)), row=1, col=1)
    if "BB_Upper" in sig.columns:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["BB_Upper"], name="Upper band", line=dict(color=MUTED, dash="dot", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sig.index, y=sig["BB_Lower"], name="Lower band", line=dict(color=MUTED, dash="dot", width=1)), row=1, col=1)
    buys, sells = sig[sig["Trade_Event"] == 1.0], sig[sig["Trade_Event"] == -1.0]
    fig.add_trace(go.Scatter(x=buys.index, y=buys["Price"], mode="markers", name="Buy",
                             marker=dict(symbol="triangle-up", size=11, color=UP, line=dict(width=1, color="#fff"))), row=1, col=1)
    fig.add_trace(go.Scatter(x=sells.index, y=sells["Price"], mode="markers", name="Exit",
                             marker=dict(symbol="triangle-down", size=11, color=DOWN, line=dict(width=1, color="#fff"))), row=1, col=1)
    fig.add_trace(go.Scatter(x=sig.index, y=sig["Strategy_Equity"], name="Strategy", line=dict(color=MAROON, width=2.6)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sig.index, y=sig["BuyHold_Equity"], name="Buy and hold", line=dict(color=MUTED, width=2, dash="dash")), row=2, col=1)
    fig.update_layout(height=640, legend=dict(orientation="h", y=-0.08))
    render_chart(fig)

    dd_s = drawdown_series(sig["Strategy_Equity"])
    dd_b = drawdown_series(sig["BuyHold_Equity"])
    fig_u = go.Figure()
    fig_u.add_trace(go.Scatter(x=dd_s.index, y=dd_s, name="Strategy", line=dict(color=MAROON, width=2), fill="tozeroy",
                               fillcolor="rgba(155,27,48,.10)"))
    fig_u.add_trace(go.Scatter(x=dd_b.index, y=dd_b, name="Buy and hold", line=dict(color=MUTED, width=1.6, dash="dash")))
    fig_u.update_layout(title="Underwater curve (drawdown from peak, %)", height=260, legend=dict(orientation="h", y=1.15, x=0))
    render_chart(fig_u)

    with st.expander("SMA parameter grid optimiser"):
        st.caption("Tests every fast and slow SMA pair and ranks them by Sharpe ratio.")
        if st.button(f"Run grid search on {bank} ({horizon})", key="grid_run"):
            with st.spinner("Searching parameter grid…"):
                grid = optimize_sma_grid(series, tc_bps=float(tc))
            show_df(grid.head(12), key=f"sma_grid_{bank}_{horizon}")
            piv = grid.pivot(index="SMA_Fast", columns="SMA_Slow", values="Sharpe_Ratio")
            fig_g = px.imshow(piv, text_auto=".2f", color_continuous_scale=[(0, DOWN), (0.5, "#F6F7F5"), (1, UP)],
                              title=f"SMA Sharpe heatmap · {bank} ({horizon})")
            render_chart(fig_g, hover=None)


def render_library() -> None:
    view_header(
        "Research library",
        "The project reports, the supporting workbook and the datasets behind every chart in this app.",
    )
    items = [
        ("📄", "Part 1 report: ML models and indicator analysis", REPORTS_DIR / "Part1_ML_Banking_Indicators_Report.pdf", "application/pdf"),
        ("📄", "Part 2 report: portfolio, ARDL and algorithmic trading", REPORTS_DIR / "Part2_Stock_Portfolio_ARDL_AlgoTrading_Report.pdf", "application/pdf"),
        ("📊", "Supporting analysis workbook (multi-sheet Excel)", TABLES_DIR / "Group7_Supporting_Analysis_Workbook.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("🧹", "Cleaned fundamentals for the four banks", DATA_PROCESSED_DIR / "banks_fundamentals_4banks_clean.csv", "text/csv"),
        ("📈", "Daily stock prices, 5 years", DATA_PROCESSED_DIR / "stock_prices_5y_close.csv", "text/csv"),
        ("📈", "Daily stock prices, 2 years", DATA_PROCESSED_DIR / "stock_prices_2y_close.csv", "text/csv"),
        ("📈", "Daily stock prices, 1 year", DATA_PROCESSED_DIR / "stock_prices_1y_close.csv", "text/csv"),
    ]
    ready = sum(1 for _, _, f, _ in items if f.exists())
    st.caption(f"{ready} of {len(items)} files available")
    for icon, label, fpath, mime in items:
        left, right = st.columns([3.2, 1.0], vertical_alignment="center") if _ST_VER >= (1, 36) else st.columns([3.2, 1.0])
        exists = fpath.exists()
        size = f"{fpath.stat().st_size / 1024:,.0f} KB" if exists else "Not generated yet"
        left.markdown(
            f'<div class="file-row"><div class="file-ico">{icon}</div><div><div class="file-t">{label}</div>'
            f'<div class="file-m">{fpath.name} · {size}</div></div></div>',
            unsafe_allow_html=True,
        )
        if exists:
            right.download_button("Download", data=fpath.read_bytes(), file_name=fpath.name, mime=mime,
                                  key=f"dl_{fpath.name}", **FILL)
        else:
            right.caption("Run the report pipeline to create this file.")


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
{
    "Overview": render_overview,
    "Machine learning": render_ml,
    "Portfolio lab": render_portfolio,
    "ARDL econometrics": render_ardl,
    "Algorithmic trading": render_algo,
    "Research library": render_library,
}[view]()

html(
    '<div class="foot"><span>Group 07 · IDFC First Bank and peer banks quantitative analytics</span>'
    "<span>Research and education only. Not investment advice.</span></div>"
)
