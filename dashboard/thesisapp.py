import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
TFT_DIR     = BASE_DIR / "data" / "tft"
NBEATSX_DIR = BASE_DIR / "data" / "nbeatsx"
OPTUNA_DIR  = BASE_DIR / "data" / "optuna"

st.set_page_config(
    page_title="USD-PHP Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0f172a;
    padding-top: 1rem;
}
section[data-testid="stSidebar"] *     { color: #f1f5f9 !important; }
section[data-testid="stSidebar"] hr   { border-color: #1e293b !important; }

/* Sidebar nav buttons */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left;
    padding: 10px 16px;
    border-radius: 8px;
    font-size: 0.9rem;
    font-weight: 500;
    border: 1.5px solid #334155;
    background: transparent;
    color: #cbd5e1 !important;
    transition: all 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #1e293b;
    border-color: #475569;
    color: #f1f5f9 !important;
}
/* Active nav button (primary type) */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #2563eb !important;
    border-color: #2563eb !important;
    color: #ffffff !important;
    font-weight: 600;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #1e293b;
    border: 1.5px solid #334155;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.4);
}
[data-testid="stMetricLabel"] > div {
    font-size: 0.7rem !important;
    font-weight: 700 !important;
    color: #94a3b8 !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
[data-testid="stMetricValue"] > div {
    font-size: 1.45rem !important;
    font-weight: 700 !important;
    color: #f1f5f9 !important;
    line-height: 1.15;
}
[data-testid="stMetricDelta"] > div {
    font-size: 0.72rem !important;
    margin-top: 2px;
}

/* ── Section headers ── */
h1 { color: #f1f5f9 !important; font-weight: 700 !important; font-size: 1.6rem !important; }
h2 { color: #e2e8f0 !important; font-weight: 600 !important; }
h3 { color: #cbd5e1 !important; font-weight: 600 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]  { gap: 6px; border-bottom: 2px solid #334155; }
.stTabs [data-baseweb="tab"]       { border-radius: 6px 6px 0 0; font-weight: 500; padding: 6px 22px; }

/* ── Expander ── */
details summary { font-weight: 600; color: #cbd5e1; }

/* ── Insight callout ── */
.callout {
    background: rgba(37,99,235,0.15);
    border-left: 4px solid #2563eb;
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 8px 0 16px;
}
.callout-title { font-weight: 700; font-size: 0.95rem; color: #93c5fd; margin-bottom: 4px; }
.callout-body  { color: #cbd5e1; font-size: 0.88rem; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# THESIS DATA
# ═════════════════════════════════════════════════════════════════════════════
HORIZONS = [1, 3, 7, 14, 21, 30]
H_LABELS = ["1-Day", "3-Day", "7-Day", "14-Day", "21-Day", "30-Day"]
MODELS   = ["N-BEATSx", "TFT", "Constrained Ensemble", "Naive Baseline"]

MODEL_COLORS = {
    "TFT":                  "#2563eb",
    "N-BEATSx":             "#ea580c",
    "Constrained Ensemble": "#16a34a",
    "Naive Baseline":       "#7c3aed",
}

METRICS = {
    "MAE": {
        "N-BEATSx":            [0.1777, 0.2679, 0.3542, 0.5192, 0.6478, 0.8459],
        "TFT":                 [0.1681, 0.1651, 0.1752, 1.3390, 1.2313, 1.0709],
        "Constrained Ensemble":[0.1422, 0.1562, 0.1634, 0.3715, 0.5590, 0.7965],
        "Naive Baseline":      [0.1565, 0.2546, 0.3834, 0.5265, 0.7119, 0.9463],
    },
    "MSE": {
        "N-BEATSx":            [0.0517, 0.1216, 0.2184, 0.4687, 0.7082, 1.1510],
        "TFT":                 [0.0443, 0.0397, 0.0452, 2.5037, 2.2974, 1.7512],
        "Constrained Ensemble":[0.0326, 0.0352, 0.0380, 0.2205, 0.4477, 0.9200],
        "Naive Baseline":      [0.0431, 0.1156, 0.2671, 0.4688, 0.7471, 1.1507],
    },
    "MAPE": {
        "N-BEATSx":            [0.0031, 0.0047, 0.0062, 0.0091, 0.0113, 0.0147],
        "TFT":                 [0.0029, 0.0029, 0.0030, 0.0234, 0.0213, 0.0186],
        "Constrained Ensemble":[0.0025, 0.0026, 0.0027, 0.0065, 0.0097, 0.0139],
        "Naive Baseline":      [0.0027, 0.0044, 0.0067, 0.0092, 0.0125, 0.0165],
    },
    "R²": {
        "N-BEATSx":            [ 0.9532,  0.8899,  0.8019,  0.5739,  0.3507, -0.0675],
        "TFT":                 [ 0.9597,  0.9639,  0.9586, -1.3225, -1.2355, -0.7614],
        "Constrained Ensemble":[ 0.9694,  0.9676,  0.9660,  0.7953,  0.5643, -0.0643],
        "Naive Baseline":      [ 0.9610,  0.8956,  0.7610,  0.5945,  0.3505, -0.0558],
    },
}

ENSEMBLE_WEIGHTS = {
    1: (0.4013, 0.5987), 3: (0.1880, 0.8120), 7:  (0.1380, 0.8620),
    14:(0.9577, 0.0423), 21:(1.0000, 0.0000), 30: (0.9382, 0.0618),
}

NBEATSX_LOFO = {
    1:  [("Core Inflation", 21.20), ("Gasoline Prices", 20.29),
         ("Overnight Deposit Rate", 18.89), ("Inflation Rate", 12.40), ("Imports", 5.13)],
    3:  [("Interest Rate", 40.40), ("Inflation Rate", 24.94),
         ("Gasoline Prices", 17.46), ("Overnight Deposit Rate", 17.20)],
    7:  [("Inflation Rate", 42.56), ("Overnight Deposit Rate", 26.44),
         ("Core Inflation", 22.80), ("Balance of Trade", 18.63), ("Price Group", 9.76)],
    14: [("Inflation Rate", 33.62), ("Gasoline Prices", 23.01),
         ("Overnight Deposit Rate", 17.10), ("Price Group", 8.81), ("Balance of Trade", 6.98)],
    21: [("Gasoline Prices", 33.62), ("Core Inflation", 23.01),
         ("Cash Remittances", 17.10), ("Overnight Deposit Rate", 8.81), ("Interest Rate", 6.98)],
    30: [("Balance of Trade", 20.15), ("Cash Remittances", 16.62),
         ("Inflation Rate", 15.10), ("Exports", 9.81), ("Gasoline Prices", 8.70)],
}

TFT_ENCODER = {
    1:  [("Inflation Rate", 34.50), ("Gasoline Prices", 29.91),
         ("Close", 5.26), ("Exports", 4.90), ("High", 3.80)],
    3:  [("Interest Rate", 95.20), ("Rel. Time Index", 0.82),
         ("Core Inflation", 0.55), ("Cash Remittances", 0.37), ("Forex Reserves", 0.33)],
    7:  [("High", 70.00), ("Interest Rate", 12.07),
         ("Low", 2.42), ("Rel. Time Index", 2.19), ("Open", 1.91)],
    14: [("Interest Rate", 97.82), ("Core Inflation", 0.30),
         ("High", 0.18), ("Overnight Rate", 0.16), ("Gasoline Prices", 0.16)],
    21: [("Interest Rate", 76.46), ("High", 9.25),
         ("Overnight Deposit", 1.64), ("Forex Reserves", 1.59), ("Exports", 1.35)],
    30: [("Cash Remittances", 20.16), ("High", 13.21),
         ("Balance of Trade", 12.63), ("Low", 11.00), ("Interest Rate", 9.44)],
}

TFT_DECODER = {
    1:  [("High", 90.17), ("Low", 1.61), ("Forex Reserves", 1.39),
         ("Open", 1.12), ("Overnight Rate", 0.93)],
    3:  [("High", 78.40), ("Low", 3.62), ("Gasoline Prices", 2.68),
         ("Rel. Time Index", 2.44), ("Open", 2.07)],
    7:  [("High", 58.58), ("Imports", 6.76), ("Low", 6.01),
         ("Gasoline Prices", 4.37), ("Overnight Rate", 4.19)],
    14: [("High", 63.46), ("Low", 6.00), ("Imports", 4.86),
         ("Gasoline Prices", 3.48), ("Overnight Deposit", 3.41)],
    21: [("High", 50.53), ("Gasoline Prices", 7.22), ("Inflation Rate", 5.99),
         ("Low", 5.91), ("Forex Reserves", 5.87)],
    30: [("High", 50.53), ("Gasoline Prices", 7.22), ("Forex Reserves", 5.87),
         ("Inflation Rate", 5.99), ("Balance of Trade", 5.00)],
}

REGIME_TEXT = {
    1:  ("Short-Term · 1-Day",
         "Both models rely on <b>cost-push indicators</b> — Core Inflation and Gasoline Prices. "
         "Daily exchange rate fluctuations are highly sensitive to real-time inflationary pressures."),
    3:  ("Short-Term · 3-Day",
         "A clear shift toward <b>monetary policy</b> — the Interest Rate dominates TFT (95.20%) and "
         "tops N-BEATSx (40.40%). The cost of borrowing becomes the primary medium-term currency anchor."),
    7:  ("Medium-Term · 7-Day",
         "Models briefly <b>diverge</b>. N-BEATSx relies on Inflation Rate (42.56%) and Overnight "
         "Deposit Rate (26.44%). TFT pivots to structural market boundaries — historical High (70.00%)."),
    14: ("Medium-Term · 14-Day",
         "TFT overwhelmingly anchors on <b>Interest Rate (97.82%)</b>. N-BEATSx maintains a "
         "distributed macroeconomic profile: Inflation Rate (33.62%) and Gasoline Prices (23.01%)."),
    21: ("Long-Term · 21-Day",
         "A structural <b>pivot begins</b> — Cash Remittances emerge as a top-3 feature in "
         "N-BEATSx (17.10%), signaling that international capital inflows outweigh short-term domestic volatility."),
    30: ("Long-Term · 30-Day",
         "A complete <b>regime shift</b> to international trade dynamics. Both models independently "
         "prioritize Balance of Trade and Cash Remittances — the true determinants of monthly USD-PHP movements."),
}


# ── Loaders ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_tft(horizon: int):
    path = TFT_DIR / f"tft_{horizon}d.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)


@st.cache_data
def load_nbeatsx(horizon: int):
    path = NBEATSX_DIR / f"nbeatsx_{horizon}d.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)


@st.cache_data
def load_ensemble(horizon: int):
    tft = load_tft(horizon)
    nb  = load_nbeatsx(horizon)
    if tft is None or nb is None:
        return None
    merged = pd.merge(
        tft[["Date", "Actual", "Predicted"]].rename(columns={"Predicted": "TFT"}),
        nb[["Date", "Predicted"]].rename(columns={"Predicted": "NBEATSx"}),
        on="Date", how="inner",
    ).reset_index(drop=True)
    w_nb, w_tft = ENSEMBLE_WEIGHTS[horizon]
    merged["Predicted"] = w_nb * merged["NBEATSx"] + w_tft * merged["TFT"]
    return merged[["Date", "Actual", "Predicted"]]


# ── Chart helpers ─────────────────────────────────────────────────────────────
def heatmap_fig(metric: str, low_is_good: bool = True, height: int = 270) -> go.Figure:
    data  = METRICS[metric]
    z     = [data[m] for m in MODELS]
    scale = "RdYlGn_r" if low_is_good else "RdYlGn"
    # Dynamic text color: use white on dark cells, black on light
    text  = [[f"{v:.4f}" for v in row] for row in z]
    fig   = go.Figure(go.Heatmap(
        z=z, x=H_LABELS, y=MODELS,
        colorscale=scale,
        text=text, texttemplate="<b>%{text}</b>",
        textfont={"size": 11},
        hovertemplate="<b>%{y}</b>  |  %{x}<br>Value: %{text}<extra></extra>",
        showscale=False,
    ))
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=metric, font=dict(size=13, color="#e2e8f0", weight="bold")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11, color="#94a3b8"),
        margin=dict(l=4, r=4, t=44, b=4),
        xaxis=dict(side="top", tickfont=dict(size=10, color="#94a3b8"), fixedrange=True),
        yaxis=dict(tickfont=dict(size=10, color="#94a3b8"), fixedrange=True),
    )
    return fig


def bar_fig(items: list, title: str, color: str, height: int = 280) -> go.Figure:
    rev      = list(reversed(items))
    features = [i[0] for i in rev]
    values   = [i[1] for i in rev]
    max_val  = max(values)
    fig = go.Figure(go.Bar(
        x=values, y=features, orientation="h",
        marker_color=color,
        opacity=0.88,
        text=[f"  {v:.1f}%" for v in values],
        textposition="outside",
        textfont=dict(size=11, color="#cbd5e1"),
        cliponaxis=False,
    ))
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=12, color="#e2e8f0")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        margin=dict(l=4, r=80, t=44, b=4),
        xaxis=dict(
            title=None,
            range=[0, max_val * 1.35],
            showgrid=True, gridcolor="#334155",
            zeroline=False, ticksuffix="%",
            tickfont=dict(size=10, color="#94a3b8"),
            fixedrange=True,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=11, color="#94a3b8"),
            fixedrange=True,
        ),
    )
    return fig


def line_fig(dates, actual, predicted, model_name: str, horizon: int, height: int = 500) -> go.Figure:
    color = MODEL_COLORS.get(model_name, "#334155")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=actual, name="Actual USD-PHP",
        line=dict(color="#e2e8f0", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=predicted, name=f"{model_name}",
        line=dict(color=color, width=2, dash="dash"),
    ))
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"{model_name}  ·  {horizon}-Day Horizon — Actual vs. Predicted",
            font=dict(size=14, color="#e2e8f0"),
        ),
        xaxis_title="Date",
        yaxis_title="USD-PHP Exchange Rate",
        hovermode="x unified",
        legend=dict(
            orientation="h", y=-0.12, x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#94a3b8"),
        xaxis=dict(showgrid=True, gridcolor="#334155", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#334155", zeroline=False),
        margin=dict(l=10, r=10, t=56, b=50),
    )
    return fig


def kpi_row(labels: list, values: list, deltas: list = None, delta_colors: list = None):
    """Render a uniform row of KPI metric cards."""
    cols = st.columns(len(labels))
    for i, (col, label, val) in enumerate(zip(cols, labels, values)):
        delta     = deltas[i]      if deltas      else None
        d_color   = delta_colors[i] if delta_colors else "normal"
        col.metric(label, val, delta=delta, delta_color=d_color)


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR  — button-based navigation
# ═════════════════════════════════════════════════════════════════════════════
if "page" not in st.session_state:
    st.session_state.page = "Error Metrics"

NAV_PAGES = {
    "Error Metrics":      "📊  Error Metrics",
    "Feature Importance": "🔍  Feature Importance",
    "Line Plots":         "📈  Line Plots",
}

with st.sidebar:
    st.markdown("### 📈 USD-PHP Forecast")
    st.markdown(
        "<p style='font-size:0.70rem;color:inherit;opacity:0.6;line-height:1.45;margin-top:-8px'>"
        "Comparative Analysis of N-BEATSx, TFT, & Ensemble Model for USD-PHP Forecasting"
        "</p>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("<span style='color:#94a3b8;font-size:0.75rem;font-weight:600;letter-spacing:0.08em'>NAVIGATION</span>",
                unsafe_allow_html=True)
    for key, label in NAV_PAGES.items():
        btn_type = "primary" if st.session_state.page == key else "secondary"
        if st.button(label, key=f"nav_{key}", use_container_width=True, type=btn_type):
            st.session_state.page = key
            st.rerun()

    st.divider()
    st.markdown("<span style='color:#94a3b8;font-size:0.75rem;font-weight:600;letter-spacing:0.08em'>MODEL COLORS</span>",
                unsafe_allow_html=True)
    BADGES = {
        "TFT":                  ("#60a5fa", "rgba(37,99,235,0.2)"),
        "N-BEATSx":             ("#fb923c", "rgba(234,88,12,0.2)"),
        "Constrained Ensemble": ("#4ade80", "rgba(22,163,74,0.2)"),
        "Naive Baseline":       ("#a78bfa", "rgba(124,58,237,0.2)"),
    }
    for model, (fg, bg) in BADGES.items():
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0">'
            f'<span style="background:{bg};color:{fg};border-radius:4px;padding:2px 8px;'
            f'font-size:0.72rem;font-weight:700">{model[:3] if model=="Constrained Ensemble" else model.split()[0]}</span>'
            f'<span style="color:#94a3b8;font-size:0.8rem">{model}</span></div>',
            unsafe_allow_html=True,
        )
    st.divider()
    st.markdown("<span style='color:#94a3b8;font-size:0.78rem'>Horizons: 1 · 3 · 7 · 14 · 21 · 30 days</span>",
                unsafe_allow_html=True)

page = st.session_state.page

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Error Metrics
# ═════════════════════════════════════════════════════════════════════════════
if page == "Error Metrics":
    st.markdown("## Comparative Analysis of Error Metrics")
    st.markdown(
        "Four evaluation metrics — **MAE**, **MSE**, **MAPE**, and **R²** — visualized as heatmaps "
        "across 4 models × 6 forecasting horizons. &nbsp; 🟢 Green = better &nbsp;&nbsp; 🔴 Red = worse"
    )
    st.divider()

    # 2 × 2 heatmap grid
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        st.plotly_chart(heatmap_fig("MAE",  low_is_good=True),  use_container_width=True)
        st.caption("Lower is better. Ensemble achieves the lowest error at every horizon.")
    with col_b:
        st.plotly_chart(heatmap_fig("MSE",  low_is_good=True),  use_container_width=True)
        st.caption("TFT peaks at 2.5037 at 14-day; Ensemble holds 0.2205 at the same point.")

    col_c, col_d = st.columns(2, gap="medium")
    with col_c:
        st.plotly_chart(heatmap_fig("MAPE", low_is_good=True),  use_container_width=True)
        st.caption("Ensemble stays ≤ 0.0097 even at 21 days. TFT spikes to 0.0234 at 14 days.")
    with col_d:
        st.plotly_chart(heatmap_fig("R²",   low_is_good=False), use_container_width=True)
        st.caption("TFT crashes to −1.3225 at 14-day. Ensemble holds 0.7953 at the same point.")

    st.divider()

    # Key insight cards
    st.markdown("### Key Takeaways")
    ins1, ins2, ins3 = st.columns(3, gap="medium")
    ins1.success("**Ensemble wins all horizons.**  \nLowest MAE from 0.1422 (1-day) to 0.7965 (30-day) — consistent across every metric.")
    ins2.error("**TFT collapses after 7 days.**  \nMAE spikes to 1.3390 and R² drops to −1.3225 at the 14-day horizon.")
    ins3.warning("**30-day forecasting fails.**  \nEvery model records a negative R² at 30 days, confirming the statistical limit of point-prediction.")

    st.divider()

    # Ensemble weight stacked bar
    st.markdown("### Constrained Ensemble Weight Allocations")
    ew_df = pd.DataFrame(
        [(f"{h}-Day", w[0], w[1]) for h, w in ENSEMBLE_WEIGHTS.items()],
        columns=["Horizon", "N-BEATSx", "TFT"],
    )
    fig_ew = go.Figure()
    fig_ew.add_bar(
        x=ew_df["Horizon"], y=ew_df["TFT"],
        name="TFT", marker_color=MODEL_COLORS["TFT"],
        text=[f"{v:.0%}" for v in ew_df["TFT"]],
        textposition="inside", textfont=dict(color="white", size=11, family="Inter"),
    )
    fig_ew.add_bar(
        x=ew_df["Horizon"], y=ew_df["N-BEATSx"],
        name="N-BEATSx", marker_color=MODEL_COLORS["N-BEATSx"],
        text=[f"{v:.0%}" for v in ew_df["N-BEATSx"]],
        textposition="inside", textfont=dict(color="white", size=11, family="Inter"),
    )
    fig_ew.update_layout(
        template="plotly_dark",
        barmode="stack",
        xaxis_title="Forecast Horizon", yaxis_title="Weight Allocation",
        legend=dict(orientation="h", y=1.12, bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#94a3b8"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#334155", tickformat=".0%"),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig_ew, use_container_width=True)
    st.caption(
        "TFT leads at short horizons (59.87% at 1-day → 86.20% at 7-day). "
        "N-BEATSx dominates at extended horizons (95.77% at 14-day, **100%** at 21-day)."
    )

    with st.expander("📋 Full Metrics Table"):
        for metric in ["MAE", "MSE", "MAPE", "R²"]:
            st.markdown(f"**{metric}**")
            df_m = pd.DataFrame(METRICS[metric], index=H_LABELS).T
            st.dataframe(df_m.style.format("{:.4f}"), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Feature Importance
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Feature Importance":
    st.markdown("## Comparative Analysis of Feature Importance")
    st.markdown(
        "N-BEATSx **LOFO** ablation scores vs. TFT **Variable Selection Network** weights. "
        "Slide the horizon to trace how each model's economic logic evolves over time."
    )
    st.divider()

    horizon = st.select_slider(
        "Forecast Horizon",
        options=HORIZONS,
        format_func=lambda x: f"{x}-Day Horizon",
    )

    # Regime callout
    label, desc = REGIME_TEXT[horizon]
    st.markdown(
        f'<div class="callout">'
        f'<div class="callout-title">📌 {label}</div>'
        f'<div class="callout-body">{desc}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    col_nb, col_tft = st.columns(2, gap="large")

    with col_nb:
        st.markdown(
            f'<div style="background:rgba(234,88,12,0.12);border:1.5px solid rgba(234,88,12,0.4);border-radius:8px;'
            f'padding:6px 14px;display:inline-block;margin-bottom:8px">'
            f'<span style="color:#fb923c;font-weight:700;font-size:0.82rem">● N-BEATSx — LOFO Importance</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            bar_fig(NBEATSX_LOFO[horizon], f"Top Features · {horizon}-Day",
                    MODEL_COLORS["N-BEATSx"], height=300),
            use_container_width=True,
        )

    with col_tft:
        st.markdown(
            f'<div style="background:rgba(37,99,235,0.12);border:1.5px solid rgba(37,99,235,0.4);border-radius:8px;'
            f'padding:6px 14px;display:inline-block;margin-bottom:8px">'
            f'<span style="color:#60a5fa;font-weight:700;font-size:0.82rem">● TFT — Variable Selection Network</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        enc_tab, dec_tab = st.tabs(["📥 Encoder (Historical)", "📤 Decoder (Future Known)"])
        with enc_tab:
            st.plotly_chart(
                bar_fig(TFT_ENCODER[horizon], f"Encoder Weights · {horizon}-Day",
                        MODEL_COLORS["TFT"], height=300),
                use_container_width=True,
            )
        with dec_tab:
            st.plotly_chart(
                bar_fig(TFT_DECODER[horizon], f"Decoder Weights · {horizon}-Day",
                        "#0891b2", height=300),
                use_container_width=True,
            )

    with st.expander("📊 All-Horizon Summary — Top Feature per Model"):
        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**N-BEATSx — #1 Feature per Horizon**")
            st.dataframe(
                pd.DataFrame(
                    [(f"{h}-Day", NBEATSX_LOFO[h][0][0], f"{NBEATSX_LOFO[h][0][1]:.2f}%")
                     for h in HORIZONS],
                    columns=["Horizon", "Top Feature", "Importance"],
                ),
                hide_index=True, use_container_width=True,
            )
        with s2:
            st.markdown("**TFT Encoder — #1 Feature per Horizon**")
            st.dataframe(
                pd.DataFrame(
                    [(f"{h}-Day", TFT_ENCODER[h][0][0], f"{TFT_ENCODER[h][0][1]:.2f}%")
                     for h in HORIZONS],
                    columns=["Horizon", "Top Feature", "Weight"],
                ),
                hide_index=True, use_container_width=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Line Plots
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Line Plots":
    st.markdown("## Actual vs. Predicted — Line Plots")
    st.markdown("Inspect the full forecast trajectory or replay it day-by-day in the simulation.")
    st.divider()

    ctrl1, ctrl2 = st.columns(2, gap="medium")
    with ctrl1:
        h_choice = st.selectbox("Forecast Horizon", HORIZONS, format_func=lambda x: f"{x}-Day")
    with ctrl2:
        model_choice = st.selectbox("Model", list(MODEL_COLORS.keys())[:3])

    if model_choice == "TFT":
        df = load_tft(h_choice)
    elif model_choice == "N-BEATSx":
        df = load_nbeatsx(h_choice)
    else:
        df = load_ensemble(h_choice)

    if df is None:
        st.error(f"Prediction file not found for **{model_choice}** at **{h_choice}-Day** horizon.")
        st.stop()

    dates     = df["Date"].values
    actual    = df["Actual"].values
    predicted = df["Predicted"].values
    n         = len(dates)
    color     = MODEL_COLORS[model_choice]

    mae  = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mape = float(mean_absolute_percentage_error(actual, predicted) * 100)
    r2   = float(r2_score(actual, predicted))
    da   = float(np.mean((np.diff(actual) > 0) == (np.diff(predicted) > 0)) * 100)

    naive_mae = METRICS["MAE"]["Naive Baseline"][HORIZONS.index(h_choice)]
    naive_r2  = METRICS["R²"]["Naive Baseline"][HORIZONS.index(h_choice)]

    # KPI cards — uniform 5-column row
    c1, c2, c3, c4, c5 = st.columns(5, gap="small")
    c1.metric("MAE",            f"{mae:.4f}",
              delta=f"{mae - naive_mae:+.4f} vs Naive", delta_color="inverse")
    c2.metric("RMSE",           f"{rmse:.4f}")
    c3.metric("MAPE",           f"{mape:.2f}%")
    c4.metric("R² Score",       f"{r2:.4f}",
              delta=f"{r2 - naive_r2:+.4f} vs Naive")
    c5.metric("Dir. Accuracy",  f"{da:.1f}%")
    st.divider()

    tab_full, tab_sim = st.tabs(["📊 Full Chart", "▶ Animated Simulation"])

    with tab_full:
        st.plotly_chart(
            line_fig(dates, actual, predicted, model_choice, h_choice),
            use_container_width=True,
        )

    with tab_sim:
        st.caption("Step through the test period and watch the running metrics update in real time.")
        min_window = min(30, n)

        if "sim_idx"  not in st.session_state: st.session_state.sim_idx  = min_window
        if "playing"  not in st.session_state: st.session_state.playing  = False
        if "sim_key"  not in st.session_state: st.session_state.sim_key  = (h_choice, model_choice)

        if st.session_state.sim_key != (h_choice, model_choice):
            st.session_state.sim_idx = min_window
            st.session_state.playing = False
            st.session_state.sim_key = (h_choice, model_choice)

        pb_col, sp_col = st.columns([1, 3], gap="medium")
        with pb_col:
            play_label = "⏸  Pause" if st.session_state.playing else "▶  Play"
            if st.button(play_label, use_container_width=True,
                         type="primary" if not st.session_state.playing else "secondary"):
                st.session_state.playing = not st.session_state.playing
            if st.button("⏮  Reset", use_container_width=True):
                st.session_state.sim_idx = min_window
                st.session_state.playing = False
        with sp_col:
            speed = st.slider("Playback speed", 1, 20, 5, format="%d steps/sec")

        frame = st.slider(
            "Date", min_value=min_window, max_value=n,
            value=st.session_state.sim_idx,
            format="Day %d",
        )
        st.session_state.sim_idx = frame
        end      = frame
        cur_date = pd.Timestamp(dates[end - 1]).strftime("%b %d, %Y")
        progress = end / n

        st.progress(progress, text=f"**{cur_date}** — Day {end} of {n}  ({progress:.0%} complete)")

        run_mae = float(mean_absolute_error(actual[:end], predicted[:end]))
        run_r2  = float(r2_score(actual[:end], predicted[:end]))

        # Simulation chart
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=dates, y=actual,
            name="Full Actual (preview)",
            line=dict(color="rgba(241,245,249,0.1)", width=1),
            hoverinfo="skip", showlegend=True,
        ))
        fig3.add_trace(go.Scatter(
            x=dates[:end], y=actual[:end],
            name="Actual USD-PHP",
            line=dict(color="#e2e8f0", width=2.5),
        ))
        fig3.add_trace(go.Scatter(
            x=dates[:end], y=predicted[:end],
            name=f"{model_choice}",
            line=dict(color=color, width=2.5, dash="dash"),
        ))
        fig3.add_trace(go.Scatter(
            x=[dates[end - 1]], y=[actual[end - 1]],
            mode="markers",
            marker=dict(size=12, color=color, line=dict(color="white", width=2.5)),
            showlegend=False, hoverinfo="skip",
        ))
        fig3.update_layout(
            template="plotly_dark",
            title=dict(
                text=f"{model_choice}  ·  {h_choice}-Day  ·  {cur_date}",
                font=dict(size=14, color="#e2e8f0"),
            ),
            xaxis_title="Date",
            yaxis_title="USD-PHP Exchange Rate",
            hovermode="x unified",
            legend=dict(
                orientation="h", y=-0.14, x=0,
                bgcolor="rgba(0,0,0,0)", font=dict(size=11),
            ),
            height=460,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", size=12, color="#94a3b8"),
            xaxis=dict(showgrid=True, gridcolor="#334155", zeroline=False),
            yaxis=dict(showgrid=True, gridcolor="#334155", zeroline=False),
            margin=dict(l=10, r=10, t=56, b=60),
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Running metrics row — 4 uniform cards
        rm1, rm2, rm3, rm4 = st.columns(4, gap="small")
        rm1.metric("Actual Today",      f"₱ {actual[end-1]:.4f}")
        rm2.metric(f"{model_choice}",   f"₱ {predicted[end-1]:.4f}",
                   delta=f"{predicted[end-1] - actual[end-1]:+.4f}")
        rm3.metric("Running MAE",       f"{run_mae:.4f}")
        rm4.metric("Running R²",        f"{run_r2:.4f}")

        if st.session_state.playing:
            if st.session_state.sim_idx < n:
                time.sleep(1.0 / speed)
                st.session_state.sim_idx = min(st.session_state.sim_idx + 1, n)
                st.rerun()
            else:
                st.session_state.playing = False
                st.rerun()
