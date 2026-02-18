"""
app.py
------
AI Risk & Fraud Intelligence Dashboard
Premium dark-themed Streamlit app with:
  - Stock dropdown selector (sidebar)
  - Live market indicators (VIX, Gold, Oil, 10Y Yield)
  - Risk gauge (Plotly Indicator)
  - Risk trend chart with anomaly overlays (red dots)
  - Predicted risk overlay (rolling 5-day)
  - Fraud alerts table
  - Download CSV report button
  - Auto-refresh toggle
"""

import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_loader import fetch_stock_data, get_market_indicators, SUPPORTED_STOCKS
from risk_model import calculate_risk, classify_risk
from fraud_detection import detect_anomalies, get_fraud_summary

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Risk & Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Premium CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

  * { font-family: 'Inter', sans-serif !important; box-sizing: border-box; }

  /* ── Global Background ─────────────────────────────────── */
  .stApp, .main { background: #05050f !important; color: #e2e8f0; }
  header[data-testid="stHeader"] {
    background: rgba(5,5,15,0.85);
    backdrop-filter: blur(16px);
    border-bottom: 1px solid rgba(255,255,255,0.04);
  }
  section[data-testid="stSidebar"] {
    background: #08081a !important;
    border-right: 1px solid rgba(255,255,255,0.05);
  }
  #MainMenu, footer { visibility: hidden; }

  /* ── Animated Gradient Orbs ────────────────────────────── */
  .orb-bg {
    position: fixed; top: 0; left: 0;
    width: 100vw; height: 100vh;
    pointer-events: none; z-index: 0;
    background:
      radial-gradient(ellipse 70% 50% at 15% 25%, rgba(99,102,241,0.07), transparent),
      radial-gradient(ellipse 55% 45% at 80% 65%, rgba(16,185,129,0.05), transparent),
      radial-gradient(ellipse 45% 35% at 55% 45%, rgba(239,68,68,0.03), transparent);
  }

  /* ── Hero ──────────────────────────────────────────────── */
  .hero {
    text-align: center;
    padding: 44px 0 16px 0;
  }
  .hero-title {
    font-size: 2.8rem; font-weight: 900;
    letter-spacing: -1.5px; line-height: 1.1;
    background: linear-gradient(135deg, #fff 0%, #818cf8 35%, #06b6d4 65%, #10b981 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0;
  }
  .hero-sub {
    color: #64748b; font-size: 1rem; margin-top: 10px; font-weight: 400;
  }
  .hero-pill {
    display: inline-block; margin-top: 14px;
    padding: 5px 14px;
    background: rgba(99,102,241,0.1);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 100px; color: #818cf8;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.5px;
  }

  /* ── Stats Bar ─────────────────────────────────────────── */
  .stats-bar {
    display: flex; justify-content: center; gap: 48px;
    padding: 18px 0; margin: 16px 0 28px 0;
    border-top: 1px solid rgba(255,255,255,0.04);
    border-bottom: 1px solid rgba(255,255,255,0.04);
  }
  .stat-item { text-align: center; }
  .stat-num { font-size: 1.45rem; font-weight: 800; color: #f1f5f9; }
  .stat-lbl { font-size: 0.68rem; color: #64748b; text-transform: uppercase; letter-spacing: 1.2px; margin-top: 2px; }

  /* ── Section Header ────────────────────────────────────── */
  .sec-hdr {
    display: flex; align-items: center; gap: 10px;
    margin-bottom: 14px; padding-bottom: 10px;
    border-bottom: 1px solid rgba(255,255,255,0.05);
  }
  .sec-icon {
    width: 34px; height: 34px; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
  }
  .sec-title { color: #f1f5f9; font-size: 1.1rem; font-weight: 700; letter-spacing: -0.2px; }

  /* ── Metric Cards ──────────────────────────────────────── */
  .metric-card {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px; padding: 18px 14px;
    text-align: center;
    backdrop-filter: blur(20px);
    transition: all 0.25s ease;
    position: relative; overflow: hidden;
  }
  .metric-card::after {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: var(--accent, #818cf8);
    opacity: 0.6;
  }
  .metric-card:hover {
    background: rgba(255,255,255,0.045);
    border-color: rgba(255,255,255,0.1);
    transform: translateY(-3px);
    box-shadow: 0 12px 36px rgba(0,0,0,0.4);
  }
  .m-icon { font-size: 1.5rem; margin-bottom: 6px; display: block; }
  .m-label { color: #64748b; font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.3px; margin-bottom: 6px; }
  .m-value { color: #f1f5f9; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.4px; }

  /* ── Alert Boxes ───────────────────────────────────────── */
  .alert-high {
    background: linear-gradient(135deg, rgba(220,38,38,0.1), rgba(185,28,28,0.15));
    border: 1px solid rgba(248,113,113,0.2);
    border-radius: 14px; padding: 28px; text-align: center;
    animation: pulse-red 3s ease-in-out infinite;
    position: relative; overflow: hidden;
  }
  .alert-high::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #ef4444, #f97316, #ef4444);
    background-size: 200% auto; animation: shimmer 2s linear infinite;
  }
  .alert-medium {
    background: linear-gradient(135deg, rgba(245,158,11,0.08), rgba(217,119,6,0.12));
    border: 1px solid rgba(251,191,36,0.15);
    border-radius: 14px; padding: 28px; text-align: center;
  }
  .alert-low {
    background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(5,150,105,0.12));
    border: 1px solid rgba(52,211,153,0.15);
    border-radius: 14px; padding: 28px; text-align: center;
  }
  .alert-title { font-size: 1.2rem; font-weight: 700; margin: 10px 0 5px 0; letter-spacing: -0.2px; }
  .alert-desc { font-size: 0.88rem; opacity: 0.8; }

  @keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 20px rgba(239,68,68,0.08); }
    50%       { box-shadow: 0 0 40px rgba(239,68,68,0.18); }
  }
  @keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
  }

  /* ── Fraud Table ───────────────────────────────────────── */
  .fraud-row {
    background: rgba(239,68,68,0.06);
    border: 1px solid rgba(239,68,68,0.12);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center;
  }
  .fraud-date { color: #f87171; font-weight: 600; font-size: 0.88rem; }
  .fraud-score { color: #fca5a5; font-size: 0.82rem; }

  /* ── Footer ────────────────────────────────────────────── */
  .footer {
    text-align: center; color: #1e293b;
    font-size: 0.72rem; padding: 36px 0 16px 0;
    border-top: 1px solid rgba(255,255,255,0.04); margin-top: 40px;
  }

  /* ── Sidebar tweaks ────────────────────────────────────── */
  .stSelectbox label, .stSlider label, .stToggle label {
    color: #94a3b8 !important; font-size: 0.82rem !important;
  }
  div[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 10px !important; color: #f1f5f9 !important;
  }
  .stDownloadButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    padding: 10px 20px !important; width: 100% !important;
    transition: all 0.2s ease !important;
  }
  .stDownloadButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(99,102,241,0.35) !important;
  }
</style>
<div class="orb-bg"></div>
""", unsafe_allow_html=True)


# ─── Cached Data Loaders ─────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner="📡 Fetching market data…")
def load_stock(ticker: str, period: str) -> pd.DataFrame:
    return fetch_stock_data(ticker, period)

@st.cache_data(ttl=1800, show_spinner=False)
def load_indicators() -> dict:
    return get_market_indicators()


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:16px 0 8px 0;">
      <div style="font-size:1.8rem;">🛡️</div>
      <div style="color:#818cf8;font-weight:700;font-size:1rem;letter-spacing:-0.3px;">Risk Intelligence</div>
      <div style="color:#475569;font-size:0.72rem;margin-top:4px;">AI-Powered Analytics</div>
    </div>
    <hr style="border-color:rgba(255,255,255,0.05);margin:12px 0;">
    """, unsafe_allow_html=True)

    # Stock selector
    st.markdown("<div style='color:#94a3b8;font-size:0.78rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;'>Select Stock</div>", unsafe_allow_html=True)
    stock_name = st.selectbox("", list(SUPPORTED_STOCKS.keys()), label_visibility="collapsed")
    ticker = SUPPORTED_STOCKS[stock_name]

    # Period selector
    st.markdown("<div style='color:#94a3b8;font-size:0.78rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin:14px 0 6px 0;'>Data Period</div>", unsafe_allow_html=True)
    period_map = {"1 Year": "1y", "2 Years": "2y", "3 Years": "3y", "5 Years": "5y"}
    period_label = st.selectbox("", list(period_map.keys()), index=2, label_visibility="collapsed")
    period = period_map[period_label]

    st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:16px 0;'>", unsafe_allow_html=True)

    # Auto-refresh
    st.markdown("<div style='color:#94a3b8;font-size:0.78rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>Auto-Refresh</div>", unsafe_allow_html=True)
    auto_refresh = st.toggle("Enable auto-refresh", value=False)
    if auto_refresh:
        refresh_interval = st.slider("Refresh every (seconds)", 30, 300, 60, step=30)
        st.markdown(f"<div style='color:#64748b;font-size:0.75rem;margin-top:4px;'>⏱ Refreshes every {refresh_interval}s</div>", unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='color:#334155;font-size:0.68rem;text-align:center;'>Data via Yahoo Finance · Free, no API key</div>", unsafe_allow_html=True)


# ─── Load & Process Data ─────────────────────────────────────────────────────

df_raw = load_stock(ticker, period)
df = calculate_risk(df_raw)
df = detect_anomalies(df)
fraud_summary = get_fraud_summary(df)
indicators = load_indicators()

latest = df.iloc[-1]
latest_risk = float(latest["RiskScore"])
risk_level = classify_risk(latest_risk)
last_date = df.index[-1].strftime("%b %d, %Y")
anomaly_count = fraud_summary.get("anomaly_count", 0)


# ─── Hero ────────────────────────────────────────────────────────────────────

st.markdown(f"""
<div class="hero">
  <div class="hero-title">AI Risk & Fraud Intelligence</div>
  <div class="hero-sub">Real-time risk scoring · Anomaly detection · Predictive analytics</div>
  <div class="hero-pill">● LIVE — {stock_name} · {last_date}</div>
</div>
""", unsafe_allow_html=True)

# Stats bar
st.markdown(f"""
<div class="stats-bar">
  <div class="stat-item">
    <div class="stat-num">{latest_risk:.1f}</div>
    <div class="stat-lbl">Current Risk Score</div>
  </div>
  <div class="stat-item">
    <div class="stat-num">{risk_level}</div>
    <div class="stat-lbl">Risk Level</div>
  </div>
  <div class="stat-item">
    <div class="stat-num">{anomaly_count}</div>
    <div class="stat-lbl">Anomalies Detected</div>
  </div>
  <div class="stat-item">
    <div class="stat-num">{fraud_summary.get('anomaly_pct', 0):.1f}%</div>
    <div class="stat-lbl">Anomaly Rate</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─── Section 1: Market Indicators ────────────────────────────────────────────

st.markdown("""
<div class="sec-hdr">
  <div class="sec-icon" style="background:rgba(129,140,248,0.12);">📈</div>
  <div class="sec-title">Live Market Indicators</div>
</div>
""", unsafe_allow_html=True)

ind_items = [
    ("🔥", "VIX (Fear Index)", indicators.get("VIX", 0), ".2f", "#f87171"),
    ("🥇", "Gold (USD/oz)", indicators.get("Gold", 0), ",.2f", "#fcd34d"),
    ("🛢️", "Crude Oil (USD)", indicators.get("Crude Oil", 0), ",.2f", "#34d399"),
    ("💰", "US 10Y Yield (%)", indicators.get("US 10Y Yield", 0), ".3f", "#60a5fa"),
]
cols = st.columns(4)
for col, (icon, label, val, fmt, accent) in zip(cols, ind_items):
    with col:
        st.markdown(f"""
        <div class="metric-card" style="--accent:{accent};">
          <span class="m-icon">{icon}</span>
          <div class="m-label">{label}</div>
          <div class="m-value">{val:{fmt}}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─── Section 2 & 3: Gauge + Risk Trend ───────────────────────────────────────

col_gauge, col_trend = st.columns([1, 2])

with col_gauge:
    st.markdown("""
    <div class="sec-hdr">
      <div class="sec-icon" style="background:rgba(16,185,129,0.12);">🎯</div>
      <div class="sec-title">Risk Score Gauge</div>
    </div>
    """, unsafe_allow_html=True)

    gauge_color = "#34d399" if risk_level == "Low" else "#fbbf24" if risk_level == "Medium" else "#f87171"

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=latest_risk,
        delta={"reference": float(df["RiskScore"].iloc[-6:-1].mean()), "valueformat": ".1f",
               "font": {"size": 16, "color": "#94a3b8"}},
        number={"font": {"size": 48, "color": "#f1f5f9", "family": "Inter"}, "valueformat": ".1f"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1,
                     "tickcolor": "rgba(255,255,255,0.1)",
                     "tickfont": {"color": "#64748b", "family": "Inter"}},
            "bar": {"color": gauge_color, "thickness": 0.22},
            "bgcolor": "rgba(255,255,255,0.02)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],  "color": "rgba(52,211,153,0.07)"},
                {"range": [40, 70], "color": "rgba(251,191,36,0.07)"},
                {"range": [70, 100],"color": "rgba(248,113,113,0.07)"},
            ],
            "threshold": {
                "line": {"color": gauge_color, "width": 3},
                "thickness": 0.8,
                "value": latest_risk,
            },
        },
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=300, margin=dict(l=20, r=20, t=40, b=10),
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)
    st.markdown(
        f"<p style='text-align:center;margin-top:-8px;font-size:0.88rem;'>"
        f"Status: <span style='color:{gauge_color};font-weight:700;'>{risk_level.upper()}</span></p>",
        unsafe_allow_html=True
    )

with col_trend:
    st.markdown("""
    <div class="sec-hdr">
      <div class="sec-icon" style="background:rgba(6,182,212,0.12);">📉</div>
      <div class="sec-title">Risk Score Trend & Anomalies</div>
    </div>
    """, unsafe_allow_html=True)

    recent = df.tail(252).copy()
    anomalies_df = recent[recent["Anomaly"] == -1]

    fig_trend = go.Figure()

    # Risk score line
    fig_trend.add_trace(go.Scatter(
        x=recent.index, y=recent["RiskScore"],
        mode="lines", name="Risk Score",
        line=dict(color="#818cf8", width=2),
        fill="tozeroy", fillcolor="rgba(129,140,248,0.05)",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Risk: %{y:.1f}<extra></extra>",
    ))

    # Predicted risk overlay
    fig_trend.add_trace(go.Scatter(
        x=recent.index, y=recent["PredictedRisk"],
        mode="lines", name="Predicted (5d avg)",
        line=dict(color="#06b6d4", width=1.5, dash="dot"),
        hovertemplate="<b>%{x|%b %d}</b><br>Predicted: %{y:.1f}<extra></extra>",
    ))

    # Anomaly dots
    if not anomalies_df.empty:
        fig_trend.add_trace(go.Scatter(
            x=anomalies_df.index, y=anomalies_df["RiskScore"],
            mode="markers", name="Anomaly 🚨",
            marker=dict(color="#ef4444", size=9, symbol="circle",
                        line=dict(width=2, color="#fca5a5")),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>⚠️ ANOMALY<br>Risk: %{y:.1f}<extra></extra>",
        ))

    # Threshold lines
    fig_trend.add_hline(y=40, line_dash="dot", line_color="rgba(52,211,153,0.35)",
                        annotation_text="Low/Medium", annotation_font=dict(color="#34d399", size=10))
    fig_trend.add_hline(y=70, line_dash="dot", line_color="rgba(248,113,113,0.35)",
                        annotation_text="High Risk", annotation_font=dict(color="#f87171", size=10))

    fig_trend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#64748b", linecolor="rgba(255,255,255,0.05)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.03)",
                   color="#64748b", range=[0, 105], linecolor="rgba(255,255,255,0.05)"),
        height=320, margin=dict(l=40, r=20, t=10, b=40),
        legend=dict(font=dict(color="#94a3b8", family="Inter", size=11),
                    bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.06)", borderwidth=1),
        font=dict(family="Inter"),
        hoverlabel=dict(bgcolor="#1e293b", bordercolor="rgba(255,255,255,0.1)",
                        font=dict(color="#f1f5f9", family="Inter")),
    )
    st.plotly_chart(fig_trend, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─── Section 4: Price + Volume Chart ─────────────────────────────────────────

st.markdown("""
<div class="sec-hdr">
  <div class="sec-icon" style="background:rgba(251,191,36,0.12);">💹</div>
  <div class="sec-title">Stock Price & Volume</div>
</div>
""", unsafe_allow_html=True)

recent_price = df_raw.tail(252).copy()

fig_price = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           row_heights=[0.7, 0.3], vertical_spacing=0.04)

# Candlestick
fig_price.add_trace(go.Candlestick(
    x=recent_price.index,
    open=recent_price["Open"], high=recent_price["High"],
    low=recent_price["Low"],  close=recent_price["Close"],
    name="Price",
    increasing=dict(line=dict(color="#34d399"), fillcolor="rgba(52,211,153,0.3)"),
    decreasing=dict(line=dict(color="#f87171"), fillcolor="rgba(248,113,113,0.3)"),
), row=1, col=1)

# Volume bars
vol_colors = ["rgba(52,211,153,0.5)" if c >= o else "rgba(248,113,113,0.5)"
              for c, o in zip(recent_price["Close"], recent_price["Open"])]
fig_price.add_trace(go.Bar(
    x=recent_price.index, y=recent_price["Volume"],
    name="Volume", marker_color=vol_colors, showlegend=False,
), row=2, col=1)

fig_price.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(showgrid=False, color="#64748b", rangeslider=dict(visible=False)),
    xaxis2=dict(showgrid=False, color="#64748b"),
    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.03)", color="#64748b"),
    yaxis2=dict(showgrid=False, color="#64748b"),
    height=420, margin=dict(l=50, r=20, t=10, b=40),
    legend=dict(font=dict(color="#94a3b8", family="Inter"),
                bgcolor="rgba(0,0,0,0)"),
    font=dict(family="Inter"),
    hoverlabel=dict(bgcolor="#1e293b", bordercolor="rgba(255,255,255,0.1)",
                    font=dict(color="#f1f5f9", family="Inter")),
)
st.plotly_chart(fig_price, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─── Section 5: Fraud / Anomaly Alerts ───────────────────────────────────────

st.markdown("""
<div class="sec-hdr">
  <div class="sec-icon" style="background:rgba(239,68,68,0.12);">🚨</div>
  <div class="sec-title">Fraud & Anomaly Alerts</div>
</div>
""", unsafe_allow_html=True)

fraud_df = df[df["Anomaly"] == -1][["Close", "Returns", "RiskScore", "AnomalyScore"]].copy()
fraud_df = fraud_df.sort_index(ascending=False)

col_fraud_stats, col_fraud_table = st.columns([1, 2])

with col_fraud_stats:
    st.markdown(f"""
    <div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.12);
                border-radius:14px;padding:20px;text-align:center;">
      <div style="font-size:2.5rem;font-weight:900;color:#f87171;">{anomaly_count}</div>
      <div style="color:#fca5a5;font-size:0.82rem;font-weight:600;text-transform:uppercase;
                  letter-spacing:1px;margin-top:4px;">Anomalies Detected</div>
      <div style="color:#64748b;font-size:0.75rem;margin-top:12px;">
        {fraud_summary.get('anomaly_pct', 0):.2f}% of trading days<br>
        Latest: {fraud_summary.get('latest_anomaly_date', 'N/A')}
      </div>
    </div>
    <br>
    <div style="background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.12);
                border-radius:14px;padding:16px;text-align:center;">
      <div style="color:#818cf8;font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;">
        Model
      </div>
      <div style="color:#f1f5f9;font-size:0.9rem;font-weight:600;margin-top:6px;">
        Isolation Forest
      </div>
      <div style="color:#64748b;font-size:0.72rem;margin-top:4px;">
        contamination=2% · 100 estimators
      </div>
    </div>
    """, unsafe_allow_html=True)

with col_fraud_table:
    if not fraud_df.empty:
        display_df = fraud_df.copy()
        display_df.index = display_df.index.strftime("%b %d, %Y")
        display_df.columns = ["Close ($)", "Daily Return", "Risk Score", "Anomaly Score"]
        display_df["Daily Return"] = display_df["Daily Return"].map("{:.2%}".format)
        display_df["Risk Score"] = display_df["Risk Score"].map("{:.1f}".format)
        display_df["Anomaly Score"] = display_df["Anomaly Score"].map("{:.4f}".format)
        display_df["Close ($)"] = display_df["Close ($)"].map("{:,.2f}".format)

        st.dataframe(
            display_df.head(20),
            use_container_width=True,
            height=280,
        )
    else:
        st.markdown("""
        <div style="background:rgba(16,185,129,0.06);border:1px solid rgba(52,211,153,0.15);
                    border-radius:14px;padding:28px;text-align:center;">
          <span style="font-size:2rem;">✅</span>
          <div style="color:#6ee7b7;font-weight:600;margin-top:8px;">No anomalies detected</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─── Section 6: Risk Alert Banner ────────────────────────────────────────────

st.markdown("""
<div class="sec-hdr">
  <div class="sec-icon" style="background:rgba(251,191,36,0.12);">🔔</div>
  <div class="sec-title">Risk Alert</div>
</div>
""", unsafe_allow_html=True)

if risk_level == "High":
    st.markdown(f"""
    <div class="alert-high">
      <span style="font-size:2.2rem;">🚨</span>
      <div class="alert-title" style="color:#fca5a5;">ALERT: Elevated Financial Risk Detected</div>
      <div class="alert-desc" style="color:#fecaca;">
        {stock_name} risk score is <strong>{latest_risk:.1f}/100</strong>.
        Consider portfolio rebalancing, reviewing exposure to volatile assets, and hedging positions.
      </div>
    </div>
    """, unsafe_allow_html=True)
elif risk_level == "Medium":
    st.markdown(f"""
    <div class="alert-medium">
      <span style="font-size:2.2rem;">⚠️</span>
      <div class="alert-title" style="color:#fcd34d;">CAUTION: Moderate Risk Level</div>
      <div class="alert-desc" style="color:#fde68a;">
        {stock_name} risk score is <strong>{latest_risk:.1f}/100</strong>.
        Monitor market conditions closely. No immediate action required.
      </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="alert-low">
      <span style="font-size:2.2rem;">✅</span>
      <div class="alert-title" style="color:#6ee7b7;">All Clear — Low Risk</div>
      <div class="alert-desc" style="color:#a7f3d0;">
        {stock_name} risk score is <strong>{latest_risk:.1f}/100</strong>.
        Market conditions are stable. Continue normal operations.
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─── Section 7: Download Report ──────────────────────────────────────────────

st.markdown("""
<div class="sec-hdr">
  <div class="sec-icon" style="background:rgba(99,102,241,0.12);">📥</div>
  <div class="sec-title">Download Report</div>
</div>
""", unsafe_allow_html=True)

col_dl1, col_dl2, col_dl3 = st.columns([1, 1, 2])

# Full report CSV
report_df = df[["Close", "Returns", "Volatility", "RiskScore", "RiskLevel", "PredictedRisk", "Anomaly", "AnomalyScore"]].copy()
report_df.index.name = "Date"
report_csv = report_df.to_csv().encode("utf-8")

with col_dl1:
    st.download_button(
        label="⬇️ Full Report (CSV)",
        data=report_csv,
        file_name=f"{ticker}_risk_report.csv",
        mime="text/csv",
    )

# Fraud-only CSV
with col_dl2:
    fraud_csv = fraud_df.to_csv().encode("utf-8") if not fraud_df.empty else b"No anomalies"
    st.download_button(
        label="🚨 Fraud Alerts (CSV)",
        data=fraud_csv,
        file_name=f"{ticker}_fraud_alerts.csv",
        mime="text/csv",
    )

with col_dl3:
    st.markdown(f"""
    <div style="padding:10px 0;color:#64748b;font-size:0.8rem;">
      📊 Report includes {len(report_df):,} trading days of data for <strong style="color:#94a3b8;">{stock_name}</strong>
      · Period: <strong style="color:#94a3b8;">{period_label}</strong>
    </div>
    """, unsafe_allow_html=True)


# ─── Footer ──────────────────────────────────────────────────────────────────

st.markdown("""
<div class="footer">
  Built with Python · yfinance · scikit-learn · Streamlit · Plotly &nbsp;│&nbsp; Data by Yahoo Finance (free, no API key)<br>
  <span style="color:#0f172a;">© 2026 AI Risk & Fraud Intelligence Dashboard</span>
</div>
""", unsafe_allow_html=True)


# ─── Auto-Refresh ─────────────────────────────────────────────────────────────

if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
