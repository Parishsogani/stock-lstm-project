"""Streamlit app: streamlit run app.py"""
import json
import os

import joblib
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import train
from data_loader import load_latest_stock_data, load_stock_universe
from forecast import forecast_next_day_linear
from nifty50 import NIFTY50_STOCKS, estimate_stock

st.set_page_config(
    page_title="Stock Price Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def cached_nifty50_histories(tickers, start, force_refresh=False):
    return load_stock_universe(tickers, start=start, force_refresh=force_refresh)


if st.session_state.get("_stock_app_version") != 2:
    st.session_state["_stock_app_version"] = 2
    st.session_state["show_demo"] = False

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --canvas: #08111d;
        --panel: #101c2b;
        --panel-raised: #142337;
        --line: rgba(148, 173, 197, 0.16);
        --muted: #9aacc1;
        --text: #edf4fb;
        --teal: #54dfc2;
        --green: #42d4a7;
        --red: #fb7185;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 78% -8%, rgba(32, 75, 96, 0.36), transparent 38%),
            linear-gradient(145deg, #0b1522 0%, var(--canvas) 58%, #0a1420 100%);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e1927 0%, #0a1420 100%);
        border-right: 1px solid var(--line);
    }
    section.main > div.block-container {
        max-width: 1560px;
        padding: 1.7rem clamp(1.3rem, 3.2vw, 3.2rem) 4rem;
    }
    h1, h2, h3 {
        color: var(--text);
        letter-spacing: -0.035em;
    }
    h2 { font-size: 1.65rem !important; }
    h3 { font-size: 1.2rem !important; }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] {
        color: #a9b8ca;
    }
    .studio-hero {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        overflow: hidden;
        padding: clamp(1.5rem, 3vw, 2.35rem);
        margin: 0.35rem 0 2rem;
        border: 1px solid rgba(112, 184, 190, 0.22);
        border-radius: 22px;
        background:
            radial-gradient(ellipse at 90% 0%, rgba(45, 154, 145, 0.22), transparent 38%),
            linear-gradient(125deg, rgba(20, 39, 56, 0.98), rgba(13, 27, 41, 0.98));
        box-shadow: 0 20px 55px rgba(0, 0, 0, 0.2);
    }
    .studio-hero::after {
        position: absolute;
        right: -72px;
        bottom: -132px;
        width: 270px;
        height: 270px;
        border: 1px solid rgba(84, 223, 194, 0.1);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(84, 223, 194, 0.025), 0 0 0 58px rgba(84, 223, 194, 0.02);
        content: "";
        pointer-events: none;
    }
    .studio-hero__main, .studio-hero__aside { position: relative; z-index: 1; }
    .studio-hero__main { min-width: 0; }
    .studio-hero h1 {
        margin: 0.72rem 0 0.45rem;
        color: #f3f8fc;
        font-size: clamp(2rem, 3.1vw, 2.8rem) !important;
        line-height: 1.08;
        letter-spacing: -0.055em;
    }
    .studio-hero p {
        max-width: 590px;
        margin: 0;
        color: #aebfd0;
        font-size: 0.98rem;
        line-height: 1.65;
    }
    [data-testid="stMetric"] {
        position: relative;
        overflow: hidden;
        min-height: 108px;
        padding: 17px 19px;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(20, 35, 54, 0.98), rgba(14, 27, 42, 0.98));
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.12);
        transition: border-color 160ms ease, transform 160ms ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(84, 223, 194, 0.36);
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.035em;
    }
    [data-testid="stMetricValue"] {
        color: #f4f8fc;
        font-size: 1.55rem !important;
        font-weight: 700;
        white-space: nowrap;
    }
    .eyebrow {
        color: var(--teal);
        font-size: 0.69rem;
        font-weight: 700;
        letter-spacing: 0.17em;
    }
    .studio-hero__aside {
        display: grid;
        flex: 0 0 154px;
        gap: 0.85rem;
        padding-left: 1.5rem;
        border-left: 1px solid rgba(148, 173, 197, 0.2);
    }
    .hero-context__item { display: grid; gap: 0.25rem; }
    .hero-context__label {
        color: #8297ad;
        font-size: 0.62rem;
        font-weight: 700;
        letter-spacing: 0.13em;
    }
    .hero-context__value {
        color: #e8f3f7;
        font-size: 0.92rem;
        font-weight: 650;
    }
    .hero-context__value--live { color: var(--teal); }
    .section-intro { margin: 0.15rem 0 1.05rem; }
    .section-intro h2 {
        margin: 0.35rem 0 0.3rem;
        color: #eef5fb;
        font-size: clamp(1.45rem, 2.2vw, 1.85rem) !important;
        line-height: 1.2;
        letter-spacing: -0.04em;
    }
    .section-intro p {
        margin: 0;
        color: #9eafc2;
        font-size: 0.94rem;
        line-height: 1.55;
    }
    .section-kicker { color: #7892a7; }
    .notice-strip {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin: 0.7rem 0 1rem;
        padding: 0.75rem 0.95rem;
        border: 1px solid rgba(116, 145, 166, 0.18);
        border-radius: 11px;
        background: rgba(18, 31, 47, 0.7);
        color: #a9b8c8;
        font-size: 0.84rem;
        line-height: 1.5;
    }
    .notice-strip strong {
        flex: 0 0 auto;
        color: #7edbc9;
        font-size: 0.66rem;
        letter-spacing: 0.12em;
    }
    .method-card {
        display: flex;
        gap: 0.85rem;
        align-items: flex-start;
        margin: 0.85rem 0 1rem;
        padding: 0.9rem 1rem;
        border: 1px solid rgba(91, 188, 171, 0.2);
        border-radius: 12px;
        background: linear-gradient(110deg, rgba(19, 47, 52, 0.56), rgba(18, 32, 47, 0.72));
        color: #b7c8d4;
        font-size: 0.85rem;
        line-height: 1.55;
    }
    .method-card__label {
        flex: 0 0 auto;
        padding: 0.2rem 0.4rem;
        border-radius: 5px;
        background: rgba(84, 223, 194, 0.1);
        color: var(--teal);
        font-size: 0.63rem;
        font-weight: 700;
        letter-spacing: 0.09em;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin: 0.3rem 0 1.1rem;
        padding: 0.8rem 0.2rem 1rem;
        border-bottom: 1px solid var(--line);
    }
    .sidebar-brand__mark {
        display: grid;
        width: 37px;
        height: 37px;
        place-items: center;
        border: 1px solid rgba(84, 223, 194, 0.28);
        border-radius: 11px;
        background: linear-gradient(145deg, rgba(84, 223, 194, 0.18), rgba(39, 99, 112, 0.15));
        color: var(--teal);
        font-size: 1rem;
        font-weight: 800;
    }
    .sidebar-brand__copy { display: grid; gap: 0.16rem; }
    .sidebar-brand__copy strong { color: #edf4fb; font-size: 0.9rem; }
    .sidebar-brand__copy small {
        color: #7890a5;
        font-size: 0.59rem;
        font-weight: 700;
        letter-spacing: 0.13em;
    }
    .sidebar-data-card {
        display: grid;
        gap: 0.38rem;
        margin-top: 1.35rem;
        padding: 0.9rem;
        border: 1px solid rgba(84, 223, 194, 0.16);
        border-radius: 12px;
        background:
            radial-gradient(ellipse at 100% 0%, rgba(39, 130, 124, 0.13), transparent 58%),
            rgba(16, 29, 44, 0.78);
    }
    .sidebar-data-card__title {
        color: #77dfca;
        font-size: 0.64rem;
        font-weight: 750;
        letter-spacing: 0.13em;
    }
    .sidebar-data-card__value {
        color: #e3edf5;
        font-size: 0.82rem;
        font-weight: 650;
    }
    .sidebar-data-card__note {
        color: #8297ab;
        font-size: 0.69rem;
        line-height: 1.45;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label,
    [data-testid="stSidebar"] h2 {
        color: #dce7f1;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        margin-bottom: 0.45rem;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    [data-testid="stSidebar"] h2 {
        margin-top: 1.3rem;
        font-size: 0.92rem !important;
        letter-spacing: 0.01em;
    }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #a7b8c9;
        font-size: 0.82rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label {
        padding: 0.48rem 0.55rem;
        border: 1px solid transparent;
        border-radius: 9px;
        transition: background 140ms ease, border-color 140ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
        border-color: rgba(84, 223, 194, 0.17);
        background: rgba(84, 223, 194, 0.055);
    }
    [data-testid="stSidebar"] [data-testid="stSlider"] {
        padding: 0.4rem 0.55rem 0.2rem;
        border: 1px solid rgba(148, 173, 197, 0.11);
        border-radius: 10px;
        background: rgba(13, 25, 39, 0.42);
    }
    [data-testid="stSidebar"] [data-testid="stDateInput"],
    [data-testid="stSidebar"] [data-testid="stTextInput"] {
        margin-bottom: 0.3rem;
    }
    [data-testid="stSidebar"] hr {
        margin: 0.9rem 0;
        border-color: rgba(148, 173, 197, 0.14);
    }
    [data-testid="stSidebar"] div.stButton > button {
        min-height: 2.55rem;
        border-radius: 9px;
        font-size: 0.82rem;
    }
    div.stButton > button {
        min-height: 2.85rem;
        border: 1px solid rgba(148, 173, 197, 0.22);
        border-radius: 11px;
        font-weight: 600;
        transition: border-color 160ms ease, transform 160ms ease, box-shadow 160ms ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        border-color: rgba(84, 223, 194, 0.55);
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.17);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(115deg, #16a890, #159b9a);
        border-color: #1bb49f;
        color: #f5fffd;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(115deg, #1bb69b, #18a8a4);
        border-color: #48d7bf;
    }
    [data-testid="stDateInput"] input,
    [data-testid="stTextInput"] input {
        border-radius: 10px;
        background: rgba(17, 30, 45, 0.85);
    }
    [data-testid="stSlider"] [role="slider"] { border-color: var(--teal); }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        background: rgba(14, 27, 41, 0.54);
    }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        border: 1px solid var(--line);
        border-radius: 15px;
        overflow: hidden;
        background: rgba(13, 25, 39, 0.64);
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.12);
    }
    [data-testid="stAlert"] {
        border: 1px solid rgba(148, 173, 197, 0.17);
        border-radius: 12px;
        background: rgba(17, 31, 47, 0.82);
    }
    [data-testid="stTabs"] button[role="tab"] {
        min-height: 2.8rem;
        margin-right: 0.35rem;
        padding: 0.55rem 1rem;
        border: 1px solid transparent;
        border-radius: 10px 10px 4px 4px;
        color: #9eafc2;
        font-weight: 650;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        border-color: rgba(84, 223, 194, 0.2);
        background: linear-gradient(180deg, rgba(33, 76, 80, 0.5), rgba(20, 35, 54, 0.88));
        color: #77e2cd;
    }
    [data-testid="stTabs"] [data-baseweb="tab-border"] {
        background: rgba(148, 173, 197, 0.15);
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background: #54dfc2;
    }
    [data-testid="stTabs"] [data-baseweb="tab-panel"] {
        padding-top: 1.15rem;
    }
    .workspace-heading {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem;
        margin: 0.2rem 0 1.1rem;
    }
    .workspace-heading h3 {
        margin: 0.25rem 0 0;
        color: #edf4fb;
        font-size: 1.35rem !important;
    }
    .workspace-heading p {
        margin: 0;
        color: #91a5ba;
        font-size: 0.84rem;
    }
    .signal-note {
        margin-top: 0.55rem;
        padding: 0.65rem 0.8rem;
        border-left: 2px solid rgba(84, 223, 194, 0.55);
        border-radius: 0 8px 8px 0;
        background: rgba(21, 39, 55, 0.55);
        color: #9fb0c1;
        font-size: 0.78rem;
    }
    @media (max-width: 1180px) {
        .studio-hero__aside { display: none; }
    }
    @media (max-width: 760px) {
        .studio-hero { align-items: flex-start; padding: 1.35rem; }
        .studio-hero h1 { font-size: 2rem !important; }
        .method-card { display: grid; }
        section.main > div.block-container { padding: 1.1rem 1rem 3rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="studio-hero">
      <div class="studio-hero__main">
        <div class="eyebrow">INDIA MARKETS &nbsp;·&nbsp; STOCK ANALYTICS</div>
        <h1>Stock Price Studio</h1>
        <p>Actual daily closes and transparent next-session estimates for Indian equities.</p>
      </div>
      <div class="studio-hero__aside">
        <div class="hero-context__item">
          <span class="hero-context__label">DATA MODE</span>
          <span class="hero-context__value hero-context__value--live">Daily market close</span>
        </div>
        <div class="hero-context__item">
          <span class="hero-context__label">COVERAGE</span>
          <span class="hero-context__value">NSE &amp; BSE equities</span>
        </div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)


def save_latest_close(raw, path):
    if "Close" not in raw or raw.empty:
        raise ValueError("No closing-price data is available.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    latest = raw[["Close"]].tail(2).copy()
    latest.index.name = "Date"
    latest.to_csv(path)
    return latest


def render_nifty_stock_detail(selected, start, widget_prefix):
    ticker = str(selected["Ticker"])
    actual_close = float(selected["Latest close (₹)"])
    next_close = float(selected["Next close estimate (₹)"])
    estimate_change = float(selected["Estimated change (%)"])
    date_columns = st.columns(4)
    date_columns[0].metric(
        f"Actual close · {pd.Timestamp(selected['Price date']).strftime('%d %b')}",
        f"₹{actual_close:,.2f}",
    )
    date_columns[1].metric(
        "Daily move", f"{float(selected['Daily change (%)']):+.2f}%"
    )
    date_columns[2].metric(
        f"Next close · {pd.Timestamp(selected['Prediction date']).strftime('%d %b')}",
        f"₹{next_close:,.2f}",
    )
    date_columns[3].metric(
        "Model estimate",
        f"{estimate_change:+.2f}%",
        delta=f"{next_close - actual_close:+,.2f} ₹",
    )

    histories = st.session_state.get("nifty50_histories", {})
    history_start = st.session_state.get("nifty50_history_start")
    if history_start != str(start):
        histories = {}
    if ticker not in histories and st.button(
        f"Load {ticker} price history",
        type="primary",
        key=f"{widget_prefix}_load_history",
    ):
        try:
            with st.spinner(f"Loading daily history for {ticker}..."):
                loaded, history_errors = cached_nifty50_histories(
                    (ticker,), start=str(start)
                )
            if ticker not in loaded:
                raise RuntimeError(
                    history_errors.get(ticker, "No price history was returned.")
                )
            histories = dict(histories)
            histories[ticker] = loaded[ticker]
            st.session_state["nifty50_histories"] = histories
            st.session_state["nifty50_history_start"] = str(start)
        except Exception as err:
            st.error(f"Could not load chart history: {err}")
    history = histories.get(ticker)
    if history is None:
        st.info(
            "Load this stock's daily history to display its candlestick chart, volume, "
            "moving averages and momentum indicators."
        )
        return

    history = history.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    close = pd.to_numeric(history["Close"], errors="coerce").dropna()
    if close.empty:
        st.error(f"No valid closing-price history is available for {ticker}.")
        return
    history = history.loc[close.index]
    close = close.tail(260)
    visible_history = history.loc[close.index].tail(100)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    daily_returns = close.diff()
    average_gain = daily_returns.clip(lower=0).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean().iloc[-1]
    average_loss = (-daily_returns.clip(upper=0)).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean().iloc[-1]
    if pd.isna(average_gain) or pd.isna(average_loss):
        rsi_value = None
    elif average_loss == 0:
        rsi_value = 100.0 if average_gain > 0 else 50.0
    else:
        relative_strength = average_gain / average_loss
        rsi_value = 100 - 100 / (1 + relative_strength)

    trend_metrics = st.columns(4)
    trend_metrics[0].metric(
        "RSI · 14 day", "—" if rsi_value is None else f"{rsi_value:.1f}"
    )
    trend_metrics[1].metric(
        "20-day average",
        "—" if pd.isna(sma20.iloc[-1]) else f"₹{sma20.iloc[-1]:,.2f}",
    )
    trend_metrics[2].metric(
        "50-day average",
        "—" if pd.isna(sma50.iloc[-1]) else f"₹{sma50.iloc[-1]:,.2f}",
    )
    trend_metrics[3].metric("52-week high", f"₹{close.tail(252).max():,.2f}")

    trend_context = "mixed"
    if pd.notna(sma20.iloc[-1]) and pd.notna(sma50.iloc[-1]):
        if actual_close > sma20.iloc[-1] and actual_close > sma50.iloc[-1]:
            trend_context = "above both the 20-day and 50-day averages"
        elif actual_close < sma20.iloc[-1] and actual_close < sma50.iloc[-1]:
            trend_context = "below both the 20-day and 50-day averages"
    st.markdown(
        f'<div class="signal-note"><strong>{ticker}</strong> is trading {trend_context}. '
        "This is historical context, not a buy/sell signal.</div>",
        unsafe_allow_html=True,
    )

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.76, 0.24],
    )
    figure.add_trace(go.Candlestick(
        x=visible_history.index,
        open=visible_history["Open"],
        high=visible_history["High"],
        low=visible_history["Low"],
        close=visible_history["Close"],
        name="Daily price",
        increasing_line_color="#42d4a7",
        decreasing_line_color="#fb7185",
    ), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=sma20.loc[visible_history.index].index,
        y=sma20.loc[visible_history.index],
        name="20-day average",
        mode="lines",
        line=dict(color="#58a6ff", width=1.5),
    ), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=sma50.loc[visible_history.index].index,
        y=sma50.loc[visible_history.index],
        name="50-day average",
        mode="lines",
        line=dict(color="#f4b860", width=1.5),
    ), row=1, col=1)
    prediction_date = pd.Timestamp(selected["Prediction date"])
    figure.add_trace(go.Scatter(
        x=[prediction_date],
        y=[next_close],
        name="Model estimate",
        mode="markers+text",
        text=["ESTIMATE"],
        textposition="top center",
        marker=dict(
            color="#42d4a7" if estimate_change >= 0 else "#fb7185",
            size=11,
            symbol="diamond",
        ),
        hovertemplate="Estimate · %{x|%d %b}<br>₹%{y:,.2f}<extra></extra>",
    ), row=1, col=1)
    volume_colors = [
        "#42d4a7" if close_value >= open_value else "#fb7185"
        for open_value, close_value in zip(
            visible_history["Open"], visible_history["Close"]
        )
    ]
    figure.add_trace(go.Bar(
        x=visible_history.index,
        y=visible_history["Volume"],
        marker_color=volume_colors,
        opacity=0.7,
        name="Volume",
        hovertemplate="%{x|%d %b}<br>Volume: %{y:,.0f}<extra></extra>",
    ), row=2, col=1)
    figure.update_layout(
        height=650,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#aebfd0", size=12),
        margin=dict(l=16, r=18, t=24, b=12),
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.03, x=0.02),
    )
    figure.update_yaxes(
        title_text="Price (₹)", gridcolor="rgba(148, 173, 197, 0.12)", row=1, col=1
    )
    figure.update_yaxes(
        title_text="Volume", gridcolor="rgba(148, 173, 197, 0.08)", row=2, col=1
    )
    figure.update_xaxes(showgrid=False, row=1, col=1)
    figure.update_xaxes(showgrid=False, row=2, col=1)
    st.plotly_chart(
        figure, width="stretch", key=f"{widget_prefix}_candlestick"
    )
    st.caption(
        "Candles and volume show observed history. Moving averages and RSI are descriptive indicators; "
        "the model estimate is shown separately."
    )


run_nifty_clicked = False
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <span class="sidebar-brand__mark">S</span>
          <span class="sidebar-brand__copy">
            <strong>Stock Price Studio</strong>
            <small>INDIA MARKET DESK</small>
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    workspace = st.radio(
        "Workspace",
        ["Single stock", "NIFTY 50 screener"],
        index=1,
    )
    st.markdown("## Analysis settings")
    if workspace == "NIFTY 50 screener":
        start = st.date_input(
            "History starts", pd.Timestamp("2024-01-01"), key="nifty_history_start"
        )
        window = st.slider(
            "Lookback window (trading days)",
            30, 120, 30, 10, key="nifty_window",
        )
        st.caption("Controls the amount of recent market history used by the quick batch model.")
        refresh_nifty_clicked = st.button(
            "Refresh cached prices", use_container_width=True
        )
    else:
        ticker = st.text_input("Yahoo Finance ticker", "RELIANCE.NS").strip().upper()
        start = st.date_input("History starts", pd.Timestamp("2012-01-01"))
        window = st.slider("Lookback window (trading days)", 30, 120, 60, 10)
        epochs = st.slider("Maximum training epochs", 10, 150, 50, 10)
        n_days = st.slider("Prediction horizon (trading days)", 1, 10, 5)
        st.markdown("---")
        price_clicked = st.button("Get latest actual price", use_container_width=True)
        quick_clicked = st.button("Quick next-day prediction", use_container_width=True)
        demo_clicked = st.button("Try offline demo", use_container_width=True)
        train_clicked = st.button("Train LSTM model", type="primary", use_container_width=True)
    st.markdown(
        """
        <div class="sidebar-data-card">
          <span class="sidebar-data-card__title">MARKET DATA</span>
          <span class="sidebar-data-card__value">Yahoo Finance · Daily close</span>
          <span class="sidebar-data-card__note">Recent history is reused from a six-hour cache. Refresh prices when you need newer data.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

if workspace == "NIFTY 50 screener":
    st.markdown(
        """
        <div class="section-intro">
          <div class="eyebrow section-kicker">MARKET OVERVIEW &nbsp;·&nbsp; 50 CONSTITUENTS</div>
          <h2>NIFTY 50 screener</h2>
          <p>Latest actual closes and next-session estimates for every listed constituent.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    action_column, settings_column = st.columns([1.35, 3])
    with action_column:
        run_nifty_clicked = st.button(
            "Analyze all 50 stocks",
            type="primary",
            use_container_width=True,
            key="nifty_main_analyze",
        )
    with settings_column:
        st.caption("Uses the history and lookback settings in the sidebar.")
    with st.expander("Data & methodology", expanded=False):
        st.markdown(
            "Daily closes (not live quotes) are cached for six hours. The fast batch baseline is "
            "Linear Regression—not 50 independently trained LSTM models. Estimates are statistical "
            "and not investment recommendations."
        )

    with st.expander("View the 50 constituents", expanded=False):
        st.dataframe(
            pd.DataFrame(NIFTY50_STOCKS, columns=["Company", "Yahoo Finance ticker"]),
            width="stretch",
            hide_index=True,
        )

    if refresh_nifty_clicked:
        cached_nifty50_histories.clear()
        st.session_state["nifty50_force_refresh"] = True
        st.success("Price-history cache cleared. The next analysis will download fresh data.")

    if run_nifty_clicked:
        tickers = tuple(symbol for _, symbol in NIFTY50_STOCKS)
        force_refresh = st.session_state.pop("nifty50_force_refresh", False)
        progress = st.progress(0, text="Downloading history for 50 constituents...")
        try:
            with st.spinner("Downloading NIFTY 50 price history from Yahoo Finance..."):
                stock_histories, download_errors = cached_nifty50_histories(
                    tickers, start=str(start), force_refresh=force_refresh
                )
            st.session_state["nifty50_histories"] = stock_histories
            st.session_state["nifty50_history_start"] = str(start)
            progress.progress(0.1, text="Price history ready. Calculating estimates...")
            rows = []
            for index, (company, symbol) in enumerate(NIFTY50_STOCKS):
                history = stock_histories.get(symbol)
                if history is None:
                    rows.append({
                        "Company": company,
                        "Ticker": symbol,
                        "Price date": "",
                        "Prediction date": "",
                        "Latest close (₹)": None,
                        "Daily change (%)": None,
                        "Next close estimate (₹)": None,
                        "Estimated change (%)": None,
                        "Model direction": "—",
                        "Status": download_errors.get(symbol, "Price history unavailable"),
                    })
                else:
                    try:
                        rows.append(estimate_stock(company, symbol, history, window=window))
                    except Exception as err:
                        rows.append({
                            "Company": company,
                            "Ticker": symbol,
                            "Price date": "",
                            "Prediction date": "",
                            "Latest close (₹)": None,
                            "Daily change (%)": None,
                            "Next close estimate (₹)": None,
                            "Estimated change (%)": None,
                            "Model direction": "—",
                            "Status": f"Prediction unavailable: {err}",
                        })
                progress.progress(
                    0.1 + 0.9 * (index + 1) / len(NIFTY50_STOCKS),
                    text=f"Processed {index + 1} of {len(NIFTY50_STOCKS)} constituents",
                )
            progress.empty()
            results = pd.DataFrame(rows)
            st.session_state["nifty50_results"] = results
            st.session_state["nifty50_run_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
            os.makedirs("outputs", exist_ok=True)
            results.to_csv("outputs/NIFTY50_predictions.csv", index=False)
        except Exception as err:
            progress.empty()
            st.error(f"Could not run the NIFTY 50 analysis: {err}")

    results = st.session_state.get("nifty50_results")
    if results is None and os.path.exists("outputs/NIFTY50_predictions.csv"):
        try:
            results = pd.read_csv("outputs/NIFTY50_predictions.csv")
            st.session_state["nifty50_results"] = results
            modified_at = pd.Timestamp.fromtimestamp(
                os.path.getmtime("outputs/NIFTY50_predictions.csv")
            )
            st.session_state["nifty50_run_at"] = modified_at.strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError, pd.errors.ParserError) as err:
            st.error(f"Could not read the saved NIFTY 50 results: {err}")
    if results is None:
        st.info("Choose the history start and lookback window, then select **Analyze all 50 stocks**.")
    else:
        ready = results[results["Status"] == "Ready"].copy()
        if ready.empty:
            st.warning("No estimates are currently ready. Check the Status column in the screener.")
            st.dataframe(results, width="stretch", hide_index=True)
            st.stop()

        changes = ready["Estimated change (%)"].astype(float)
        advances = int((changes > 0).sum())
        declines = int((changes < 0).sum())
        unchanged = len(ready) - advances - declines
        average_move = float(changes.mean())
        largest_move = ready.loc[changes.abs().idxmax()]
        run_time = st.session_state.get("nifty50_run_at", "—")

        overview_metrics = st.columns(4)
        overview_metrics[0].metric(
            "Coverage", f"{len(ready)} / 50", help="Constituents with a successful estimate."
        )
        overview_metrics[1].metric(
            "Higher / lower", f"{advances} / {declines}",
            help="Counts based on next-session model estimates.",
        )
        overview_metrics[2].metric(
            "Avg. estimate", f"{average_move:+.2f}%",
            help="Mean estimated percentage move across ready stocks.",
        )
        overview_metrics[3].metric(
            "Largest move",
            f"{float(largest_move['Estimated change (%)']):+.2f}%",
            help=f"Company: {largest_move['Company']}",
        )
        st.caption(
            f"Updated {run_time} · Daily close data · Estimates are statistical, not investment advice."
        )

        overview_tab, explorer_tab, screener_tab, watchlist_tab = st.tabs(
            ["Market overview", "Stock explorer", "Screener", "Watchlist"]
        )

        with overview_tab:
            st.markdown(
                """
                <div class="workspace-heading">
                  <div><h3>Market overview</h3>
                  <p>Advances, declines and the biggest estimated moves in the selected universe.</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            top = ready.assign(
                _magnitude=changes.abs()
            ).nlargest(12, "_magnitude").sort_values("Estimated change (%)")
            movers = go.Figure(go.Bar(
                x=top["Estimated change (%)"],
                y=top["Company"],
                orientation="h",
                marker=dict(
                    color=[
                        "#42d4a7" if value >= 0 else "#fb7185"
                        for value in top["Estimated change (%)"]
                    ],
                    line=dict(width=0),
                ),
                customdata=top[["Ticker", "Next close estimate (₹)"]].values,
                hovertemplate=(
                    "%{y} (%{customdata[0]})<br>Estimate: %{x:+.2f}%"
                    "<br>Next close: ₹%{customdata[1]:,.2f}<extra></extra>"
                ),
            ))
            movers.update_layout(
                title=dict(text="Largest projected moves", font=dict(size=17, color="#e7f1f8"), x=0.03),
                height=430,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Estimated next-session move (%)",
                yaxis_title="",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#aebfd0", size=12),
                margin=dict(l=12, r=16, t=48, b=12),
            )
            movers.update_xaxes(
                gridcolor="rgba(148, 173, 197, 0.13)",
                zerolinecolor="rgba(148, 173, 197, 0.3)",
                ticksuffix="%",
            )
            movers.update_yaxes(showgrid=False, automargin=True)

            breadth = go.Figure(go.Pie(
                labels=["Higher estimate", "Lower estimate", "Unchanged"],
                values=[advances, declines, unchanged],
                hole=0.76,
                sort=False,
                marker=dict(
                    colors=["#42d4a7", "#fb7185", "#65758b"],
                    line=dict(color="#101c2b", width=4),
                ),
                textinfo="none",
                hovertemplate="%{label}: %{value} stocks (%{percent})<extra></extra>",
            ))
            breadth.update_layout(
                title=dict(text="Estimate breadth", font=dict(size=17, color="#e7f1f8"), x=0.05),
                height=430,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#aebfd0", size=12),
                margin=dict(l=12, r=12, t=48, b=12),
                legend=dict(orientation="h", y=-0.02, x=0.5, xanchor="center"),
                annotations=[dict(
                    text=f"<b>{advances}</b><br><span style='font-size:11px'>higher</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=21, color="#edf4fb"),
                )],
            )
            movers_column, breadth_column = st.columns([1.55, 1])
            with movers_column:
                st.plotly_chart(movers, width="stretch", key="overview_movers")
            with breadth_column:
                st.plotly_chart(breadth, width="stretch", key="overview_breadth")
            tone = "positive" if advances > declines else "negative" if declines > advances else "mixed"
            st.markdown(
                f'<div class="signal-note">Estimate breadth is <strong>{tone}</strong>: '
                f'{advances} higher, {declines} lower and {unchanged} unchanged estimates. '
                "This summarizes model output; it is not a market prediction.</div>",
                unsafe_allow_html=True,
            )

        with explorer_tab:
            st.markdown(
                """
                <div class="workspace-heading">
                  <div><h3>Stock explorer</h3>
                  <p>Inspect price action, volume and common technical indicators for one constituent.</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            company_to_ticker = dict(zip(ready["Company"], ready["Ticker"]))
            selected_company = st.selectbox(
                "Select a constituent",
                ready["Company"].drop_duplicates().tolist(),
                format_func=lambda company: f"{company}  ·  {company_to_ticker[company]}",
                key="nifty50_explorer_company",
            )
            selected = ready[ready["Company"] == selected_company].iloc[0]
            selected_ticker = str(selected["Ticker"])
            actual_close = float(selected["Latest close (₹)"])
            next_close = float(selected["Next close estimate (₹)"])
            estimate_change = float(selected["Estimated change (%)"])
            date_columns = st.columns(4)
            date_columns[0].metric(
                f"Actual close · {pd.Timestamp(selected['Price date']).strftime('%d %b')}",
                f"₹{actual_close:,.2f}",
            )
            date_columns[1].metric("Daily move", f"{float(selected['Daily change (%)']):+.2f}%")
            date_columns[2].metric(
                f"Next close · {pd.Timestamp(selected['Prediction date']).strftime('%d %b')}",
                f"₹{next_close:,.2f}",
            )
            date_columns[3].metric(
                "Model estimate",
                f"{estimate_change:+.2f}%",
                delta=f"{next_close - actual_close:+,.2f} ₹",
            )

            histories = st.session_state.get("nifty50_histories", {})
            history_start = st.session_state.get("nifty50_history_start")
            if history_start != str(start):
                histories = {}
            if selected_ticker not in histories and st.button(
                "Load price chart history",
                type="primary",
                key="nifty50_load_selected_history",
            ):
                try:
                    with st.spinner(f"Loading daily history for {selected_ticker}..."):
                        loaded, history_errors = cached_nifty50_histories(
                            (selected_ticker,), start=str(start)
                        )
                    if selected_ticker not in loaded:
                        raise RuntimeError(
                            history_errors.get(selected_ticker, "No price history was returned.")
                        )
                    histories = dict(histories)
                    histories[selected_ticker] = loaded[selected_ticker]
                    st.session_state["nifty50_histories"] = histories
                    st.session_state["nifty50_history_start"] = str(start)
                except Exception as err:
                    st.error(f"Could not load chart history: {err}")
            history = histories.get(selected_ticker)
            if history is None:
                st.info(
                    "Load the selected stock's daily OHLCV history to display its candlestick chart, "
                    "moving averages, volume and technical indicators."
                )
            else:
                history = history.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                close = pd.to_numeric(history["Close"], errors="coerce").dropna()
                history = history.loc[close.index]
                close = close.tail(260)
                visible_history = history.loc[close.index].tail(100)
                sma20 = close.rolling(20).mean()
                sma50 = close.rolling(50).mean()
                daily_returns = close.diff()
                average_gain = daily_returns.clip(lower=0).rolling(14).mean().iloc[-1]
                average_loss = (-daily_returns.clip(upper=0)).rolling(14).mean().iloc[-1]
                if pd.isna(average_gain) or pd.isna(average_loss):
                    rsi_value = None
                elif average_loss == 0:
                    rsi_value = 100.0 if average_gain > 0 else 50.0
                else:
                    relative_strength = average_gain / average_loss
                    rsi_value = 100 - 100 / (1 + relative_strength)
                technicals = st.columns(4)
                technicals[0].metric("RSI · 14 day", "—" if rsi_value is None else f"{rsi_value:.1f}")
                technicals[1].metric(
                    "20-day average",
                    "—" if pd.isna(sma20.iloc[-1]) else f"₹{sma20.iloc[-1]:,.2f}",
                )
                technicals[2].metric(
                    "50-day average",
                    "—" if pd.isna(sma50.iloc[-1]) else f"₹{sma50.iloc[-1]:,.2f}",
                )
                technicals[3].metric("52-week high", f"₹{close.tail(252).max():,.2f}")

                figure = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.035,
                    row_heights=[0.76, 0.24],
                )
                figure.add_trace(go.Candlestick(
                    x=visible_history.index,
                    open=visible_history["Open"],
                    high=visible_history["High"],
                    low=visible_history["Low"],
                    close=visible_history["Close"],
                    name="Daily price",
                    increasing_line_color="#42d4a7",
                    decreasing_line_color="#fb7185",
                ), row=1, col=1)
                figure.add_trace(go.Scatter(
                    x=sma20.loc[visible_history.index].index,
                    y=sma20.loc[visible_history.index],
                    name="20-day average",
                    mode="lines",
                    line=dict(color="#58a6ff", width=1.5),
                ), row=1, col=1)
                figure.add_trace(go.Scatter(
                    x=sma50.loc[visible_history.index].index,
                    y=sma50.loc[visible_history.index],
                    name="50-day average",
                    mode="lines",
                    line=dict(color="#f4b860", width=1.5),
                ), row=1, col=1)
                prediction_date = pd.Timestamp(selected["Prediction date"])
                figure.add_trace(go.Scatter(
                    x=[prediction_date],
                    y=[next_close],
                    name="Model estimate",
                    mode="markers+text",
                    text=["ESTIMATE"],
                    textposition="top center",
                    marker=dict(
                        color="#42d4a7" if estimate_change >= 0 else "#fb7185",
                        size=11,
                        symbol="diamond",
                    ),
                    hovertemplate="Estimate · %{x|%d %b}<br>₹%{y:,.2f}<extra></extra>",
                ), row=1, col=1)
                volume_colors = [
                    "#42d4a7" if close_value >= open_value else "#fb7185"
                    for open_value, close_value in zip(
                        visible_history["Open"], visible_history["Close"]
                    )
                ]
                figure.add_trace(go.Bar(
                    x=visible_history.index,
                    y=visible_history["Volume"],
                    marker_color=volume_colors,
                    opacity=0.7,
                    name="Volume",
                    hovertemplate="%{x|%d %b}<br>Volume: %{y:,.0f}<extra></extra>",
                ), row=2, col=1)
                figure.update_layout(
                    height=650,
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter, Segoe UI, sans-serif", color="#aebfd0", size=12),
                    margin=dict(l=16, r=18, t=24, b=12),
                    hovermode="x unified",
                    xaxis_rangeslider_visible=False,
                    legend=dict(orientation="h", y=1.03, x=0.02),
                )
                figure.update_yaxes(title_text="Price (₹)", gridcolor="rgba(148, 173, 197, 0.12)", row=1, col=1)
                figure.update_yaxes(title_text="Volume", gridcolor="rgba(148, 173, 197, 0.08)", row=2, col=1)
                figure.update_xaxes(showgrid=False, row=1, col=1)
                figure.update_xaxes(showgrid=False, row=2, col=1)
                st.plotly_chart(figure, width="stretch", key="explorer_candlestick")
                st.caption(
                    "Technical indicators are descriptive historical calculations, not a buy/sell signal. "
                    "The model estimate is shown separately from observed prices."
                )

        with screener_tab:
            st.markdown(
                """
                <div class="workspace-heading">
                  <div><h3>Constituent screener</h3>
                  <p>Search, filter and rank the latest estimate for every available stock.</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            filter_columns = st.columns([1.35, 1, 1])
            with filter_columns[0]:
                stock_query = st.text_input(
                    "Company or ticker",
                    placeholder="Search NIFTY 50",
                    key="nifty50_stock_search",
                ).strip()
            with filter_columns[1]:
                direction_filter = st.selectbox(
                    "Estimate direction",
                    ["All stocks", "Positive estimates", "Negative estimates", "Unavailable"],
                    key="nifty50_direction_filter",
                )
            with filter_columns[2]:
                sort_order = st.selectbox(
                    "Rank by",
                    ["Largest moves", "Highest estimates", "Lowest estimates", "Company A–Z"],
                    key="nifty50_sort_order",
                )
            display_results = results.copy()
            if stock_query:
                company_match = display_results["Company"].fillna("").astype(str).str.contains(
                    stock_query, case=False, regex=False
                )
                ticker_match = display_results["Ticker"].fillna("").astype(str).str.contains(
                    stock_query, case=False, regex=False
                )
                display_results = display_results[company_match | ticker_match]
            if direction_filter == "Positive estimates":
                display_results = display_results[
                    (display_results["Status"] == "Ready")
                    & (display_results["Estimated change (%)"] > 0)
                ]
            elif direction_filter == "Negative estimates":
                display_results = display_results[
                    (display_results["Status"] == "Ready")
                    & (display_results["Estimated change (%)"] < 0)
                ]
            elif direction_filter == "Unavailable":
                display_results = display_results[display_results["Status"] != "Ready"]
            if sort_order == "Largest moves":
                display_results = display_results.assign(
                    _sort_value=display_results["Estimated change (%)"].abs()
                ).sort_values("_sort_value", ascending=False, na_position="last").drop(
                    columns="_sort_value"
                )
            elif sort_order == "Highest estimates":
                display_results = display_results.sort_values(
                    "Estimated change (%)", ascending=False, na_position="last"
                )
            elif sort_order == "Lowest estimates":
                display_results = display_results.sort_values(
                    "Estimated change (%)", ascending=True, na_position="last"
                )
            else:
                display_results = display_results.sort_values("Company")

            st.caption(f"Showing {len(display_results)} of {len(results)} constituents.")
            if display_results.empty:
                st.info("No constituents match these filters. Adjust the search or direction.")
            else:
                display_table = display_results.copy()
                number_columns = [
                    "Latest close (₹)",
                    "Daily change (%)",
                    "Next close estimate (₹)",
                    "Estimated change (%)",
                ]
                display_table[number_columns] = display_table[number_columns].round(2)
                screener_event = st.dataframe(
                    display_table,
                    width="stretch",
                    hide_index=True,
                    height=640,
                    row_height=42,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="nifty50_screener_table",
                    column_config={
                        "Latest close (₹)": st.column_config.NumberColumn(
                            "Actual close", format="₹%.2f"
                        ),
                        "Daily change (%)": st.column_config.NumberColumn(
                            "Day move", format="%+.2f%%"
                        ),
                        "Next close estimate (₹)": st.column_config.NumberColumn(
                            "Next close estimate", format="₹%.2f"
                        ),
                        "Estimated change (%)": st.column_config.NumberColumn(
                            "Model move", format="%+.2f%%"
                        ),
                        "Model direction": st.column_config.TextColumn("Signal"),
                        "Status": st.column_config.TextColumn("Data status"),
                    },
                )
                selected_rows = screener_event.selection.rows
                if selected_rows:
                    selected_screener_stock = display_results.iloc[selected_rows[0]]
                    st.markdown(
                        f"#### {selected_screener_stock['Company']} · {selected_screener_stock['Ticker']}"
                    )
                    render_nifty_stock_detail(
                        selected_screener_stock, start, "screener"
                    )
                export_columns = st.columns(2)
                with export_columns[0]:
                    st.download_button(
                        "Download filtered results",
                        display_results.to_csv(index=False).encode("utf-8"),
                        "nifty50_filtered_predictions.csv",
                        "text/csv",
                        use_container_width=True,
                    )
                with export_columns[1]:
                    st.download_button(
                        "Download all 50 results",
                        results.to_csv(index=False).encode("utf-8"),
                        "nifty50_predictions.csv",
                        "text/csv",
                        use_container_width=True,
                    )
            failed_count = int((display_results["Status"] != "Ready").sum())
            if failed_count:
                st.warning(
                    f"{failed_count} matching constituent(s) could not be estimated."
                )

        with watchlist_tab:
            st.markdown(
                """
                <div class="workspace-heading">
                  <div><h3>Your watchlist</h3>
                  <p>Keep a focused group of constituents for this browser session.</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            watchlist = st.multiselect(
                "Add or remove constituents",
                sorted(ready["Company"].drop_duplicates().tolist()),
                key="nifty50_watchlist",
                placeholder="Choose companies to add",
            )
            if watchlist:
                watchlist_results = ready[ready["Company"].isin(watchlist)].copy()
                watchlist_changes = watchlist_results["Estimated change (%)"].astype(float)
                watchlist_metrics = st.columns(3)
                watchlist_metrics[0].metric("Tracked stocks", f"{len(watchlist_results)}")
                watchlist_metrics[1].metric(
                    "Higher estimates", f"{int((watchlist_changes > 0).sum())}"
                )
                watchlist_metrics[2].metric(
                    "Average model move", f"{watchlist_changes.mean():+.2f}%"
                )
                st.dataframe(
                    watchlist_results.round(2),
                    width="stretch",
                    hide_index=True,
                    height=min(540, 90 + 44 * len(watchlist_results)),
                )
                st.download_button(
                    f"Download watchlist ({len(watchlist_results)} stocks)",
                    watchlist_results.to_csv(index=False).encode("utf-8"),
                    "nifty50_watchlist.csv",
                    "text/csv",
                )
            else:
                st.info("Your watchlist is empty. Add constituents above to create a focused view.")

        st.caption(
            "NIFTY 50 membership can change at official NSE Indices rebalances. "
            "The maintained constituent list is shown above."
        )
    st.stop()

st.subheader(f"{ticker} stock analysis")

if demo_clicked:
    st.session_state["show_demo"] = True
elif price_clicked or quick_clicked or train_clicked:
    st.session_state["show_demo"] = False

show_demo = st.session_state.get("show_demo", False)
result_name = "DEMO" if show_demo else ticker
quote_path = f"outputs/{result_name}_latest_quote.csv"
metrics_path = f"outputs/{result_name}_metrics.csv"
pred_path = f"outputs/{result_name}_test_predictions.csv"
model_path = f"models/{result_name}_lstm.keras"
quick_prediction_path = f"outputs/{result_name}_quick_prediction.csv"

if price_clicked:
    try:
        with st.spinner(f"Getting the latest available close for {ticker}..."):
            save_latest_close(load_latest_stock_data(ticker), quote_path)
        st.success(f"Latest market close loaded for {ticker}.")
    except Exception as err:
        st.error(f"Could not load the latest market price for '{ticker}': {err}")

if quick_clicked or demo_clicked:
    try:
        with st.spinner("Preparing historical prices and calculating the model prediction..."):
            result = train.run(
                ticker=ticker,
                start=str(start),
                window=window,
                demo=demo_clicked,
                baselines_only=True,
                name="DEMO" if demo_clicked else None,
                verbose=0,
            )
            save_latest_close(result["raw"], quote_path)
            linear_model = train.M.fit_linear_regression(result["ds"])
            quick_prediction = forecast_next_day_linear(
                linear_model, result["ds"].scaler, result["raw"], window=window
            )
            quick_prediction.to_csv(quick_prediction_path)
        if demo_clicked:
            st.warning("Offline demo prices are synthetic; they are not real market data.")
        else:
            st.success(f"Next-day estimate ready for {ticker} using the Linear Regression baseline.")
    except Exception as err:
        label = "offline demo" if demo_clicked else f"'{ticker}'"
        st.error(f"Could not calculate a price prediction for {label}: {err}")

if train_clicked:
    try:
        with st.spinner("Downloading prices and training the LSTM and RNN models..."):
            result = train.run(
                ticker=ticker,
                start=str(start),
                window=window,
                epochs=epochs,
                verbose=0,
            )
            save_latest_close(result["raw"], quote_path)
        st.success(f"Model training finished for {ticker}.")
    except Exception as err:
        st.error(f"Could not train a model for '{ticker}': {err}")

if show_demo:
    st.warning("Offline demo: every displayed price is synthetic and does not represent a real stock.")

if os.path.exists(quote_path):
    quote = pd.read_csv(quote_path, index_col=0, parse_dates=True)
    if not quote.empty:
        latest_close = float(quote["Close"].iloc[-1])
        quote_date = quote.index[-1].date()
        previous_close = float(quote["Close"].iloc[-2]) if len(quote) > 1 else None
        is_demo = show_demo
        currency_prefix = (
            "₹" if not is_demo and ticker.endswith((".NS", ".BO")) else ""
        )
        first_label = (
            f"Demo close · {quote_date.strftime('%b %d')}"
            if is_demo
            else f"Actual close · {quote_date.strftime('%b %d')}"
        )
        second_label = "Demo daily move" if is_demo else "Daily change"
        quote_columns = st.columns(2)
        with quote_columns[0]:
            st.metric(first_label, f"{currency_prefix}{latest_close:,.2f}")
        with quote_columns[1]:
            if previous_close is None:
                st.metric(second_label, "—")
            else:
                change = latest_close - previous_close
                change_pct = change / previous_close * 100 if previous_close else 0
                st.metric(
                    second_label,
                    f"{currency_prefix}{change:+,.2f}",
                    f"{change_pct:+.2f}%",
                )
        if not is_demo:
            st.caption(
                f"Latest actual market close is from {quote_date}. "
                "Yahoo Finance supplies daily closes, not a live intraday quote."
            )
        if os.path.exists(quick_prediction_path):
            prediction = pd.read_csv(quick_prediction_path, index_col=0, parse_dates=True)
            estimate = float(prediction["Predicted_Close"].iloc[-1])
            estimate_date = prediction.index[-1].strftime("%b %d")
            estimate_column, _ = st.columns(2)
            with estimate_column:
                st.metric(
                    f"Next close · {estimate_date}",
                    f"{currency_prefix}{estimate:,.2f}",
                )
        else:
            estimate_column, _ = st.columns(2)
            with estimate_column:
                st.metric("Next close", "Not calculated")

if not (os.path.exists(metrics_path) and os.path.exists(pred_path)):
    st.info("Load the latest actual price, create a quick next-day estimate, or train the full LSTM model. The offline demo is synthetic.")
    st.stop()

metrics = pd.read_csv(metrics_path, index_col=0)
predictions = pd.read_csv(pred_path, index_col=0, parse_dates=True)

st.subheader("Historical model comparison")
st.caption("Actual closing prices compared with model estimates on the held-out test period.")
chart = go.Figure()
for column in predictions.columns:
    chart.add_trace(
        go.Scatter(
            x=predictions.index,
            y=predictions[column],
            name=column,
            mode="lines",
            line=dict(width=2.7 if column == "Actual" else 1.7),
        )
    )
chart.update_layout(
    height=440,
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Trading date",
    yaxis_title="Closing price",
    legend_orientation="h",
    margin=dict(l=12, r=12, t=24, b=12),
    hovermode="x unified",
)
st.plotly_chart(chart, width="stretch")

with st.expander("Model accuracy on historical test data", expanded=True):
    st.dataframe(metrics.round(4), width="stretch")
    st.caption("Directional accuracy is undefined for the Naive baseline because it always repeats the previous close.")

st.subheader(f"Estimated closing prices · next {n_days} trading days")
if not os.path.exists(model_path):
    st.info("The LSTM has not been trained for this ticker. The quick estimate above uses the Linear Regression baseline.")
else:
    try:
        from tensorflow import keras
        from forecast import forecast_next_days

        with open(f"models/{result_name}_meta.json") as file:
            meta = json.load(file)
        model = keras.models.load_model(model_path)
        scaler = joblib.load(f"models/{result_name}_scaler.pkl")
        raw = train.load_stock_data(ticker, str(start))
        price_predictions = forecast_next_days(
            model, scaler, raw, n_days=n_days, window=meta["window"]
        ).rename(columns={"Predicted_Close": "Estimated close"})
        st.dataframe(price_predictions.round(2), width="stretch")
        st.download_button(
            "Download price estimates",
            price_predictions.to_csv().encode(),
            f"{result_name}_price_estimates.csv",
            "text/csv",
        )
        st.caption("Multi-day estimates use earlier estimated closes as inputs, so uncertainty increases with each step.")
    except Exception as err:
        st.error(f"Could not calculate the LSTM price estimates: {err}")
