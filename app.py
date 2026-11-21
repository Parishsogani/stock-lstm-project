"""Streamlit app: streamlit run app.py"""
import json
import os

import joblib
import pandas as pd
import plotly.graph_objects as go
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
        run_nifty_clicked = st.button(
            "Analyze all 50 stocks", type="primary", use_container_width=True
        )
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
    st.markdown(
        """
        <div class="notice-strip">
          <strong>PRICE DATA</strong>
          <span>Daily closes, not live quotes. Recent history is cached for 6 hours; refresh when you need newer data.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="method-card">
          <span class="method-card__label">METHODOLOGY</span>
          <span>Fast Linear Regression baseline across all 50 stocks—not 50 separately trained LSTM models.
          Estimates are statistical, not investment recommendations.</span>
        </div>
        """,
        unsafe_allow_html=True,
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
        if not ready.empty:
            up_count = int((ready["Estimated change (%)"] > 0).sum())
            average_move = float(ready["Estimated change (%)"].mean())
            overview = st.columns(3)
            overview[0].metric("Stocks analyzed", f"{len(ready)} / 50")
            overview[1].metric("Higher estimates", f"{up_count}")
            overview[2].metric("Average estimated move", f"{average_move:+.2f}%")
            st.caption(
                f"Last run: {st.session_state.get('nifty50_run_at', '—')}. "
                "Constituents can change when NSE Indices rebalances the index."
            )

        filter_columns = st.columns([1.25, 1])
        with filter_columns[0]:
            stock_query = st.text_input(
                "Find a stock",
                placeholder="Search company or ticker",
                key="nifty50_stock_search",
            ).strip()
        with filter_columns[1]:
            direction_filter = st.selectbox(
                "Estimate direction",
                ["All stocks", "Positive estimates", "Negative estimates", "Unavailable"],
                key="nifty50_direction_filter",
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

        st.caption(
            f"Showing {len(display_results)} of {len(results)} stocks. "
            "Select a table heading to sort its values."
        )
        filtered_ready = display_results[display_results["Status"] == "Ready"].copy()
        if not filtered_ready.empty:
            top = filtered_ready.assign(
                _magnitude=filtered_ready["Estimated change (%)"].abs()
            ).nlargest(10, "_magnitude").sort_values("Estimated change (%)")
            colors = [
                "#36c9a5" if value >= 0 else "#f17183"
                for value in top["Estimated change (%)"]
            ]
            chart = go.Figure(go.Bar(
                x=top["Estimated change (%)"],
                y=top["Company"],
                orientation="h",
                marker_color=colors,
                hovertemplate="%{y}<br>Estimated move: %{x:.2f}%<extra></extra>",
            ))
            chart.update_layout(
                title=dict(
                    text="Largest estimated swings",
                    font=dict(size=17, color="#e7f1f8"),
                    x=0.02,
                    xanchor="left",
                ),
                height=390,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Estimated next-session move (%)",
                yaxis_title="",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#aebfd0", size=12),
                margin=dict(l=12, r=12, t=48, b=12),
            )
            chart.update_xaxes(
                gridcolor="rgba(148, 173, 197, 0.13)",
                zerolinecolor="rgba(148, 173, 197, 0.25)",
                ticksuffix="%",
            )
            chart.update_yaxes(showgrid=False, automargin=True)
            st.plotly_chart(chart, width="stretch")
        elif display_results.empty:
            st.info("No stocks match these filters. Try another company, ticker, or direction.")

        failed_count = int((display_results["Status"] != "Ready").sum())
        if failed_count:
            st.warning(f"{failed_count} matching constituent(s) could not be estimated. See Status in the table.")
        st.subheader("NIFTY 50 stock list")
        number_columns = [
            "Latest close (₹)",
            "Daily change (%)",
            "Next close estimate (₹)",
            "Estimated change (%)",
        ]
        display_results[number_columns] = display_results[number_columns].round(2)
        st.dataframe(display_results, width="stretch", hide_index=True, height=610, row_height=42)
        st.download_button(
            "Download all 50 results (CSV)",
            results.to_csv(index=False).encode("utf-8"),
            "nifty50_predictions.csv",
            "text/csv",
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
