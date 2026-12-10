"""Premium NIFTY 50 analytics interface built on the existing project services."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from threading import Lock

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from threadpoolctl import threadpool_limits

import train
from data_loader import load_stock_universe
from evaluate import plot_loss
from forecast import forecast_next_days
from market_heatmap import build_heatmap_data, build_heatmap_figure
from market_sectors import SECTOR_BY_TICKER
from market_ui import COLORS, apply_premium_theme, render_page_heading, render_section_label
from nifty50 import (
    NIFTY50_STOCKS,
    build_stock_comparison,
    estimate_stock,
    should_refresh_nifty50_daily,
)
from stock_news import (
    FINBERT_MODEL,
    fetch_company_news,
    load_finbert_model,
    score_finbert_texts,
    summarize_sentiment,
)
from technical_analysis import analyze_stock


NAVIGATION = [
    "Dashboard",
    "NIFTY 50 Stocks",
    "Stock News",
    "AI Prediction",
    "Technical Analysis",
    "AI Recommendations",
    "Stock Comparison",
    "Watchlist",
    "Gainers & Losers",
    "Sector Analysis",
    "Model Performance",
    "AI Assistant",
    "Settings",
]
PAGE_COPY = {
    "Dashboard": (
        "MARKET DESK",
        "NIFTY 50 overview",
        "A clear snapshot of constituent performance, recent movers and your latest research.",
    ),
    "NIFTY 50 Stocks": (
        "50 CONSTITUENTS",
        "NIFTY 50 stocks",
        "Search the maintained constituent universe, review actual closes and open a stock profile.",
    ),
    "Stock News": (
        "PUBLISHER-SOURCED NEWS",
        "NIFTY 50 stock news",
        "Review actual headlines for the selected constituent and analyze their financial sentiment with FinBERT.",
    ),
    "AI Prediction": (
        "MODEL WORKSPACE",
        "LSTM price prediction",
        "Review actual history and saved model forecasts. Train the existing LSTM when no saved model is available.",
    ),
    "Technical Analysis": (
        "PRICE ACTION",
        "Technical analysis",
        "Inspect daily price action, trend, momentum, volatility bands and trading volume.",
    ),
    "AI Recommendations": (
        "EXPLAINABLE SIGNALS",
        "AI recommendations",
        "See the BUY, SELL or HOLD rule outcome and the exact indicator evidence behind it.",
    ),
    "Stock Comparison": (
        "RELATIVE PERFORMANCE",
        "Compare stocks",
        "Compare shared-date historical returns and the available next-session baseline estimates.",
    ),
    "Watchlist": (
        "SAVED RESEARCH",
        "Your watchlist",
        "Keep a focused list of NIFTY 50 constituents and export their latest observed data.",
    ),
    "Gainers & Losers": (
        "DAILY MOVERS",
        "Gainers & losers",
        "Rank constituents by their latest observed daily close-to-close move and inspect available volume.",
    ),
    "Sector Analysis": (
        "CONSTITUENT GROUPS",
        "Sector analysis",
        "Compare broad sector groupings using constituent daily moves and model baseline estimates.",
    ),
    "Model Performance": (
        "VALIDATION RESULTS",
        "Model performance",
        "Review saved holdout metrics, actual-versus-predicted values and training curves.",
    ),
    "AI Assistant": (
        "DATA-BOUND HELP",
        "Market assistant",
        "Ask about the selected NIFTY 50 stock, its available estimates, technical signal or current market breadth.",
    ),
    "Settings": (
        "PREFERENCES",
        "Settings",
        "Manage history, model settings and the local market-data cache.",
    ),
}

COMPANY_TO_TICKER = dict(NIFTY50_STOCKS)
TICKER_TO_COMPANY = {ticker: company for company, ticker in NIFTY50_STOCKS}
_REFRESH_EXECUTOR = ThreadPoolExecutor(max_workers=1)
_REFRESH_LOCK = Lock()
_REFRESH_FUTURE = None
_REFRESH_SETTINGS = None


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def cached_histories(tickers, start, force_refresh=False):
    return load_stock_universe(
        tickers, start=str(start), force_refresh=force_refresh
    )


def _refresh_histories(start, force_refresh):
    tickers = tuple(ticker for _, ticker in NIFTY50_STOCKS)
    return load_stock_universe(
        tickers, start=str(start), force_refresh=force_refresh
    )


def _start_market_refresh(start, window, force_refresh):
    global _REFRESH_FUTURE, _REFRESH_SETTINGS
    with _REFRESH_LOCK:
        if _REFRESH_FUTURE is not None and not _REFRESH_FUTURE.done():
            return False
        _REFRESH_SETTINGS = (str(start), int(window), bool(force_refresh))
        _REFRESH_FUTURE = _REFRESH_EXECUTOR.submit(
            _refresh_histories, str(start), bool(force_refresh)
        )
        return True


def _take_finished_market_refresh():
    global _REFRESH_FUTURE, _REFRESH_SETTINGS
    with _REFRESH_LOCK:
        if _REFRESH_FUTURE is None or not _REFRESH_FUTURE.done():
            return None
        future = _REFRESH_FUTURE
        settings = _REFRESH_SETTINGS
        _REFRESH_FUTURE = None
        _REFRESH_SETTINGS = None
    try:
        histories, errors = future.result()
        return settings, histories, errors, None
    except Exception as err:
        return settings, {}, {}, err


def _market_refresh_is_running():
    with _REFRESH_LOCK:
        return _REFRESH_FUTURE is not None and not _REFRESH_FUTURE.done()


@st.fragment(run_every="1s")
def _render_market_refresh_status():
    with _REFRESH_LOCK:
        future = _REFRESH_FUTURE
    if future is None:
        return
    if future.done():
        st.rerun(scope="app")
    st.info(
        "Refreshing market prices in the background. You can continue using the "
        "last saved snapshot while Yahoo Finance responds."
    )


@st.cache_data(ttl=12 * 60 * 60, show_spinner=False)
def cached_market_caps(tickers):
    """Fetch Yahoo Finance market caps, retaining per-symbol lookup failures."""
    import yfinance as yf

    def fetch_market_cap(ticker):
        try:
            value = yf.Ticker(ticker).fast_info.get("market_cap")
            market_cap = float(value)
            if not np.isfinite(market_cap) or market_cap <= 0:
                raise ValueError("Yahoo Finance did not provide a positive market cap.")
            return ticker, market_cap, None
        except Exception as err:
            return ticker, None, str(err)

    market_caps = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [
            executor.submit(fetch_market_cap, ticker)
            for ticker in tickers
        ]
        for future in as_completed(futures):
            ticker, market_cap, error = future.result()
            if error is None:
                market_caps[ticker] = market_cap
            else:
                errors[ticker] = error
    return market_caps, errors


@st.cache_data(ttl=15 * 60, show_spinner=False)
def cached_stock_news(ticker):
    return fetch_company_news(ticker)


@st.cache_resource(show_spinner=False)
def cached_finbert_model():
    return load_finbert_model()


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def cached_finbert_scores(texts):
    tokenizer, model = cached_finbert_model()
    return score_finbert_texts(texts, tokenizer, model)


@st.cache_resource(show_spinner=False)
def load_lstm_artifacts(ticker, model_mtime, scaler_mtime, metadata_mtime):
    from tensorflow import keras

    model = keras.models.load_model(f"models/{ticker}_lstm.keras")
    scaler = joblib.load(f"models/{ticker}_scaler.pkl")
    with open(f"models/{ticker}_meta.json", encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("ticker") not in (ticker, None):
        raise ValueError(
            f"Saved LSTM belongs to {metadata['ticker']}, not {ticker}."
        )
    return model, scaler, metadata


def saved_lstm_forecast(ticker, history, days):
    model_path = f"models/{ticker}_lstm.keras"
    scaler_path = f"models/{ticker}_scaler.pkl"
    metadata_path = f"models/{ticker}_meta.json"
    if not os.path.exists(model_path):
        return None, "No trained LSTM is saved for this stock yet."
    missing = [path for path in (scaler_path, metadata_path) if not os.path.exists(path)]
    if missing:
        return None, "The saved LSTM is missing its scaler or metadata."
    try:
        timestamps = tuple(
            os.path.getmtime(path)
            for path in (model_path, scaler_path, metadata_path)
        )
        model, scaler, metadata = load_lstm_artifacts(ticker, *timestamps)
        forecast = forecast_next_days(
            model,
            scaler,
            history,
            n_days=int(days),
            window=int(metadata["window"]),
        )
        return forecast, None
    except Exception as err:
        return None, f"Could not use the saved LSTM: {err}"


def _plot_layout(figure, height=420, legend=True):
    figure.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, Segoe UI, sans-serif",
            color=COLORS["muted"],
            size=12,
        ),
        margin=dict(l=14, r=18, t=30, b=14),
        hovermode="x unified",
        legend=(
            dict(orientation="h", y=1.05, x=0.01)
            if legend
            else dict(visible=False)
        ),
    )
    figure.update_xaxes(
        showgrid=False,
        rangeslider_visible=False,
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor="rgba(255,255,255,0.8)",
            activecolor="rgba(69,104,220,0.15)",
            font=dict(color="#536579", size=10),
        ),
    )
    figure.update_yaxes(
        gridcolor=COLORS["grid"],
        zerolinecolor="rgba(89,107,134,0.18)",
    )
    return figure


def _metric_row(values):
    columns = st.columns(len(values))
    for column, (label, value, delta, help_text) in zip(columns, values):
        column.metric(label, value, delta, help=help_text)


def _format_money(value):
    return "—" if pd.isna(value) else f"₹{float(value):,.2f}"


def _format_percent(value):
    return "—" if pd.isna(value) else f"{float(value):+.2f}%"


def _enrich_results(results, histories=None):
    result = results.copy()
    if "Sector" not in result.columns:
        result["Sector"] = result["Ticker"].map(SECTOR_BY_TICKER).fillna("Other")
    if "Latest volume" not in result.columns:
        result["Latest volume"] = np.nan
    result["Latest volume"] = pd.to_numeric(result["Latest volume"], errors="coerce")
    if "Refresh status" not in result.columns:
        result["Refresh status"] = "Not recorded in saved snapshot"
    histories = histories or {}
    for index, row in result.iterrows():
        history = histories.get(str(row["Ticker"]))
        if (
            pd.isna(result.at[index, "Latest volume"])
            and history is not None
            and not history.empty
            and "Volume" in history
        ):
            result.at[index, "Latest volume"] = pd.to_numeric(
                history["Volume"], errors="coerce"
            ).iloc[-1]
    return result


def _save_snapshot(start, window, histories, errors):
    rows = [None] * len(NIFTY50_STOCKS)
    progress = st.progress(0, text="Preparing the NIFTY 50 snapshot...")

    def unavailable_row(company, ticker, status):
        return {
            "Company": company,
            "Ticker": ticker,
            "Sector": SECTOR_BY_TICKER.get(ticker, "Other"),
            "Price date": "",
            "Prediction date": "",
            "Latest close (₹)": np.nan,
            "Daily change (%)": np.nan,
            "Latest volume": np.nan,
            "Next close estimate (₹)": np.nan,
            "Estimated change (%)": np.nan,
            "Model direction": "—",
            "Refresh status": status,
            "Status": status,
        }

    def calculate_row(company, ticker, history):
        try:
            row = estimate_stock(company, ticker, history, window=window)
            row["Sector"] = SECTOR_BY_TICKER.get(ticker, "Other")
            row["Latest volume"] = float(history["Volume"].iloc[-1])
            row["Refresh status"] = errors.get(
                ticker, "Available from Yahoo Finance or local cache"
            )
        except Exception as err:
            row = unavailable_row(
                company,
                ticker,
                f"Analysis unavailable: {err}",
            )
            row["Refresh status"] = errors.get(
                ticker, "Available from Yahoo Finance or local cache"
            )
        return row

    pending = {}
    completed = 0
    with threadpool_limits(limits=1), ThreadPoolExecutor(
        max_workers=min(3, len(NIFTY50_STOCKS))
    ) as executor:
        for index, (company, ticker) in enumerate(NIFTY50_STOCKS):
            history = histories.get(ticker)
            if history is None:
                rows[index] = unavailable_row(
                    company,
                    ticker,
                    errors.get(ticker, "Price history unavailable"),
                )
                completed += 1
                continue
            pending[executor.submit(calculate_row, company, ticker, history)] = index

        for future in as_completed(pending):
            rows[pending[future]] = future.result()
            completed += 1
            progress.progress(
                completed / len(NIFTY50_STOCKS),
                text=f"Analyzed {completed} of {len(NIFTY50_STOCKS)} constituents",
            )

    progress.empty()
    results = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/NIFTY50_predictions.csv", index=False)
    metadata = {
        "updated_at": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M"),
        "history_start": str(start),
        "lookback_window": int(window),
    }
    with open("outputs/NIFTY50_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    st.session_state["nifty50_results"] = results
    st.session_state["nifty50_histories"] = histories
    st.session_state["nifty50_history_start"] = str(start)
    st.session_state["nifty50_run_at"] = metadata["updated_at"]
    st.session_state["nifty50_run_settings"] = (str(start), int(window))
    return results


def _get_histories(tickers, start, force_refresh=False):
    histories, errors = cached_histories(
        tuple(tickers), str(start), force_refresh=force_refresh
    )
    current = dict(st.session_state.get("nifty50_histories", {}))
    if st.session_state.get("nifty50_history_start") != str(start):
        current = {}
    current.update(histories)
    st.session_state["nifty50_histories"] = current
    st.session_state["nifty50_history_start"] = str(start)
    return current, errors


def _history_for(ticker, start):
    current = st.session_state.get("nifty50_histories", {})
    if st.session_state.get("nifty50_history_start") == str(start):
        history = current.get(ticker)
        if history is not None and not history.empty:
            return history
    histories, errors = _get_histories((ticker,), start)
    if ticker not in histories:
        raise RuntimeError(errors.get(ticker, f"No price history was returned for {ticker}."))
    return histories[ticker]


def _render_rules(ticker, history):
    forecast, forecast_note = saved_lstm_forecast(ticker, history, 1)
    predicted_close = (
        float(forecast["Predicted_Close"].iloc[0])
        if forecast is not None and not forecast.empty
        else None
    )
    analysis = analyze_stock(history, lstm_predicted_close=predicted_close)
    return analysis, forecast_note


def _render_signal_panel(ticker, history, show_values=True):
    try:
        analysis, forecast_note = _render_rules(ticker, history)
    except ValueError as err:
        st.error(f"Technical analysis is unavailable: {err}")
        return None

    left, right = st.columns([1, 2.2])
    with left:
        st.metric(
            "Rule-based signal",
            analysis["signal"],
            f"{analysis['buy_votes']} BUY · {analysis['sell_votes']} SELL votes",
        )
    with right:
        st.markdown("**Why this signal?**")
        st.write(
            "A BUY or SELL requires at least three votes and at least a two-vote "
            "lead over the opposite direction. Otherwise the signal is HOLD."
        )
    if forecast_note:
        st.info(f"{forecast_note} The LSTM rule is not counted.")

    rule_table = pd.DataFrame([
        {
            "Indicator rule": rule["indicator"],
            "Vote": rule["vote"] or "Unavailable",
            "Reason": rule["reason"],
        }
        for rule in analysis["rules"]
    ])
    with st.expander("Signal explanation", expanded=True):
        st.dataframe(
            rule_table,
            width="stretch",
            hide_index=True,
            height=min(390, 68 + 42 * len(rule_table)),
        )
    if show_values:
        render_section_label("Indicator values")
        indicator_labels = {
            "Latest close (₹)": "Latest close",
            "RSI (14)": "RSI · 14 day",
            "MACD": "MACD",
            "MACD signal": "MACD signal line",
            "MACD histogram": "MACD histogram",
            "20-day moving average (₹)": "20-day SMA",
            "50-day moving average (₹)": "50-day SMA",
            "200-day moving average (₹)": "200-day SMA",
            "Bollinger lower (₹)": "Bollinger lower band",
            "Bollinger middle (₹)": "Bollinger middle band",
            "Bollinger upper (₹)": "Bollinger upper band",
            "Trading volume": "Latest volume",
            "20-day average volume": "20-day average volume",
            "Volume / 20-day average": "Volume / average",
            "LSTM estimated next close (₹)": "LSTM next-close estimate",
            "LSTM estimated move (%)": "LSTM estimated move",
        }
        rows = []
        for name, value in analysis["indicators"].items():
            if value is None or pd.isna(value):
                display = "Unavailable"
            elif name.endswith("(₹)"):
                display = _format_money(value)
            elif name == "Volume / 20-day average":
                display = f"{value:.2f}×"
            elif "volume" in name.lower():
                display = f"{value:,.0f}"
            elif name == "RSI (14)":
                display = f"{value:.1f}"
            elif name.endswith("(%)"):
                display = _format_percent(value)
            else:
                display = f"{value:.2f}"
            rows.append({"Indicator": indicator_labels[name], "Value": display})
        st.dataframe(
            pd.DataFrame(rows), width="stretch", hide_index=True, height=470
        )
    st.caption(
        "Signals use fixed, visible rules and may be wrong. They are educational "
        "information, not personalized advice or a guarantee of returns."
    )
    return analysis


def _render_financial_chart(ticker, history, show_macd=True):
    history = history.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    close = pd.to_numeric(history["Close"], errors="coerce").dropna()
    if close.empty:
        st.warning("There are no valid daily closes available to chart.")
        return
    history = history.loc[close.index]
    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = sma20 + 2 * bb_std
    bb_lower = sma20 - 2 * bb_std
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    delta = close.diff()
    average_gain = delta.clip(lower=0).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    average_loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    rsi = 100 - 100 / (
        1 + average_gain.div(average_loss.replace(0, np.nan))
    )
    rsi = rsi.mask(average_loss.eq(0) & average_gain.gt(0), 100)
    visible = history.tail(260)
    dates = visible.index
    figure = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=[0.56, 0.18, 0.13, 0.13],
    )
    figure.add_trace(go.Candlestick(
        x=dates,
        open=visible["Open"],
        high=visible["High"],
        low=visible["Low"],
        close=visible["Close"],
        name="Daily candles",
        increasing_line_color=COLORS["green"],
        decreasing_line_color=COLORS["red"],
    ), row=1, col=1)
    for series, name, color, width in (
        (sma20, "SMA 20", COLORS["blue"], 1.6),
        (sma50, "SMA 50", COLORS["purple"], 1.5),
        (sma200, "SMA 200", "#D99A36", 1.5),
        (bb_upper, "Bollinger upper", "#9EABD0", 1),
        (bb_lower, "Bollinger lower", "#9EABD0", 1),
    ):
        figure.add_trace(go.Scatter(
            x=dates,
            y=series.reindex(dates),
            name=name,
            mode="lines",
            line=dict(color=color, width=width),
        ), row=1, col=1)
    volume_colors = [
        COLORS["green"] if close_value >= open_value else COLORS["red"]
        for open_value, close_value in zip(visible["Open"], visible["Close"])
    ]
    figure.add_trace(go.Bar(
        x=dates,
        y=visible["Volume"],
        name="Volume",
        marker_color=volume_colors,
        opacity=0.68,
        hovertemplate="%{x|%d %b %Y}<br>Volume: %{y:,.0f}<extra></extra>",
    ), row=2, col=1)
    figure.add_trace(go.Scatter(
        x=dates, y=macd.reindex(dates), mode="lines", name="MACD",
        line=dict(color=COLORS["blue"], width=1.5),
    ), row=3, col=1)
    figure.add_trace(go.Scatter(
        x=dates, y=macd_signal.reindex(dates), mode="lines", name="MACD signal",
        line=dict(color=COLORS["purple"], width=1.3),
    ), row=3, col=1)
    figure.add_trace(go.Scatter(
        x=dates, y=rsi.reindex(dates), mode="lines", name="RSI 14",
        line=dict(color=COLORS["teal"], width=1.5),
        hovertemplate="%{x|%d %b %Y}<br>RSI: %{y:.1f}<extra></extra>",
    ), row=4, col=1)
    figure.add_hline(y=0, line_dash="dot", line_color=COLORS["grid"], row=3, col=1)
    figure.add_hline(y=70, line_dash="dot", line_color="rgba(228,91,101,0.45)", row=4, col=1)
    figure.add_hline(y=30, line_dash="dot", line_color="rgba(22,163,106,0.45)", row=4, col=1)
    _plot_layout(figure, height=760)
    figure.update_layout(title=dict(text=f"{ticker} · daily price and indicators", x=0.015))
    figure.update_yaxes(title_text="₹", gridcolor=COLORS["grid"], row=1, col=1)
    figure.update_yaxes(title_text="Volume", gridcolor=COLORS["grid"], row=2, col=1)
    figure.update_yaxes(title_text="MACD", gridcolor=COLORS["grid"], row=3, col=1)
    figure.update_yaxes(title_text="RSI", range=[0, 100], gridcolor=COLORS["grid"], row=4, col=1)
    st.plotly_chart(
        figure, width="stretch", key=f"financial_chart_{ticker}_{show_macd}"
    )


def _render_prediction_chart(history, forecast, ticker):
    figure = go.Figure()
    visible_history = history["Close"].tail(260)
    figure.add_trace(go.Scatter(
        x=visible_history.index,
        y=visible_history.values,
        name="Observed close",
        mode="lines",
        line=dict(color=COLORS["blue"], width=2.5),
        hovertemplate="%{x|%d %b %Y}<br>Actual ₹%{y:,.2f}<extra></extra>",
    ))
    if forecast is not None and not forecast.empty:
        figure.add_trace(go.Scatter(
            x=forecast.index,
            y=forecast["Predicted_Close"],
            name="LSTM estimate",
            mode="lines+markers",
            line=dict(color=COLORS["purple"], width=2.4, dash="dash"),
            marker=dict(size=6),
            hovertemplate="%{x|%d %b %Y}<br>Estimate ₹%{y:,.2f}<extra></extra>",
        ))
    _plot_layout(figure, height=440)
    figure.update_layout(
        title=dict(text=f"{ticker} · observed closes and model estimate", x=0.015),
        yaxis_title="Closing price (₹)",
    )
    st.plotly_chart(figure, width="stretch", key=f"prediction_chart_{ticker}")


def _render_test_predictions(ticker):
    prediction_path = f"outputs/{ticker}_test_predictions.csv"
    metrics_path = f"outputs/{ticker}_metrics.csv"
    if not (os.path.exists(prediction_path) and os.path.exists(metrics_path)):
        st.info("No saved holdout metrics are available for this stock yet.")
        return
    try:
        predictions = pd.read_csv(prediction_path, index_col=0, parse_dates=True)
        metrics = pd.read_csv(metrics_path, index_col=0)
    except (OSError, ValueError, pd.errors.ParserError) as err:
        st.error(f"Saved model evaluation files could not be read: {err}")
        return
    if predictions.empty:
        st.info("The saved test-set predictions are empty.")
        return
    figure = go.Figure()
    palette = [COLORS["blue"], COLORS["purple"], COLORS["teal"], "#D99A36", "#9A6BC4"]
    for index, column in enumerate(predictions.columns):
        figure.add_trace(go.Scatter(
            x=predictions.index,
            y=predictions[column],
            name=column,
            mode="lines",
            line=dict(
                color=COLORS["text"] if column == "Actual" else palette[index % len(palette)],
                width=2.6 if column == "Actual" else 1.7,
            ),
        ))
    _plot_layout(figure, height=420)
    figure.update_layout(
        title=dict(text=f"{ticker} · held-out actual vs predicted closes", x=0.015),
        yaxis_title="Closing price (₹)",
    )
    st.plotly_chart(figure, width="stretch", key=f"holdout_chart_{ticker}")
    st.dataframe(metrics, width="stretch", height=190)
    loss_path = f"outputs/{ticker}_loss.csv"
    if os.path.exists(loss_path):
        try:
            loss_data = pd.read_csv(loss_path)
            if {"loss", "val_loss"}.issubset(loss_data.columns):
                loss_figure = go.Figure()
                loss_figure.add_trace(go.Scatter(
                    x=loss_data["epoch"], y=loss_data["loss"],
                    name="Training loss", line=dict(color=COLORS["blue"], width=2),
                ))
                loss_figure.add_trace(go.Scatter(
                    x=loss_data["epoch"], y=loss_data["val_loss"],
                    name="Validation loss", line=dict(color=COLORS["purple"], width=2),
                ))
                _plot_layout(loss_figure, height=330)
                loss_figure.update_layout(
                    title=dict(text="LSTM training and validation loss", x=0.015),
                    xaxis_title="Epoch",
                    yaxis_title="Mean squared error",
                )
                st.plotly_chart(
                    loss_figure, width="stretch", key=f"training_loss_{ticker}"
                )
        except (OSError, ValueError, pd.errors.ParserError) as err:
            st.error(f"Saved training-loss history could not be read: {err}")


def _run_lstm_training(ticker, start, window, epochs):
    try:
        with st.spinner(
            f"Training the existing stacked LSTM and RNN baselines for {ticker}..."
        ):
            train.run(
                ticker=ticker,
                start=str(start),
                window=int(window),
                epochs=int(epochs),
                verbose=0,
            )
        load_lstm_artifacts.clear()
        st.success(f"Model training and holdout evaluation finished for {ticker}.")
        st.rerun()
    except Exception as err:
        st.error(f"Could not train the saved models for {ticker}: {err}")


def _remember_stock(ticker):
    recent = st.session_state.get("recently_analyzed", [])
    st.session_state["recently_analyzed"] = [ticker] + [
        item for item in recent if item != ticker
    ][:4]


def _get_stock_history(ticker, start):
    try:
        with st.spinner(f"Loading daily price history for {ticker}..."):
            return _history_for(ticker, start)
    except Exception as err:
        st.error(f"Price history for {ticker} could not be loaded: {err}")
        return None


def _render_stock_profile(ticker, company, results, start):
    row = results.loc[results["Ticker"].eq(ticker)]
    if row.empty:
        st.warning(f"There is no saved NIFTY snapshot row for {ticker}.")
        return
    stock = row.iloc[0]
    _remember_stock(ticker)
    _metric_row([
        ("Latest observed close", _format_money(stock["Latest close (₹)"]),
         _format_percent(stock.get("Daily change (%)")), "Most recent available daily close, not an intraday quote."),
        ("Next-session baseline", _format_money(stock["Next close estimate (₹)"]),
         _format_percent(stock.get("Estimated change (%)")), "Existing Linear Regression baseline; not an LSTM forecast."),
        ("Observed price date", str(stock.get("Price date", "—")), None, "Date attached to the latest daily close."),
        ("Sector grouping", str(stock.get("Sector", "Other")), None, "Broad classification for this constituent."),
    ])
    history = _get_stock_history(ticker, start)
    if history is not None:
        _render_financial_chart(ticker, history)


def _render_dashboard(results, start):
    _render_market_heatmap(results)
    ready = results.loc[results["Status"].eq("Ready")].copy()
    if ready.empty:
        st.warning("There are no ready NIFTY 50 estimates to display. Refresh market data to retry.")
        return
    daily = pd.to_numeric(ready["Daily change (%)"], errors="coerce")
    latest_date = ready["Price date"].dropna().astype(str).max()
    average_move = daily.mean()
    positive = int(daily.gt(0).sum())
    negative = int(daily.lt(0).sum())
    top = ready.loc[pd.to_numeric(ready["Daily change (%)"], errors="coerce").idxmax()]
    _metric_row([
        ("Constituents covered", f"{len(ready)} / 50", None, "Stocks with a usable downloaded price history and baseline estimate."),
        ("Average daily move", _format_percent(average_move), None, "Equal-weight mean of observed constituent daily changes."),
        ("Advancers / decliners", f"{positive} / {negative}", None, "Based on the latest observed daily closes in the available snapshot."),
        ("Best observed mover", str(top["Ticker"]), _format_percent(top["Daily change (%)"]), str(top["Company"])),
    ])
    st.caption(
        f"Daily close snapshot · latest price date represented: {latest_date or 'unavailable'} · "
        "NIFTY breadth is calculated from available constituents, not an official index quote."
    )
    left, right = st.columns([1.5, 1])
    with left:
        render_section_label("Constituent performance")
        current_histories = st.session_state.get("nifty50_histories", {})
        missing = [ticker for _, ticker in NIFTY50_STOCKS if ticker not in current_histories]
        if missing:
            if st.button("Load market history for the performance chart", key="dashboard_load_history"):
                with st.spinner("Loading daily histories for the NIFTY 50..."):
                    histories, errors = _get_histories(
                        [ticker for _, ticker in NIFTY50_STOCKS], start
                    )
                if errors:
                    st.warning(f"{len(errors)} constituent histories could not be refreshed.")
                current_histories = histories
        if current_histories:
            close_series = {
                ticker: pd.to_numeric(history["Close"], errors="coerce")
                for ticker, history in current_histories.items()
                if history is not None and not history.empty and "Close" in history
            }
            if close_series:
                close_frame = pd.concat(close_series, axis=1, join="inner").dropna()
                if not close_frame.empty:
                    indexed = close_frame.div(close_frame.iloc[0]).sub(1).mul(100)
                    breadth = indexed.mean(axis=1).rename("Equal-weight return")
                    figure = go.Figure()
                    figure.add_trace(go.Scatter(
                        x=breadth.index,
                        y=breadth.values,
                        name="Equal-weight return",
                        mode="lines",
                        line=dict(color=COLORS["blue"], width=2.8),
                        fill="tozeroy",
                        fillcolor="rgba(69,104,220,0.08)",
                        hovertemplate="%{x|%d %b %Y}<br>Mean constituent return: %{y:.2f}%<extra></extra>",
                    ))
                    _plot_layout(figure, height=360, legend=False)
                    figure.update_layout(
                        title=dict(text="Equal-weight constituent return since selected history start", x=0.015),
                        yaxis_title="Return (%)",
                    )
                    st.plotly_chart(figure, width="stretch", key="dashboard_breadth_chart")
                    st.caption(
                        "Equal-weight average of available constituent close returns; this is not the official NIFTY 50 index."
                    )
                else:
                    st.info("There are not enough common trading dates to calculate the constituent chart.")
            else:
                st.info("Historical price data is unavailable for the constituent chart.")
        else:
            st.info("Load the market histories to display the historical performance chart.")
    with right:
        render_section_label("Top gainers")
        gainers = ready.nlargest(5, "Daily change (%)")[
            ["Company", "Ticker", "Latest close (₹)", "Daily change (%)"]
        ]
        st.dataframe(
            gainers,
            width="stretch",
            hide_index=True,
            column_config={
                "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
            height=230,
        )
        render_section_label("Top losers")
        losers = ready.nsmallest(5, "Daily change (%)")[
            ["Company", "Ticker", "Latest close (₹)", "Daily change (%)"]
        ]
        st.dataframe(
            losers,
            width="stretch",
            hide_index=True,
            column_config={
                "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
            height=230,
        )

    render_section_label("Recently analyzed")
    recent = st.session_state.get("recently_analyzed", [])
    if recent:
        recent_rows = ready.loc[ready["Ticker"].isin(recent), [
            "Company", "Ticker", "Latest close (₹)", "Daily change (%)"
        ]]
        st.dataframe(recent_rows, width="stretch", hide_index=True, height=180)
    else:
        st.caption("Open a stock profile to add it to your recent research list.")


def _render_market_heatmap(results):
    render_section_label("NIFTY 50 market heatmap")
    sectors = sorted(
        results["Sector"].dropna().astype(str).unique()
        if "Sector" in results
        else set(SECTOR_BY_TICKER.values())
    )
    selected_sectors = st.multiselect(
        "Filter heatmap by sector",
        options=sectors,
        key="nifty50_heatmap_sector_filter",
        placeholder="All sectors",
    )
    market_caps = st.session_state.get("nifty50_market_caps", {})
    errors = {}
    if not market_caps and st.button(
        "Load market-cap tile sizing",
        key="load_market_cap_tile_sizing",
        help="Fetches optional Yahoo Finance market-cap metadata for 50 stocks.",
    ):
        tickers = tuple(ticker for _, ticker in NIFTY50_STOCKS)
        with st.spinner("Loading optional market-cap data from Yahoo Finance..."):
            market_caps, errors = cached_market_caps(tickers)
        st.session_state["nifty50_market_caps"] = market_caps
    data = build_heatmap_data(results, market_caps)
    if selected_sectors:
        data = data.loc[data["Sector"].isin(selected_sectors)]
    figure = build_heatmap_figure(data)
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False},
        key="nifty50_market_heatmap",
    )
    cap_count = len(market_caps)
    st.caption(
        f"{len(data)} of 50 constituents shown · tile area uses Yahoo Finance market "
        f"capitalization when available ({cap_count}/50); unavailable caps use median "
        "market-cap sizing, or equal sizing when none are available. "
        "Green/red tiles represent the latest available daily close-to-close return."
    )
    if not market_caps:
        st.caption(
            "Showing equal-size tiles. Load optional market-cap sizing above when needed."
        )
    if errors:
        st.warning(
            f"Yahoo Finance market capitalization was unavailable for {len(errors)} "
            "constituents; fallback tile sizes are being used."
        )
        with st.expander("Market capitalization lookup details"):
            for ticker, error in sorted(errors.items())[:10]:
                st.write(f"`{ticker}`: {error}")
            if len(errors) > 10:
                st.caption(f"{len(errors) - 10} additional lookup errors not shown.")


def _render_stock_news(ticker):
    company = TICKER_TO_COMPANY[ticker]
    st.caption(
        f"Headlines and publication details are fetched from Yahoo Finance for "
        f"{company} ({ticker}). No sample or generated articles are used."
    )
    try:
        with st.spinner("Fetching publisher-sourced company news..."):
            articles = cached_stock_news(ticker)
    except Exception as err:
        st.error(f"News for {company} could not be fetched: {err}")
        return

    if not articles:
        st.info(
            f"Yahoo Finance returned no eligible news articles for {company}. "
            "No headlines have been fabricated."
        )
        return

    display = pd.DataFrame(articles)
    display["Published (IST)"] = display["Published at"].map(
        lambda value: value.strftime("%d %b %Y, %H:%M")
    )
    display["Article"] = display["URL"].replace("", None)
    st.dataframe(
        display[["Headline", "Published (IST)", "Source", "Article"]],
        width="stretch",
        hide_index=True,
        column_config={
            "Article": st.column_config.LinkColumn(
                "Article source",
                display_text="Open article",
            ),
        },
        height=420,
    )

    texts = tuple(
        " ".join(part for part in (article["Headline"], article["Summary"]) if part)
        for article in articles
    )
    try:
        with st.spinner(
            f"Analyzing {len(articles)} articles with {FINBERT_MODEL}..."
        ):
            scores = cached_finbert_scores(texts)
    except Exception as err:
        st.error(f"FinBERT sentiment analysis could not be completed: {err}")
        st.caption(
            "Install the project requirements and check model-download connectivity. "
            "FinBERT weights are downloaded and cached on first use."
        )
        return

    if len(scores) != len(articles):
        st.error("FinBERT returned an unexpected number of sentiment results.")
        return
    scored = [
        {**article, **score}
        for article, score in zip(articles, scores)
    ]
    distribution, trend = summarize_sentiment(scored)
    counts = distribution.set_index("Sentiment")
    article_count = len(scored)
    _metric_row([
        ("Articles analyzed", str(article_count), None, "Actual Yahoo Finance articles analyzed by FinBERT."),
        ("Positive", f"{counts.at['Positive', 'Articles']} · {counts.at['Positive', 'Share (%)']:.1f}%", None, "Headlines classified positive by the FinBERT model."),
        ("Negative", f"{counts.at['Negative', 'Articles']} · {counts.at['Negative', 'Share (%)']:.1f}%", None, "Headlines classified negative by the FinBERT model."),
        ("Neutral", f"{counts.at['Neutral', 'Articles']} · {counts.at['Neutral', 'Share (%)']:.1f}%", None, "Headlines classified neutral by the FinBERT model."),
    ])

    left, right = st.columns(2)
    with left:
        render_section_label("Overall sentiment distribution")
        distribution_figure = go.Figure(go.Pie(
            labels=distribution["Sentiment"],
            values=distribution["Articles"],
            hole=0.62,
            sort=False,
            marker=dict(colors=[
                COLORS["green"],
                COLORS["red"],
                COLORS["muted"],
            ]),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} articles (%{percent})<extra></extra>",
        ))
        distribution_figure.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=12, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(
            distribution_figure,
            width="stretch",
            key=f"news_sentiment_distribution_{ticker}",
        )

    with right:
        render_section_label("Historical sentiment trend")
        if trend.empty:
            st.info("No valid publication dates are available for the trend.")
        else:
            trend_figure = go.Figure(go.Scatter(
                x=trend["Date"],
                y=trend["Net sentiment"],
                customdata=trend["Articles"],
                mode="lines+markers",
                line=dict(color=COLORS["blue"], width=2.5),
                marker=dict(size=8, color=COLORS["purple"]),
                fill="tozeroy",
                fillcolor="rgba(69,104,220,0.08)",
                hovertemplate=(
                    "%{x|%d %b %Y}<br>Mean net sentiment: %{y:+.3f}"
                    "<br>Articles: %{customdata}<extra></extra>"
                ),
            ))
            trend_figure.update_layout(
                height=390,
                margin=dict(l=12, r=12, t=12, b=12),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(
                    title="Mean P(positive) − P(negative)",
                    range=[-1, 1],
                    zeroline=True,
                    zerolinecolor=COLORS["grid"],
                    gridcolor=COLORS["grid"],
                ),
                xaxis=dict(title="Publication date", showgrid=False),
                showlegend=False,
            )
            st.plotly_chart(
                trend_figure,
                width="stretch",
                key=f"news_sentiment_trend_{ticker}",
            )
        st.caption(
            "Trend is calculated from the publication dates of articles returned by "
            "Yahoo Finance; it is not a complete historical news archive."
        )

    sentiment_table = pd.DataFrame(scored)
    sentiment_table["Published (IST)"] = sentiment_table["Published at"].map(
        lambda value: value.strftime("%d %b %Y, %H:%M")
    )
    sentiment_table["Confidence (%)"] = sentiment_table["Confidence"] * 100
    sentiment_table["Net sentiment"] = sentiment_table["Net sentiment"].round(3)
    render_section_label("Article-level FinBERT analysis")
    st.dataframe(
        sentiment_table[[
            "Headline", "Published (IST)", "Source", "Sentiment",
            "Confidence (%)", "Net sentiment", "URL",
        ]],
        width="stretch",
        hide_index=True,
        column_config={
            "Confidence (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "URL": st.column_config.LinkColumn("Article source", display_text="Open"),
        },
        height=520,
    )
    st.caption(
        f"Sentiment model: {FINBERT_MODEL}. Each net score is P(positive) − "
        "P(negative), ranging from −1 to +1. This is automated text classification, "
        "not investment advice."
    )


def _render_stock_explorer(results, start, selected_ticker):
    ready = results.copy()
    render_section_label("All NIFTY 50 constituents")
    search_col, sector_col = st.columns([1.5, 1])
    with search_col:
        search_text = st.text_input(
            "Filter companies or ticker symbols",
            placeholder="Search a company or symbol",
            key="stock_explorer_search",
        ).strip().lower()
    with sector_col:
        sector_options = sorted(ready["Sector"].dropna().unique())
        selected_sectors = st.multiselect(
            "Filter by sector",
            sector_options,
            key="stock_explorer_sectors",
        )
    if search_text:
        matches = (
            ready["Company"].astype(str).str.lower().str.contains(search_text, regex=False)
            | ready["Ticker"].astype(str).str.lower().str.contains(search_text, regex=False)
        )
        ready = ready.loc[matches]
    if selected_sectors:
        ready = ready.loc[ready["Sector"].isin(selected_sectors)]
    view = ready[[
        "Company", "Ticker", "Sector", "Latest close (₹)", "Daily change (%)",
        "Next close estimate (₹)", "Estimated change (%)", "Refresh status", "Status",
    ]].sort_values("Company")
    st.dataframe(
        view,
        width="stretch",
        hide_index=True,
        height=590,
        column_config={
            "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Next close estimate (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )
    st.download_button(
        "Download filtered results",
        view.to_csv(index=False).encode("utf-8"),
        "nifty50_filtered_predictions.csv",
        "text/csv",
        key="download_filtered_stocks",
    )
    if ready.empty:
        st.info("No constituents match the current filters.")
        return
    company = TICKER_TO_COMPANY.get(selected_ticker, selected_ticker)
    render_section_label(f"Selected stock · {company}")
    _render_stock_profile(selected_ticker, company, ready, start)


def _render_prediction(results, ticker, start, window, epochs):
    company = TICKER_TO_COMPANY[ticker]
    row = results.loc[results["Ticker"].eq(ticker)]
    if row.empty:
        st.warning("A baseline estimate is not available for this stock.")
        return
    stock = row.iloc[0]
    history = _get_stock_history(ticker, start)
    if history is None:
        return
    _remember_stock(ticker)
    st.markdown(f"**{company}** · `{ticker}` · daily market data")
    horizon = st.select_slider(
        "LSTM forecast horizon",
        options=[7, 15, 30],
        value=7,
        format_func=lambda days: f"{days} trading days",
        help="Uses the saved, stock-specific LSTM artifact. No LSTM estimate is synthesized when a model is missing.",
    )
    forecast, forecast_error = saved_lstm_forecast(ticker, history, horizon)
    last_close = float(history["Close"].iloc[-1])
    lstm_close = (
        float(forecast["Predicted_Close"].iloc[-1])
        if forecast is not None and not forecast.empty
        else None
    )
    lstm_change = (lstm_close / last_close - 1) * 100 if lstm_close is not None else None
    _metric_row([
        ("Latest observed close", _format_money(last_close), _format_percent(stock.get("Daily change (%)")), str(stock.get("Price date", "Daily close date"))),
        ("LSTM estimate · horizon end", _format_money(lstm_close), _format_percent(lstm_change), "Recursive forecast from this stock's saved trained LSTM."),
        ("Horizon", f"{horizon} trading days", None, "Trading-day steps produced by the saved model."),
        ("Linear Regression baseline", _format_money(stock.get("Next close estimate (₹)")), _format_percent(stock.get("Estimated change (%)")), "Existing next-session Linear Regression estimate; not an LSTM forecast."),
    ])
    if forecast_error:
        st.info(f"{forecast_error} Use the existing Train LSTM button to create this stock's model.")
    if forecast is not None:
        _render_prediction_chart(history, forecast, ticker)
        forecast_table = forecast.rename(columns={"Predicted_Close": "Predicted close (₹)"})
        st.download_button(
            "Download forecast CSV",
            forecast_table.to_csv(index_label="Date").encode("utf-8"),
            file_name=f"{ticker}_lstm_forecast_{horizon}d.csv",
            mime="text/csv",
            key=f"download_forecast_{ticker}",
        )
    else:
        _render_prediction_chart(history, None, ticker)
        if st.button(f"Train LSTM for {ticker}", type="primary", key=f"train_lstm_{ticker}"):
            _run_lstm_training(ticker, start, window, epochs)
    st.caption(
        "Forecasts are model outputs, not guarantees. They can diverge materially from "
        "future market prices and are not financial advice."
    )
    render_section_label("Recent actual price history")
    _render_financial_chart(ticker, history)


def _render_technical_page(ticker, start):
    company = TICKER_TO_COMPANY[ticker]
    st.markdown(f"**{company}** · `{ticker}`")
    history = _get_stock_history(ticker, start)
    if history is None:
        return
    _remember_stock(ticker)
    _render_financial_chart(ticker, history)
    render_section_label("Indicator calculation and transparent rules")
    _render_signal_panel(ticker, history, show_values=True)


def _render_recommendations(ticker, start):
    company = TICKER_TO_COMPANY[ticker]
    st.markdown(f"**{company}** · `{ticker}`")
    history = _get_stock_history(ticker, start)
    if history is None:
        return
    _remember_stock(ticker)
    _render_signal_panel(ticker, history, show_values=True)
    render_section_label("Price trend context")
    _render_financial_chart(ticker, history)


def _render_comparison(results, start, selected_ticker):
    ready = results.loc[results["Status"].eq("Ready")]
    ticker_options = ready["Ticker"].tolist()
    selection = st.multiselect(
        "Choose 2–4 NIFTY 50 stocks",
        options=ticker_options,
        default=[selected_ticker] if selected_ticker in ticker_options else [],
        format_func=lambda ticker: f"{TICKER_TO_COMPANY.get(ticker, ticker)} ({ticker})",
        max_selections=4,
        key="comparison_tickers",
    )
    period = st.select_slider(
        "Historical comparison period",
        options=[20, 60, 120, 252],
        value=60,
        format_func=lambda days: f"{days} sessions",
        key="comparison_period",
    )
    if len(selection) < 2:
        st.info("Select at least two constituents to compare historical performance.")
        return
    histories, errors = _get_histories(selection, start)
    unavailable = [ticker for ticker in selection if ticker not in histories]
    if unavailable:
        st.error("Could not load comparison data for: " + ", ".join(unavailable))
        for ticker in unavailable:
            if ticker in errors:
                st.caption(f"{ticker}: {errors[ticker]}")
        return
    try:
        performance, summary = build_stock_comparison(
            histories, selection, period_sessions=period
        )
    except ValueError as err:
        st.error(f"Stocks cannot be compared: {err}")
        return
    figure = go.Figure()
    for index, ticker in enumerate(selection):
        palette = [COLORS["blue"], COLORS["purple"], COLORS["teal"], "#D99A36"]
        figure.add_trace(go.Scatter(
            x=performance.index,
            y=performance[ticker],
            name=TICKER_TO_COMPANY.get(ticker, ticker),
            mode="lines",
            line=dict(color=palette[index % len(palette)], width=2.2),
        ))
    _plot_layout(figure, height=470)
    figure.update_layout(
        title=dict(text="Shared-date normalized close performance", x=0.015),
        yaxis_title="Return since comparison start (%)",
    )
    st.plotly_chart(figure, width="stretch", key="stock_comparison_history")
    st.caption("Historical close returns start at 0% on the first shared trading date.")
    summary = summary.merge(
        ready[["Ticker", "Next close estimate (₹)", "Estimated change (%)"]],
        on="Ticker",
        how="left",
    )
    st.dataframe(
        summary,
        width="stretch",
        hide_index=True,
        column_config={
            "Start close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Period return (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Next close estimate (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
        height=210,
    )
    render_section_label("Next-session estimates · separate baseline view")
    estimate_figure = go.Figure()
    for index, ticker in enumerate(selection):
        row = ready.loc[ready["Ticker"].eq(ticker)].iloc[0]
        baseline = float(row["Latest close (₹)"])
        estimate = float(row["Next close estimate (₹)"])
        palette = [COLORS["blue"], COLORS["purple"], COLORS["teal"], "#D99A36"]
        estimate_figure.add_trace(go.Bar(
            x=[TICKER_TO_COMPANY.get(ticker, ticker)],
            y=[estimate - baseline],
            base=[baseline],
            name=f"{ticker} baseline",
            marker_color=palette[index % len(palette)],
            hovertemplate=f"{ticker}<br>Latest close ₹{baseline:,.2f}<br>Linear estimate ₹{estimate:,.2f}<extra></extra>",
        ))
    _plot_layout(estimate_figure, height=340, legend=False)
    estimate_figure.update_layout(
        title=dict(text="Latest close vs next-session Linear Regression estimate", x=0.015),
        yaxis_title="Price (₹)",
    )
    st.plotly_chart(estimate_figure, width="stretch", key="stock_comparison_estimates")


def _render_movers(results, start):
    ready = results.loc[results["Status"].eq("Ready")].copy()
    ready["Daily change (%)"] = pd.to_numeric(ready["Daily change (%)"], errors="coerce")
    left, right = st.columns(2)
    with left:
        render_section_label("Top gainers · observed daily close")
        st.dataframe(
            ready.nlargest(10, "Daily change (%)")[[
                "Company", "Ticker", "Latest close (₹)", "Daily change (%)", "Latest volume"
            ]],
            width="stretch",
            hide_index=True,
            column_config={
                "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Latest volume": st.column_config.NumberColumn(format="%.0f"),
            },
            height=420,
        )
    with right:
        render_section_label("Top losers · observed daily close")
        st.dataframe(
            ready.nsmallest(10, "Daily change (%)")[[
                "Company", "Ticker", "Latest close (₹)", "Daily change (%)", "Latest volume"
            ]],
            width="stretch",
            hide_index=True,
            column_config={
                "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Latest volume": st.column_config.NumberColumn(format="%.0f"),
            },
            height=420,
        )
    st.caption(
        "Movers use the latest observed close-to-close move in the saved snapshot. "
        "Volume is shown only when it was saved with the snapshot."
    )
    if ready["Latest volume"].isna().any():
        if st.button("Load latest volume for available stocks", key="movers_load_volume"):
            tickers = ready.loc[ready["Latest volume"].isna(), "Ticker"].tolist()
            histories, errors = _get_histories(tickers, start)
            current_results = st.session_state.get("nifty50_results", results)
            st.session_state["nifty50_results"] = _enrich_results(
                current_results, histories
            )
            if errors:
                st.warning(f"Volume could not be loaded for {len(errors)} constituents.")
            st.rerun()


def _render_sectors(results):
    ready = results.loc[results["Status"].eq("Ready")].copy()
    ready["Daily change (%)"] = pd.to_numeric(ready["Daily change (%)"], errors="coerce")
    ready["Estimated change (%)"] = pd.to_numeric(ready["Estimated change (%)"], errors="coerce")
    summary = (
        ready.groupby("Sector", as_index=False)
        .agg(
            Constituents=("Ticker", "count"),
            Advancers=("Daily change (%)", lambda values: int(values.gt(0).sum())),
            Decliners=("Daily change (%)", lambda values: int(values.lt(0).sum())),
            **{
                "Mean constituent daily move (%)": ("Daily change (%)", "mean"),
                "Mean baseline estimate (%)": ("Estimated change (%)", "mean"),
            },
        )
        .sort_values("Mean constituent daily move (%)", ascending=False)
    )
    if summary.empty:
        st.info("No sector aggregates are available for this snapshot.")
        return
    figure = go.Figure()
    colors = [
        COLORS["green"] if value >= 0 else COLORS["red"]
        for value in summary["Mean constituent daily move (%)"]
    ]
    figure.add_trace(go.Bar(
        x=summary["Sector"],
        y=summary["Mean constituent daily move (%)"],
        marker_color=colors,
        hovertemplate="%{x}<br>Mean constituent daily move: %{y:+.2f}%<extra></extra>",
    ))
    _plot_layout(figure, height=420, legend=False)
    figure.update_layout(
        title=dict(text="Equal-weight mean of constituent daily moves", x=0.015),
        yaxis_title="Average move (%)",
    )
    st.plotly_chart(figure, width="stretch", key="sector_daily_returns")
    st.dataframe(
        summary,
        width="stretch",
        hide_index=True,
        column_config={
            "Mean constituent daily move (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Mean baseline estimate (%)": st.column_config.NumberColumn(format="%+.2f%%"),
        },
        height=420,
    )
    st.caption(
        "These are broad groupings of NIFTY 50 constituents. Aggregates are not "
        "official sector-index prices or investable sector benchmarks."
    )


def _render_watchlist(results):
    ready = results.loc[results["Status"].eq("Ready")].copy()
    companies = sorted(ready["Company"].drop_duplicates().tolist())
    watchlist = st.multiselect(
        "Add or remove NIFTY 50 constituents",
        options=companies,
        key="nifty50_watchlist",
        placeholder="Choose companies to add",
    )
    if not watchlist:
        st.info("Your watchlist is empty. Add constituents above to create a focused view.")
        return
    tracked = ready.loc[ready["Company"].isin(watchlist)].copy()
    model_changes = pd.to_numeric(tracked["Estimated change (%)"], errors="coerce")
    _metric_row([
        ("Tracked stocks", str(len(tracked)), None, "Stocks selected for this browser session."),
        ("Higher baseline estimates", str(int(model_changes.gt(0).sum())), None, "Linear Regression baseline estimates above the latest close."),
        ("Average baseline move", _format_percent(model_changes.mean()), None, "Mean estimate for the selected watchlist."),
        ("Advancers today", str(int(pd.to_numeric(tracked["Daily change (%)"], errors="coerce").gt(0).sum())), None, "Stocks with a positive observed daily close-to-close move."),
    ])
    st.dataframe(
        tracked,
        width="stretch",
        hide_index=True,
        column_config={
            "Latest close (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Daily change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Next close estimate (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Estimated change (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Latest volume": st.column_config.NumberColumn(format="%.0f"),
        },
        height=min(540, 90 + 44 * len(tracked)),
    )
    st.download_button(
        f"Download watchlist ({len(tracked)} stocks)",
        tracked.to_csv(index=False).encode("utf-8"),
        "nifty50_watchlist.csv",
        "text/csv",
        mime="text/csv",
        key="download_watchlist",
    )


def _render_model_performance(ticker, start, window, epochs):
    model_path = f"models/{ticker}_lstm.keras"
    if not os.path.exists(model_path):
        st.info(f"No trained LSTM is saved for {ticker}. Baseline holdout metrics may still be available below.")
        if st.button(f"Train LSTM for {ticker}", type="primary", key=f"performance_train_{ticker}"):
            _run_lstm_training(ticker, start, window, epochs)
    else:
        st.success(f"A saved stock-specific LSTM model is available for {ticker}.")
    render_section_label("Saved holdout evaluation")
    _render_test_predictions(ticker)


def _assistant_reply(question, ticker, results, start):
    text = question.lower()
    row_data = results.loc[results["Ticker"].eq(ticker)]
    stock = row_data.iloc[0] if not row_data.empty else None
    company = TICKER_TO_COMPANY[ticker]
    if any(word in text for word in ("gainer", "loser", "market breadth", "advancer")):
        ready = results.loc[results["Status"].eq("Ready")].copy()
        ready["Daily change (%)"] = pd.to_numeric(ready["Daily change (%)"], errors="coerce")
        gainers = ready.nlargest(3, "Daily change (%)")
        losers = ready.nsmallest(3, "Daily change (%)")
        positive = int(ready["Daily change (%)"].gt(0).sum())
        negative = int(ready["Daily change (%)"].lt(0).sum())
        best = ", ".join(
            f"{item['Ticker']} ({item['Daily change (%)']:+.2f}%)"
            for _, item in gainers.iterrows()
        )
        worst = ", ".join(
            f"{item['Ticker']} ({item['Daily change (%)']:+.2f}%)"
            for _, item in losers.iterrows()
        )
        return (
            f"The saved snapshot has {positive} advancers and {negative} decliners. "
            f"Top observed movers: {best}. Weakest: {worst}. This describes constituent "
            "closes and is not an official index quote."
        )
    if any(word in text for word in ("recommend", "signal", "buy", "sell", "hold", "rsi", "macd")):
        history = _get_stock_history(ticker, start)
        if history is None:
            return f"I could not load daily history for {ticker}; no signal was calculated."
        try:
            analysis, note = _render_rules(ticker, history)
        except ValueError as err:
            return f"Technical analysis for {ticker} is unavailable: {err}"
        reasons = "; ".join(
            rule["reason"] for rule in analysis["rules"]
            if rule["vote"] == analysis["signal"]
        )
        unavailable_note = f" {note}" if note else ""
        return (
            f"{ticker} ({company}) has a rule-based {analysis['signal']} signal "
            f"({analysis['buy_votes']} BUY votes, {analysis['sell_votes']} SELL votes). "
            f"Matching rule evidence: {reasons or 'the vote threshold was not met, so the result is HOLD.'}"
            f"{unavailable_note} Signals are not guaranteed returns."
        )
    if any(word in text for word in ("lstm", "forecast", "predict", "prediction")):
        if stock is None:
            return f"No saved NIFTY snapshot row is available for {ticker}."
        if not os.path.exists(f"models/{ticker}_lstm.keras"):
            return (
                f"There is no saved trained LSTM for {ticker}. The available next-session "
                f"Linear Regression baseline is {_format_money(stock['Next close estimate (₹)'])} "
                f"({ _format_percent(stock['Estimated change (%)']) }); it is not an LSTM forecast. "
                "Open AI Prediction to train the existing model."
            )
        history = _get_stock_history(ticker, start)
        if history is None:
            return f"The saved LSTM exists, but actual history for {ticker} could not be loaded."
        forecast, error = saved_lstm_forecast(ticker, history, 7)
        if error or forecast is None or forecast.empty:
            return f"A 7-session LSTM forecast is unavailable for {ticker}: {error}"
        last_price = float(history["Close"].iloc[-1])
        forecast_price = float(forecast["Predicted_Close"].iloc[-1])
        movement = (forecast_price / last_price - 1) * 100
        return (
            f"The saved LSTM's 7-trading-day estimate for {ticker} ends at "
            f"{_format_money(forecast_price)} ({movement:+.2f}% versus the latest observed close). "
            "This is an uncertain model output, not a guaranteed return."
        )
    if any(word in text for word in ("sector", "industry", "group")):
        sector = SECTOR_BY_TICKER.get(ticker, "Other")
        members = results.loc[
            results["Sector"].eq(sector) & results["Status"].eq("Ready")
        ]
        mean_move = pd.to_numeric(members["Daily change (%)"], errors="coerce").mean()
        return (
            f"{ticker} is grouped under {sector}. The current group has {len(members)} "
            f"available constituents and a { _format_percent(mean_move) } mean observed "
            "daily move. This is a constituent aggregate, not a sector index."
        )
    if stock is None:
        return f"No saved snapshot row is available for {ticker}."
    if any(word in text for word in ("volume", "trading activity")):
        volume = stock.get("Latest volume")
        return (
            f"The saved snapshot's latest available volume for {ticker} is "
            f"{'unavailable' if pd.isna(volume) else f'{float(volume):,.0f} shares'}. "
            f"The observed close is {_format_money(stock['Latest close (₹)'])} "
            f"on {stock['Price date']}."
        )
    return (
        f"For the selected stock, {company} ({ticker}), the latest saved daily close is "
        f"{_format_money(stock['Latest close (₹)'])} on {stock['Price date']}. "
        f"The next-session Linear Regression baseline is {_format_money(stock['Next close estimate (₹)'])} "
        f"({_format_percent(stock['Estimated change (%)'])}). Ask for its technical signal, "
        "LSTM forecast availability, sector, or the NIFTY 50's observed top movers."
    )


def _render_assistant(results, ticker, start):
    st.caption(
        "This assistant is deliberately data-bound and rule-based; it does not call a "
        "generative AI service or invent prices. Select a NIFTY 50 stock in the top bar."
    )
    messages = st.session_state.setdefault("assistant_messages", [])
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = st.chat_input(
        f"Ask about {ticker}, its signal, model estimate or market movers",
        key="market_assistant_input",
    )
    if prompt:
        messages.append({"role": "user", "content": prompt})
        answer = _assistant_reply(prompt, ticker, results, start)
        messages.append({"role": "assistant", "content": answer})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            st.markdown(answer)


def _render_settings(start, window, epochs, snapshot_time):
    render_section_label("Current workspace")
    _metric_row([
        ("Universe", "NIFTY 50", None, "Analysis is limited to the configured constituent list."),
        ("History starts", str(start), None, "Beginning of the daily history requested by the data loader."),
        ("Feature window", f"{window} sessions", None, "Used by the existing forecast and training pipeline."),
        ("Training epochs", str(epochs), None, "Used only when explicitly training a saved stock model."),
    ])
    st.markdown(
        "**Data and model notes**\n\n"
        "- Prices are Yahoo Finance daily OHLCV data and may be delayed; they are not live quotes.\n"
        "- The NIFTY batch estimate is the existing Linear Regression baseline.\n"
        "- LSTM forecasts require a trained, stock-specific model artifact.\n"
        "- Sector returns are constituent aggregates, not official sector index values.\n"
        "- BUY / SELL / HOLD signals use visible technical rules and do not guarantee returns."
    )
    st.caption(f"Last successful market snapshot: {snapshot_time or 'not yet created'}")
    snapshot_path = "outputs/NIFTY50_predictions.csv"
    if os.path.exists(snapshot_path):
        try:
            with open(snapshot_path, "rb") as file:
                snapshot_bytes = file.read()
            st.download_button(
                "Download all NIFTY 50 results",
                snapshot_bytes,
                file_name="nifty50_predictions.csv",
                mime="text/csv",
                key="download_all_nifty_results",
            )
        except OSError as err:
            st.error(f"Could not prepare the saved NIFTY 50 download: {err}")
    first, second = st.columns(2)
    with first:
        if st.button("Clear temporary Streamlit data cache", key="settings_clear_cache"):
            cached_histories.clear()
            st.session_state.pop("nifty50_histories", None)
            st.success("The Streamlit history cache was cleared. Saved CSV price data was not deleted.")
    with second:
        if st.button("Clear recent research list", key="settings_clear_recent"):
            st.session_state["recently_analyzed"] = []
            st.success("The recent research list was cleared.")
    if st.button("Clear assistant conversation", key="settings_clear_chat"):
        st.session_state["assistant_messages"] = []
        st.success("The assistant conversation was cleared.")


def _read_saved_snapshot():
    current = st.session_state.get("nifty50_results")
    if current is not None:
        return _enrich_results(
            current, st.session_state.get("nifty50_histories", {})
        )
    path = "outputs/NIFTY50_predictions.csv"
    if not os.path.exists(path):
        return None
    try:
        results = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as err:
        st.error(f"The saved market snapshot could not be read: {err}")
        return None
    required = {"Company", "Ticker", "Latest close (₹)", "Status"}
    if not required.issubset(results.columns):
        st.error("The saved NIFTY snapshot has an unexpected format. Refresh market data to replace it.")
        return None
    metadata_path = "outputs/NIFTY50_metadata.json"
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, encoding="utf-8") as file:
                metadata = json.load(file)
            st.session_state["nifty50_run_at"] = metadata.get("updated_at")
            st.session_state["nifty50_history_start"] = metadata.get("history_start")
            st.session_state["nifty50_run_settings"] = (
                metadata.get("history_start"),
                metadata.get("lookback_window"),
            )
        except (OSError, ValueError, TypeError) as err:
            st.warning(f"Snapshot metadata could not be read: {err}")
    if "nifty50_run_at" not in st.session_state:
        file_time = pd.Timestamp.fromtimestamp(
            os.path.getmtime(path), tz="Asia/Kolkata"
        )
        st.session_state["nifty50_run_at"] = file_time.strftime("%Y-%m-%d %H:%M")
    st.session_state["nifty50_results"] = results
    return _enrich_results(results, st.session_state.get("nifty50_histories", {}))


def main():
    st.set_page_config(
        page_title="NIFTY 50 Market Desk",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_premium_theme()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup" style="margin:0.25rem 0 1.05rem">
              <div class="brand-mark">N</div>
              <div class="brand-copy"><strong>Market Desk</strong><span>NIFTY 50 ANALYTICS</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Workspace",
            NAVIGATION,
            key="premium_page_navigation",
            label_visibility="visible",
        )
        st.markdown(
            '<div class="sidebar-data-card"><strong>DATA POLICY</strong>'
            '<span>Daily market closes · NIFTY 50 only · model outputs clearly labeled</span></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Analysis settings", expanded=False):
            start = st.date_input(
                "History start date",
                value=pd.Timestamp("2018-01-01").date(),
                min_value=pd.Timestamp("2000-01-01").date(),
                max_value=pd.Timestamp.now().date(),
                key="market_history_start_input",
            )
            window = st.slider(
                "Model lookback window", min_value=20, max_value=120,
                value=60, step=5, key="market_window_input",
            )
            epochs = st.slider(
                "Training epochs", min_value=5, max_value=100,
                value=30, step=5, key="market_epochs_input",
            )
        st.caption("Use the sidebar chevron to collapse or reopen navigation.")

    top_left, top_center, top_right = st.columns([1.2, 2.1, 0.9], vertical_alignment="center")
    with top_left:
        st.markdown(
            """
            <div class="brand-row" style="border:0;margin:0;padding:0.15rem 0 0.7rem">
              <div class="brand-lockup"><div class="brand-mark">N</div>
                <div class="brand-copy"><strong>Market Desk</strong><span>RESEARCH & ANALYTICS</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_center:
        selected_company = st.selectbox(
            "Search NIFTY 50 stocks",
            options=list(COMPANY_TO_TICKER),
            format_func=lambda company: f"{company} · {COMPANY_TO_TICKER[company]}",
            key="global_stock_search",
            label_visibility="collapsed",
        )
        selected_ticker = COMPANY_TO_TICKER[selected_company]
    with top_right:
        snapshot_exists = os.path.exists("outputs/NIFTY50_predictions.csv")
        update_label = "Refresh market data" if snapshot_exists else "Run 50-stock scan"
        refresh_clicked = st.button(
            update_label,
            type="primary",
            use_container_width=True,
            key="market_refresh_button",
        )

    render_page_heading(*PAGE_COPY[page])
    refresh_completed = False
    completed_refresh = _take_finished_market_refresh()
    if completed_refresh is not None:
        settings, histories, errors, refresh_error = completed_refresh
        if refresh_error is not None:
            st.session_state["nifty50_refresh_error"] = str(refresh_error)
            st.session_state["nifty50_refresh_attempted_at"] = pd.Timestamp.now(
                tz="Asia/Kolkata"
            ).strftime("%Y-%m-%d %H:%M")
        else:
            refresh_start, refresh_window, _ = settings
            cached_histories.clear()
            with st.spinner("Calculating estimates from the refreshed prices..."):
                _save_snapshot(refresh_start, refresh_window, histories, errors)
            st.session_state.pop("nifty50_refresh_error", None)
            refresh_completed = True
            if errors:
                failed = ", ".join(list(errors)[:8])
                suffix = "…" if len(errors) > 8 else ""
                st.warning(
                    f"{len(errors)} constituent histories could not be refreshed: "
                    f"{failed}{suffix}. Cached prices remain visible, with their price dates."
                )
    results = _read_saved_snapshot()
    previous_run = st.session_state.get("nifty50_run_at")
    last_attempt = st.session_state.get(
        "nifty50_refresh_attempted_at", previous_run
    )
    auto_refresh = bool(
        results is not None and should_refresh_nifty50_daily(last_attempt)
    )
    changed_settings = (
        results is not None
        and st.session_state.get("nifty50_run_settings") is not None
        and st.session_state["nifty50_run_settings"] != (str(start), int(window))
    )
    if refresh_clicked or auto_refresh or changed_settings:
        force_refresh = bool(refresh_clicked or auto_refresh)
        started = _start_market_refresh(start, window, force_refresh)
        if started:
            st.session_state["nifty50_refresh_attempted_at"] = pd.Timestamp.now(
                tz="Asia/Kolkata"
            ).strftime("%Y-%m-%d %H:%M")
            st.session_state.pop("nifty50_refresh_error", None)
    refresh_running = _market_refresh_is_running()
    if refresh_running:
        _render_market_refresh_status()
    refresh_error = st.session_state.get("nifty50_refresh_error")
    if refresh_error:
        st.error(f"Market data refresh failed: {refresh_error}")

    results = _enrich_results(
        results, st.session_state.get("nifty50_histories", {})
    ) if results is not None else None
    if results is None:
        if refresh_running:
            st.info(
                "The first market snapshot is being prepared. This page will show "
                "real prices and estimates as soon as the download completes."
            )
        elif page == "Stock News":
            _render_stock_news(selected_ticker)
            return
        else:
            st.info(
                "Run a NIFTY 50 scan to load actual daily prices and calculate the existing "
                "next-session Linear Regression baseline. No sample prices or recommendations are displayed."
            )
        if page == "Settings":
            _render_settings(start, window, epochs, None)
        return

    if refresh_running:
        latest_price_date = results["Price date"].dropna().astype(str).max()
        st.caption(
            f"Showing the saved snapshot through {latest_price_date or 'an unavailable date'} "
            "while daily price updates run in the background."
        )
    elif refresh_completed:
        run_time = st.session_state.get("nifty50_run_at")
        st.success(f"Market snapshot refreshed · {run_time or 'timestamp unavailable'} IST")

    if page == "Dashboard":
        _render_dashboard(results, start)
    elif page == "NIFTY 50 Stocks":
        _render_stock_explorer(results, start, selected_ticker)
    elif page == "Stock News":
        _render_stock_news(selected_ticker)
    elif page == "AI Prediction":
        _render_prediction(results, selected_ticker, start, window, epochs)
    elif page == "Technical Analysis":
        _render_technical_page(selected_ticker, start)
    elif page == "AI Recommendations":
        _render_recommendations(selected_ticker, start)
    elif page == "Stock Comparison":
        _render_comparison(results, start, selected_ticker)
    elif page == "Watchlist":
        _render_watchlist(results)
    elif page == "Gainers & Losers":
        _render_movers(results, start)
    elif page == "Sector Analysis":
        _render_sectors(results)
    elif page == "Model Performance":
        _render_model_performance(selected_ticker, start, window, epochs)
    elif page == "AI Assistant":
        _render_assistant(results, selected_ticker, start)
    elif page == "Settings":
        _render_settings(start, window, epochs, st.session_state.get("nifty50_run_at"))


if __name__ == "__main__":
    main()
