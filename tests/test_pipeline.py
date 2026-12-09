import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import prepare_features, FEATURES
from preprocess import build_dataset, inverse_close
from train import synthetic_prices
from data_loader import load_stock_universe
from model import fit_linear_regression
from forecast import forecast_next_day_linear, forecast_next_days
from nifty50 import (
    NIFTY50_STOCKS,
    build_stock_comparison,
    estimate_stock,
    should_refresh_nifty50_daily,
)
from technical_analysis import analyze_stock
from market_sectors import SECTOR_BY_TICKER
from market_heatmap import build_heatmap_data, build_heatmap_figure
from stock_news import normalize_yahoo_news, summarize_sentiment

RAW = synthetic_prices(1200)
DF = prepare_features(RAW)
WINDOW = 60


def test_t1_no_nan_after_warmup():
    assert not DF[FEATURES].isna().any().any()
    assert len(FEATURES) == 12


def test_t2_rsi_range():
    assert DF["RSI_14"].min() >= 0 and DF["RSI_14"].max() <= 100


def test_t3_window_shapes():
    ds = build_dataset(DF, window=WINDOW)
    assert ds.X_train.shape[1:] == (WINDOW, 12)
    assert ds.X_train.shape[0] == ds.y_train.shape[0]
    assert ds.X_test.shape[0] == ds.y_test.shape[0] == len(ds.dates_test)


def test_t4_chronological_split_no_overlap():
    n = len(DF)
    ds = build_dataset(DF, window=WINDOW)
    train_end = int(n * 0.8)
    assert ds.dates_test.min() >= DF.index[int(n * 0.9)]
    assert len(ds.X_train) == train_end - WINDOW  # last training target is row train_end - 1


def test_t5_scaler_fit_on_train_only():
    n = len(DF)
    ds = build_dataset(DF, window=WINDOW)
    train_min = DF.iloc[: int(n * 0.8)][FEATURES].min().to_numpy()
    assert np.allclose(ds.scaler.data_min_, train_min)


def test_t6_inverse_scaling_roundtrip():
    ds = build_dataset(DF, window=WINDOW)
    sample = DF["Close"].iloc[100:110].to_numpy()
    lo, hi = ds.scaler.data_min_[ds.close_idx], ds.scaler.data_max_[ds.close_idx]
    back = inverse_close((sample - lo) / (hi - lo), ds.scaler, ds.close_idx)
    assert np.allclose(back, sample, atol=1e-6)


def test_t7_forecast_shape_and_dates():
    ds = build_dataset(DF, window=WINDOW)

    class Dummy:  # stands in for a Keras model
        def predict(self, x, verbose=0):
            return np.full((len(x), 1), 0.5)

    out = forecast_next_days(Dummy(), ds.scaler, RAW, n_days=5, window=WINDOW)
    assert len(out) == 5
    assert out.index.is_monotonic_increasing and out.index[0] > RAW.index[-1]


def test_t8_linear_quick_forecast_shape_and_dates():
    ds = build_dataset(DF, window=WINDOW)

    class Dummy:
        def predict(self, x):
            return np.full((len(x),), 0.5)

    out = forecast_next_day_linear(Dummy(), ds.scaler, RAW, window=WINDOW)
    assert len(out) == 1
    assert out.index[0] > RAW.index[-1]
    assert np.isfinite(out["Predicted_Close"].iloc[0])


def test_t9_nifty50_constituent_count_and_unique_tickers():
    tickers = [ticker for _, ticker in NIFTY50_STOCKS]
    assert len(NIFTY50_STOCKS) == 50
    assert len(set(tickers)) == 50
    assert all(ticker.endswith(".NS") for ticker in tickers)
    assert set(SECTOR_BY_TICKER) == set(tickers)
    assert all(SECTOR_BY_TICKER.values())


def test_market_heatmap_keeps_all_constituents_and_uses_market_cap_sizing():
    results = pd.DataFrame([
        {
            "Ticker": "ADANIENT.NS",
            "Status": "Ready",
            "Sector": "Industrials & Infrastructure",
            "Daily change (%)": 2.5,
            "Latest close (₹)": 2500.0,
            "Price date": "2026-11-27",
        },
        {
            "Ticker": "ADANIPORTS.NS",
            "Status": "Ready",
            "Sector": "Industrials & Infrastructure",
            "Daily change (%)": -1.5,
            "Latest close (₹)": 1400.0,
            "Price date": "2026-11-27",
        },
    ])
    data = build_heatmap_data(
        results,
        {"ADANIENT.NS": 1_000_000_000, "ADANIPORTS.NS": 3_000_000_000},
    )

    assert len(data) == 50
    assert data["Ticker"].nunique() == 50
    indexed = data.set_index("Ticker")
    assert indexed.loc["ADANIENT.NS", "Size"] == 1_000_000_000
    assert indexed.loc["ADANIPORTS.NS", "Size"] == 3_000_000_000
    assert pd.isna(indexed.loc["BSE.NS", "Daily change (%)"])

    trace = build_heatmap_figure(data).data[0]
    assert "ADANIENT" in trace.labels
    assert "ADANIPORTS" in trace.labels
    assert "BSE" in trace.labels
    assert len(trace.labels) > 50
    colors = dict(zip(trace.labels, trace.marker.colors))
    assert int(colors["ADANIENT"][3:5], 16) > int(colors["ADANIENT"][1:3], 16)
    assert int(colors["ADANIPORTS"][1:3], 16) > int(colors["ADANIPORTS"][3:5], 16)


def test_market_heatmap_uses_equal_sizes_when_market_caps_are_missing():
    data = build_heatmap_data(pd.DataFrame())

    assert len(data) == 50
    assert data["Size"].nunique() == 1
    assert data["Daily change (%)"].isna().all()
    figure = build_heatmap_figure(data)
    assert all(color == "#8895A7" for color in figure.data[0].marker.colors[1:])


def test_yahoo_news_normalization_keeps_real_headline_source_and_date():
    legacy_timestamp = pd.Timestamp("2026-11-26T14:30:00Z").timestamp()
    articles = normalize_yahoo_news([
        {
            "content": {
                "title": "Company reports quarterly results",
                "pubDate": "2026-11-27T09:00:00Z",
                "provider": {"displayName": "Reuters"},
                "canonicalUrl": {"url": "https://example.com/article"},
                "summary": "Revenue increased during the quarter.",
            },
        },
        {
            "title": "Shares fall after outlook update",
            "publisher": "Market News",
            "providerPublishTime": legacy_timestamp,
            "link": "https://example.com/legacy",
        },
        {"title": "Article without a publisher or date"},
    ])

    assert len(articles) == 2
    assert articles[0]["Headline"] == "Company reports quarterly results"
    assert articles[0]["Source"] == "Reuters"
    assert articles[0]["URL"] == "https://example.com/article"
    assert articles[0]["Published at"].strftime("%Y-%m-%d") == "2026-11-27"
    assert articles[1]["Source"] == "Market News"
    assert articles[1]["Headline"] == "Shares fall after outlook update"


def test_news_sentiment_summary_reports_distribution_and_daily_trend():
    articles = [
        {
            "Headline": "Positive report",
            "Published at": "2026-11-26T10:00:00+05:30",
            "Sentiment": "Positive",
            "Net sentiment": 0.7,
        },
        {
            "Headline": "Negative report",
            "Published at": "2026-11-26T14:00:00+05:30",
            "Sentiment": "Negative",
            "Net sentiment": -0.3,
        },
        {
            "Headline": "Neutral report",
            "Published at": "2026-11-27T10:00:00+05:30",
            "Sentiment": "Neutral",
            "Net sentiment": -0.5,
        },
    ]

    distribution, trend = summarize_sentiment(articles)

    assert distribution["Articles"].tolist() == [1, 1, 1]
    assert np.allclose(distribution["Share (%)"], [100 / 3] * 3)
    assert trend["Articles"].tolist() == [2, 1]
    assert np.allclose(trend["Net sentiment"], [0.2, -0.5])


def test_force_refresh_updates_recent_bars_and_preserves_cached_history(monkeypatch):
    dates = pd.bdate_range("2026-01-05", periods=5)
    original = pd.DataFrame({
        "Open": [10, 11, 12],
        "High": [11, 12, 13],
        "Low": [9, 10, 11],
        "Close": [10, 11, 12],
        "Volume": [100, 110, 120],
    }, index=dates[:3])
    refreshed = pd.DataFrame({
        "Open": [120, 13, 14],
        "High": [130, 14, 15],
        "Low": [110, 12, 13],
        "Close": [125, 13, 14],
        "Volume": [125, 130, 140],
    }, index=dates[2:])
    batch = pd.concat({"AAA.NS": refreshed}, axis=1)
    calls = []

    def fake_download(tickers, start=None, period=None):
        calls.append((tuple(tickers), start, period))
        return batch

    monkeypatch.setattr("data_loader._download_batch", fake_download)
    with tempfile.TemporaryDirectory() as cache_dir:
        original.to_csv(os.path.join(cache_dir, "AAA.NS.csv"))

        histories, errors = load_stock_universe(
            ["AAA.NS"],
            start=dates[0].date().isoformat(),
            cache_dir=cache_dir,
            force_refresh=True,
        )

    assert calls == [(("AAA.NS",), None, "5d")]
    assert not errors
    assert histories["AAA.NS"]["Close"].tolist() == [10, 11, 125, 13, 14]
    assert histories["AAA.NS"].index.is_unique


def test_failed_recent_refresh_retains_cached_prices_with_explicit_error(monkeypatch):
    dates = pd.bdate_range("2026-01-05", periods=3)
    original = pd.DataFrame({
        "Open": [10, 11, 12],
        "High": [11, 12, 13],
        "Low": [9, 10, 11],
        "Close": [10, 11, 12],
        "Volume": [100, 110, 120],
    }, index=dates)

    def failed_download(*args, **kwargs):
        raise RuntimeError("Yahoo Finance unavailable")

    monkeypatch.setattr("data_loader._download_batch", failed_download)
    with tempfile.TemporaryDirectory() as cache_dir:
        original.to_csv(os.path.join(cache_dir, "AAA.NS.csv"))

        histories, errors = load_stock_universe(
            ["AAA.NS"],
            start=dates[0].date().isoformat(),
            cache_dir=cache_dir,
            force_refresh=True,
        )

    assert histories["AAA.NS"]["Close"].tolist() == [10, 11, 12]
    assert "cached prices through" in errors["AAA.NS"]
    assert "Yahoo Finance unavailable" in errors["AAA.NS"]


def test_failed_history_backfill_does_not_return_incomplete_cache(monkeypatch):
    dates = pd.bdate_range("2021-01-04", periods=3)
    incomplete = pd.DataFrame({
        "Open": [10, 11, 12],
        "High": [11, 12, 13],
        "Low": [9, 10, 11],
        "Close": [10, 11, 12],
        "Volume": [100, 110, 120],
    }, index=dates)

    def failed_download(*args, **kwargs):
        raise RuntimeError("Yahoo Finance unavailable")

    monkeypatch.setattr(
        "data_loader._download_batch",
        failed_download,
    )
    monkeypatch.setattr(
        "data_loader.load_stock_data",
        lambda ticker, start, end, cache_dir: incomplete,
    )
    with tempfile.TemporaryDirectory() as cache_dir:
        incomplete.to_csv(os.path.join(cache_dir, "AAA.NS.csv"))

        histories, errors = load_stock_universe(
            ["AAA.NS"],
            start="2018-01-01",
            cache_dir=cache_dir,
            force_refresh=True,
        )

    assert "AAA.NS" not in histories
    assert "incomplete history" in errors["AAA.NS"]
    assert "requested from 2018-01-01" in errors["AAA.NS"]


def test_fast_linear_baseline_matches_standard_ols_predictions():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 5, 3))
    y = rng.normal(size=120)
    dataset = SimpleNamespace(X_train=X, y_train=y)
    reference = LinearRegression().fit(X.reshape(len(X), -1), y)
    optimized = fit_linear_regression(dataset)

    assert np.allclose(
        optimized.predict(X.reshape(len(X), -1)),
        reference.predict(X.reshape(len(X), -1)),
        rtol=1e-9,
        atol=1e-9,
    )


def test_t10_nifty50_stock_estimate_shape():
    result = estimate_stock("Sample Company", "SAMPLE.NS", RAW, window=WINDOW)
    assert result["Status"] == "Ready"
    assert result["Company"] == "Sample Company"
    assert result["Prediction date"] > result["Price date"]
    assert np.isfinite(result["Latest close (₹)"])
    assert np.isfinite(result["Next close estimate (₹)"])


def test_nifty50_daily_refresh_runs_once_after_market_close():
    assert not should_refresh_nifty50_daily(
        "2026-11-26 18:00", now="2026-11-27 16:59"
    )
    assert should_refresh_nifty50_daily(
        "2026-11-26 18:00", now="2026-11-27 17:00"
    )
    assert not should_refresh_nifty50_daily(
        "2026-11-27 17:00", now="2026-11-27 18:00"
    )


def test_stock_comparison_uses_common_dates_and_normalized_returns():
    dates = pd.date_range("2026-01-01", periods=3, freq="B")
    histories = {
        "AAA.NS": pd.DataFrame({"Close": [100, 110, 125]}, index=dates),
        "BBB.NS": pd.DataFrame({"Close": [50, 55, 60]}, index=dates),
    }

    performance, summary = build_stock_comparison(
        histories, ["AAA.NS", "BBB.NS"], period_sessions=2
    )

    assert performance.iloc[0].eq(0).all()
    assert np.isclose(performance.iloc[-1]["AAA.NS"], 25)
    assert np.isclose(performance.iloc[-1]["BBB.NS"], 20)
    assert summary["Latest date"].eq(dates[-1].date().isoformat()).all()


def test_technical_analysis_uses_deterministic_rules_for_buy_sell_and_hold():
    dates = pd.bdate_range("2025-01-01", periods=260)
    volume = np.full(260, 1000.0)
    volume[-1] = 3000
    rising = pd.DataFrame(
        {"Close": np.arange(100.0, 360.0), "Volume": volume},
        index=dates,
    )
    falling = pd.DataFrame(
        {"Close": np.arange(360.0, 100.0, -1), "Volume": volume},
        index=dates,
    )
    flat = pd.DataFrame(
        {"Close": np.full(260, 200.0), "Volume": np.full(260, 1000.0)},
        index=dates,
    )

    buy = analyze_stock(rising, lstm_predicted_close=370)
    sell = analyze_stock(falling, lstm_predicted_close=90)
    hold = analyze_stock(flat)

    assert buy["signal"] == "BUY"
    assert sell["signal"] == "SELL"
    assert hold["signal"] == "HOLD"
    assert buy["indicators"]["200-day moving average (₹)"] is not None
    assert buy["indicators"]["Bollinger upper (₹)"] is not None
    assert any(rule["indicator"] == "Trained LSTM" for rule in buy["rules"])
    assert "Not included" in next(
        rule["reason"] for rule in hold["rules"] if rule["indicator"] == "Trained LSTM"
    )
