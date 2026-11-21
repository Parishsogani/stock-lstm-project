import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import prepare_features, FEATURES
from preprocess import build_dataset, inverse_close
from train import synthetic_prices
from forecast import forecast_next_day_linear, forecast_next_days
from nifty50 import NIFTY50_STOCKS, estimate_stock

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


def test_t10_nifty50_stock_estimate_shape():
    result = estimate_stock("Sample Company", "SAMPLE.NS", RAW, window=WINDOW)
    assert result["Status"] == "Ready"
    assert result["Company"] == "Sample Company"
    assert result["Prediction date"] > result["Price date"]
    assert np.isfinite(result["Latest close (₹)"])
    assert np.isfinite(result["Next close estimate (₹)"])
