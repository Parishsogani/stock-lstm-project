"""End-to-end training and evaluation.

Usage:
    python train.py --ticker RELIANCE.NS --start 2012-01-01 --epochs 100
    python train.py --csv my_prices.csv --name MYSTOCK
    python train.py --demo --baselines-only      # synthetic data, no TensorFlow needed
"""
import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import joblib

from data_loader import load_stock_data, load_from_csv
from features import prepare_features, FEATURES
from preprocess import build_dataset, inverse_close
from evaluate import (compute_metrics, metrics_table, plot_history, plot_loss,
                      plot_prediction, plot_errors)
import model as M

SEED = 42


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def synthetic_prices(n=2500, seed=SEED):
    """Random-walk OHLCV data for demos/tests only - NOT real market data."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.bdate_range("2015-01-01", periods=n, name="Date")
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def run(ticker="RELIANCE.NS", start="2012-01-01", window=60, epochs=100,
        csv=None, demo=False, baselines_only=False, name=None,
        model_dir="models", out_dir="outputs", verbose=1):
    set_seeds()
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    name = name or ("DEMO" if demo else ticker)

    raw = synthetic_prices() if demo else (load_from_csv(csv) if csv else load_stock_data(ticker, start))
    df = prepare_features(raw)
    ds = build_dataset(df, window=window)
    n = len(df)
    print(f"{name}: {n} rows | train {len(ds.X_train)} | val {len(ds.X_val)} | test {len(ds.X_test)}")

    plot_history(df, int(n * 0.8), int(n * 0.9), f"{out_dir}/{name}_history.png", name)

    results, preds = {}, {}
    to_price = lambda s: inverse_close(s, ds.scaler, ds.close_idx)

    # 1) Naive persistence baseline
    preds["Naive (previous close)"] = ds.prev_close_test
    # 2) Linear Regression baseline
    lin = M.fit_linear_regression(ds)
    preds["Linear Regression"] = to_price(M.predict_linear(lin, ds.X_test))

    history = None
    if not baselines_only:
        rnn = M.build_simple_rnn(window, len(FEATURES))
        M.fit_model(rnn, ds, epochs=epochs, verbose=verbose)
        preds["Simple RNN"] = to_price(rnn.predict(ds.X_test, verbose=0).ravel())

        lstm = M.build_lstm(window, len(FEATURES))
        history = M.fit_model(lstm, ds, epochs=epochs, verbose=verbose)
        preds["Stacked LSTM"] = to_price(lstm.predict(ds.X_test, verbose=0).ravel())

        lstm.save(f"{model_dir}/{name}_lstm.keras")
        plot_loss(history, f"{out_dir}/{name}_loss.png", name)
        if history is not None and {"loss", "val_loss"}.issubset(history.history):
            loss_data = pd.DataFrame({
                "epoch": np.arange(1, len(history.history["loss"]) + 1),
                "loss": history.history["loss"],
                "val_loss": history.history["val_loss"],
            })
            loss_data.to_csv(f"{out_dir}/{name}_loss.csv", index=False)
        plot_errors(ds.actual_test, preds["Stacked LSTM"], f"{out_dir}/{name}_errors.png", name)

    for k, p in preds.items():
        results[k] = compute_metrics(ds.actual_test, p, ds.prev_close_test)

    table = metrics_table(results)
    table.to_csv(f"{out_dir}/{name}_metrics.csv")
    pd.DataFrame({"Actual": ds.actual_test, **preds}, index=ds.dates_test).to_csv(
        f"{out_dir}/{name}_test_predictions.csv")
    plot_prediction(ds.dates_test, ds.actual_test, preds, f"{out_dir}/{name}_prediction.png", name)

    joblib.dump(ds.scaler, f"{model_dir}/{name}_scaler.pkl")
    with open(f"{model_dir}/{name}_meta.json", "w") as f:
        json.dump({"ticker": ticker, "window": window, "features": FEATURES,
                   "rows": n, "last_date": str(df.index[-1].date())}, f, indent=2)

    print("\nTest-set metrics:\n", table.to_string())
    return {"table": table, "preds": preds, "ds": ds, "raw": raw, "history": history, "name": name}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="RELIANCE.NS")
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--csv", default=None, help="use a local CSV instead of downloading")
    ap.add_argument("--name", default=None, help="name used for output files")
    ap.add_argument("--demo", action="store_true", help="synthetic data (pipeline test only)")
    ap.add_argument("--baselines-only", action="store_true", help="skip neural networks")
    a = ap.parse_args()
    run(a.ticker, a.start, a.window, a.epochs, a.csv, a.demo, a.baselines_only, a.name)
