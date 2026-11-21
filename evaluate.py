"""Metrics and plots."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_metrics(actual, pred, prev_close):
    actual, pred, prev_close = map(np.asarray, (actual, pred, prev_close))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    mape = float(np.mean(np.abs((actual - pred) / actual)) * 100)
    r2 = float(r2_score(actual, pred))
    true_dir = np.sign(actual - prev_close)
    pred_dir = np.sign(pred - prev_close)
    if np.all(pred_dir == 0):          # e.g. naive baseline: direction is undefined
        dir_acc = float("nan")
    else:
        dir_acc = float(np.mean(true_dir == pred_dir) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2, "Directional accuracy (%)": dir_acc}


def metrics_table(results):
    """results: {model_name: metrics_dict} -> DataFrame."""
    return pd.DataFrame(results).T.round(4)


def plot_history(df, train_end, val_end, path, title):
    plt.figure(figsize=(11, 4))
    plt.plot(df.index, df["Close"], lw=1)
    plt.axvline(df.index[train_end], color="g", ls="--", label="train | validation")
    plt.axvline(df.index[val_end], color="r", ls="--", label="validation | test")
    plt.title(f"{title} - closing price"); plt.xlabel("Date"); plt.ylabel("Price"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_loss(history, path, title):
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="validation loss")
    plt.title(f"{title} - LSTM loss"); plt.xlabel("Epoch"); plt.ylabel("MSE"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_prediction(dates, actual, preds, path, title):
    plt.figure(figsize=(11, 4.5))
    plt.plot(dates, actual, label="Actual", lw=1.5)
    for name, p in preds.items():
        plt.plot(dates, p, label=name, lw=1, alpha=0.85)
    plt.title(f"{title} - actual vs predicted (test set)")
    plt.xlabel("Date"); plt.ylabel("Price"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_errors(actual, pred, path, title):
    err = np.asarray(pred) - np.asarray(actual)
    plt.figure(figsize=(6, 4))
    plt.hist(err, bins=40)
    plt.title(f"{title} - LSTM prediction error"); plt.xlabel("Error (pred - actual)"); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
