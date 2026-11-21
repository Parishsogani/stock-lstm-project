"""Chronological split, scaling (fit on train only) and sliding windows."""
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from features import FEATURES, TARGET


@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    close_idx: int
    dates_test: object
    prev_close_test: np.ndarray     # previous day's actual close for each test target (price units)
    actual_test: np.ndarray         # actual close for each test target (price units)


def make_windows(scaled, close_idx, window):
    """Sample i uses rows [i-window, i) and predicts the scaled close of row i."""
    X, y, tgt = [], [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i - window:i])
        y.append(scaled[i, close_idx])
        tgt.append(i)
    return np.array(X), np.array(y), np.array(tgt)


def inverse_close(scaled_close, scaler, close_idx):
    lo, hi = scaler.data_min_[close_idx], scaler.data_max_[close_idx]
    return np.asarray(scaled_close) * (hi - lo) + lo


def build_dataset(df, window=60, train_frac=0.8, val_frac=0.1):
    """df must already contain the FEATURES columns (see features.prepare_features)."""
    n = len(df)
    if n < window + 50:
        raise ValueError(f"Not enough rows ({n}) for window={window}.")
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    scaler = MinMaxScaler().fit(df.iloc[:train_end][FEATURES])   # train rows only -> no leakage
    scaled = scaler.transform(df[FEATURES])
    close_idx = FEATURES.index(TARGET)

    X, y, tgt = make_windows(scaled, close_idx, window)
    tr = tgt < train_end
    va = (tgt >= train_end) & (tgt < val_end)
    te = tgt >= val_end

    closes = df[TARGET].to_numpy()
    test_tgt = tgt[te]
    return Dataset(
        X[tr], y[tr], X[va], y[va], X[te], y[te],
        scaler, close_idx,
        df.index[test_tgt],
        closes[test_tgt - 1],
        closes[test_tgt],
    )
