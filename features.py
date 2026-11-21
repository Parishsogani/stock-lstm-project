"""Technical-indicator feature engineering (pandas only)."""
import numpy as np
import pandas as pd

FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_20", "SMA_50", "EMA_20", "RSI_14", "MACD", "MACD_signal", "BB_width",
]
TARGET = "Close"


def add_indicators(df):
    """Return a copy of df with the 12 model features plus the daily return."""
    df = df.copy()
    close = df["Close"]

    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI_14"] = (100 - 100 / (1 + rs)).fillna(100.0)    # loss == 0 -> RSI 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    sma20 = df["SMA_20"]
    std20 = close.rolling(20).std()
    df["BB_width"] = (4 * std20) / sma20                    # (upper - lower) / middle

    df["Return"] = close.pct_change()
    return df


def prepare_features(df):
    """Add indicators and drop the warm-up rows that contain NaN."""
    out = add_indicators(df).dropna(subset=FEATURES + ["Return"])
    return out
