"""Recursive multi-day forecast."""
import numpy as np
import pandas as pd
from features import FEATURES, prepare_features
from model import predict_linear
from preprocess import inverse_close

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def forecast_next_day_linear(model, scaler, raw_df, window=60):
    """Predict the next close with the linear-regression baseline."""
    feat = prepare_features(raw_df[OHLCV])
    if len(feat) < window:
        raise ValueError("Not enough history to build a prediction window.")

    x = scaler.transform(feat[FEATURES].tail(window))[np.newaxis]
    close_idx = FEATURES.index("Close")
    scaled_close = float(predict_linear(model, x).ravel()[0])
    price = float(inverse_close(scaled_close, scaler, close_idx))
    next_date = pd.bdate_range(raw_df.index[-1] + pd.Timedelta(days=1), periods=1)[0]
    return pd.DataFrame({"Predicted_Close": [price]}, index=pd.DatetimeIndex([next_date], name="Date"))


def forecast_next_days(model, scaler, raw_df, n_days=5, window=60):
    """Predict n_days ahead. Each predicted close is appended to the history
    (O/H/L = predicted close, Volume = last known volume), indicators are
    recomputed, and the process repeats. Errors accumulate with horizon."""
    close_idx = FEATURES.index("Close")
    df = raw_df[OHLCV].copy()
    last_volume = float(df["Volume"].iloc[-1])
    rows = []
    for _ in range(n_days):
        feat = prepare_features(df)
        if len(feat) < window:
            raise ValueError("Not enough history to build a prediction window.")
        x = scaler.transform(feat[FEATURES].tail(window))[np.newaxis]
        p_scaled = float(np.asarray(model.predict(x, verbose=0)).ravel()[0])
        price = float(inverse_close(p_scaled, scaler, close_idx))
        next_date = pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), periods=1)[0]
        df.loc[next_date] = [price, price, price, price, last_volume]
        rows.append((next_date, price))
    return pd.DataFrame(rows, columns=["Date", "Predicted_Close"]).set_index("Date")
