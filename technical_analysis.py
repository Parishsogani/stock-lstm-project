"""Transparent technical-indicator rules for daily stock data."""
import numpy as np
import pandas as pd


MIN_SIGNAL_VOTES = 3
MIN_SIGNAL_MARGIN = 2
LSTM_NEUTRAL_BAND_PERCENT = 0.5


def _last_finite(series):
    if series.empty:
        return None
    value = series.iloc[-1]
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def analyze_stock(raw_prices, lstm_predicted_close=None):
    """Calculate indicator values and a deterministic BUY/SELL/HOLD signal."""
    if not isinstance(raw_prices, pd.DataFrame) or raw_prices.empty:
        raise ValueError("Provide non-empty daily price history.")
    if "Close" not in raw_prices or "Volume" not in raw_prices:
        raise ValueError("Daily history must include Close and Volume columns.")

    data = raw_prices[["Close", "Volume"]].copy()
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
    data = data.dropna(subset=["Close"]).sort_index()
    data = data.loc[data["Close"] > 0]
    if data.empty:
        raise ValueError("Daily history contains no valid positive closing prices.")

    close = data["Close"]
    volume = data["Volume"].where(data["Volume"] >= 0)
    daily_change = close.pct_change() * 100

    delta = close.diff()
    average_gain = delta.clip(lower=0).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    average_loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    relative_strength = average_gain.div(average_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + relative_strength))
    no_losses = average_loss.eq(0) & average_gain.gt(0)
    no_movement = average_loss.eq(0) & average_gain.eq(0)
    rsi = rsi.mask(no_losses, 100).mask(no_movement, 50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_histogram = macd - macd_signal

    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    bb_middle = sma20
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_middle + 2 * bb_std
    bb_lower = bb_middle - 2 * bb_std
    average_volume20 = volume.rolling(20, min_periods=20).mean()

    latest_close = float(close.iloc[-1])
    latest_volume = _last_finite(volume)
    latest_average_volume = _last_finite(average_volume20)
    latest_rsi = _last_finite(rsi)
    latest_macd = _last_finite(macd)
    latest_macd_signal = _last_finite(macd_signal)
    latest_macd_histogram = _last_finite(macd_histogram)
    latest_sma20 = _last_finite(sma20)
    latest_sma50 = _last_finite(sma50)
    latest_sma200 = _last_finite(sma200)
    latest_bb_middle = _last_finite(bb_middle)
    latest_bb_upper = _last_finite(bb_upper)
    latest_bb_lower = _last_finite(bb_lower)
    latest_daily_change = _last_finite(daily_change)

    volume_ratio = (
        latest_volume / latest_average_volume
        if latest_volume is not None
        and latest_average_volume is not None
        and latest_average_volume > 0
        else None
    )

    predicted_close = None
    predicted_change = None
    if lstm_predicted_close is not None:
        try:
            predicted_close = float(lstm_predicted_close)
        except (TypeError, ValueError) as err:
            raise ValueError("LSTM forecast must be a finite positive price.") from err
        if not np.isfinite(predicted_close) or predicted_close <= 0:
            raise ValueError("LSTM forecast must be a finite positive price.")
        predicted_change = (predicted_close / latest_close - 1) * 100

    rules = []

    def add_rule(indicator, vote, reason):
        rules.append({"indicator": indicator, "vote": vote, "reason": reason})

    if latest_rsi is None:
        add_rule("RSI (14)", None, "Unavailable: at least 15 valid closes are needed.")
    elif latest_rsi <= 30:
        add_rule("RSI (14)", "BUY", f"{latest_rsi:.1f} is at or below 30 (oversold rule).")
    elif latest_rsi >= 70:
        add_rule("RSI (14)", "SELL", f"{latest_rsi:.1f} is at or above 70 (overbought rule).")
    else:
        add_rule("RSI (14)", "HOLD", f"{latest_rsi:.1f} is between the 30 and 70 thresholds.")

    if latest_macd is None or latest_macd_signal is None:
        add_rule("MACD", None, "Unavailable: MACD values could not be calculated.")
    elif latest_macd > latest_macd_signal:
        add_rule(
            "MACD",
            "BUY",
            f"MACD ({latest_macd:.2f}) is above its signal line ({latest_macd_signal:.2f}).",
        )
    elif latest_macd < latest_macd_signal:
        add_rule(
            "MACD",
            "SELL",
            f"MACD ({latest_macd:.2f}) is below its signal line ({latest_macd_signal:.2f}).",
        )
    else:
        add_rule("MACD", "HOLD", "MACD is equal to its signal line.")

    if latest_sma20 is None or latest_sma50 is None:
        add_rule("20/50-day trend", None, "Unavailable: at least 50 valid closes are needed.")
    elif latest_close > latest_sma20 > latest_sma50:
        add_rule(
            "20/50-day trend",
            "BUY",
            "Close is above the 20-day average, which is above the 50-day average.",
        )
    elif latest_close < latest_sma20 < latest_sma50:
        add_rule(
            "20/50-day trend",
            "SELL",
            "Close is below the 20-day average, which is below the 50-day average.",
        )
    else:
        add_rule(
            "20/50-day trend",
            "HOLD",
            "Close and 20/50-day averages are not in a fully aligned trend.",
        )

    if latest_sma200 is None:
        add_rule("200-day trend", None, "Unavailable: at least 200 valid closes are needed.")
    elif latest_close > latest_sma200:
        add_rule(
            "200-day trend",
            "BUY",
            f"Close (₹{latest_close:,.2f}) is above the 200-day average (₹{latest_sma200:,.2f}).",
        )
    elif latest_close < latest_sma200:
        add_rule(
            "200-day trend",
            "SELL",
            f"Close (₹{latest_close:,.2f}) is below the 200-day average (₹{latest_sma200:,.2f}).",
        )
    else:
        add_rule("200-day trend", "HOLD", "Close is equal to the 200-day average.")

    if latest_bb_lower is None or latest_bb_upper is None:
        add_rule("Bollinger Bands (20, 2)", None, "Unavailable: at least 20 valid closes are needed.")
    elif latest_close <= latest_bb_lower:
        add_rule(
            "Bollinger Bands (20, 2)",
            "BUY",
            "Close is at or below the lower band.",
        )
    elif latest_close >= latest_bb_upper:
        add_rule(
            "Bollinger Bands (20, 2)",
            "SELL",
            "Close is at or above the upper band.",
        )
    else:
        add_rule(
            "Bollinger Bands (20, 2)",
            "HOLD",
            "Close is between the lower and upper bands.",
        )

    if volume_ratio is None or latest_daily_change is None:
        add_rule("Volume confirmation", None, "Unavailable: current and 20-day volume data are required.")
    elif volume_ratio < 1.2:
        add_rule(
            "Volume confirmation",
            "HOLD",
            f"Volume is {volume_ratio:.2f}× its 20-day average; the confirmation threshold is 1.20×.",
        )
    elif latest_daily_change >= 0.25:
        add_rule(
            "Volume confirmation",
            "BUY",
            f"Volume is {volume_ratio:.2f}× its 20-day average with a positive daily move.",
        )
    elif latest_daily_change <= -0.25:
        add_rule(
            "Volume confirmation",
            "SELL",
            f"Volume is {volume_ratio:.2f}× its 20-day average with a negative daily move.",
        )
    else:
        add_rule(
            "Volume confirmation",
            "HOLD",
            f"Volume is elevated ({volume_ratio:.2f}×), but the daily move is under 0.25%.",
        )

    if predicted_change is None:
        add_rule("Trained LSTM", None, "Not included: no compatible trained LSTM forecast is available.")
    elif predicted_change >= LSTM_NEUTRAL_BAND_PERCENT:
        add_rule(
            "Trained LSTM",
            "BUY",
            f"Model estimate is {predicted_change:+.2f}% versus the latest close.",
        )
    elif predicted_change <= -LSTM_NEUTRAL_BAND_PERCENT:
        add_rule(
            "Trained LSTM",
            "SELL",
            f"Model estimate is {predicted_change:+.2f}% versus the latest close.",
        )
    else:
        add_rule(
            "Trained LSTM",
            "HOLD",
            f"Model estimate ({predicted_change:+.2f}%) is within the ±{LSTM_NEUTRAL_BAND_PERCENT:.1f}% neutral band.",
        )

    buy_votes = sum(rule["vote"] == "BUY" for rule in rules)
    sell_votes = sum(rule["vote"] == "SELL" for rule in rules)
    if buy_votes >= MIN_SIGNAL_VOTES and buy_votes - sell_votes >= MIN_SIGNAL_MARGIN:
        signal = "BUY"
    elif sell_votes >= MIN_SIGNAL_VOTES and sell_votes - buy_votes >= MIN_SIGNAL_MARGIN:
        signal = "SELL"
    else:
        signal = "HOLD"

    indicators = {
        "Latest close (₹)": latest_close,
        "RSI (14)": latest_rsi,
        "MACD": latest_macd,
        "MACD signal": latest_macd_signal,
        "MACD histogram": latest_macd_histogram,
        "20-day moving average (₹)": latest_sma20,
        "50-day moving average (₹)": latest_sma50,
        "200-day moving average (₹)": latest_sma200,
        "Bollinger lower (₹)": latest_bb_lower,
        "Bollinger middle (₹)": latest_bb_middle,
        "Bollinger upper (₹)": latest_bb_upper,
        "Trading volume": latest_volume,
        "20-day average volume": latest_average_volume,
        "Volume / 20-day average": volume_ratio,
        "LSTM estimated next close (₹)": predicted_close,
        "LSTM estimated move (%)": predicted_change,
    }
    return {
        "signal": signal,
        "buy_votes": buy_votes,
        "sell_votes": sell_votes,
        "price_date": close.index[-1],
        "indicators": indicators,
        "rules": rules,
    }
