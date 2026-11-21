"""NIFTY 50 constituents and lightweight next-close estimates."""
import model
import numpy as np
import pandas as pd
from features import FEATURES, prepare_features
from preprocess import build_dataset, inverse_close

NIFTY50_STOCKS = (
    ("Adani Enterprises", "ADANIENT.NS"),
    ("Adani Ports", "ADANIPORTS.NS"),
    ("Apollo Hospitals", "APOLLOHOSP.NS"),
    ("Asian Paints", "ASIANPAINT.NS"),
    ("Axis Bank", "AXISBANK.NS"),
    ("Bajaj Auto", "BAJAJ-AUTO.NS"),
    ("Bajaj Finance", "BAJFINANCE.NS"),
    ("Bajaj Finserv", "BAJAJFINSV.NS"),
    ("Bharat Electronics", "BEL.NS"),
    ("Bharti Airtel", "BHARTIARTL.NS"),
    ("BSE", "BSE.NS"),
    ("Cipla", "CIPLA.NS"),
    ("Coal India", "COALINDIA.NS"),
    ("Dr. Reddy's Laboratories", "DRREDDY.NS"),
    ("Eicher Motors", "EICHERMOT.NS"),
    ("Eternal", "ETERNAL.NS"),
    ("Grasim Industries", "GRASIM.NS"),
    ("HCLTech", "HCLTECH.NS"),
    ("HDFC Bank", "HDFCBANK.NS"),
    ("HDFC Life", "HDFCLIFE.NS"),
    ("Hindalco Industries", "HINDALCO.NS"),
    ("Hindustan Unilever", "HINDUNILVR.NS"),
    ("ICICI Bank", "ICICIBANK.NS"),
    ("IndiGo", "INDIGO.NS"),
    ("Infosys", "INFY.NS"),
    ("ITC", "ITC.NS"),
    ("Jio Financial Services", "JIOFIN.NS"),
    ("JSW Steel", "JSWSTEEL.NS"),
    ("Kotak Mahindra Bank", "KOTAKBANK.NS"),
    ("Larsen & Toubro", "LT.NS"),
    ("Mahindra & Mahindra", "M&M.NS"),
    ("Maruti Suzuki", "MARUTI.NS"),
    ("Max Healthcare", "MAXHEALTH.NS"),
    ("Nestle India", "NESTLEIND.NS"),
    ("NTPC", "NTPC.NS"),
    ("ONGC", "ONGC.NS"),
    ("Power Grid", "POWERGRID.NS"),
    ("Reliance Industries", "RELIANCE.NS"),
    ("SBI Life Insurance", "SBILIFE.NS"),
    ("Shriram Finance", "SHRIRAMFIN.NS"),
    ("State Bank of India", "SBIN.NS"),
    ("Sun Pharma", "SUNPHARMA.NS"),
    ("Tata Consultancy Services", "TCS.NS"),
    ("Tata Consumer Products", "TATACONSUM.NS"),
    ("Tata Motors Passenger Vehicles", "TMPV.NS"),
    ("Tata Steel", "TATASTEEL.NS"),
    ("Tech Mahindra", "TECHM.NS"),
    ("Titan Company", "TITAN.NS"),
    ("Trent", "TRENT.NS"),
    ("UltraTech Cement", "ULTRACEMCO.NS"),
)


def estimate_stock(company, ticker, raw_prices, window=60):
    """Return actual-close context and a Linear Regression next-close estimate."""
    features = prepare_features(raw_prices)
    dataset = build_dataset(features, window=window)
    regressor = model.fit_linear_regression(dataset)
    latest_features = dataset.scaler.transform(features[FEATURES].tail(window))
    scaled_close = float(
        model.predict_linear(regressor, latest_features[np.newaxis]).ravel()[0]
    )
    close_index = FEATURES.index("Close")
    next_close = float(inverse_close(scaled_close, dataset.scaler, close_index))

    latest_close = float(raw_prices["Close"].iloc[-1])
    previous_close = float(raw_prices["Close"].iloc[-2]) if len(raw_prices) > 1 else None
    daily_change = (
        (latest_close - previous_close) / previous_close * 100
        if previous_close
        else None
    )
    estimated_change = (next_close - latest_close) / latest_close * 100
    prediction_date = pd.bdate_range(
        raw_prices.index[-1] + pd.Timedelta(days=1), periods=1
    )[0].date().isoformat()
    if next_close > latest_close:
        direction = "Higher"
    elif next_close < latest_close:
        direction = "Lower"
    else:
        direction = "Flat"

    return {
        "Company": company,
        "Ticker": ticker,
        "Price date": raw_prices.index[-1].date().isoformat(),
        "Prediction date": prediction_date,
        "Latest close (₹)": latest_close,
        "Daily change (%)": daily_change,
        "Next close estimate (₹)": next_close,
        "Estimated change (%)": estimated_change,
        "Model direction": direction,
        "Status": "Ready",
    }
