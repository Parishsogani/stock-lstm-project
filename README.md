# AI-Based Stock Price Prediction Using LSTM

Next-day closing-price prediction with a stacked LSTM, compared with Naive, Linear Regression and Simple RNN baselines, plus a Streamlit app.

## Setup
```
pip install -r requirements.txt
```

## Train and evaluate
```
python train.py --ticker RELIANCE.NS --start 2012-01-01 --epochs 100
```
Outputs: `outputs/<ticker>_metrics.csv`, figures (`_history`, `_loss`, `_prediction`, `_errors`), saved model and scaler in `models/`.

Other options: `--csv file.csv --name NAME` (local data), `--window 90`, `--demo --baselines-only` (synthetic data, quick pipeline check, no TensorFlow needed).

## Web app
```
streamlit run app.py
```
Use **Get latest actual price** to load the latest available daily close from Yahoo Finance (not an intraday quote), **Quick next-day prediction** for a fast Linear Regression baseline, or **Train LSTM model** for neural-network estimates. **Try offline demo** displays a clearly labeled synthetic example without market data.
Choose **NIFTY 50 screener** in the sidebar to calculate next-session Linear Regression estimates for the 50 listed constituents in one batch. Its workspaces include a market overview with breadth and projected-move charts, a stock explorer, a searchable/rankable screener, and a session watchlist. Select a screener row to view that stock's actual close, model estimate, candlestick chart, volume, 20/50-day averages, RSI and 52-week high; its chart history can be loaded on demand. Export filtered results, all constituents or the watchlist as CSV. Recent history is cached for six hours, results persist between app sessions, and **Refresh cached prices** forces a new download. Constituents may change at official index rebalances; the symbol list is maintained in `nifty50.py`.

## Tests
```
pytest tests/
```

## Notes
- Data: Yahoo Finance via `yfinance` (cached to `data/`). Internet is needed for the first download.
- The scaler is fitted on training rows only and the split is chronological, to avoid look-ahead leakage.
- For academic use only. Not financial advice.
