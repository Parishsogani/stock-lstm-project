# NIFTY 50 Market Desk

A Streamlit financial analytics platform for daily NIFTY 50 constituent data. It combines the existing LSTM training pipeline with Linear Regression baselines, transparent technical indicators, comparisons, and an explainable rule-based signal.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app's collapsible sidebar contains the Dashboard, NIFTY 50 Stocks, Stock News, AI Prediction, Technical Analysis, AI Recommendations, Stock Comparison, Watchlist, Gainers & Losers, Sector Analysis, Model Performance, AI Assistant, and Settings workspaces. Search for a constituent in the top bar to focus the stock-specific pages. Use **Run 50-stock scan** on first launch, then **Refresh market data** to update the snapshot. Daily refresh is also checked after 5 PM India time when the app is opened or rerun.

The Dashboard includes an interactive NIFTY 50 treemap heatmap. Tile color reflects the latest available daily close-to-close move, sector filters narrow the view, and tile area uses Yahoo Finance market capitalization when available. Missing market-cap values use a median-size fallback (equal sizes if no caps are available); stocks without a usable price change remain visible as neutral tiles.

## Data, estimates, and signals

- Prices and volume come from Yahoo Finance daily OHLCV history, cached locally under `data/`. Values are daily closes, may be delayed, and are not intraday quotes.
- Market refresh reuses cached multi-year history and requests only Yahoo Finance's latest five daily bars for symbols that need refreshing. New symbols or missing historical ranges are fetched separately; if an update fails, the UI keeps cached data and identifies the failed refresh instead of waiting through repeated sequential full-history retries. Daily refreshes run in the background so the saved dashboard stays usable while Yahoo Finance responds.
- Stock News fetches publisher-sourced articles from Yahoo Finance for the selected NIFTY 50 company. FinBERT (`ProsusAI/finbert`) classifies actual headlines and summaries; the dashboard shows article dates/sources, overall class shares, and daily sentiment trends only for articles returned by Yahoo Finance. No sample or generated articles are substituted when the feed is empty. The model weights are downloaded and cached on first use. ProsusAI/FinBERT is licensed CC-BY-NC-SA-4.0; review its terms before commercial use.
- The NIFTY 50 batch snapshot uses the existing Linear Regression baseline for next-session estimates. These are labeled separately from LSTM output throughout the UI.
- The AI Prediction page shows 7-, 15-, or 30-trading-day forecasts only when a trained model artifact exists for that specific stock. Use **Train LSTM** to run the existing training pipeline and save the stock model. The model architecture and forecast algorithms are unchanged.
- Technical Analysis and AI Recommendations report RSI, MACD, 20/50/200-day moving averages, Bollinger Bands, volume, and—only if available—the trained LSTM estimate. BUY/SELL requires at least three votes and a two-vote margin; otherwise the result is HOLD. The indicator-by-indicator rule reasons are shown.
- Sector Analysis groups constituent daily changes into broad sectors. It reports equal-weight constituent aggregates, not official sector-index prices.
- The AI Assistant is deliberately local and data-bound. It answers from the selected NIFTY 50 snapshot and existing rule logic; it does not call an external generative service or invent prices.
- Predictions and technical signals are uncertain, are not personalized investment advice, and do not guarantee returns.

The stock universe is maintained in `nifty50.py`; sector groupings are in `market_sectors.py`. Download filtered results, the full snapshot, watchlist data, and available stock forecasts as CSV from the app.

## Train and evaluate

```powershell
python train.py --ticker RELIANCE.NS --start 2012-01-01 --epochs 100
```

Training writes holdout metrics, actual-versus-predicted values, loss figures, a CSV of training/validation loss, and saved model/scaler metadata under `outputs/` and `models/`.

Other options include `--csv file.csv --name NAME` for local data, `--window 90`, or `--demo --baselines-only` for a synthetic pipeline test. Synthetic demo data is never used by the market dashboard.

## Tests

```powershell
pytest tests/
```

The chronological train/validation/test split and training-only scaler fitting are retained to avoid look-ahead leakage.
