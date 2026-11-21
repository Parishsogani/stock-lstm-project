"""Download and cache historical OHLCV data."""
from contextlib import contextmanager
import os
import shutil
import tempfile
import time

import pandas as pd

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@contextmanager
def _yahoo_session():
    """Provide an ASCII-path CA bundle for curl_cffi on Windows Unicode paths."""
    import certifi

    ca_bundle = certifi.where()
    custom_bundle = any(
        os.environ.get(name)
        for name in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE")
    )
    if ca_bundle.isascii() or custom_bundle:
        yield None
        return

    temp_root = tempfile.gettempdir()
    if not temp_root.isascii():
        raise RuntimeError("Yahoo Finance SSL setup requires an ASCII temporary-folder path.")

    with tempfile.TemporaryDirectory(prefix="stock-lstm-") as temp_dir:
        ascii_bundle = os.path.join(temp_dir, "cacert.pem")
        shutil.copyfile(ca_bundle, ascii_bundle)
        from curl_cffi.requests import Session

        session = Session(impersonate="chrome", verify=ascii_bundle)
        try:
            yield session
        finally:
            session.close()


def _normalize_stock_data(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    missing = [column for column in COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Stock data is missing columns {missing}.")
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    df.index.name = "Date"
    if df.empty:
        raise ValueError("No valid daily stock prices were returned.")
    return df


def load_stock_data(ticker, start="2012-01-01", end=None, cache_dir="data"):
    """Download historical daily data, falling back to a valid cached CSV."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{ticker}.csv")
    try:
        import yfinance as yf

        with _yahoo_session() as session:
            df = yf.download(
                ticker, start=start, end=end, auto_adjust=False,
                progress=False, session=session,
            )
        if df.empty:
            raise ValueError(f"No data returned for ticker '{ticker}'.")
        df = _normalize_stock_data(df)
        df.to_csv(path)
        return df
    except Exception as err:
        if os.path.exists(path):
            try:
                cached = _normalize_stock_data(pd.read_csv(path, index_col=0, parse_dates=True))
            except Exception as cache_err:
                raise RuntimeError(
                    f"Could not download '{ticker}' and its cached data is invalid: {cache_err}"
                ) from err
            print(f"[warn] download failed ({err}); using cached file {path}")
            return cached
        raise RuntimeError(
            f"Could not download '{ticker}' and no cached file exists: {err}"
        ) from err


def load_latest_stock_data(ticker):
    """Fetch recent, unadjusted daily OHLCV prices for the displayed market close."""
    import yfinance as yf

    with _yahoo_session() as session:
        df = yf.download(
            ticker, period="5d", auto_adjust=False, progress=False, session=session,
        )
    if df.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no recent price data for '{ticker}'. "
            "Check the ticker symbol and your internet connection."
        )
    return _normalize_stock_data(df)


def load_stock_universe(tickers, start="2018-01-01", cache_dir="data", force_refresh=False):
    """Download multiple Yahoo histories together; retry missing symbols individually."""
    tickers = list(dict.fromkeys(tickers))
    os.makedirs(cache_dir, exist_ok=True)
    prices = {}
    errors = {}
    requested_start = pd.Timestamp(start)
    if not force_refresh:
        for ticker in tickers:
            path = os.path.join(cache_dir, f"{ticker}.csv")
            if not os.path.isfile(path) or time.time() - os.path.getmtime(path) > 6 * 60 * 60:
                continue
            try:
                cached = _normalize_stock_data(
                    pd.read_csv(path, index_col=0, parse_dates=True)
                )
                if cached.index.min() > requested_start:
                    continue
                cached = cached.loc[cached.index >= requested_start]
                if not cached.empty:
                    prices[ticker] = cached
            except Exception:
                continue
    pending = [ticker for ticker in tickers if ticker not in prices]
    if not pending:
        return prices, errors

    batch = pd.DataFrame()
    try:
        import yfinance as yf

        with _yahoo_session() as session:
            batch = yf.download(
                pending,
                start=start,
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                session=session,
            )
    except Exception as err:
        batch_error = str(err)
    else:
        batch_error = "Yahoo Finance returned no grouped data."

    for ticker in pending:
        try:
            if batch.empty:
                raise ValueError(batch_error)
            if isinstance(batch.columns, pd.MultiIndex):
                history = None
                for level in range(batch.columns.nlevels):
                    if ticker in batch.columns.get_level_values(level):
                        history = batch.xs(ticker, axis=1, level=level, drop_level=True)
                        break
                if history is None:
                    raise ValueError("Ticker was not present in the grouped response.")
            elif len(pending) == 1:
                history = batch
            else:
                raise ValueError("Yahoo Finance returned an unexpected column layout.")
            history = _normalize_stock_data(history.copy())
            history.to_csv(os.path.join(cache_dir, f"{ticker}.csv"))
            prices[ticker] = history
        except Exception as batch_err:
            try:
                prices[ticker] = load_stock_data(ticker, start=start, cache_dir=cache_dir)
            except Exception as individual_err:
                errors[ticker] = f"{batch_err} Individual retry failed: {individual_err}"
    return prices, errors


def load_from_csv(path):
    """Load a price CSV; tolerate extra header rows and different column cases."""
    df = pd.read_csv(path)
    df.columns = [str(column).strip().title() for column in df.columns]
    date_col = next(
        (column for column in df.columns if column in ("Date", "Datetime", "Timestamp", "Price")),
        df.columns[0],
    )
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)
    return _normalize_stock_data(df)
