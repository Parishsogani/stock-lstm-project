"""Download and cache historical OHLCV data."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import shutil
import tempfile
import time

import pandas as pd

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
CACHE_TTL_SECONDS = 6 * 60 * 60
RECENT_REFRESH_PERIOD = "5d"
YAHOO_TIMEOUT_SECONDS = 10
DOWNLOAD_BATCH_SIZE = 10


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
                progress=False, session=session, timeout=YAHOO_TIMEOUT_SECONDS,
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
            ticker, period="5d", auto_adjust=False, progress=False,
            session=session, timeout=YAHOO_TIMEOUT_SECONDS,
        )
    if df.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no recent price data for '{ticker}'. "
            "Check the ticker symbol and your internet connection."
        )
    return _normalize_stock_data(df)


def _extract_batch_history(batch, ticker, batch_tickers):
    if batch.empty:
        raise ValueError("Yahoo Finance returned no grouped data.")
    if isinstance(batch.columns, pd.MultiIndex):
        history = None
        for level in range(batch.columns.nlevels):
            if ticker in batch.columns.get_level_values(level):
                history = batch.xs(ticker, axis=1, level=level, drop_level=True)
                break
        if history is None:
            raise ValueError("Ticker was not present in the grouped response.")
    elif len(batch_tickers) == 1:
        history = batch
    else:
        raise ValueError("Yahoo Finance returned an unexpected column layout.")
    return _normalize_stock_data(history.copy())


def _download_batch(tickers, start=None, period=None):
    import yfinance as yf

    with _yahoo_session() as session:
        return yf.download(
            tickers,
            start=start,
            period=period,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            session=session,
            timeout=YAHOO_TIMEOUT_SECONDS,
        )


def _download_batches(tickers, start=None, period=None):
    """Download bounded ticker groups concurrently so one large request cannot stall refresh."""
    groups = [
        tickers[index:index + DOWNLOAD_BATCH_SIZE]
        for index in range(0, len(tickers), DOWNLOAD_BATCH_SIZE)
    ]
    with ThreadPoolExecutor(max_workers=min(5, len(groups))) as executor:
        futures = {
            executor.submit(_download_batch, group, start, period): group
            for group in groups
        }
        for future in as_completed(futures):
            group = futures[future]
            try:
                yield group, future.result(), None
            except Exception as err:
                yield group, pd.DataFrame(), str(err)


def load_stock_universe(tickers, start="2018-01-01", cache_dir="data", force_refresh=False):
    """Load cached histories and refresh only recent bars for existing symbols."""
    tickers = list(dict.fromkeys(tickers))
    os.makedirs(cache_dir, exist_ok=True)
    prices = {}
    errors = {}
    incomplete_cache = set()
    requested_start = pd.Timestamp(start)
    refresh_recent = []
    fetch_full = []
    now = time.time()
    for ticker in tickers:
        path = os.path.join(cache_dir, f"{ticker}.csv")
        cached = None
        if os.path.isfile(path):
            try:
                cached = _normalize_stock_data(
                    pd.read_csv(path, index_col=0, parse_dates=True)
                )
            except (OSError, ValueError, pd.errors.ParserError):
                cached = None

        if cached is None:
            fetch_full.append(ticker)
            continue

        cached = cached.loc[cached.index >= requested_start]
        if cached.empty:
            fetch_full.append(ticker)
            continue
        prices[ticker] = cached

        needs_backfill = cached.index.min() > requested_start + pd.Timedelta(days=7)
        is_stale = now - os.path.getmtime(path) >= CACHE_TTL_SECONDS
        if needs_backfill:
            incomplete_cache.add(ticker)
            fetch_full.append(ticker)
        elif force_refresh or is_stale:
            refresh_recent.append(ticker)

    if not refresh_recent and not fetch_full:
        return prices, errors

    for requested_tickers, period, batch_start in (
        (refresh_recent, RECENT_REFRESH_PERIOD, None),
        (fetch_full, None, start),
    ):
        if not requested_tickers:
            continue
        for batch_tickers, batch, batch_error in _download_batches(
            requested_tickers, start=batch_start, period=period
        ):
            failed_without_cache = []
            for ticker in batch_tickers:
                try:
                    history = _extract_batch_history(batch, ticker, batch_tickers)
                    history = history.loc[history.index >= requested_start]
                    if history.empty:
                        raise ValueError("No prices were returned in the requested date range.")
                    if ticker in prices:
                        history = pd.concat([prices[ticker], history])
                        history = history.loc[~history.index.duplicated(keep="last")].sort_index()
                    history.to_csv(os.path.join(cache_dir, f"{ticker}.csv"))
                    prices[ticker] = history
                except Exception as batch_err:
                    detail = str(batch_err) if not batch.empty else (
                        batch_error or "Yahoo Finance returned no grouped data."
                    )
                    if ticker not in prices or ticker in incomplete_cache:
                        errors[ticker] = detail
                        failed_without_cache.append(ticker)
                        if ticker in incomplete_cache:
                            prices.pop(ticker, None)
                    else:
                        errors[ticker] = (
                            f"Recent refresh failed; showing cached prices through "
                            f"{prices[ticker].index[-1].date()}: {detail}"
                        )

            if failed_without_cache:
                with ThreadPoolExecutor(max_workers=5) as executor:
                    futures = {
                        executor.submit(
                            load_stock_data, ticker, start, None, cache_dir
                        ): ticker
                        for ticker in failed_without_cache
                    }
                    for future in as_completed(futures):
                        ticker = futures[future]
                        try:
                            history = future.result()
                            if history.empty or history.index.min() > requested_start + pd.Timedelta(days=7):
                                first_date = (
                                    history.index.min().date()
                                    if not history.empty
                                    else "unavailable"
                                )
                                prices.pop(ticker, None)
                                errors[ticker] = (
                                    f"{errors[ticker]} Individual retry returned incomplete "
                                    f"history starting {first_date}; requested from "
                                    f"{requested_start.date()}."
                                )
                                continue
                            prices[ticker] = history.loc[history.index >= requested_start]
                            errors.pop(ticker, None)
                        except Exception as err:
                            errors[ticker] = (
                                f"{errors[ticker]} Individual retry failed: {err}"
                            )

    for ticker, history in list(prices.items()):
        prices[ticker] = history.loc[history.index >= requested_start]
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
