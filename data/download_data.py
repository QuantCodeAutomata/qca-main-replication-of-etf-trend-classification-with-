"""
Data download module for ETF trend classification replication.

Downloads daily OHLCV + Adjusted Close data for ECH, EWZ, and IVV
using the Massive API (primary) with yfinance as fallback.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent
TICKERS = ["ECH", "EWZ", "IVV"]

# Two candidate date windows from the paper (paper is inconsistent)
DATE_WINDOWS = {
    "a": ("2009-12-12", "2020-01-01"),
    "b": ("2009-01-01", "2020-01-01"),
}
DEFAULT_WINDOW = "b"  # Use broader window for maximum data


def download_via_massive(
    ticker: str,
    start_date: str,
    end_date: str,
) -> Optional[pd.DataFrame]:
    """
    Download daily OHLCV data using the Massive API.

    Parameters
    ----------
    ticker : str
        ETF ticker symbol.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.

    Returns
    -------
    pd.DataFrame or None
        DataFrame with columns Open, High, Low, Close, Adj Close, Volume,
        indexed by date. Returns None if download fails.
    """
    try:
        from massive import RESTClient

        api_key = os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")
        if not api_key:
            logger.warning("MASSIVE_TOKEN not set; skipping Massive API download.")
            return None

        client = RESTClient(api_key=api_key)
        aggs = []
        for a in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=start_date,
            to=end_date,
            limit=50000,
        ):
            aggs.append(a)

        if not aggs:
            logger.warning(f"No data returned from Massive for {ticker}.")
            return None

        records = []
        for a in aggs:
            records.append(
                {
                    "Date": pd.to_datetime(a.timestamp, unit="ms"),
                    "Open": float(a.open),
                    "High": float(a.high),
                    "Low": float(a.low),
                    "Close": float(a.close),
                    "Adj Close": float(a.close),  # Massive doesn't provide adj close
                    "Volume": float(a.volume),
                }
            )

        df = pd.DataFrame(records).set_index("Date").sort_index()
        df.index = pd.DatetimeIndex(df.index.date)
        logger.info(f"Massive: downloaded {len(df)} rows for {ticker}.")
        return df

    except Exception as exc:
        logger.warning(f"Massive download failed for {ticker}: {exc}")
        return None


def download_via_yfinance(
    ticker: str,
    start_date: str,
    end_date: str,
) -> Optional[pd.DataFrame]:
    """
    Download daily OHLCV + Adjusted Close data using yfinance.

    Parameters
    ----------
    ticker : str
        ETF ticker symbol.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.

    Returns
    -------
    pd.DataFrame or None
        DataFrame with columns Open, High, Low, Close, Adj Close, Volume.
    """
    try:
        import yfinance as yf

        raw = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)
        if raw.empty:
            logger.warning(f"yfinance returned empty data for {ticker}.")
            return None

        # Flatten MultiIndex columns if present
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].copy()
        df.index = pd.DatetimeIndex(df.index.date)
        logger.info(f"yfinance: downloaded {len(df)} rows for {ticker}.")
        return df

    except Exception as exc:
        logger.warning(f"yfinance download failed for {ticker}: {exc}")
        return None


def download_etf_data(
    ticker: str,
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download and cache daily OHLCV data for an ETF.

    Tries Massive API first, falls back to yfinance.
    Caches result as parquet in the data directory.

    Parameters
    ----------
    ticker : str
        ETF ticker symbol (e.g., 'ECH', 'EWZ', 'IVV').
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    force_refresh : bool
        If True, re-download even if cached file exists.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns Open, High, Low, Close, Adj Close, Volume.

    Raises
    ------
    RuntimeError
        If all download methods fail.
    """
    cache_path = DATA_DIR / f"{ticker}_raw.parquet"

    if cache_path.exists() and not force_refresh:
        logger.info(f"Loading cached data for {ticker} from {cache_path}.")
        return pd.read_parquet(cache_path)

    logger.info(f"Downloading {ticker} from {start_date} to {end_date}...")

    df = download_via_massive(ticker, start_date, end_date)
    if df is None or df.empty:
        logger.info(f"Falling back to yfinance for {ticker}.")
        df = download_via_yfinance(ticker, start_date, end_date)

    if df is None or df.empty:
        raise RuntimeError(
            f"Failed to download data for {ticker} from both Massive and yfinance."
        )

    df.to_parquet(cache_path)
    logger.info(f"Saved {ticker} raw data to {cache_path} ({len(df)} rows).")
    return df


def download_all_etfs(
    window: str = DEFAULT_WINDOW,
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Download data for all three ETFs (ECH, EWZ, IVV).

    Parameters
    ----------
    window : str
        Date window key: 'a' (2009-12-12 to 2020-01-01) or
        'b' (2009-01-01 to 2020-01-01).
    force_refresh : bool
        If True, re-download even if cached files exist.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from ticker to raw OHLCV DataFrame.
    """
    if window not in DATE_WINDOWS:
        raise ValueError(f"window must be one of {list(DATE_WINDOWS.keys())}")

    start_date, end_date = DATE_WINDOWS[window]
    logger.info(f"Using date window '{window}': {start_date} to {end_date}")

    data = {}
    metadata = {"window": window, "start_date": start_date, "end_date": end_date, "tickers": {}}

    for ticker in TICKERS:
        df = download_etf_data(ticker, start_date, end_date, force_refresh=force_refresh)
        data[ticker] = df
        metadata["tickers"][ticker] = {
            "raw_rows": len(df),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
        }

    meta_path = DATA_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {meta_path}.")

    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = download_all_etfs(window=DEFAULT_WINDOW, force_refresh=False)
    for ticker, df in data.items():
        print(f"{ticker}: {len(df)} rows, {df.index.min()} to {df.index.max()}")
