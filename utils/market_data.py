"""
yfinance wrappers with rate-limit protection.
"""
import time
import io
from typing import Optional

from typing import Optional
import pandas as pd
import yfinance as yf
import requests

from utils.logger import get_logger

logger = get_logger(__name__)

_DELAY = 0.5   # seconds between individual ticker fetches


def fetch_ticker_info(ticker: str) -> dict:
    """Return yfinance .info dict; empty dict on failure."""
    try:
        t = yf.Ticker(ticker)
        return t.info or {}
    except Exception as e:
        logger.warning(f"[{ticker}] info fetch failed: {e}")
        return {}


def fetch_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Return OHLCV DataFrame; empty on failure."""
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, interval=interval)
        time.sleep(_DELAY)
        return df
    except Exception as e:
        logger.warning(f"[{ticker}] history fetch failed: {e}")
        return pd.DataFrame()


def bulk_download(tickers: list[str], period: str = "3mo") -> pd.DataFrame:
    """
    Bulk download close prices for a list of tickers.
    Returns a DataFrame with tickers as columns.
    """
    try:
        df = yf.download(
            tickers,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        return df
    except Exception as e:
        logger.warning(f"Bulk download failed: {e}")
        return pd.DataFrame()


def get_sp500_tickers() -> list[str]:
    """Scrape S&P 500 tickers from Wikipedia."""
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        logger.info(f"Fetched {len(tickers)} S&P 500 tickers from Wikipedia")
        return tickers
    except Exception as e:
        logger.warning(f"S&P 500 scrape failed: {e}")
        return []


def get_nasdaq100_tickers() -> list[str]:
    """Scrape NASDAQ 100 tickers from Wikipedia."""
    try:
        url = "https://en.wikipedia.org/wiki/Nasdaq-100"
        tables = pd.read_html(url)
        # Find the table that has 'Ticker' column
        for t in tables:
            if "Ticker" in t.columns:
                tickers = t["Ticker"].str.replace(".", "-", regex=False).tolist()
                logger.info(f"Fetched {len(tickers)} NASDAQ 100 tickers")
                return tickers
        return []
    except Exception as e:
        logger.warning(f"NASDAQ 100 scrape failed: {e}")
        return []


def get_calendar_data(ticker: str) -> dict:
    """Return earnings/dividend calendar for a ticker."""
    try:
        t = yf.Ticker(ticker)
        calendar = t.calendar
        if calendar is None:
            return {}
        # calendar can be a DataFrame or dict depending on version
        if isinstance(calendar, pd.DataFrame):
            return calendar.to_dict()
        return calendar
    except Exception:
        return {}
