"""
Agent 1: Universe Scanner
Pulls S&P 500 + NASDAQ 100, filters by market cap / volume / price,
ranks survivors by momentum pre-score + Relative Strength (RS) rating,
and boosts stocks in the top-3 performing sectors (sector rotation).

Ranking formula (from bulk 1y price download — no per-ticker API calls):
  momentum_score = (
      0.30 * price_vs_52w_low_pct     # how far above 52-week low
      0.25 * volume_surge_ratio        # recent volume vs 20-day avg
      0.25 * rsi_score                 # RSI in sweet spot (40-65)
      0.20 * price_momentum_20d        # 20-day price return
  )

RS rating = 12-month return percentile within universe (0-100).
Sector rotation = +SECTOR_BOOST_FACTOR bonus for stocks in top-3 sector ETFs.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from config import (
    MIN_MARKET_CAP, MIN_AVG_VOLUME, MIN_PRICE, MAX_PRICE, UNIVERSE_SCAN_LIMIT,
    MIN_RS_RATING, TOP_SECTORS_COUNT, SECTOR_BOOST_FACTOR, SECTOR_LOOKBACK_DAYS,
    SECTOR_ETFS,
)
from utils.market_data import get_sp500_tickers, get_nasdaq100_tickers
from utils.logger import get_logger

logger = get_logger(__name__)

# Fetch info for up to this many ranked candidates to find UNIVERSE_SCAN_LIMIT passers
_INFO_FETCH_CAP = UNIVERSE_SCAN_LIMIT * 3   # e.g. 120 to find 40 passers

# Module-level RS rating cache (populated during run())
_rs_ratings: dict[str, float] = {}


def get_rs_rating(ticker: str) -> float:
    """Return the most recently computed RS rating for ticker (0-100). Default 50."""
    return _rs_ratings.get(ticker, 50.0)


# ─── Hard filters (need yfinance .info) ─────────────────────────────────────

def _passes_filters(info: dict) -> bool:
    market_cap    = info.get("marketCap", 0) or 0
    avg_volume    = info.get("averageVolume", 0) or 0
    current_price = (
        info.get("currentPrice")
        or info.get("regularMarketPrice")
        or 0
    )
    return (
        market_cap    >= MIN_MARKET_CAP
        and avg_volume >= MIN_AVG_VOLUME
        and MIN_PRICE  <= current_price <= MAX_PRICE
    )


# ─── Relative Strength ratings ───────────────────────────────────────────────

def _compute_rs_ratings(tickers: list[str], raw: pd.DataFrame) -> dict[str, float]:
    """
    Compute 12-month return percentile (RS rating 0-100) for each ticker.
    Skip-last-week: use close[-6] as the end point to avoid short-term reversal.
    """
    returns: dict[str, float] = {}

    for ticker in tickers:
        try:
            if len(tickers) == 1:
                close = raw["Close"].dropna()
            else:
                close = raw["Close"][ticker].dropna()

            if len(close) < 126:     # Need at least 6 months
                continue

            # Skip last 5 trading days (reversal-avoidance)
            end_close   = float(close.iloc[-6]) if len(close) > 10 else float(close.iloc[-1])
            start_close = float(close.iloc[0])
            if start_close <= 0:
                continue
            returns[ticker] = (end_close - start_close) / start_close
        except Exception:
            continue

    if not returns:
        return {}

    values = list(returns.values())
    ratings: dict[str, float] = {}
    for ticker, ret in returns.items():
        pct = float(np.sum(np.array(values) <= ret)) / len(values) * 100
        ratings[ticker] = round(pct, 1)

    return ratings


# ─── Sector rotation (ETF-based) ─────────────────────────────────────────────

# Maps sector ETF → GICS sector name as yfinance returns it
_ETF_TO_SECTOR = {
    "XLK":  "Technology",
    "XLF":  "Financial Services",
    "XLV":  "Healthcare",
    "XLE":  "Energy",
    "XLI":  "Industrials",
    "XLC":  "Communication Services",
    "XLRE": "Real Estate",
    "XLU":  "Utilities",
    "XLP":  "Consumer Defensive",
    "XLB":  "Basic Materials",
    "XLY":  "Consumer Cyclical",
}


def _get_leading_sectors() -> set[str]:
    """
    Download SECTOR_LOOKBACK_DAYS of data for all sector ETFs.
    Return the set of GICS sector names for the top TOP_SECTORS_COUNT performers.
    """
    try:
        logger.info("[SCAN] Fetching sector ETF performance for rotation...")
        raw = yf.download(
            SECTOR_ETFS,
            period=f"{SECTOR_LOOKBACK_DAYS + 5}d",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        etf_returns: dict[str, float] = {}
        for etf in SECTOR_ETFS:
            try:
                if len(SECTOR_ETFS) == 1:
                    close = raw["Close"].dropna()
                else:
                    close = raw["Close"][etf].dropna()
                if len(close) < 2:
                    continue
                ret = float((close.iloc[-1] - close.iloc[0]) / (close.iloc[0] + 1e-9))
                etf_returns[etf] = ret
            except Exception:
                continue

        if not etf_returns:
            return set()

        top_etfs = sorted(etf_returns, key=etf_returns.get, reverse=True)[:TOP_SECTORS_COUNT]
        leading  = {_ETF_TO_SECTOR[etf] for etf in top_etfs if etf in _ETF_TO_SECTOR}
        logger.info(f"[SCAN] Leading sectors ({SECTOR_LOOKBACK_DAYS}d): {leading}")
        return leading

    except Exception as e:
        logger.warning(f"[SCAN] Sector rotation failed: {e}")
        return set()


# ─── Momentum pre-score (from bulk OHLCV — no .info needed) ─────────────────

def _rsi_score(close: pd.Series, window: int = 14) -> float:
    """Return a 0-1 score: highest for RSI in the 40-65 momentum sweet spot."""
    if len(close) < window + 1:
        return 0.5
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / (loss + 1e-9)
    rsi   = float((100 - 100 / (1 + rs)).iloc[-1])
    return max(0.0, 1 - abs(rsi - 52) / 52)


def _momentum_score(close: pd.Series, volume: pd.Series) -> float:
    """Composite momentum score 0-1 for a single ticker."""
    if close.empty or len(close) < 30:
        return 0.0

    try:
        last   = float(close.iloc[-1])
        low52  = float(close.rolling(min(252, len(close))).min().iloc[-1])
        high52 = float(close.rolling(min(252, len(close))).max().iloc[-1])

        rng           = high52 - low52
        pct_above_low = (last - low52) / rng if rng > 0 else 0.5
        low_score     = max(0.0, 1 - abs(pct_above_low - 0.4) / 0.4)

        avg_vol20  = float(volume.rolling(20).mean().iloc[-1])
        avg_vol5   = float(volume.tail(5).mean())
        vol_ratio  = min(avg_vol5 / (avg_vol20 + 1), 3.0) / 3.0

        rsi_s = _rsi_score(close)

        ret_20d   = float((close.iloc[-1] - close.iloc[-20]) / (close.iloc[-20] + 1e-9))
        mom_score = min(max((ret_20d + 0.20) / 0.40, 0.0), 1.0)

        score = (
            0.30 * low_score
            + 0.25 * vol_ratio
            + 0.25 * rsi_s
            + 0.20 * mom_score
        )
        return round(float(score), 4)

    except Exception:
        return 0.0


def _rank_universe(tickers: list[str]) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """
    Bulk-download 1y OHLCV for all tickers, compute:
      - momentum score for ranking
      - RS rating (12m return percentile)
    Returns: (sorted list of (ticker, score), rs_ratings dict)
    """
    logger.info(f"[SCAN] Bulk-downloading 1y price data for {len(tickers)} tickers...")
    try:
        raw = yf.download(
            tickers,
            period="1y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as e:
        logger.warning(f"[SCAN] Bulk download failed: {e}. Falling back to equal scores.")
        return [(t, 0.5) for t in tickers], {}

    # Compute RS ratings from the same bulk download
    rs_ratings = _compute_rs_ratings(tickers, raw)

    scored: list[tuple[str, float]] = []

    for ticker in tickers:
        try:
            if len(tickers) == 1:
                close  = raw["Close"].dropna()
                volume = raw["Volume"].dropna()
            else:
                close  = raw["Close"][ticker].dropna()
                volume = raw["Volume"][ticker].dropna()

            if len(close) < 20:
                scored.append((ticker, 0.0))
                continue

            s = _momentum_score(close, volume)
            scored.append((ticker, s))
        except Exception:
            scored.append((ticker, 0.0))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored, rs_ratings


# ─── Main entry point ────────────────────────────────────────────────────────

def run(override_tickers: Optional[list[str]] = None) -> dict:
    """
    Returns:
        {
          "ticker": None,
          "signal": "INFO",
          "confidence": 1.0,
          "reasoning": "...",
          "data": {"shortlist": [...], "scores": {...}, "rs_ratings": {...}}
        }
    """
    global _rs_ratings
    logger.info("[SCAN] Building investment universe...")

    if override_tickers:
        universe = list(set(override_tickers))
    else:
        sp500    = get_sp500_tickers()
        nq100    = get_nasdaq100_tickers()
        universe = list(set(sp500 + nq100))

    logger.info(f"[SCAN] Universe: {len(universe)} tickers. Fetching sector leaders...")

    # Step 1: Get leading sectors (separate ETF download)
    leading_sectors = _get_leading_sectors()

    # Step 2: Rank entire universe by momentum + compute RS ratings (one 1y bulk download)
    logger.info("[SCAN] Ranking universe by momentum + RS rating...")
    ranked, rs_ratings = _rank_universe(universe)
    _rs_ratings = rs_ratings   # cache for downstream use via get_rs_rating()

    # Step 3: Apply sector boost to score_map
    score_map: dict[str, float] = {t: s for t, s in ranked}

    if leading_sectors:
        logger.info(f"[SCAN] Applying {SECTOR_BOOST_FACTOR} sector boost for: {leading_sectors}")
        for ticker in list(score_map.keys()):
            try:
                info   = yf.Ticker(ticker).info
                sector = info.get("sector", "")
                if sector in leading_sectors:
                    score_map[ticker] = round(score_map[ticker] + SECTOR_BOOST_FACTOR, 4)
                time.sleep(0.15)
            except Exception:
                pass

        # Re-sort after sector boost
        ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)

    top_candidates = [t for t, _ in ranked[:_INFO_FETCH_CAP]]

    logger.info(
        f"[SCAN] Top {len(top_candidates)} candidates. "
        f"Applying hard filters + RS >= {MIN_RS_RATING}..."
    )

    # Step 4: Apply hard filters (market cap / volume / price / RS rating) top-down
    shortlist: list[str] = []

    for ticker in top_candidates:
        if len(shortlist) >= UNIVERSE_SCAN_LIMIT:
            break

        # RS rating filter
        rs = rs_ratings.get(ticker, 50.0)
        if rs < MIN_RS_RATING:
            continue

        try:
            info = yf.Ticker(ticker).info
            if _passes_filters(info):
                shortlist.append(ticker)
                logger.info(
                    f"[SCAN] ✓ {ticker}  momentum={score_map.get(ticker, 0):.3f}"
                    f"  RS={rs:.0f}"
                )
            time.sleep(0.3)
        except Exception as e:
            logger.warning(f"[SCAN] Skip {ticker}: {e}")

    logger.info(f"[SCAN] Final shortlist ({len(shortlist)}): {shortlist}")

    return {
        "ticker":     None,
        "signal":     "INFO",
        "confidence": 1.0,
        "reasoning":  (
            f"Ranked {len(universe)} tickers by momentum+RS, "
            f"sector leaders={leading_sectors}, "
            f"filtered top {len(top_candidates)} candidates → "
            f"{len(shortlist)} shortlisted"
        ),
        "data": {
            "shortlist":        shortlist,
            "momentum_scores":  {t: score_map.get(t, 0) for t in shortlist},
            "rs_ratings":       {t: rs_ratings.get(t, 50.0) for t in shortlist},
            "leading_sectors":  list(leading_sectors),
        },
    }
