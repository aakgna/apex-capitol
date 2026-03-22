"""
Agent 6: Risk Management
Checks earnings proximity, ex-dividend dates, beta, duplicate suppression,
and recommends a position size.
"""
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

from utils.market_data import fetch_ticker_info
from utils.database import was_recently_signaled
from utils.logger import get_logger
from config import (
    EARNINGS_WARNING_DAYS, DIVIDEND_WARNING_DAYS,
    MAX_BETA, SUPPRESS_DUPLICATE_DAYS, MAX_PORTFOLIO_ALLOCATION
)

logger = get_logger(__name__)


def _get_next_earnings(ticker: str) -> Optional[datetime]:
    """Return datetime of next earnings, or None."""
    try:
        t = yf.Ticker(ticker)
        cal = t.calendar
        if cal is None:
            return None
        if isinstance(cal, dict):
            dates = cal.get("Earnings Date", [])
            if dates:
                d = dates[0] if isinstance(dates, list) else dates
                return pd.Timestamp(d).to_pydatetime() if hasattr(d, "strftime") else None
        # DataFrame form
        if "Earnings Date" in cal.columns:
            val = cal["Earnings Date"].iloc[0]
            return pd.Timestamp(val).to_pydatetime()
    except Exception:
        pass
    return None


def _get_ex_dividend_date(info: dict) -> Optional[datetime]:
    ts = info.get("exDividendDate")
    if ts:
        try:
            return datetime.utcfromtimestamp(int(ts))
        except Exception:
            pass
    return None


def run(ticker: str, base_confidence: float) -> dict:
    """
    Args:
        ticker:           Stock symbol
        base_confidence:  Aggregated confidence before risk adjustment (0-1)
    Returns standard agent verdict dict.
    """
    logger.info(f"[RISK] Evaluating {ticker}")
    try:
        info         = fetch_ticker_info(ticker)
        risk_flags:  list[str] = []
        confidence   = base_confidence
        now          = datetime.utcnow()

        # ── Duplicate suppression ──────────────────────────────────────────
        if was_recently_signaled(ticker, SUPPRESS_DUPLICATE_DAYS):
            return {
                "ticker":     ticker,
                "signal":     "PASS",
                "confidence": 0.0,
                "reasoning":  f"Duplicate: {ticker} had a BUY signal within {SUPPRESS_DUPLICATE_DAYS} days",
                "data":       {"suppressed": True},
            }

        # ── Beta check ────────────────────────────────────────────────────
        beta = info.get("beta")
        if beta and float(beta) > MAX_BETA:
            risk_flags.append(f"high_beta={beta:.1f}")
            confidence -= 0.10

        # ── Earnings proximity ───────────────────────────────────────────
        earnings_dt = _get_next_earnings(ticker)
        days_to_earnings = None
        if earnings_dt:
            days_to_earnings = (earnings_dt - now).days
            if 0 <= days_to_earnings <= EARNINGS_WARNING_DAYS:
                risk_flags.append(f"earnings_in_{days_to_earnings}d")
                confidence -= 0.20

        # ── Ex-dividend proximity ─────────────────────────────────────────
        ex_div = _get_ex_dividend_date(info)
        days_to_exdiv = None
        if ex_div:
            days_to_exdiv = (ex_div - now).days
            if 0 <= days_to_exdiv <= DIVIDEND_WARNING_DAYS:
                risk_flags.append(f"ex_div_in_{days_to_exdiv}d")

        confidence = max(0.0, min(1.0, confidence))

        # ── Position sizing ───────────────────────────────────────────────
        # Scale linearly: high confidence → up to MAX_PORTFOLIO_ALLOCATION
        position_pct = round(confidence * MAX_PORTFOLIO_ALLOCATION * 100, 2)

        risk_summary = (
            f"Risk flags: {risk_flags or ['none']}. "
            f"Adjusted confidence: {confidence:.2f}. "
            f"Suggested size: {position_pct:.1f}%."
        )

        return {
            "ticker":     ticker,
            "signal":     "BUY" if confidence >= 0.5 else "HOLD",
            "confidence": round(confidence, 3),
            "reasoning":  risk_summary,
            "data": {
                "risk_flags":        risk_flags,
                "beta":              beta,
                "days_to_earnings":  days_to_earnings,
                "days_to_exdiv":     days_to_exdiv,
                "position_size_pct": position_pct,
            },
        }

    except Exception as e:
        logger.error(f"[RISK] {ticker} error: {e}")
        return {"ticker": ticker, "signal": "HOLD", "confidence": 0.5,
                "reasoning": str(e), "data": {}}
