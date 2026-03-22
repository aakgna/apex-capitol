"""
Agent 5: Macro Context
Fetches VIX, 10Y Treasury yield, DXY, SPY trend hourly (not just once per day).
Detects market regime (bull/transition/bear) and gates all buy signals.
"""
import time
from datetime import datetime
from typing import Optional

import yfinance as yf
import pandas as pd

from utils.claude_client import ask_claude
from utils.logger import get_logger
from config import (
    MACRO_GATE_THRESHOLD,
    MACRO_CACHE_HOURS,
    REGIME_BULL_VIX_THRESHOLD,
    REGIME_BEAR_VIX_THRESHOLD,
)

logger = get_logger(__name__)

_SYSTEM = (
    "You are a macro economist and portfolio strategist. "
    "Respond ONLY with valid JSON matching this schema: "
    '{"signal":"BUY"|"HOLD"|"PASS","confidence":0.0-1.0,'
    '"reasoning":"string","data":{"macro_score":0.0-1.0,'
    '"risk_regime":"low|medium|high","key_factors":[]}}'
)

# Module-level cache: re-fetch if older than MACRO_CACHE_HOURS
_cache: dict = {}
_cache_time: Optional[datetime] = None


def _fetch_macro() -> dict:
    macro = {}
    for sym, key in [("^VIX", "vix"), ("^TNX", "ten_yr_yield"), ("DX-Y.NYB", "dxy")]:
        try:
            t  = yf.Ticker(sym)
            df = t.history(period="5d", interval="1d")
            if not df.empty:
                macro[key] = round(float(df["Close"].iloc[-1]), 2)
            time.sleep(0.3)
        except Exception as e:
            logger.warning(f"[MACRO] Failed to fetch {sym}: {e}")
            macro[key] = None

    # SPY trend: 50-day and 200-day SMA (need 1y of data for 200-day)
    try:
        df = yf.Ticker("SPY").history(period="1y", interval="1d")
        if len(df) >= 50:
            sma50  = float(df["Close"].rolling(50).mean().iloc[-1])
            last   = float(df["Close"].iloc[-1])
            macro["spy_above_50sma"] = last > sma50
            macro["spy_price"]       = round(last, 2)
            macro["spy_sma50"]       = round(sma50, 2)
        if len(df) >= 200:
            sma200 = float(df["Close"].rolling(200).mean().iloc[-1])
            macro["spy_above_200sma"] = last > sma200
            macro["spy_sma200"]       = round(sma200, 2)
        else:
            macro["spy_above_200sma"] = None
    except Exception as e:
        logger.warning(f"[MACRO] SPY trend failed: {e}")
        macro["spy_above_50sma"]  = None
        macro["spy_above_200sma"] = None

    return macro


def _detect_regime(macro: dict) -> str:
    """
    Returns 'bull', 'transition', or 'bear'.
    Bull:  SPY > 50-SMA AND SPY > 200-SMA AND VIX < 20
    Bear:  SPY < 200-SMA OR VIX > 30
    Transition: everything else
    """
    vix        = macro.get("vix") or 25
    above_50   = macro.get("spy_above_50sma", False) or False
    above_200  = macro.get("spy_above_200sma")

    # If we don't have enough history for 200-SMA, be conservative
    if above_200 is None:
        above_200 = above_50

    if above_50 and above_200 and vix < REGIME_BULL_VIX_THRESHOLD:
        return "bull"
    elif (not above_200) or vix > REGIME_BEAR_VIX_THRESHOLD:
        return "bear"
    else:
        return "transition"


def run() -> dict:
    global _cache, _cache_time

    now = datetime.utcnow()
    if (
        _cache_time is not None
        and _cache
        and (now - _cache_time).total_seconds() < MACRO_CACHE_HOURS * 3600
    ):
        logger.info("[MACRO] Using cached macro data (< 1h old)")
        return _cache

    logger.info("[MACRO] Fetching live macro data...")
    macro = _fetch_macro()

    # Detect market regime
    regime = _detect_regime(macro)
    macro["regime"] = regime
    logger.info(f"[MACRO] Regime detected: {regime.upper()}")

    vix       = macro.get("vix")
    yield_10y = macro.get("ten_yr_yield")
    dxy       = macro.get("dxy")
    spy_50    = macro.get("spy_above_50sma")
    spy_200   = macro.get("spy_above_200sma")

    trend_50  = "above" if spy_50  else ("below" if spy_50  is not None else "unknown")
    trend_200 = "above" if spy_200 else ("below" if spy_200 is not None else "unknown")

    prompt = (
        f"Given current macro conditions:\n"
        f"- VIX (fear index): {vix}\n"
        f"- 10-year Treasury yield: {yield_10y}%\n"
        f"- DXY (dollar index): {dxy}\n"
        f"- SPY vs 50-day SMA: {trend_50}\n"
        f"- SPY vs 200-day SMA: {trend_200}\n"
        f"- Market regime: {regime.upper()}\n\n"
        f"How favourable is the environment for long equity positions?\n"
        f"A score of 1.0 = highly favourable, 0.0 = severe risk-off environment.\n"
        f"Gate threshold: scores below {MACRO_GATE_THRESHOLD} should suppress all buy signals.\n"
        f"In BEAR regime, use much higher conviction requirements.\n"
        f"Return ONLY JSON."
    )

    result = ask_claude(prompt, system=_SYSTEM, max_tokens=512)
    result.setdefault("data", {})
    result["data"].update(macro)
    result["data"]["macro_gate_threshold"] = MACRO_GATE_THRESHOLD
    result["data"]["regime"]               = regime
    result["ticker"] = "MACRO"

    _cache      = result
    _cache_time = now
    return result
