"""
Agent 2: Technical Analysis
Computes RSI, MACD, Bollinger Bands, SMA crossovers, volume surges, ATR.
Blends original signal count with three quantitative factors:
  - Skip-last-week momentum (1m/3m/6m returns)
  - Low-volatility score (penalise 30-day annualised vol > 40%)
  - Quality proxy (ROE, gross margin, FCF positivity)
"""
import numpy as np
import pandas as pd

try:
    import ta
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False

from utils.market_data import fetch_history, fetch_ticker_info
from utils.logger import get_logger
from config import (
    RSI_OVERSOLD, RSI_MOMENTUM_LOW, RSI_MOMENTUM_HIGH, VOLUME_SURGE_FACTOR,
    MAX_REALIZED_VOL_PCT, MULTI_FACTOR_WEIGHT,
)

logger = get_logger(__name__)


# ─── Quantitative factor helpers ─────────────────────────────────────────────

def _compute_momentum_factor(close: pd.Series) -> float:
    """
    Skip-last-week momentum: average of 1m / 3m / 6m returns.
    Returns 0.0-1.0; maps [-30%, +30%] → [0, 1].
    """
    c = close.iloc[:-5] if len(close) > 10 else close
    if len(c) < 21:
        return 0.5

    last = float(c.iloc[-1])

    def _ret(n: int) -> float:
        if len(c) < n:
            return 0.0
        start = float(c.iloc[-n])
        return (last - start) / (start + 1e-9)

    r1m = _ret(21)
    r3m = _ret(63)
    r6m = _ret(126)
    avg = (r1m + r3m + r6m) / 3
    return round(min(max((avg + 0.30) / 0.60, 0.0), 1.0), 4)


def _compute_low_vol_factor(close: pd.Series) -> float:
    """
    Penalise high realised volatility.
    30-day annualised vol > MAX_REALIZED_VOL_PCT → score towards 0.
    Returns 0.0-1.0.
    """
    if len(close) < 31:
        return 0.5
    daily_rets  = close.pct_change().dropna().tail(30)
    ann_vol_pct = float(daily_rets.std() * np.sqrt(252) * 100)
    return round(max(0.0, 1.0 - ann_vol_pct / MAX_REALIZED_VOL_PCT), 4)


def _compute_quality_factor(ticker: str) -> float:
    """
    Quality proxy: ROE > 20%, gross margin > 50%, FCF > 0.
    Falls back to 0.5 on missing data.
    """
    try:
        info       = fetch_ticker_info(ticker)
        components = []

        roe = info.get("returnOnEquity")
        if roe is not None:
            components.append(min(max(float(roe) / 0.20, 0.0), 1.0))

        gm = info.get("grossMargins")
        if gm is not None:
            components.append(min(max(float(gm) / 0.50, 0.0), 1.0))

        fcf = info.get("freeCashflow")
        if fcf is not None:
            components.append(1.0 if float(fcf) > 0 else 0.0)

        return round(sum(components) / len(components), 4) if components else 0.5
    except Exception:
        return 0.5


# ─── Core scorer ─────────────────────────────────────────────────────────────

def _score_ticker(ticker: str) -> dict:
    df = fetch_history(ticker, period="1y")
    if df.empty or len(df) < 50:
        return {"signal": "HOLD", "confidence": 0.5, "reasoning": "Insufficient data", "data": {}}

    bullish_signals = []
    data: dict = {}

    close  = df["Close"]
    volume = df["Volume"]

    if TA_AVAILABLE:
        # RSI
        try:
            rsi_series = ta.momentum.RSIIndicator(close=close, window=14).rsi()
            rsi = float(rsi_series.iloc[-1])
            data["rsi"] = round(rsi, 2)
            if rsi < RSI_OVERSOLD:
                bullish_signals.append("rsi_oversold")
            elif RSI_MOMENTUM_LOW <= rsi <= RSI_MOMENTUM_HIGH:
                bullish_signals.append("rsi_momentum")
        except Exception:
            pass

        # MACD
        try:
            macd_ind    = ta.trend.MACD(close=close)
            macd_line   = macd_ind.macd().iloc[-1]
            signal_line = macd_ind.macd_signal().iloc[-1]
            data["macd"]        = round(float(macd_line), 4)
            data["macd_signal"] = round(float(signal_line), 4)
            if macd_line > signal_line:
                bullish_signals.append("macd_crossover")
        except Exception:
            pass

        # Bollinger Bands
        try:
            bb        = ta.volatility.BollingerBands(close=close, window=20)
            bb_low    = float(bb.bollinger_lband().iloc[-1])
            current   = float(close.iloc[-1])
            pct_from_lower = (current - bb_low) / bb_low if bb_low else 1
            data["bb_pct_from_lower"] = round(pct_from_lower, 4)
            if pct_from_lower < 0.02:
                bullish_signals.append("bollinger_mean_reversion")
        except Exception:
            pass

        # SMA 50 / 200 — Golden Cross
        try:
            sma50  = ta.trend.SMAIndicator(close=close, window=50).sma_indicator()
            sma200 = ta.trend.SMAIndicator(close=close, window=200).sma_indicator()
            s50    = float(sma50.iloc[-1])
            s200   = float(sma200.iloc[-1])
            data["sma_50"]  = round(s50, 2)
            data["sma_200"] = round(s200, 2)
            if s50 > s200:
                bullish_signals.append("golden_cross")
        except Exception:
            pass

        # ATR (needed for stop-loss calculation in aggregator)
        try:
            atr_series = ta.volatility.AverageTrueRange(
                high=df["High"], low=df["Low"], close=close, window=14
            ).average_true_range()
            data["atr"] = round(float(atr_series.iloc[-1]), 4)
        except Exception:
            pass

    else:
        # Fallback: manual RSI
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / (loss + 1e-9)
        rsi   = float((100 - 100 / (1 + rs)).iloc[-1])
        data["rsi"] = round(rsi, 2)
        if rsi < RSI_OVERSOLD:
            bullish_signals.append("rsi_oversold")
        elif RSI_MOMENTUM_LOW <= rsi <= RSI_MOMENTUM_HIGH:
            bullish_signals.append("rsi_momentum")

    # Volume surge
    try:
        avg_vol   = float(volume.rolling(20).mean().iloc[-1])
        last_vol  = float(volume.iloc[-1])
        vol_ratio = last_vol / avg_vol if avg_vol else 0
        data["volume_ratio"] = round(vol_ratio, 2)
        if vol_ratio >= VOLUME_SURGE_FACTOR:
            bullish_signals.append("volume_surge")
    except Exception:
        pass

    data["bullish_signals"] = bullish_signals

    # ── Quantitative multi-factor scores ─────────────────────────────────────
    mom_factor  = _compute_momentum_factor(close)
    low_vol_fac = _compute_low_vol_factor(close)
    quality_fac = _compute_quality_factor(ticker)

    data["momentum_factor"] = mom_factor
    data["low_vol_factor"]  = low_vol_fac
    data["quality_factor"]  = quality_fac

    max_signals       = 6
    signal_confidence = min(len(bullish_signals) / max_signals, 1.0)
    quant_confidence  = (mom_factor + low_vol_fac + quality_fac) / 3
    confidence        = (
        (1 - MULTI_FACTOR_WEIGHT) * signal_confidence
        + MULTI_FACTOR_WEIGHT * quant_confidence
    )
    confidence = round(confidence, 3)
    signal     = "BUY" if confidence >= 0.5 else "HOLD"

    return {
        "ticker":     ticker,
        "signal":     signal,
        "confidence": confidence,
        "reasoning":  (
            f"Bullish signals: {bullish_signals}. "
            f"Momentum factor: {mom_factor:.2f}, "
            f"Low-vol factor: {low_vol_fac:.2f}, "
            f"Quality factor: {quality_fac:.2f}"
        ),
        "data": data,
    }


def run(ticker: str) -> dict:
    logger.info(f"[TECHNICAL] Analysing {ticker}")
    try:
        return _score_ticker(ticker)
    except Exception as e:
        logger.error(f"[TECHNICAL] {ticker} error: {e}")
        return {"ticker": ticker, "signal": "HOLD", "confidence": 0.5,
                "reasoning": f"Error: {e}", "data": {}}
