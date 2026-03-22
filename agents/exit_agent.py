"""
Agent 8: Exit Monitor
Runs once per trading day (09:31 ET) to check all open positions against
four exit conditions (in priority order):
  1. stop     — current price <= stop_loss
  2. target   — current price >= target_price
  3. time     — position held >= MAX_HOLD_DAYS trading days
  4. regime   — market flipped to BEAR after entry in bull/transition

Sends a SELL SMS for each triggered position.
Does NOT call Claude (pure rule-based — fast and deterministic).
"""
from __future__ import annotations

import time
from datetime import datetime

import yfinance as yf

from agents import macro_agent
from config import MAX_HOLD_DAYS
from utils.database import PositionLog
from utils.portfolio import close_position, get_open_positions
from utils.sms import format_exit_sms, send_sms
from utils.logger import get_logger

logger = get_logger(__name__)


def _fetch_current_price(ticker: str) -> float | None:
    """Return the most recent close price for ticker, or None on error."""
    try:
        t  = yf.Ticker(ticker)
        df = t.history(period="2d", interval="1d")
        if df.empty:
            return None
        return round(float(df["Close"].iloc[-1]), 2)
    except Exception as e:
        logger.warning(f"[EXIT] Could not fetch price for {ticker}: {e}")
        return None


def _check_exit_condition(pos: PositionLog, current_price: float, regime: str) -> str | None:
    """
    Return exit reason string if an exit condition is triggered, else None.
    Priority: stop > target > time > regime
    """
    # 1. Stop loss
    if pos.stop_loss and current_price <= pos.stop_loss:
        return "stop"

    # 2. Profit target
    if pos.target_price and current_price >= pos.target_price:
        return "target"

    # 3. Time exit
    entry_date  = pos.entry_date or datetime.utcnow()
    held_days   = (datetime.utcnow() - entry_date).days
    if held_days >= MAX_HOLD_DAYS:
        return "time"

    # 4. Regime reversal (entered in bull/transition, now bear)
    entry_regime = pos.regime_at_entry or "transition"
    if regime == "bear" and entry_regime in ("bull", "transition"):
        return "regime"

    return None


def run(dry_run: bool = False) -> list[dict]:
    """
    Check all open positions and fire exits where triggered.
    Returns a list of exit event dicts for logging.
    """
    logger.info("[EXIT] Checking open positions for exit conditions...")

    positions = get_open_positions()
    if not positions:
        logger.info("[EXIT] No open positions to check.")
        return []

    # Get current macro regime (uses hourly cache — cheap)
    try:
        macro_result = macro_agent.run()
        regime       = macro_result.get("data", {}).get("regime", "transition")
    except Exception as e:
        logger.warning(f"[EXIT] Macro call failed: {e}. Defaulting regime to 'transition'.")
        regime = "transition"

    logger.info(f"[EXIT] Current regime: {regime.upper()}. Checking {len(positions)} positions...")

    exits: list[dict] = []

    for pos in positions:
        ticker = pos.ticker
        price  = _fetch_current_price(ticker)
        if price is None:
            logger.warning(f"[EXIT] Skipping {ticker} — could not fetch price.")
            continue

        reason = _check_exit_condition(pos, price, regime)

        if reason:
            entry_price = pos.entry_price or price
            pnl_pct     = round((price - entry_price) / (entry_price + 1e-9) * 100, 2)
            held_days   = (datetime.utcnow() - (pos.entry_date or datetime.utcnow())).days

            logger.info(
                f"[EXIT] {ticker}: trigger={reason} | price=${price:.2f} | "
                f"entry=${entry_price:.2f} | P&L={pnl_pct:+.2f}% | held={held_days}d"
            )

            # Send SELL SMS
            body = format_exit_sms(
                ticker       = ticker,
                company_name = pos.company_name or ticker,
                exit_price   = price,
                entry_price  = entry_price,
                pnl_pct      = pnl_pct,
                close_reason = reason,
                held_days    = held_days,
            )
            send_sms(body, dry_run=dry_run)

            # Update database
            close_position(ticker, price, reason)

            exits.append({
                "ticker":      ticker,
                "reason":      reason,
                "price":       price,
                "entry_price": entry_price,
                "pnl_pct":     pnl_pct,
                "held_days":   held_days,
            })

        time.sleep(0.3)   # Rate limit yfinance calls

    logger.info(f"[EXIT] Done. {len(exits)} position(s) closed.")
    return exits
