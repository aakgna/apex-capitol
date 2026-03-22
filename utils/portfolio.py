"""
Portfolio state management for APEX CAPITAL.
Tracks open positions, enforces sector concentration limits and position caps.
All writes go to the PositionLog SQLite table via utils/database.py.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from utils.database import PositionLog, get_session
from utils.logger import get_logger

logger = get_logger(__name__)


def open_position(
    ticker: str,
    company_name: str,
    entry_price: float,
    entry_type: str,
    stop_loss: float,
    target_price: float,
    position_size_pct: float,
    sector: str,
    beta: Optional[float],
    regime: str,
) -> PositionLog:
    """Register a new open position. Returns the saved PositionLog row."""
    with get_session() as session:
        pos = PositionLog(
            ticker            = ticker,
            company_name      = company_name,
            sector            = sector,
            entry_date        = datetime.utcnow(),
            entry_price       = entry_price,
            entry_type        = entry_type,
            stop_loss         = stop_loss,
            target_price      = target_price,
            position_size_pct = position_size_pct,
            beta              = beta,
            regime_at_entry   = regime,
            status            = "open",
        )
        session.add(pos)
        session.commit()
        session.refresh(pos)
        logger.info(
            f"[PORTFOLIO] Opened {ticker} @ ${entry_price:.2f} | "
            f"stop=${stop_loss:.2f} target=${target_price:.2f} | "
            f"size={position_size_pct:.1f}% sector={sector}"
        )
        return pos


def close_position(
    ticker: str,
    close_price: float,
    close_reason: str,
) -> Optional[PositionLog]:
    """
    Mark the most recent open position for ticker as closed.
    Returns the updated row, or None if no open position found.
    """
    with get_session() as session:
        pos = (
            session.query(PositionLog)
            .filter_by(ticker=ticker, status="open")
            .order_by(PositionLog.entry_date.desc())
            .first()
        )
        if pos is None:
            logger.warning(f"[PORTFOLIO] close_position: no open position for {ticker}")
            return None

        entry = pos.entry_price or close_price
        pnl   = round((close_price - entry) / (entry + 1e-9) * 100, 2)

        pos.status       = "closed"
        pos.close_date   = datetime.utcnow()
        pos.close_price  = close_price
        pos.close_reason = close_reason
        pos.pnl_pct      = pnl

        session.commit()
        session.refresh(pos)
        logger.info(
            f"[PORTFOLIO] Closed {ticker} @ ${close_price:.2f} | "
            f"reason={close_reason} | P&L={pnl:+.2f}%"
        )
        return pos


def check_position_exists(ticker: str) -> bool:
    """Return True if there is currently an open position for ticker."""
    with get_session() as session:
        count = (
            session.query(PositionLog)
            .filter_by(ticker=ticker, status="open")
            .count()
        )
        return count > 0


def get_open_positions() -> list[PositionLog]:
    """Return all currently open positions."""
    with get_session() as session:
        return (
            session.query(PositionLog)
            .filter_by(status="open")
            .order_by(PositionLog.entry_date.asc())
            .all()
        )


def get_sector_concentration() -> dict[str, float]:
    """
    Return {sector: total_position_pct} for all open positions.
    Values are fractions (0-1) of portfolio.
    """
    positions = get_open_positions()
    concentration: dict[str, float] = {}
    for pos in positions:
        sector = pos.sector or "Unknown"
        size   = (pos.position_size_pct or 0) / 100.0   # convert % to fraction
        concentration[sector] = concentration.get(sector, 0.0) + size
    return concentration


def get_portfolio_beta() -> float:
    """
    Weighted average beta of all open positions.
    Returns 1.0 if no open positions or beta data unavailable.
    """
    positions  = get_open_positions()
    total_size = 0.0
    beta_sum   = 0.0
    for pos in positions:
        size = (pos.position_size_pct or 0) / 100.0
        beta = pos.beta or 1.0
        beta_sum   += beta * size
        total_size += size
    return round(beta_sum / total_size, 3) if total_size > 0 else 1.0


def get_max_available_size(sector: str, regime: str) -> float:
    """
    Return the maximum additional position size (as % of portfolio) that can be
    allocated given sector concentration limits and bear-regime cap.

    Returns a value in [0, MAX_PORTFOLIO_ALLOCATION].
    """
    from config import MAX_PORTFOLIO_ALLOCATION, MAX_SECTOR_ALLOCATION, BEAR_MAX_POSITION_PCT

    base_max = MAX_PORTFOLIO_ALLOCATION
    if regime == "bear":
        base_max = min(base_max, BEAR_MAX_POSITION_PCT)

    conc     = get_sector_concentration()
    used_pct = conc.get(sector, 0.0)
    sector_room = max(0.0, MAX_SECTOR_ALLOCATION - used_pct)

    return round(min(base_max, sector_room), 4)
