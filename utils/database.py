"""
SQLAlchemy models and helpers for APEX CAPITAL signal logging.
Includes SignalLog (buy signals) and PositionLog (open/closed positions).
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer, String, Text, create_engine, inspect, text
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config import DB_URL

engine       = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass


class SignalLog(Base):
    __tablename__ = "signal_log"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    timestamp        = Column(DateTime, default=datetime.utcnow, nullable=False)
    ticker           = Column(String(10), nullable=False)
    company_name     = Column(String(100))
    price            = Column(Float)

    # Agent scores (0-1)
    technical_score   = Column(Float)
    fundamental_score = Column(Float)
    sentiment_score   = Column(Float)
    macro_score       = Column(Float)
    risk_score        = Column(Float)
    weighted_score    = Column(Float)

    signal    = Column(String(10))   # BUY / HOLD / PASS
    sms_sent  = Column(Boolean, default=False)

    # New fields (added via migrate_db if column missing)
    entry_price       = Column(Float)
    entry_type        = Column(String(20))
    stop_loss         = Column(Float)
    target_price      = Column(Float)
    risk_reward_ratio = Column(Float)
    regime            = Column(String(20))
    rs_rating         = Column(Float)

    # JSON blobs
    agent_data = Column(Text)   # JSON of all agent data dicts
    cio_thesis = Column(Text)

    def set_agent_data(self, data: dict) -> None:
        self.agent_data = json.dumps(data)

    def get_agent_data(self) -> dict:
        return json.loads(self.agent_data) if self.agent_data else {}


class PositionLog(Base):
    __tablename__ = "position_log"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    ticker           = Column(String(10), nullable=False, index=True)
    company_name     = Column(String(100))
    sector           = Column(String(50))

    entry_date       = Column(DateTime, default=datetime.utcnow, nullable=False)
    entry_price      = Column(Float)
    entry_type       = Column(String(20))   # market / limit_support / limit_discount

    stop_loss        = Column(Float)
    target_price     = Column(Float)
    position_size_pct = Column(Float)       # % of portfolio
    beta             = Column(Float)
    regime_at_entry  = Column(String(20))   # bull / transition / bear

    status           = Column(String(10), default="open")   # open / closed
    close_date       = Column(DateTime)
    close_price      = Column(Float)
    close_reason     = Column(String(20))   # stop / target / time / regime / manual
    pnl_pct          = Column(Float)


def migrate_db() -> None:
    """Add any missing columns to signal_log (backward-compatible schema migration)."""
    new_columns = {
        "entry_price":       "REAL",
        "entry_type":        "TEXT",
        "stop_loss":         "REAL",
        "target_price":      "REAL",
        "risk_reward_ratio": "REAL",
        "regime":            "TEXT",
        "rs_rating":         "REAL",
    }
    try:
        inspector = inspect(engine)
        existing  = {c["name"] for c in inspector.get_columns("signal_log")}
        with engine.connect() as conn:
            for col_name, col_type in new_columns.items():
                if col_name not in existing:
                    conn.execute(text(
                        f"ALTER TABLE signal_log ADD COLUMN {col_name} {col_type}"
                    ))
                    conn.commit()
    except Exception:
        pass   # Table may not exist yet; init_db() will create it fresh


def init_db() -> None:
    Base.metadata.create_all(engine)
    migrate_db()


def get_session() -> Session:
    return SessionLocal()


def log_signal(
    ticker: str,
    company_name: str,
    price: float,
    scores: dict[str, float],
    weighted_score: float,
    signal: str,
    sms_sent: bool,
    agent_data: dict,
    cio_thesis: str,
    # New fields (all optional for backward compat)
    entry_price: Optional[float]       = None,
    entry_type: Optional[str]          = None,
    stop_loss: Optional[float]         = None,
    target_price: Optional[float]      = None,
    risk_reward_ratio: Optional[float] = None,
    regime: Optional[str]              = None,
    rs_rating: Optional[float]         = None,
) -> SignalLog:
    with get_session() as session:
        row = SignalLog(
            ticker            = ticker,
            company_name      = company_name,
            price             = price,
            technical_score   = scores.get("technical", 0),
            fundamental_score = scores.get("fundamental", 0),
            sentiment_score   = scores.get("sentiment", 0),
            macro_score       = scores.get("macro", 0),
            risk_score        = scores.get("risk", 0),
            weighted_score    = weighted_score,
            signal            = signal,
            sms_sent          = sms_sent,
            cio_thesis        = cio_thesis,
            entry_price       = entry_price,
            entry_type        = entry_type,
            stop_loss         = stop_loss,
            target_price      = target_price,
            risk_reward_ratio = risk_reward_ratio,
            regime            = regime,
            rs_rating         = rs_rating,
        )
        row.set_agent_data(agent_data)
        session.add(row)
        session.commit()
        session.refresh(row)
        return row


def was_recently_signaled(ticker: str, days: int) -> bool:
    """Return True if ticker had a BUY signal within the last N days."""
    with get_session() as session:
        result = session.execute(
            text(
                "SELECT COUNT(*) FROM signal_log "
                "WHERE ticker = :ticker "
                "  AND signal = 'BUY' "
                "  AND timestamp >= datetime('now', :offset)"
            ),
            {"ticker": ticker, "offset": f"-{days} days"},
        ).scalar()
        return (result or 0) > 0


def get_recent_signals(limit: int = 30) -> list[SignalLog]:
    with get_session() as session:
        return (
            session.query(SignalLog)
            .order_by(SignalLog.timestamp.desc())
            .limit(limit)
            .all()
        )
