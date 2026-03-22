"""
Email sender for APEX CAPITAL alerts (SMTP).
Thread-safe daily counter; extended format includes entry, stop, target, regime.
"""
import os
import smtplib
import threading
from datetime import date, datetime, timedelta
from email.mime.text import MIMEText
from typing import Optional

from dotenv import load_dotenv

from config import MAX_DAILY_SMS, SMS_DISCLAIMER, MAX_HOLD_DAYS
from utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

# ── Thread-safe SMS counter ───────────────────────────────────────────────────
_sms_lock: threading.Lock = threading.Lock()
_sms_sent_today: int = 0
_last_reset_date: Optional[date] = None


def _check_reset() -> None:
    """Must be called inside _sms_lock."""
    global _sms_sent_today, _last_reset_date
    today = date.today()
    if _last_reset_date != today:
        _sms_sent_today = 0
        _last_reset_date = today


# ── Message formatter ─────────────────────────────────────────────────────────

def format_sms(
    ticker: str,
    company_name: str,
    price: float,
    score: float,
    thesis: str,
    agent_scores: dict,
    position_size_pct: float,
    key_risk: str,
    # New hedge-fund fields (all have backward-compatible defaults)
    entry_label: str = "Market Order",
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
    stop_pct: float = 0.0,
    target_pct: float = 0.0,
    risk_reward_ratio: float = 2.5,
    regime: str = "transition",
    max_hold_days: int = MAX_HOLD_DAYS,
) -> str:
    conviction_label = (
        "Strong" if score >= 0.85
        else "High" if score >= 0.75
        else "Moderate"
    )
    tech  = agent_scores.get("technical",   0)
    fund  = agent_scores.get("fundamental", 0)
    sent  = agent_scores.get("sentiment",   0)
    macro = agent_scores.get("macro",       0)
    risk  = agent_scores.get("risk",        0)
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M ET")

    exit_by = (date.today() + timedelta(days=max_hold_days)).strftime("%b %d, %Y")
    regime_upper = regime.upper()

    stop_line   = (
        f"🛑 Stop Loss:  ${stop_loss:.2f} ({stop_pct:+.1f}%)"
        if stop_loss else "🛑 Stop Loss:  N/A"
    )
    target_line = (
        f"🎯 Target:     ${target_price:.2f} ({target_pct:+.1f}%)"
        if target_price else "🎯 Target:     N/A"
    )

    return (
        f"🚨 APEX CAPITAL — BUY SIGNAL\n\n"
        f"📈 ${ticker} — {company_name}\n"
        f"💰 Price: ${price:.2f}  |  ⭐ {score*100:.0f}% ({conviction_label})\n\n"
        f"📊 THESIS:\n{thesis}\n\n"
        f"─────────────────────\n"
        f"🎯 Entry:  {entry_label}\n"
        f"{stop_line}\n"
        f"{target_line}\n"
        f"📊 R/R:    {risk_reward_ratio:.1f}:1\n"
        f"🌡  Regime: {regime_upper}\n"
        f"⏰ Max Hold: {max_hold_days} days (exit by {exit_by})\n"
        f"─────────────────────\n"
        f"🔢 SIGNALS:\n"
        f"• Technical:    {tech*100:.0f}%  {'✅' if tech>=0.6 else '⚠️'}\n"
        f"• Fundamental:  {fund*100:.0f}%  {'✅' if fund>=0.6 else '⚠️'}\n"
        f"• Sentiment:    {sent*100:.0f}%  {'✅' if sent>=0.6 else '⚠️'}\n"
        f"• Macro:        {macro*100:.0f}%  {'✅' if macro>=0.6 else '⚠️'}\n"
        f"• Risk Score:   {risk*100:.0f}%\n\n"
        f"📐 Size: {position_size_pct:.1f}%  |  ⚠️ Risk: {key_risk}\n\n"
        f"— APEX CAPITAL AI | {ts}\n"
        f"_{SMS_DISCLAIMER}_"
    )


def format_exit_sms(
    ticker: str,
    company_name: str,
    exit_price: float,
    entry_price: float,
    pnl_pct: float,
    close_reason: str,
    held_days: int,
) -> str:
    reason_labels = {
        "stop":   "Stop Loss Hit",
        "target": "Target Reached 🎉",
        "time":   "30-Day Time Exit",
        "regime": "Macro Regime Reversal",
        "manual": "Manual Exit",
    }
    label  = reason_labels.get(close_reason, close_reason.replace("_", " ").title())
    icon   = "✅" if pnl_pct >= 0 else "❌"
    status = "PROFIT" if pnl_pct >= 0 else "LOSS"
    ts     = datetime.now().strftime("%Y-%m-%d %H:%M ET")

    return (
        f"🚨 APEX CAPITAL — SELL SIGNAL\n\n"
        f"📉 ${ticker} — {company_name}\n"
        f"EXIT: {label}\n\n"
        f"💰 Exit Price:  ${exit_price:.2f}\n"
        f"📊 Entry Price: ${entry_price:.2f}\n"
        f"{icon} P&L: {pnl_pct:+.2f}% ({status})\n"
        f"⏰ Held: {held_days} days\n\n"
        f"— APEX CAPITAL AI | {ts}\n"
        f"_{SMS_DISCLAIMER}_"
    )


# ── Send ──────────────────────────────────────────────────────────────────────

def send_sms(body: str, dry_run: bool = False) -> bool:
    """
    Send an alert email via SMTP.
    Thread-safe daily cap enforcement.
    Returns True on success, False on failure or cap reached.
    """
    global _sms_sent_today

    with _sms_lock:
        _check_reset()
        if _sms_sent_today >= MAX_DAILY_SMS:
            logger.warning(f"Daily alert cap ({MAX_DAILY_SMS}) reached. Not sending.")
            return False
        _sms_sent_today += 1

    if dry_run:
        logger.info("[DRY RUN] Would send email:\n" + body)
        return True

    try:
        smtp_host = os.environ["SMTP_HOST"]
        smtp_port = int(os.environ.get("SMTP_PORT", 587))
        smtp_user = os.environ["SMTP_USER"]
        smtp_pass = os.environ["SMTP_PASS"]
        to_email  = os.environ["MY_EMAIL"]

        msg            = MIMEText(body)
        msg["Subject"] = "🚨 APEX CAPITAL — Signal Alert"
        msg["From"]    = smtp_user
        msg["To"]      = to_email

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)

        logger.info(f"Email sent to {to_email}")
        return True

    except Exception as e:
        logger.error(f"Email send failed: {e}")
        with _sms_lock:
            _sms_sent_today = max(0, _sms_sent_today - 1)
        return False
