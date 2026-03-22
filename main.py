"""
APEX CAPITAL — Main Entry Point
Orchestrates the full analysis pipeline and APScheduler cron.

Usage:
    python main.py                         # Live mode with scheduler
    python main.py --dry-run               # Full pipeline, SMS to terminal only
    python main.py --dry-run --tickers AAPL MSFT NVDA   # Override ticker list
    python main.py --run-once              # Single immediate run, then exit
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()

from config import SCHEDULE_TIMES_ET, MAX_OPEN_POSITIONS, MAX_SECTOR_ALLOCATION
from utils.database import init_db, log_signal
from utils.logger import get_logger, log_signal as log_signal_display
from utils.sms import format_sms, send_sms
from utils.market_data import fetch_ticker_info
from utils.portfolio import (
    open_position, check_position_exists, get_open_positions,
    get_sector_concentration,
)

import agents.scan_agent       as scan_agent
import agents.technical_agent  as technical_agent
import agents.fundamental_agent as fundamental_agent
import agents.sentiment_agent  as sentiment_agent
import agents.macro_agent      as macro_agent
import agents.risk_agent       as risk_agent
import agents.aggregator_agent as aggregator_agent
import agents.exit_agent       as exit_agent

logger  = get_logger(__name__)
console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Market-hours guard
# ─────────────────────────────────────────────────────────────────────────────
def _is_market_open() -> bool:
    """Return True if today is a US equity trading day."""
    try:
        import exchange_calendars as xcals
        nyse  = xcals.get_calendar("XNYS")
        today = datetime.now().strftime("%Y-%m-%d")
        return nyse.is_session(today)
    except Exception:
        return datetime.now().weekday() < 5


# ─────────────────────────────────────────────────────────────────────────────
# Per-ticker analysis
# ─────────────────────────────────────────────────────────────────────────────
def _analyse_ticker(
    ticker: str,
    macro_result: dict,
    dry_run: bool,
) -> Optional[dict]:
    """Run full pipeline for a single ticker. Returns aggregator result or None."""
    try:
        info         = fetch_ticker_info(ticker)
        company_name = info.get("longName") or info.get("shortName") or ticker
        price        = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0)

        # Run technical + fundamental + sentiment in parallel
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_tech  = pool.submit(technical_agent.run,   ticker)
            f_fund  = pool.submit(fundamental_agent.run, ticker)
            f_sent  = pool.submit(sentiment_agent.run,   ticker, company_name)
            tech  = f_tech.result()
            fund  = f_fund.result()
            sent  = f_sent.result()

        # Risk agent needs confidence from the three above
        base_conf = (
            tech.get("confidence", 0.5) * 0.33
            + fund.get("confidence", 0.5) * 0.33
            + sent.get("confidence", 0.5) * 0.34
        )
        risk = risk_agent.run(ticker, base_conf)

        result = aggregator_agent.run(
            ticker=ticker,
            company_name=company_name,
            price=price,
            technical=tech,
            fundamental=fund,
            sentiment=sent,
            macro=macro_result,
            risk=risk,
        )

        return result

    except Exception as e:
        logger.error(f"[MAIN] Error analysing {ticker}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Full analysis cycle
# ─────────────────────────────────────────────────────────────────────────────
def run_analysis(dry_run: bool = False, tickers_override: Optional[list[str]] = None) -> None:
    if not _is_market_open():
        logger.info("[MAIN] Market closed today — skipping run.")
        return

    console.print(Panel.fit(
        "[bold cyan]APEX CAPITAL — Analysis Cycle Starting[/bold cyan]",
        border_style="cyan"
    ))

    # Step 1: Universe scan
    scan    = scan_agent.run(override_tickers=tickers_override)
    tickers = scan["data"]["shortlist"]
    rs_ratings = scan["data"].get("rs_ratings", {})
    if not tickers:
        logger.warning("[MAIN] No tickers in shortlist. Aborting.")
        return

    # Step 2: Macro context (once, shared across all tickers)
    macro_result = macro_agent.run()
    macro_score  = float(macro_result.get("confidence", 0.5))
    regime       = macro_result.get("data", {}).get("regime", "transition")
    logger.info(f"[MAIN] Macro score: {macro_score:.2f} | Regime: {regime.upper()}")

    # Step 3: Parallel per-ticker analysis
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_analyse_ticker, t, macro_result, dry_run): t
            for t in tickers
        }
        for future in as_completed(futures):
            res = future.result()
            if res:
                results.append(res)

    # Step 4: Sort by score, log, send SMS for BUYs
    results.sort(key=lambda r: r.get("weighted_score", 0), reverse=True)

    open_positions = get_open_positions()
    sector_conc    = get_sector_concentration()

    for res in results:
        ticker  = res["ticker"]
        score   = res.get("weighted_score", 0)
        signal  = res.get("signal", "PASS")
        sms_ok  = False

        if signal == "BUY" and res.get("sms_ready"):
            # ── Portfolio guard checks ────────────────────────────────────
            if check_position_exists(ticker):
                logger.info(f"[MAIN] {ticker}: already open position — skipping.")
                continue

            if len(open_positions) >= MAX_OPEN_POSITIONS:
                logger.info(f"[MAIN] Portfolio full ({MAX_OPEN_POSITIONS} positions) — skipping {ticker}.")
                continue

            # Sector concentration guard
            info   = fetch_ticker_info(ticker)
            sector = info.get("sector", "Unknown")
            beta   = info.get("beta")
            used   = sector_conc.get(sector, 0.0)
            pos_pct = (res.get("position_size_pct", 0) or 0) / 100.0
            if used + pos_pct > MAX_SECTOR_ALLOCATION:
                logger.info(
                    f"[MAIN] {ticker}: sector '{sector}' full "
                    f"({used*100:.1f}% + {pos_pct*100:.1f}% > {MAX_SECTOR_ALLOCATION*100:.0f}%) — skipping."
                )
                continue

            sms_body = format_sms(
                ticker            = ticker,
                company_name      = res.get("company_name", ticker),
                price             = res.get("price", 0),
                score             = score,
                thesis            = res.get("thesis", ""),
                agent_scores      = res.get("agent_scores", {}),
                position_size_pct = res.get("position_size_pct", 0),
                key_risk          = res.get("key_risk", ""),
                entry_label       = res.get("entry_label", "Market Order"),
                stop_loss         = res.get("stop_loss"),
                target_price      = res.get("target_price"),
                stop_pct          = res.get("stop_pct", 0.0),
                target_pct        = res.get("target_pct", 0.0),
                risk_reward_ratio = res.get("risk_reward_ratio", 2.5),
                regime            = res.get("regime", "transition"),
            )
            sms_ok = send_sms(sms_body, dry_run=dry_run)

            # Open position in portfolio tracker
            try:
                open_position(
                    ticker            = ticker,
                    company_name      = res.get("company_name", ticker),
                    entry_price       = res.get("entry_price") or res.get("price", 0),
                    entry_type        = res.get("entry_type", "market"),
                    stop_loss         = res.get("stop_loss", 0),
                    target_price      = res.get("target_price", 0),
                    position_size_pct = res.get("position_size_pct", 0),
                    sector            = sector,
                    beta              = float(beta) if beta else None,
                    regime            = regime,
                )
                # Refresh open positions + sector concentration
                open_positions = get_open_positions()
                sector_conc    = get_sector_concentration()
            except Exception as e:
                logger.error(f"[MAIN] Could not open position for {ticker}: {e}")

        # Log to DB
        try:
            log_signal(
                ticker            = ticker,
                company_name      = res.get("company_name", ticker),
                price             = res.get("price", 0),
                scores            = res.get("agent_scores", {}),
                weighted_score    = score,
                signal            = signal,
                sms_sent          = sms_ok,
                agent_data        = res.get("agent_data", {}),
                cio_thesis        = res.get("thesis", ""),
                entry_price       = res.get("entry_price"),
                entry_type        = res.get("entry_type"),
                stop_loss         = res.get("stop_loss"),
                target_price      = res.get("target_price"),
                risk_reward_ratio = res.get("risk_reward_ratio"),
                regime            = res.get("regime"),
                rs_rating         = rs_ratings.get(ticker),
            )
        except Exception as e:
            logger.error(f"[DB] Log failed for {ticker}: {e}")

        log_signal_display(ticker, score, sms_ok)

    console.print(Panel.fit(
        f"[bold green]Cycle complete. Analysed {len(results)} tickers.[/bold green]",
        border_style="green"
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Scheduler
# ─────────────────────────────────────────────────────────────────────────────
def start_scheduler(dry_run: bool = False) -> None:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BlockingScheduler(timezone="America/New_York")

    # Exit agent: runs at 09:31 ET every weekday (before analysis)
    scheduler.add_job(
        exit_agent.run,
        CronTrigger(day_of_week="mon-fri", hour=9, minute=31),
        kwargs={"dry_run": dry_run},
        misfire_grace_time=300,
    )
    logger.info("[SCHEDULER] Exit agent scheduled at 09:31 ET (weekdays)")

    # Analysis runs
    for schedule in SCHEDULE_TIMES_ET:
        scheduler.add_job(
            run_analysis,
            CronTrigger(
                day_of_week="mon-fri",
                hour=schedule["hour"],
                minute=schedule["minute"],
            ),
            kwargs={"dry_run": dry_run},
            misfire_grace_time=300,
        )
        logger.info(
            f"[SCHEDULER] Scheduled run at {schedule['hour']:02d}:{schedule['minute']:02d} ET (weekdays)"
        )

    console.print(Panel.fit(
        "[bold yellow]APEX CAPITAL Scheduler running. Press Ctrl+C to stop.[/bold yellow]",
        border_style="yellow",
    ))
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("[SCHEDULER] Stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="APEX CAPITAL — Autonomous AI Hedge Fund")
    parser.add_argument("--dry-run",   action="store_true", help="Print SMS instead of sending")
    parser.add_argument("--run-once",  action="store_true", help="Run once then exit")
    parser.add_argument("--tickers",   nargs="+",           help="Override ticker list (e.g. AAPL MSFT)")
    args = parser.parse_args()

    init_db()

    if args.run_once or args.tickers:
        run_analysis(dry_run=args.dry_run, tickers_override=args.tickers)
    else:
        start_scheduler(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
