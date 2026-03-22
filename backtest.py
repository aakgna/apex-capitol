"""
APEX CAPITAL — Backtest
Replays past BUY signals from the SQLite log against actual historical prices.
Computes per-trade P&L plus portfolio-level metrics:
  - Win rate
  - Average return
  - Sharpe ratio (annualised)
  - Sortino ratio (annualised)
  - Max drawdown
  - Win rate by sector (from agent_data JSON)

Usage:
    python backtest.py
    python backtest.py --days 30
    python backtest.py --real-holds   # use actual hold from PositionLog if available
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta

import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box

from utils.database import init_db, get_session, SignalLog, PositionLog
from utils.market_data import fetch_history
from config import BACKTEST_HOLD_DAYS

console = Console()


# ─── Metrics ─────────────────────────────────────────────────────────────────

def _compute_metrics(returns: list[float], hold_days_list: list[int]) -> dict:
    """
    Compute Sharpe, Sortino, max drawdown, and average hold days from
    a list of per-trade returns (as percentages).
    """
    if not returns:
        return {"sharpe": 0.0, "sortino": 0.0, "max_drawdown": 0.0, "avg_hold_days": 0.0}

    r          = np.array(returns) / 100.0
    avg_hold   = float(np.mean(hold_days_list)) if hold_days_list else BACKTEST_HOLD_DAYS
    ann_factor = np.sqrt(252 / max(avg_hold, 1))

    mean_r = float(r.mean())
    std_r  = float(r.std(ddof=1)) if len(r) > 1 else 1e-9

    sharpe  = (mean_r / max(std_r, 1e-9)) * ann_factor

    downside = r[r < 0]
    down_std = float(downside.std(ddof=1)) if len(downside) > 1 else 1e-9
    sortino  = (mean_r / max(down_std, 1e-9)) * ann_factor

    cum      = np.cumprod(1 + r)
    running_max = np.maximum.accumulate(cum)
    drawdowns   = (cum - running_max) / running_max
    max_dd      = float(drawdowns.min() * 100)

    return {
        "sharpe":        round(sharpe, 3),
        "sortino":       round(sortino, 3),
        "max_drawdown":  round(max_dd, 2),
        "avg_hold_days": round(avg_hold, 1),
    }


# ─── Main backtest ────────────────────────────────────────────────────────────

def run_backtest(hold_days: int = BACKTEST_HOLD_DAYS, use_real_holds: bool = False) -> None:
    init_db()

    with get_session() as session:
        buy_signals = (
            session.query(SignalLog)
            .filter(SignalLog.signal == "BUY")
            .order_by(SignalLog.timestamp.asc())
            .all()
        )

        # Build a lookup of actual close dates from PositionLog (if available)
        real_closes: dict[str, tuple[float, int]] = {}  # ticker → (close_price, held_days)
        if use_real_holds:
            positions = session.query(PositionLog).filter_by(status="closed").all()
            for pos in positions:
                if pos.close_price and pos.entry_date and pos.close_date:
                    held = (pos.close_date - pos.entry_date).days
                    real_closes[pos.ticker] = (pos.close_price, held)

    if not buy_signals:
        console.print("[yellow]No BUY signals in database to backtest.[/yellow]")
        return

    label = "real holds" if use_real_holds else f"{hold_days}-day hold"
    console.print(f"\n[bold cyan]APEX CAPITAL — Backtest ({label})[/bold cyan]\n")

    table = Table(
        title=f"P&L Summary ({label})",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Date",      width=12)
    table.add_column("Ticker",    width=8)
    table.add_column("Sector",    width=18)
    table.add_column("Entry $",   justify="right", width=9)
    table.add_column("Exit $",    justify="right", width=9)
    table.add_column("Return %",  justify="right", width=10)
    table.add_column("Hold",      justify="right", width=6)
    table.add_column("Score",     justify="right", width=7)
    table.add_column("Regime",    width=10)

    all_returns: list[float]     = []
    all_hold_days: list[int]     = []
    sector_returns: dict[str, list[float]] = {}
    wins = losses = skipped = 0

    for sig in buy_signals:
        ticker      = sig.ticker
        entry_date  = sig.timestamp
        entry_price = sig.price

        if not entry_price or entry_price == 0:
            skipped += 1
            continue

        # Determine sector from stored agent_data JSON
        try:
            ad     = json.loads(sig.agent_data) if sig.agent_data else {}
            sector = (
                ad.get("fundamental", {}).get("sector")
                or ad.get("risk", {}).get("sector")
                or "Unknown"
            )
        except Exception:
            sector = "Unknown"

        regime = sig.regime or "—"

        try:
            df = fetch_history(ticker, period="1y")
            if df.empty:
                skipped += 1
                continue

            df.index = df.index.tz_localize(None) if df.index.tzinfo else df.index

            after_entry = df.loc[df.index >= entry_date]
            if after_entry.empty:
                skipped += 1
                continue

            actual_entry = float(after_entry.iloc[0]["Close"])

            # Use real close if available and requested
            if use_real_holds and ticker in real_closes:
                exit_price, actual_hold = real_closes[ticker]
            elif len(after_entry) > hold_days:
                exit_price   = float(after_entry.iloc[hold_days]["Close"])
                actual_hold  = hold_days
            else:
                exit_price   = float(after_entry.iloc[-1]["Close"])
                actual_hold  = len(after_entry)

            ret_pct = (exit_price - actual_entry) / actual_entry * 100
            all_returns.append(ret_pct)
            all_hold_days.append(actual_hold)
            sector_returns.setdefault(sector, []).append(ret_pct)

            color = "green" if ret_pct >= 0 else "red"
            if ret_pct >= 0:
                wins += 1
            else:
                losses += 1

            table.add_row(
                entry_date.strftime("%Y-%m-%d"),
                ticker,
                sector[:17],
                f"${actual_entry:.2f}",
                f"${exit_price:.2f}",
                f"[{color}]{ret_pct:+.2f}%[/{color}]",
                f"{actual_hold}d",
                f"{sig.weighted_score:.2f}" if sig.weighted_score else "—",
                regime,
            )

        except Exception as e:
            console.print(f"[dim]Skip {ticker}: {e}[/dim]")
            skipped += 1

    console.print(table)

    total_trades = wins + losses
    if not total_trades:
        console.print("[yellow]No completed trades to evaluate.[/yellow]")
        return

    metrics  = _compute_metrics(all_returns, all_hold_days)
    avg_ret  = float(np.mean(all_returns))
    win_rate = wins / total_trades * 100

    console.print(f"\n[bold]═══ Portfolio Metrics ═══[/bold]")
    console.print(
        f"Trades: {total_trades}  |  "
        f"[green]Wins: {wins}[/green]  |  "
        f"[red]Losses: {losses}[/red]  |  "
        f"Skipped: {skipped}"
    )
    console.print(f"Win Rate:         {win_rate:.1f}%")
    color = "green" if avg_ret >= 0 else "red"
    console.print(f"Avg Return:       [{color}]{avg_ret:+.2f}%[/{color}] per trade")
    console.print(f"Avg Hold:         {metrics['avg_hold_days']:.1f} days")
    console.print(f"Sharpe Ratio:     {metrics['sharpe']:+.3f}")
    console.print(f"Sortino Ratio:    {metrics['sortino']:+.3f}")
    console.print(f"Max Drawdown:     [red]{metrics['max_drawdown']:+.2f}%[/red]")

    if len(sector_returns) > 1:
        console.print(f"\n[bold]Win Rate by Sector:[/bold]")
        for sec, rets in sorted(sector_returns.items(), key=lambda x: -len(x[1])):
            s_wins  = sum(1 for r in rets if r >= 0)
            s_total = len(rets)
            s_wr    = s_wins / s_total * 100
            s_avg   = float(np.mean(rets))
            color   = "green" if s_avg >= 0 else "red"
            console.print(
                f"  {sec:<22} {s_wr:5.1f}% win  "
                f"[{color}]{s_avg:+.2f}% avg[/{color}]  "
                f"({s_total} trades)"
            )

    console.print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="APEX CAPITAL Backtest")
    parser.add_argument("--days", type=int, default=BACKTEST_HOLD_DAYS,
                        help=f"Hold period in trading days (default: {BACKTEST_HOLD_DAYS})")
    parser.add_argument("--real-holds", action="store_true",
                        help="Use actual close prices from PositionLog instead of fixed hold period")
    args = parser.parse_args()
    run_backtest(hold_days=args.days, use_real_holds=args.real_holds)
