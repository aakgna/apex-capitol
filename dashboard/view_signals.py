"""
CLI dashboard — shows last 30 signals with Rich color coding.
Usage: python dashboard/view_signals.py
"""
import sys
import os

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rich.console import Console
from rich.table import Table
from rich import box
from datetime import datetime

from utils.database import init_db, get_recent_signals
from config import BUY_SIGNAL_THRESHOLD, NEAR_MISS_THRESHOLD

console = Console()


def render_table(limit: int = 30) -> None:
    init_db()
    signals = get_recent_signals(limit=limit)

    if not signals:
        console.print("[yellow]No signals in database yet.[/yellow]")
        return

    table = Table(
        title="APEX CAPITAL — Recent Signals",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan",
    )

    table.add_column("Time",        style="dim",   width=17)
    table.add_column("Ticker",      style="bold",  width=8)
    table.add_column("Company",                    width=22)
    table.add_column("Price",       justify="right", width=8)
    table.add_column("Score",       justify="right", width=7)
    table.add_column("Signal",      justify="center", width=8)
    table.add_column("SMS",         justify="center", width=5)
    table.add_column("Tech",        justify="right", width=6)
    table.add_column("Fund",        justify="right", width=6)
    table.add_column("Sent",        justify="right", width=6)
    table.add_column("Macro",       justify="right", width=7)
    table.add_column("Risk",        justify="right", width=6)
    table.add_column("Thesis",                      width=40)

    for sig in signals:
        score = sig.weighted_score or 0.0

        if sig.sms_sent:
            row_style = "bold green"
            signal_cell = "[bold green]BUY 🚨[/bold green]"
        elif score >= NEAR_MISS_THRESHOLD:
            row_style = "yellow"
            signal_cell = f"[yellow]{sig.signal}[/yellow]"
        else:
            row_style = "dim"
            signal_cell = sig.signal or "PASS"

        ts = sig.timestamp.strftime("%m-%d %H:%M") if sig.timestamp else "—"

        table.add_row(
            ts,
            sig.ticker or "—",
            (sig.company_name or "")[:22],
            f"${sig.price:.2f}" if sig.price else "—",
            f"{score:.2f}",
            signal_cell,
            "✅" if sig.sms_sent else "—",
            f"{(sig.technical_score or 0):.2f}",
            f"{(sig.fundamental_score or 0):.2f}",
            f"{(sig.sentiment_score or 0):.2f}",
            f"{(sig.macro_score or 0):.2f}",
            f"{(sig.risk_score or 0):.2f}",
            (sig.cio_thesis or "")[:40],
            style=row_style,
        )

    console.print(table)
    console.print(
        f"\n[dim]🟢 BUY sent  🟡 Near-miss (≥{NEAR_MISS_THRESHOLD:.0%})  ⚫ Pass[/dim]"
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="APEX CAPITAL — Signal Dashboard")
    parser.add_argument("--limit", type=int, default=30, help="Number of signals to show")
    args = parser.parse_args()
    render_table(limit=args.limit)
