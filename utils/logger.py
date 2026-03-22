"""
Rich-based terminal logger for APEX CAPITAL.
"""
from rich.console import Console
from rich.theme import Theme
from rich.logging import RichHandler
import logging

_theme = Theme({
    "info":    "cyan",
    "warning": "yellow",
    "error":   "bold red",
    "success": "bold green",
    "ticker":  "bold magenta",
    "score":   "bold blue",
})

console = Console(theme=_theme)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, markup=True)],
    )
    return logging.getLogger(name)


def log_signal(ticker: str, score: float, sent_sms: bool) -> None:
    color = "success" if sent_sms else ("warning" if score >= 0.60 else "info")
    icon  = "🚨" if sent_sms else ("⚠️" if score >= 0.60 else "•")
    console.print(
        f"[{color}]{icon} [{ticker}] score={score:.2f}  sms={'YES' if sent_sms else 'no'}[/{color}]"
    )
