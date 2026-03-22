"""
Agent 3: Fundamental Analysis
Pulls P/E, forward P/E, PEG, P/S, D/E, current ratio, ROE, revenue growth,
earnings growth, FCF yield — then asks Claude to assess attractiveness.
"""
from utils.market_data import fetch_ticker_info
from utils.claude_client import ask_claude
from utils.logger import get_logger
from config import MIN_ROE

logger = get_logger(__name__)

_SYSTEM = (
    "You are a CFA-level fundamental analyst. "
    "Respond ONLY with valid JSON matching this schema: "
    '{"signal":"BUY"|"HOLD"|"PASS","confidence":0.0-1.0,'
    '"reasoning":"string","data":{"key_strengths":[],"key_weaknesses":[]}}'
)


def run(ticker: str) -> dict:
    logger.info(f"[FUNDAMENTAL] Analysing {ticker}")
    try:
        info = fetch_ticker_info(ticker)
        if not info:
            return _neutral(ticker, "No info available")

        sector            = info.get("sector", "Unknown")
        pe                = info.get("trailingPE")
        fwd_pe            = info.get("forwardPE")
        peg               = info.get("pegRatio")
        ps                = info.get("priceToSalesTrailing12Months")
        de                = info.get("debtToEquity")
        current_ratio     = info.get("currentRatio")
        roe               = info.get("returnOnEquity")
        rev_growth        = info.get("revenueGrowth")
        earn_growth       = info.get("earningsGrowth")
        fcf               = info.get("freeCashflow")
        market_cap        = info.get("marketCap")
        fcf_yield         = (fcf / market_cap) if (fcf and market_cap and market_cap > 0) else None

        metrics = {
            "ticker":             ticker,
            "sector":             sector,
            "trailing_pe":        pe,
            "forward_pe":         fwd_pe,
            "peg_ratio":          peg,
            "price_to_sales":     ps,
            "debt_to_equity":     de,
            "current_ratio":      current_ratio,
            "roe_pct":            round(roe * 100, 2) if roe else None,
            "revenue_growth_pct": round(rev_growth * 100, 2) if rev_growth else None,
            "earnings_growth_pct":round(earn_growth * 100, 2) if earn_growth else None,
            "fcf_yield_pct":      round(fcf_yield * 100, 2) if fcf_yield else None,
        }

        prompt = (
            f"Evaluate the fundamentals for {ticker} ({sector} sector).\n"
            f"Metrics: {metrics}\n\n"
            f"Is this stock attractively valued? Consider:\n"
            f"- P/E vs sector average (~20x is fair for most sectors)\n"
            f"- Positive free cash flow yield preferred\n"
            f"- ROE > {MIN_ROE}% is a quality signal\n"
            f"- Low debt-to-equity preferred\n\n"
            f"Return ONLY JSON per the schema."
        )

        result = ask_claude(prompt, system=_SYSTEM, max_tokens=600)
        result["ticker"] = ticker
        result.setdefault("data", {})
        result["data"]["raw_metrics"] = metrics
        return result

    except Exception as e:
        logger.error(f"[FUNDAMENTAL] {ticker} error: {e}")
        return _neutral(ticker, str(e))


def _neutral(ticker: str, reason: str) -> dict:
    return {"ticker": ticker, "signal": "HOLD", "confidence": 0.5,
            "reasoning": reason, "data": {}}
