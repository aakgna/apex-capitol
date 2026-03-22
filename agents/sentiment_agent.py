"""
Agent 4: Sentiment & News
Fetches last 72h headlines via NewsAPI (or Yahoo RSS fallback),
optionally checks Reddit PRAW for mention velocity,
blends Claude sentiment score with options flow (put/call ratio)
as a smart-money confirmation signal.
"""
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests
import yfinance as yf
from dotenv import load_dotenv

from utils.claude_client import ask_claude
from utils.logger import get_logger
from config import NEWS_LOOKBACK_HOURS, MAX_HEADLINES, REDDIT_MENTION_SPIKE, OPTIONS_FLOW_WEIGHT

load_dotenv()
logger = get_logger(__name__)

_SYSTEM = (
    "You are a financial sentiment analyst. "
    "Respond ONLY with valid JSON matching this schema: "
    '{"signal":"BUY"|"HOLD"|"PASS","confidence":0.0-1.0,'
    '"reasoning":"string","data":{"overall_sentiment":"positive|neutral|negative",'
    '"key_catalyst":"string","risk_flags":[]}}'
)


def _fetch_newsapi(ticker: str, company_name: str) -> list[str]:
    api_key = os.getenv("NEWS_API_KEY", "")
    if not api_key:
        return []
    try:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=NEWS_LOOKBACK_HOURS)).isoformat()
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q":        f"{ticker} OR {company_name}",
                "from":     cutoff,
                "sortBy":   "publishedAt",
                "pageSize": MAX_HEADLINES,
                "apiKey":   api_key,
                "language": "en",
            },
            timeout=10,
        )
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        return [a.get("title", "") + ". " + (a.get("description") or "") for a in articles]
    except Exception as e:
        logger.warning(f"[SENTIMENT] NewsAPI failed for {ticker}: {e}")
        return []


def _fetch_yahoo_rss(ticker: str) -> list[str]:
    """Fallback: Yahoo Finance RSS feed."""
    try:
        url  = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        resp = requests.get(url, timeout=8, headers={"User-Agent": "apex-capital/1.0"})
        if resp.status_code != 200:
            return []
        import xml.etree.ElementTree as ET
        root  = ET.fromstring(resp.text)
        items = root.findall(".//item")
        headlines = []
        for item in items[:MAX_HEADLINES]:
            title = item.findtext("title") or ""
            desc  = item.findtext("description") or ""
            headlines.append(f"{title}. {desc}")
        return headlines
    except Exception as e:
        logger.warning(f"[SENTIMENT] Yahoo RSS failed for {ticker}: {e}")
        return []


def _reddit_mention_spike(ticker: str) -> Optional[float]:
    """
    Returns ratio of current 24h mentions vs baseline, or None if PRAW not configured.
    """
    client_id     = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent    = os.getenv("REDDIT_USER_AGENT", "apex-capital:v1.0")
    if not (client_id and client_secret):
        return None
    try:
        import praw
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        subreddits = ["investing", "stocks", "wallstreetbets"]
        count_24h  = 0
        for sub in subreddits:
            for post in reddit.subreddit(sub).search(ticker, sort="new", time_filter="day", limit=50):
                if ticker.upper() in post.title.upper():
                    count_24h += 1
        # Rough baseline (historical average per ticker in these subs ≈ 2-5)
        baseline   = 3
        ratio      = count_24h / baseline if baseline else 1
        return round(ratio, 2)
    except Exception as e:
        logger.warning(f"[SENTIMENT] Reddit failed for {ticker}: {e}")
        return None


def _get_options_flow(ticker: str) -> Optional[float]:
    """
    Smart-money signal via put/call volume ratio.
    Returns a 0.0-1.0 score (bullish → 1.0, bearish → 0.0).
    Returns None if options data is unavailable or illiquid (< 100 total contracts).
    """
    try:
        t      = yf.Ticker(ticker)
        exps   = t.options
        if not exps:
            return None
        # Use nearest expiration
        chain  = t.option_chain(exps[0])
        calls  = chain.calls
        puts   = chain.puts

        call_vol = float(calls["volume"].fillna(0).sum())
        put_vol  = float(puts["volume"].fillna(0).sum())
        total    = call_vol + put_vol

        if total < 100:
            return None  # Illiquid — don't use

        pc_ratio = put_vol / (call_vol + 1e-9)
        # P/C = 0 (all calls, very bullish) → 1.0
        # P/C = 3 (3x more puts, bearish)   → 0.0
        score = max(0.0, min(1.0, 1.0 - pc_ratio / 3.0))
        return round(score, 4)
    except Exception as e:
        logger.warning(f"[SENTIMENT] Options flow failed for {ticker}: {e}")
        return None


def run(ticker: str, company_name: str = "") -> dict:
    logger.info(f"[SENTIMENT] Analysing {ticker}")
    try:
        headlines = _fetch_newsapi(ticker, company_name)
        if not headlines:
            headlines = _fetch_yahoo_rss(ticker)

        reddit_ratio = _reddit_mention_spike(ticker)
        reddit_note  = ""
        if reddit_ratio is not None:
            if reddit_ratio >= REDDIT_MENTION_SPIKE:
                reddit_note = f" Reddit mentions spiked {reddit_ratio:.1f}x baseline."
            else:
                reddit_note = f" Reddit mentions at {reddit_ratio:.1f}x baseline (normal)."

        if not headlines:
            return _neutral(ticker, "No headlines found")

        headlines_text = "\n".join(f"- {h}" for h in headlines[:MAX_HEADLINES])
        prompt = (
            f"Analyse the sentiment of these recent news headlines for ${ticker}:{reddit_note}\n\n"
            f"{headlines_text}\n\n"
            f"Return ONLY JSON. Weight institutional/business news higher than retail chatter."
        )

        result = ask_claude(prompt, system=_SYSTEM, max_tokens=512)
        result["ticker"] = ticker
        result.setdefault("data", {})
        result["data"]["headline_count"] = len(headlines)
        result["data"]["reddit_ratio"]   = reddit_ratio

        # Blend options flow (smart-money signal) into Claude's sentiment score
        options_score = _get_options_flow(ticker)
        result["data"]["options_flow_score"] = options_score
        if options_score is not None:
            claude_conf = float(result.get("confidence", 0.5))
            blended     = (1 - OPTIONS_FLOW_WEIGHT) * claude_conf + OPTIONS_FLOW_WEIGHT * options_score
            result["confidence"] = round(blended, 3)
            logger.info(f"[SENTIMENT] {ticker} options P/C score={options_score:.2f}, blended={result['confidence']:.3f}")

        return result

    except Exception as e:
        logger.error(f"[SENTIMENT] {ticker} error: {e}")
        return _neutral(ticker, str(e))


def _neutral(ticker: str, reason: str) -> dict:
    return {"ticker": ticker, "signal": "HOLD", "confidence": 0.5,
            "reasoning": reason, "data": {}}
