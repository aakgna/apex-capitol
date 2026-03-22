"""
Agent 7: Conviction Aggregator (Chief Investment Officer)
Weights agent scores, checks threshold, generates CIO thesis via Claude,
computes entry price (market order vs limit), stop loss, and profit target,
logs to SQLite, and returns the final verdict with SMS payload.
"""
from utils.claude_client import ask_claude
from utils.logger import get_logger
from config import (
    AGENT_WEIGHTS, BUY_SIGNAL_THRESHOLD, MACRO_GATE_THRESHOLD,
    ATR_STOP_MULTIPLIER, RISK_REWARD_RATIO, MAX_STOP_LOSS_PCT,
    BB_NEAR_LOWER_BAND_PCT, LIMIT_ORDER_DISCOUNT_PCT, RSI_OVERSOLD,
    RSI_MOMENTUM_HIGH,
    BEAR_SIGNAL_THRESHOLD, BEAR_MAX_POSITION_PCT,
)

logger = get_logger(__name__)

_CIO_SYSTEM = (
    "You are a Chief Investment Officer at a quantitative hedge fund. "
    "Write concise, specific investment theses. "
    "Respond ONLY with valid JSON matching this schema: "
    '{"signal":"BUY"|"HOLD"|"PASS","confidence":0.0-1.0,'
    '"thesis":"string (3 sentences)","key_risk":"string (1 sentence)",'
    '"reasoning":"string"}'
)


# ─── Entry price logic ────────────────────────────────────────────────────────

def _determine_entry(price: float, tech_data: dict) -> dict:
    """
    Decide whether to use a Market Order or a Limit Order.

    Rules (in priority order):
      1. Oversold (RSI < RSI_OVERSOLD) or near Bollinger lower band (< BB_NEAR_LOWER_BAND_PCT)
         → Limit order at current price (already at support)
      2. Breakout (golden_cross AND RSI > RSI_MOMENTUM_HIGH)
         → Market Order (don't miss the breakout)
      3. Otherwise
         → Limit 1% below market (patient entry)
    """
    rsi              = tech_data.get("rsi", 50.0) or 50.0
    bb_pct           = tech_data.get("bb_pct_from_lower", 0.10) or 0.10
    bullish_signals  = tech_data.get("bullish_signals", [])

    is_oversold      = rsi < RSI_OVERSOLD
    near_bb_low      = bb_pct < BB_NEAR_LOWER_BAND_PCT
    is_breakout      = "golden_cross" in bullish_signals and rsi > RSI_MOMENTUM_HIGH

    if is_oversold or near_bb_low:
        return {
            "entry_type":  "limit_support",
            "entry_price": round(price, 2),
            "entry_label": f"Limit @ ${price:.2f} (support level)",
        }
    elif is_breakout:
        return {
            "entry_type":  "market",
            "entry_price": round(price, 2),
            "entry_label": "Market Order (momentum breakout)",
        }
    else:
        limit_price = round(price * (1 - LIMIT_ORDER_DISCOUNT_PCT), 2)
        return {
            "entry_type":  "limit_discount",
            "entry_price": limit_price,
            "entry_label": f"Limit @ ${limit_price:.2f} ({LIMIT_ORDER_DISCOUNT_PCT*100:.0f}% below market)",
        }


# ─── Risk level computation (ATR-based) ──────────────────────────────────────

def _compute_risk_levels(entry_price: float, tech_data: dict) -> dict:
    """
    Compute stop loss and profit target.

    Stop = entry - max(ATR_STOP_MULTIPLIER × ATR, 4% of entry)
    Hard floor: stop never more than MAX_STOP_LOSS_PCT below entry.
    Target = entry + (entry - stop) × RISK_REWARD_RATIO
    """
    atr = tech_data.get("atr")

    if atr and float(atr) > 0:
        raw_stop_dist = ATR_STOP_MULTIPLIER * float(atr)
    else:
        raw_stop_dist = entry_price * 0.04   # 4% fallback

    # Hard floor: never risk more than MAX_STOP_LOSS_PCT
    max_stop_dist = entry_price * MAX_STOP_LOSS_PCT
    stop_dist     = min(raw_stop_dist, max_stop_dist)

    stop_loss    = round(entry_price - stop_dist, 2)
    target_price = round(entry_price + stop_dist * RISK_REWARD_RATIO, 2)

    stop_pct   = round((stop_loss   - entry_price) / entry_price * 100, 2)
    target_pct = round((target_price - entry_price) / entry_price * 100, 2)

    return {
        "stop_loss":          stop_loss,
        "target_price":       target_price,
        "stop_pct":           stop_pct,
        "target_pct":         target_pct,
        "risk_reward_ratio":  RISK_REWARD_RATIO,
    }


# ─── Main aggregator ─────────────────────────────────────────────────────────

def run(
    ticker: str,
    company_name: str,
    price: float,
    technical:   dict,
    fundamental: dict,
    sentiment:   dict,
    macro:       dict,
    risk:        dict,
) -> dict:
    """
    Aggregates all agent results into a final verdict.
    Returns enriched dict ready for SMS formatting.
    """
    logger.info(f"[AGGREGATOR] Aggregating signals for {ticker}")

    # ── Pull regime from macro data ─────────────────────────────────────────
    macro_data = macro.get("data", {})
    regime     = macro_data.get("regime", "transition")

    # ── Macro gate ─────────────────────────────────────────────────────────
    macro_score = float(macro.get("confidence", 0.5))
    if macro_score < MACRO_GATE_THRESHOLD:
        logger.warning(f"[AGGREGATOR] Macro gate blocked {ticker} (macro={macro_score:.2f})")
        return {
            "ticker":         ticker,
            "signal":         "PASS",
            "confidence":     0.0,
            "weighted_score": 0.0,
            "thesis":         f"Blocked by macro gate (score={macro_score:.2f})",
            "key_risk":       "Unfavourable macro environment",
            "agent_scores":   {},
            "position_size_pct": 0.0,
            "sms_ready":      False,
            "regime":         regime,
        }

    # ── Duplicate / risk suppression ───────────────────────────────────────
    if risk.get("signal") == "PASS":
        return {
            "ticker":         ticker,
            "signal":         "PASS",
            "confidence":     0.0,
            "weighted_score": 0.0,
            "thesis":         risk.get("reasoning", "Suppressed by risk agent"),
            "key_risk":       "See risk agent",
            "agent_scores":   {},
            "position_size_pct": 0.0,
            "sms_ready":      False,
            "regime":         regime,
        }

    # ── Weighted score ──────────────────────────────────────────────────────
    scores = {
        "technical":   float(technical.get("confidence", 0.5)),
        "fundamental": float(fundamental.get("confidence", 0.5)),
        "sentiment":   float(sentiment.get("confidence", 0.5)),
        "macro":       macro_score,
        "risk":        float(risk.get("confidence", 0.5)),
    }

    weighted = sum(scores[k] * AGENT_WEIGHTS[k] for k in AGENT_WEIGHTS)
    weighted = round(weighted, 4)

    # Bear regime: raise the conviction bar and cap position size
    effective_threshold = BEAR_SIGNAL_THRESHOLD if regime == "bear" else BUY_SIGNAL_THRESHOLD
    signal    = "BUY" if weighted >= effective_threshold else "HOLD"
    sms_ready = signal == "BUY"

    if regime == "bear" and sms_ready:
        logger.info(f"[AGGREGATOR] Bear regime — using higher threshold {BEAR_SIGNAL_THRESHOLD}")

    # ── Entry price + stop/target ───────────────────────────────────────────
    tech_data = technical.get("data", {})
    entry     = _determine_entry(price, tech_data)
    levels    = _compute_risk_levels(entry["entry_price"], tech_data)

    # Bear regime: cap position size
    position_pct = risk.get("data", {}).get("position_size_pct", 0.0)
    if regime == "bear":
        position_pct = min(position_pct, BEAR_MAX_POSITION_PCT * 100)

    # ── CIO thesis via Claude ───────────────────────────────────────────────
    summaries = {
        "technical":   technical.get("reasoning", ""),
        "fundamental": fundamental.get("reasoning", ""),
        "sentiment":   sentiment.get("reasoning", ""),
        "macro":       macro.get("reasoning", ""),
        "risk":        risk.get("reasoning", ""),
    }

    prompt = (
        f"You are a CIO reviewing a {'BUY' if sms_ready else 'borderline'} signal for {ticker} "
        f"({company_name}) at ${price:.2f}.\n\n"
        f"Weighted conviction score: {weighted:.2f} (threshold: {effective_threshold})\n"
        f"Market regime: {regime.upper()}\n"
        f"Entry: {entry['entry_label']}\n"
        f"Stop Loss: ${levels['stop_loss']:.2f} ({levels['stop_pct']:+.1f}%)\n"
        f"Target: ${levels['target_price']:.2f} ({levels['target_pct']:+.1f}%)\n\n"
        f"Team analysis:\n"
        f"- Technical ({scores['technical']:.2f}):   {summaries['technical'][:200]}\n"
        f"- Fundamental ({scores['fundamental']:.2f}): {summaries['fundamental'][:200]}\n"
        f"- Sentiment ({scores['sentiment']:.2f}):   {summaries['sentiment'][:200]}\n"
        f"- Macro ({scores['macro']:.2f}):          {summaries['macro'][:200]}\n"
        f"- Risk ({scores['risk']:.2f}):            {summaries['risk'][:200]}\n\n"
        f"Write a 3-sentence investment thesis for an SMS alert. "
        f"Be specific about the catalyst, entry rationale, and key risk.\n"
        f"Return ONLY JSON."
    )

    cio = ask_claude(prompt, system=_CIO_SYSTEM, max_tokens=512)
    thesis   = cio.get("thesis", f"Conviction score {weighted:.2f} across 5 agent signals.")
    key_risk = cio.get("key_risk", "Market conditions may change rapidly.")

    return {
        "ticker":            ticker,
        "company_name":      company_name,
        "price":             price,
        "signal":            signal,
        "confidence":        weighted,
        "weighted_score":    weighted,
        "thesis":            thesis,
        "key_risk":          key_risk,
        "reasoning":         cio.get("reasoning", ""),
        "agent_scores":      scores,
        "position_size_pct": position_pct,
        "sms_ready":         sms_ready,
        # Entry / risk fields
        "entry_label":       entry["entry_label"],
        "entry_type":        entry["entry_type"],
        "entry_price":       entry["entry_price"],
        "stop_loss":         levels["stop_loss"],
        "target_price":      levels["target_price"],
        "stop_pct":          levels["stop_pct"],
        "target_pct":        levels["target_pct"],
        "risk_reward_ratio": levels["risk_reward_ratio"],
        "regime":            regime,
        "agent_data": {
            "technical":   technical.get("data", {}),
            "fundamental": fundamental.get("data", {}),
            "sentiment":   sentiment.get("data", {}),
            "macro":       macro_data,
            "risk":        risk.get("data", {}),
        },
    }
