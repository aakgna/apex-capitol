"""
APEX CAPITAL — Central configuration and tunable parameters.
All thresholds and weights live here; never touch agent code to tune them.
"""

# ─── Signal Thresholds ──────────────────────────────────────────────────────
BUY_SIGNAL_THRESHOLD = 0.72      # Weighted score required to fire SMS
NEAR_MISS_THRESHOLD  = 0.60      # Show as yellow in dashboard

# ─── Universe Filters ───────────────────────────────────────────────────────
MIN_MARKET_CAP       = 2_000_000_000   # $2B
MIN_AVG_VOLUME       = 500_000
MIN_PRICE            = 10.0
MAX_PRICE            = 500.0
UNIVERSE_SCAN_LIMIT  = 40              # Max tickers per run

# ─── Technical Analysis ─────────────────────────────────────────────────────
RSI_OVERSOLD         = 35
RSI_MOMENTUM_LOW     = 50
RSI_MOMENTUM_HIGH    = 65
VOLUME_SURGE_FACTOR  = 1.5             # x times 20-day avg
MAX_BETA             = 2.0

# ─── Multi-Factor Quantitative Scoring ──────────────────────────────────────
MAX_REALIZED_VOL_PCT  = 40.0           # Penalise 30-day annualised vol > 40%
MULTI_FACTOR_WEIGHT   = 0.40           # New quant factors vs old signal count

# ─── Entry Logic ─────────────────────────────────────────────────────────────
BB_NEAR_LOWER_BAND_PCT    = 0.02       # Within 2% of Bollinger lower band = support
LIMIT_ORDER_DISCOUNT_PCT  = 0.01       # Default limit 1% below market

# ─── Trade Risk Levels ───────────────────────────────────────────────────────
ATR_STOP_MULTIPLIER   = 2.0            # Stop = entry − 2x ATR
RISK_REWARD_RATIO     = 2.5            # Target = entry + (risk) × 2.5
MAX_STOP_LOSS_PCT     = 0.08           # Hard floor: stop never > 8% below entry
MAX_HOLD_DAYS         = 30             # Maximum position hold period (days)

# ─── Fundamental Analysis ───────────────────────────────────────────────────
MIN_ROE              = 15.0            # %

# ─── Sentiment ──────────────────────────────────────────────────────────────
REDDIT_MENTION_SPIKE = 2.0             # 200% increase = 3x baseline
NEWS_LOOKBACK_HOURS  = 72
MAX_HEADLINES        = 10

# ─── Risk Management ────────────────────────────────────────────────────────
EARNINGS_WARNING_DAYS    = 10
DIVIDEND_WARNING_DAYS    = 5
SUPPRESS_DUPLICATE_DAYS  = 14          # Suppress same ticker within N days
MAX_PORTFOLIO_ALLOCATION = 0.05        # 5% max per signal

# ─── Portfolio Management ────────────────────────────────────────────────────
MAX_OPEN_POSITIONS    = 8              # Max simultaneous open positions
MAX_SECTOR_ALLOCATION = 0.20           # Max 20% of portfolio in any one sector

# ─── Macro Gate ─────────────────────────────────────────────────────────────
MACRO_GATE_THRESHOLD      = 0.40       # Below this score → suppress all buys
MACRO_CACHE_HOURS         = 1          # Re-fetch macro data if older than N hours

# ─── Regime Detection ────────────────────────────────────────────────────────
REGIME_BULL_VIX_THRESHOLD = 20         # VIX < 20 = bull
REGIME_BEAR_VIX_THRESHOLD = 30         # VIX > 30 = bear
BEAR_SIGNAL_THRESHOLD     = 0.80       # Higher conviction bar in bear regime
BEAR_MAX_POSITION_PCT     = 0.02       # 2% max allocation in bear regime

# ─── Agent Weights (must sum to 1.0) ────────────────────────────────────────
AGENT_WEIGHTS = {
    "technical":   0.25,
    "fundamental": 0.25,
    "sentiment":   0.20,
    "macro":       0.15,
    "risk":        0.15,
}

# ─── SMS / Alerts ────────────────────────────────────────────────────────────
MAX_DAILY_SMS         = 3
SMS_DISCLAIMER        = "Not financial advice. AI-generated signal."

# ─── Scheduler ──────────────────────────────────────────────────────────────
# Three daily runs on weekdays (Eastern Time)
SCHEDULE_TIMES_ET = [
    {"hour": 9,  "minute": 30},
    {"hour": 13, "minute": 0},
    {"hour": 15, "minute": 30},
]

# ─── Database ────────────────────────────────────────────────────────────────
DB_URL = "sqlite:///apex_capital.db"

# ─── Universe / Scan ─────────────────────────────────────────────────────────
MIN_RS_RATING         = 60             # Min Relative Strength percentile (0-100)
TOP_SECTORS_COUNT     = 3              # Boost stocks in top N sectors
SECTOR_BOOST_FACTOR   = 0.10           # Score bonus for leading-sector stocks
SECTOR_LOOKBACK_DAYS  = 20             # Days for sector performance window
SECTOR_ETFS           = [
    "XLK", "XLF", "XLV", "XLE", "XLI",
    "XLC", "XLRE", "XLU", "XLP", "XLB", "XLY",
]

# ─── Options Flow ────────────────────────────────────────────────────────────
OPTIONS_FLOW_WEIGHT   = 0.15           # Options signal weight in sentiment blend

# ─── Backtest ────────────────────────────────────────────────────────────────
BACKTEST_HOLD_DAYS = 30                # Hold period for P&L calculation (1-month strategy)

# ─── Claude ──────────────────────────────────────────────────────────────────
CLAUDE_MODEL       = "claude-opus-4-6"
CLAUDE_MAX_TOKENS  = 1024
CLAUDE_MAX_RETRIES = 3
