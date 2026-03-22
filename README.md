# APEX CAPITAL — Autonomous AI Hedge Fund

An autonomous, multi-agent Python system that researches, analyses, and generates
stock buy signals — texting you via Twilio SMS whenever a high-confidence
opportunity is identified.

---

## Architecture

Seven specialized AI agents collaborate on every analysis cycle:

| # | Agent | Role |
|---|-------|------|
| 1 | **Universe Scanner** | Filters S&P 500 + NASDAQ 100 down to 20–40 qualifying tickers |
| 2 | **Technical Agent** | RSI, MACD, Bollinger Bands, SMA crossovers, volume surges, ATR |
| 3 | **Fundamental Agent** | P/E, PEG, P/S, ROE, FCF yield → Claude valuation opinion |
| 4 | **Sentiment Agent** | NewsAPI + Yahoo RSS headlines → Claude sentiment score; Reddit PRAW spike detection |
| 5 | **Macro Agent** | VIX + 10Y yield + DXY + SPY trend → macro environment gate |
| 6 | **Risk Agent** | Earnings proximity, beta, duplicate suppression, position sizing |
| 7 | **Aggregator (CIO)** | Weighted scoring → Claude 3-sentence thesis → SMS if score ≥ 0.72 |

All Claude calls use `claude-opus-4-6` with adaptive thinking.

---

## Quick Start

### 1. Clone & set up the virtual environment

```bash
git clone <repo>
cd apex-capital
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure secrets

```bash
cp .env.example .env
# Fill in ANTHROPIC_API_KEY, Twilio credentials, NEWS_API_KEY
```

### 3. Dry-run (no SMS sent, logs to terminal)

```bash
python main.py --dry-run --run-once
```

### 4. Target specific tickers

```bash
python main.py --dry-run --tickers AAPL MSFT NVDA TSLA
```

### 5. Start the full scheduler (weekdays, 9:30 / 13:00 / 15:30 ET)

```bash
python main.py
```

---

## API Keys

| Key | Where to get it |
|-----|-----------------|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `TWILIO_ACCOUNT_SID` + `TWILIO_AUTH_TOKEN` | [twilio.com/console](https://twilio.com/console) (free trial gives ~$15 credit) |
| `NEWS_API_KEY` | [newsapi.org](https://newsapi.org) — free tier (100 req/day) |
| `REDDIT_CLIENT_ID` + `REDDIT_CLIENT_SECRET` | reddit.com → Preferences → Apps → create script app |

---

## Project Structure

```
apex-capital/
├── main.py                   ← entry point + scheduler
├── config.py                 ← all tunable parameters
├── backtest.py               ← P&L replay tool
├── requirements.txt
├── .env.example
│
├── agents/
│   ├── scan_agent.py         ← Agent 1: Universe scanner
│   ├── technical_agent.py    ← Agent 2: Technical analysis
│   ├── fundamental_agent.py  ← Agent 3: Fundamental analysis
│   ├── sentiment_agent.py    ← Agent 4: Sentiment & news
│   ├── macro_agent.py        ← Agent 5: Macro context
│   ├── risk_agent.py         ← Agent 6: Risk management
│   └── aggregator_agent.py   ← Agent 7: CIO aggregator
│
├── utils/
│   ├── claude_client.py      ← Anthropic SDK wrapper (retry + adaptive thinking)
│   ├── market_data.py        ← yfinance helpers
│   ├── sms.py                ← Twilio SMS sender
│   ├── database.py           ← SQLAlchemy + SQLite signal log
│   └── logger.py             ← Rich terminal logger
│
└── dashboard/
    └── view_signals.py       ← CLI signal viewer
```

---

## Tuning Parameters (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BUY_SIGNAL_THRESHOLD` | `0.72` | Minimum weighted score to fire SMS |
| `MACRO_GATE_THRESHOLD` | `0.40` | Macro score below this → suppress all buys |
| `MAX_BETA` | `2.0` | Stocks above this beta flagged as high-volatility |
| `SUPPRESS_DUPLICATE_DAYS` | `14` | Don't re-signal same ticker within N days |
| `MAX_DAILY_SMS` | `3` | Daily SMS cap |
| `AGENT_WEIGHTS` | see config | Per-agent contribution to final score |

---

## CLI Tools

```bash
# View last 30 signals (color-coded)
python dashboard/view_signals.py

# View last 50 signals
python dashboard/view_signals.py --limit 50

# Backtest past signals (5-day hold by default)
python backtest.py

# Backtest with custom hold period
python backtest.py --days 10
```

---

## SMS Format

```
🚨 APEX CAPITAL — BUY SIGNAL

📈 $AAPL — Apple Inc.
💰 Price: $189.42
⭐ Conviction: 78% (High)

📊 THESIS:
Apple presents a compelling risk-adjusted entry as RSI recovers from
oversold levels while institutional sentiment improves post-earnings
guidance. The golden cross formation and strong FCF yield support a
medium-term upside thesis. Key risk is macro headwinds from rising
real rates compressing tech multiples.

🔢 SIGNALS:
• Technical:    72% ✅
• Fundamental:  80% ✅
• Sentiment:    65% ✅
• Macro:        70% ✅
• Risk Score:   85%

📐 Suggested Size: 3.9% of portfolio
⚠️ Key Risk: Rate sensitivity remains the primary macro headwind.

— APEX CAPITAL AI | 2025-01-15 09:31 ET
_Not financial advice. AI-generated signal._
```

---

## Guardrails

- Max **5% portfolio allocation** per signal
- Every SMS includes the disclaimer: *"Not financial advice. AI-generated signal."*
- **3 SMS/day cap** (configurable)
- Duplicate signals suppressed for **14 days** per ticker
- Macro gate blocks all buys in risk-off environments
- Claude API errors return neutral HOLD (pipeline never crashes)

---

## Disclaimer

This software is for **educational and research purposes only**. It does not
constitute financial advice. Past signal performance does not guarantee future
results. Always do your own research before making investment decisions.
