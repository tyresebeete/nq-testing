# NQ Powell Signal Platform

**Signal-generation, visualization & backtesting for NQ Nasdaq-100 futures.**
Modified from `tpt-future-bot` — all auto-execution removed.
Manual execution on Tradovate only.

---

## What it does

| Module | Function |
|---|---|
| **Data** | Fetches 1-min OHLCV from Finnhub; resamples to 5m/1H/4H internally |
| **Strategy** | 4H 20 EMA trend bias → 1H liquidity sweeps (NY session) → Fib zones → 5m rejection blocks |
| **Scoring** | 0–10 composite score across 5 dimensions |
| **Backtest** | Walk-forward sequential simulation; no lookahead bias |
| **Journal** | CSV-based signal/trade log with export |
| **UI** | Streamlit dashboard — signals, charts, backtest, journal |

## What it does NOT do

- ❌ No auto-execution
- ❌ No broker connection
- ❌ No order placement of any kind
- ❌ No Tradovate API calls

---

## Quick Start

```bash
# 1. Install deps
pip install -r requirements.txt

# 2. (Optional) Set API key
cp .env.example .env
# Edit .env: FINNHUB_API_KEY=your_key_here
# Leave blank to use realistic synthetic NQ data

# 3. Run
streamlit run main.py
```

Open http://localhost:8501

---

## Strategy Logic

### 1. HTF Trend (4H 20 EMA)
- Price above 4H 20 EMA → bullish bias
- Price below → bearish bias

### 2. Liquidity Sweeps (1H, NY session 10:00–11:30)
- **Bullish sweep**: 1m candle wicks below prev 1H low, closes back above
- **Bearish sweep**: 1m candle wicks above prev 1H high, closes back below
- PO3 / manipulation pattern

### 3. Fibonacci Entry Zone (0.5–0.618)
- Measured from sweep extreme to prior level
- Entry mid-point of the 50–61.8% band

### 4. Rejection Block Confirmation (5m)
- **Bullish RB**: lower wick > body, candle closes green
- **Bearish RB**: upper wick > body, candle closes red
- Must appear within 25 min after sweep

### 5. Scoring (0–10)
| Component | Max | Criteria |
|---|---|---|
| HTF Trend Strength | 2.5 | Bias + EMA distance |
| Sweep Quality | 2.5 | Excess % — ideal 0.05–0.20% |
| Wick/Body Ratio | 2.0 | RB quality — 3x+ = max |
| Session Timing | 1.5 | Best 10:10–10:35 NY |
| Structure | 1.5 | Trending vs consolidating |

---

## Project Structure

```
nq_platform/
├── main.py                    # Streamlit entry point
├── requirements.txt
├── .env.example
└── app/
    ├── config.py              # All config constants
    ├── data/
    │   └── fetcher.py         # Finnhub + synthetic data
    ├── strategy/
    │   ├── indicators.py      # EMA, sweeps, Fib, RBs
    │   └── signal_detector.py # Full detection pipeline
    ├── scoring/
    │   └── engine.py          # 0-10 composite scorer
    ├── backtester/
    │   └── engine.py          # Walk-forward backtester
    ├── charts/
    │   └── builder.py         # Plotly charts
    ├── ui/
    │   └── journal.py         # CSV journal
    └── exports/               # CSV output dir
```

---

## Prop Firm Notes (25K Apex)

- 1R risk per trade
- Default min 1:5 R:R
- 30-min cooldown between signals
- Signals scored 0–10; only ≥7 displayed by default
- No same-session compounding
- All execution manual — you control entry, sizing, and risk

---

## Disclaimer

Educational and analytical tool only. Not financial advice.  
Futures trading involves substantial risk of loss.  
Past backtest performance does not guarantee future results.
