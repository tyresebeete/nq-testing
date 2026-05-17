"""
NQ Powell Signal Platform — Configuration
All parameters in one place; override via .env or sidebar.
"""
import os
from dataclasses import dataclass, field
from typing import List

# ── Data ──────────────────────────────────────────────────────────────────────
FINNHUB_API_KEY: str = os.getenv("FINNHUB_API_KEY", "")   # set in .env
NQ_SYMBOL: str = "NQ"                  # Finnhub continuous futures symbol
NQ_FINNHUB: str = "NQ:CBOT"            # Finnhub exchange:symbol format

# ── Timeframes ────────────────────────────────────────────────────────────────
TF_1M  = "1"     # Finnhub resolution string
TF_5M  = "5"
TF_1H  = "60"
TF_4H  = "D"     # Resample 1H → 4H internally

# ── Strategy ─────────────────────────────────────────────────────────────────
SESSION_START_HOUR   = 10   # New York time
SESSION_START_MINUTE = 0
SESSION_END_HOUR     = 11
SESSION_END_MINUTE   = 30

HTF_EMA_PERIOD       = 20    # 4H 20 EMA for trend bias
FIB_LEVELS           = [0.5, 0.618]

# Rejection block rules
RB_WICK_BODY_RATIO   = 1.0   # wick must be > body × this ratio

# ── Scoring thresholds ────────────────────────────────────────────────────────
SCORE_MAX            = 10.0
DEFAULT_SCORE_THRESH = 7.0

# ── Risk / Prop firm ─────────────────────────────────────────────────────────
ACCOUNT_SIZE         = 25_000.0
RISK_PER_TRADE_R     = 1.0    # 1R per trade
MIN_RR               = 5.0    # Minimum 1:5 reward:risk
NQ_POINT_VALUE       = 20.0   # $20 per point
TICK_SIZE            = 0.25

COOLDOWN_MINUTES     = 30     # Min gap between signals

# ── Backtest defaults ─────────────────────────────────────────────────────────
BT_DEFAULT_RR        = 5.0
BT_COMMISSION        = 4.20   # $2.10 each side × 2
BT_SLIPPAGE_TICKS    = 1      # 1 tick slippage per fill
BT_RISK_PER_TRADE    = 100.0  # $100 per trade (1R on small account)

# ── UI ────────────────────────────────────────────────────────────────────────
APP_TITLE            = "NQ Powell Signal Platform"
APP_ICON             = "📊"
COLORS = {
    "bull":     "#00d26a",
    "bear":     "#ff4d4d",
    "neutral":  "#888888",
    "accent":   "#7b61ff",
    "bg":       "#0e1117",
    "surface":  "#1c1f26",
    "text":     "#e8eaed",
}
