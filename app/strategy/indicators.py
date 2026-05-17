"""
app/strategy/indicators.py
Pure calculation functions — no side effects, no execution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Basic indicators
# ─────────────────────────────────────────────────────────────────────────────
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"]  - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


# ─────────────────────────────────────────────────────────────────────────────
# HTF Trend — 4H 20 EMA
# ─────────────────────────────────────────────────────────────────────────────
def htf_trend(df_4h: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Returns a Series aligned to df_4h index:
      +1 = bullish (price above EMA)
      -1 = bearish (price below EMA)
       0 = neutral
    """
    e = ema(df_4h["close"], period)
    trend = pd.Series(0, index=df_4h.index, dtype=int)
    trend[df_4h["close"] > e] = 1
    trend[df_4h["close"] < e] = -1
    return trend


def current_htf_bias(df_4h: pd.DataFrame, period: int = 20) -> int:
    """Return the most recent HTF trend value."""
    t = htf_trend(df_4h, period)
    return int(t.iloc[-1]) if len(t) > 0 else 0


def htf_ema_distance_pct(df_4h: pd.DataFrame, period: int = 20) -> float:
    """How far (%) is price from the 4H EMA — proxy for trend strength."""
    e = ema(df_4h["close"], period)
    last_close = df_4h["close"].iloc[-1]
    last_ema   = e.iloc[-1]
    return abs((last_close - last_ema) / last_ema) * 100


# ─────────────────────────────────────────────────────────────────────────────
# Liquidity Sweeps — PO3 style manipulation
# ─────────────────────────────────────────────────────────────────────────────
def detect_liquidity_sweeps(
    df_1h: pd.DataFrame,
    df_1m: pd.DataFrame,
    session_start: tuple[int, int] = (10, 0),
    session_end:   tuple[int, int] = (11, 30),
    lookback_bars: int = 5,
) -> pd.DataFrame:
    """
    Detect when a 1-minute candle sweeps a previous 1H high/low
    during the NY session window.

    Returns a DataFrame of sweep events with columns:
      datetime, sweep_type (high/low), sweep_price, prev_level,
      excess_pct, session_bar, candle_idx
    """
    sweeps = []

    # Localise to NY time for session filtering
    df_1m_ny = df_1m.copy()
    try:
        df_1m_ny.index = df_1m_ny.index.tz_convert("America/New_York")
    except Exception:
        pass  # index already naive — work with it

    s_start = session_start[0] * 60 + session_start[1]
    s_end   = session_end[0]   * 60 + session_end[1]

    # Pre-compute 1H high/low arrays (shift so no look-ahead)
    df_1h_shifted = df_1h[["high", "low"]].shift(1).dropna()

    for i, (ts, row) in enumerate(df_1m_ny.iterrows()):
        bar_min = ts.hour * 60 + ts.minute
        if not (s_start <= bar_min <= s_end):
            continue

        # Find the most recent 1H bar prior to this 1m bar
        ts_utc = ts if ts.tzinfo is None else ts.astimezone(timezone_utc)
        prior_1h = df_1h_shifted[df_1h_shifted.index < ts_utc] if hasattr(ts, "tz_convert") else df_1h_shifted
        if len(prior_1h) < lookback_bars:
            continue

        recent = prior_1h.iloc[-lookback_bars:]
        prev_high = recent["high"].max()
        prev_low  = recent["low"].min()

        # Bullish sweep: low of candle dips below prev 1H low then closes above
        if row["low"] < prev_low and row["close"] > prev_low:
            excess = (prev_low - row["low"]) / prev_low * 100
            sweeps.append({
                "datetime":    ts,
                "sweep_type":  "low",
                "sweep_price": row["low"],
                "prev_level":  prev_low,
                "excess_pct":  excess,
                "candle_open": row["open"],
                "candle_close": row["close"],
                "candle_high": row["high"],
                "candle_low":  row["low"],
            })

        # Bearish sweep: high exceeds prev 1H high then closes below
        elif row["high"] > prev_high and row["close"] < prev_high:
            excess = (row["high"] - prev_high) / prev_high * 100
            sweeps.append({
                "datetime":    ts,
                "sweep_type":  "high",
                "sweep_price": row["high"],
                "prev_level":  prev_high,
                "excess_pct":  excess,
                "candle_open": row["open"],
                "candle_close": row["close"],
                "candle_high": row["high"],
                "candle_low":  row["low"],
            })

    return pd.DataFrame(sweeps) if sweeps else pd.DataFrame(
        columns=["datetime","sweep_type","sweep_price","prev_level",
                 "excess_pct","candle_open","candle_close","candle_high","candle_low"]
    )


try:
    from datetime import timezone as _tz
    timezone_utc = _tz.utc
except ImportError:
    timezone_utc = None


# ─────────────────────────────────────────────────────────────────────────────
# Fibonacci Retracement Zones
# ─────────────────────────────────────────────────────────────────────────────
def fibonacci_zones(
    sweep_high: float,
    sweep_low: float,
    levels: list[float] = None,
) -> dict[float, float]:
    """
    Return Fibonacci retracement price levels.
    For a bullish setup: high = liquidity sweep high, low = recent swing low.
    For a bearish setup: reverse.
    levels default: [0.5, 0.618]
    """
    if levels is None:
        levels = [0.5, 0.618]
    rng = sweep_high - sweep_low
    return {lvl: sweep_high - rng * lvl for lvl in levels}


def fib_entry_zone(
    direction: str,
    swing_high: float,
    swing_low: float,
) -> tuple[float, float]:
    """
    Returns (entry_low, entry_high) of the 0.5-0.618 fib entry band.
    direction: 'bull' or 'bear'
    """
    rng = swing_high - swing_low
    fib50  = swing_high - rng * 0.5
    fib618 = swing_high - rng * 0.618
    if direction == "bull":
        return (min(fib50, fib618), max(fib50, fib618))
    else:
        # For bearish: fibs measured from low up
        fib50  = swing_low + rng * 0.5
        fib618 = swing_low + rng * 0.618
        return (min(fib50, fib618), max(fib50, fib618))


# ─────────────────────────────────────────────────────────────────────────────
# Rejection Block Detection (5-minute)
# ─────────────────────────────────────────────────────────────────────────────
def candle_parts(row: pd.Series) -> tuple[float, float, float]:
    """Returns (body_size, upper_wick, lower_wick) for a candle row."""
    body  = abs(row["close"] - row["open"])
    upper = row["high"] - max(row["open"], row["close"])
    lower = min(row["open"], row["close"]) - row["low"]
    return body, upper, lower


def is_bullish_rejection_block(row: pd.Series, ratio: float = 1.0) -> bool:
    """
    Bullish RB:
    - lower wick > body × ratio
    - candle closes bullish (close > open)
    """
    body, _, lower = candle_parts(row)
    return (
        row["close"] > row["open"]
        and body > 0
        and lower > body * ratio
    )


def is_bearish_rejection_block(row: pd.Series, ratio: float = 1.0) -> bool:
    """
    Bearish RB:
    - upper wick > body × ratio
    - candle closes bearish (close < open)
    """
    body, upper, _ = candle_parts(row)
    return (
        row["close"] < row["open"]
        and body > 0
        and upper > body * ratio
    )


def detect_rejection_blocks(
    df_5m: pd.DataFrame,
    ratio: float = 1.0,
) -> pd.DataFrame:
    """
    Scan the 5m DataFrame and return all valid rejection block candles
    with type (bull/bear), wick/body ratio, and position.
    """
    records = []
    for ts, row in df_5m.iterrows():
        body, upper, lower = candle_parts(row)
        if body == 0:
            continue

        if is_bullish_rejection_block(row, ratio):
            records.append({
                "datetime":   ts,
                "rb_type":    "bull",
                "wick_ratio": lower / body,
                "open":  row["open"],
                "high":  row["high"],
                "low":   row["low"],
                "close": row["close"],
            })
        elif is_bearish_rejection_block(row, ratio):
            records.append({
                "datetime":   ts,
                "rb_type":    "bear",
                "wick_ratio": upper / body,
                "open":  row["open"],
                "high":  row["high"],
                "low":   row["low"],
                "close": row["close"],
            })

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["datetime","rb_type","wick_ratio","open","high","low","close"]
    )


# ─────────────────────────────────────────────────────────────────────────────
# Structure quality helpers
# ─────────────────────────────────────────────────────────────────────────────
def consolidation_score(df_1h: pd.DataFrame, lookback: int = 4) -> float:
    """
    Returns 0–1 where 1 = clean directional structure (not consolidating).
    Based on range / ATR ratio over last N bars.
    """
    recent = df_1h.iloc[-lookback:]
    total_range = recent["high"].max() - recent["low"].min()
    avg_bar_range = (recent["high"] - recent["low"]).mean()
    if avg_bar_range == 0:
        return 0.0
    ratio = total_range / (avg_bar_range * lookback)
    # ratio close to 1 = trending; ratio close to 0 = consolidating
    return float(np.clip(ratio, 0.0, 1.0))
