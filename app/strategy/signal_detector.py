"""
app/strategy/signal_detector.py
Combines HTF trend + liquidity sweep + Fib zone + RB confirmation
into candidate signals. NO execution. Returns signal dicts for scoring.
"""
from __future__ import annotations

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Optional

from app.strategy.indicators import (
    current_htf_bias,
    htf_ema_distance_pct,
    detect_liquidity_sweeps,
    detect_rejection_blocks,
    fib_entry_zone,
    fibonacci_zones,
    consolidation_score,
    candle_parts,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Signal dataclass (dict-compatible)
# ─────────────────────────────────────────────────────────────────────────────
def make_signal(
    ts: datetime,
    direction: str,          # "bull" | "bear"
    entry: float,
    sl: float,
    tp: float,
    sweep_price: float,
    prev_level: float,
    sweep_type: str,
    fib_zone: tuple[float, float],
    rb_wick_ratio: float,
    htf_bias: int,
    session_minute: int,
    struct_score: float,
    excess_pct: float,
) -> dict:
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    rr = reward / risk if risk > 0 else 0.0
    return {
        "timestamp":      ts,
        "direction":      direction,
        "entry":          round(entry, 2),
        "stop_loss":      round(sl, 2),
        "take_profit":    round(tp, 2),
        "risk":           round(risk, 2),
        "reward":         round(reward, 2),
        "rr_ratio":       round(rr, 2),
        "sweep_price":    round(sweep_price, 2),
        "prev_level":     round(prev_level, 2),
        "sweep_type":     sweep_type,
        "fib_low":        round(fib_zone[0], 2),
        "fib_high":       round(fib_zone[1], 2),
        "rb_wick_ratio":  round(rb_wick_ratio, 2),
        "htf_bias":       htf_bias,
        "session_minute": session_minute,
        "struct_score":   round(struct_score, 3),
        "excess_pct":     round(excess_pct, 4),
        "score":          0.0,   # filled by scorer
        "status":         "active",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main detector
# ─────────────────────────────────────────────────────────────────────────────
def detect_signals(
    tfs: dict[str, pd.DataFrame],
    htf_ema_period: int = 20,
    rb_ratio: float = 1.0,
    fib_levels: list[float] = None,
    session_start: tuple[int, int] = (10, 0),
    session_end:   tuple[int, int] = (11, 30),
    cooldown_minutes: int = 30,
    min_rr: float = 5.0,
) -> list[dict]:
    """
    Full signal detection pipeline.
    Returns a list of raw signal dicts (before scoring).
    """
    if fib_levels is None:
        fib_levels = [0.5, 0.618]

    df_1m = tfs.get("1m", pd.DataFrame())
    df_5m = tfs.get("5m", pd.DataFrame())
    df_1h = tfs.get("1H", pd.DataFrame())
    df_4h = tfs.get("4H", pd.DataFrame())

    if any(len(d) < 10 for d in [df_1m, df_5m, df_1h, df_4h]):
        logger.warning("Insufficient data for signal detection")
        return []

    # 1. HTF bias
    htf_bias   = current_htf_bias(df_4h, htf_ema_period)
    ema_dist   = htf_ema_distance_pct(df_4h, htf_ema_period)
    struct     = consolidation_score(df_1h)

    # 2. Liquidity sweeps
    sweeps = detect_liquidity_sweeps(df_1h, df_1m, session_start, session_end)
    if sweeps.empty:
        return []

    # 3. Rejection blocks on 5m
    rbs = detect_rejection_blocks(df_5m, rb_ratio)
    if rbs.empty:
        return []

    signals = []
    last_signal_ts: Optional[datetime] = None

    for _, sweep in sweeps.iterrows():
        sweep_ts     = pd.Timestamp(sweep["datetime"])
        sweep_type   = sweep["sweep_type"]   # "high" or "low"
        sweep_price  = sweep["sweep_price"]
        prev_level   = sweep["prev_level"]
        excess_pct   = sweep["excess_pct"]
        c_close      = sweep["candle_close"]

        # Direction logic:
        # sweep of LOW = bullish (smart money grabbed liquidity below, now up)
        # sweep of HIGH = bearish
        expected_dir = "bull" if sweep_type == "low" else "bear"

        # HTF alignment filter
        if htf_bias != 0:
            if expected_dir == "bull" and htf_bias < 0:
                continue
            if expected_dir == "bear" and htf_bias > 0:
                continue

        # Cooldown check
        if last_signal_ts is not None:
            gap = (sweep_ts - last_signal_ts).total_seconds() / 60
            if gap < cooldown_minutes:
                continue

        # Find a confirming RB on 5m within 5 bars after sweep
        window_end   = sweep_ts + timedelta(minutes=25)
        rbs_after = rbs[
            (rbs["datetime"] >= sweep_ts) &
            (rbs["datetime"] <= window_end) &
            (rbs["rb_type"] == expected_dir)
        ]
        if rbs_after.empty:
            continue
        rb = rbs_after.iloc[0]

        # Swing range for Fib (use prev_level and sweep_price)
        if sweep_type == "low":
            swing_high = prev_level
            swing_low  = sweep_price
        else:
            swing_high = sweep_price
            swing_low  = prev_level

        fib_zone = fib_entry_zone(expected_dir, swing_high, swing_low)
        entry    = np.mean(fib_zone)

        # SL below swing low (bull) or above swing high (bear)
        buffer = abs(swing_high - swing_low) * 0.05
        if expected_dir == "bull":
            sl = swing_low - buffer
            tp = entry + (entry - sl) * min_rr
        else:
            sl = swing_high + buffer
            tp = entry - (sl - entry) * min_rr

        risk   = abs(entry - sl)
        reward = abs(tp - entry)
        rr     = reward / risk if risk > 0 else 0

        if rr < min_rr * 0.9:   # 10% tolerance
            continue

        # Session minute (for scoring)
        try:
            ts_ny = sweep_ts.tz_convert("America/New_York")
        except Exception:
            ts_ny = sweep_ts
        session_minute = ts_ny.hour * 60 + ts_ny.minute - (session_start[0] * 60 + session_start[1])

        sig = make_signal(
            ts=sweep_ts,
            direction=expected_dir,
            entry=entry,
            sl=sl,
            tp=tp,
            sweep_price=sweep_price,
            prev_level=prev_level,
            sweep_type=sweep_type,
            fib_zone=fib_zone,
            rb_wick_ratio=rb["wick_ratio"],
            htf_bias=htf_bias,
            session_minute=max(0, session_minute),
            struct_score=struct,
            excess_pct=excess_pct,
        )
        signals.append(sig)
        last_signal_ts = sweep_ts

    return signals
