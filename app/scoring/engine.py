"""
app/scoring/engine.py
Scores raw signals 0–10 across 5 dimensions.
Higher = better quality setup. Only signals above threshold displayed.
"""
from __future__ import annotations

import math
from typing import Any

# Re-export so callers can do: from app.scoring.engine import htf_ema_distance_pct
from app.strategy.indicators import htf_ema_distance_pct


# ─────────────────────────────────────────────────────────────────────────────
# Sub-score functions (each returns 0.0 – max_pts)
# ─────────────────────────────────────────────────────────────────────────────
def score_htf_trend(htf_bias: int, ema_dist_pct: float, max_pts: float = 2.5) -> float:
    """
    2.5 pts for strong HTF alignment.
    - bias aligned: +base
    - strong distance from EMA: bonus
    """
    if htf_bias == 0:
        return 0.0
    base = max_pts * 0.7
    # Distance bonus (capped): 0.5% distance = full bonus
    dist_bonus = min(ema_dist_pct / 0.5, 1.0) * (max_pts * 0.3)
    return base + dist_bonus


def score_sweep_quality(excess_pct: float, max_pts: float = 2.5) -> float:
    """
    2.5 pts for sweep quality.
    Ideal sweep: 0.05%–0.20% excess (not too shallow, not too deep).
    - <0.02% = barely swept = low score
    - 0.05–0.20% = ideal
    - >0.40% = too volatile = lower
    """
    if excess_pct < 0.01:
        return 0.0
    if excess_pct < 0.05:
        # Shallow — linear ramp
        return max_pts * (excess_pct / 0.05) * 0.6
    if excess_pct <= 0.20:
        return max_pts
    if excess_pct <= 0.40:
        # Slightly too deep — slight penalty
        return max_pts * 0.75
    # Very deep sweep
    return max_pts * 0.4


def score_wick_ratio(wick_ratio: float, max_pts: float = 2.0) -> float:
    """
    2.0 pts for rejection block wick/body quality.
    Ratio >= 1.0 required. 2.0+ = excellent.
    """
    if wick_ratio < 1.0:
        return 0.0
    if wick_ratio >= 3.0:
        return max_pts
    # Linear between 1.0 and 3.0
    return max_pts * ((wick_ratio - 1.0) / 2.0)


def score_session_timing(session_minute: int, max_pts: float = 1.5) -> float:
    """
    1.5 pts for time-of-day quality.
    Best: 0–30 min into session (10:00–10:30 NY).
    """
    session_total = 90  # 10:00–11:30 = 90 min
    if session_minute < 0 or session_minute > session_total:
        return 0.0
    # Peak at 15–30 min into session
    if 10 <= session_minute <= 35:
        return max_pts
    if session_minute < 10:
        return max_pts * (session_minute / 10)
    # Later in session = decaying quality
    decay = 1.0 - ((session_minute - 35) / (session_total - 35))
    return max_pts * max(0.3, decay)


def score_structure(struct_score: float, max_pts: float = 1.5) -> float:
    """
    1.5 pts for clean structure / no consolidation.
    struct_score (0–1) from consolidation_score().
    """
    return max_pts * float(struct_score)


# ─────────────────────────────────────────────────────────────────────────────
# Composite scorer
# ─────────────────────────────────────────────────────────────────────────────
def score_signal(signal: dict[str, Any], ema_dist_pct: float = 0.3) -> float:
    """
    Compute and return a 0–10 composite score for a signal dict.
    Writes score back into the dict.
    """
    s  = score_htf_trend(signal["htf_bias"], ema_dist_pct)
    s += score_sweep_quality(signal["excess_pct"])
    s += score_wick_ratio(signal["rb_wick_ratio"])
    s += score_session_timing(signal["session_minute"])
    s += score_structure(signal["struct_score"])

    total = round(min(s, 10.0), 2)
    signal["score"] = total
    return total


def score_all(
    signals: list[dict],
    ema_dist_pct: float = 0.3,
    threshold: float = 7.0,
) -> list[dict]:
    """
    Score all signals, attach score, filter to threshold.
    Returns only signals >= threshold, sorted by score desc.
    """
    scored = []
    for sig in signals:
        sc = score_signal(sig, ema_dist_pct)
        sig["score"] = sc
        if sc >= threshold:
            scored.append(sig)
    return sorted(scored, key=lambda x: x["score"], reverse=True)


def score_breakdown(signal: dict, ema_dist_pct: float = 0.3) -> dict[str, float]:
    """Return a named breakdown for UI display."""
    return {
        "HTF Trend Strength":       round(score_htf_trend(signal["htf_bias"], ema_dist_pct), 2),
        "Sweep Quality":            round(score_sweep_quality(signal["excess_pct"]), 2),
        "Wick/Body Ratio":          round(score_wick_ratio(signal["rb_wick_ratio"]), 2),
        "Session Timing":           round(score_session_timing(signal["session_minute"]), 2),
        "Structure Cleanliness":    round(score_structure(signal["struct_score"]), 2),
    }
