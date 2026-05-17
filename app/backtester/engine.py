"""
app/backtester/engine.py
Sequential walk-forward backtester.
Simulates trade outcomes based on detected signals vs subsequent price action.
NO live execution. Purely analytical.
"""
from __future__ import annotations

import logging
import math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from app.strategy.signal_detector import detect_signals
from app.scoring.engine import score_all, htf_ema_distance_pct

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Trade result
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TradeResult:
    signal_ts:    pd.Timestamp
    direction:    str
    entry:        float
    sl:           float
    tp:           float
    rr:           float
    score:        float
    exit_ts:      Optional[pd.Timestamp] = None
    exit_price:   float = 0.0
    outcome:      str = "open"   # "win" | "loss" | "open"
    r_multiple:   float = 0.0
    pnl_dollars:  float = 0.0
    commission:   float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class BacktestMetrics:
    total_trades:   int = 0
    wins:           int = 0
    losses:         int = 0
    win_rate:       float = 0.0
    avg_r:          float = 0.0
    expectancy:     float = 0.0
    max_drawdown:   float = 0.0
    max_drawdown_r: float = 0.0
    cumulative_r:   float = 0.0
    profit_factor:  float = 0.0
    total_pnl:      float = 0.0
    equity_curve:   list  = field(default_factory=list)
    trades:         list  = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()
                if k not in ("equity_curve", "trades")}


# ─────────────────────────────────────────────────────────────────────────────
# Backtester
# ─────────────────────────────────────────────────────────────────────────────
class BacktestEngine:
    def __init__(
        self,
        risk_per_trade: float = 100.0,    # $ risk per trade (1R)
        commission:     float = 4.20,     # $ round-trip
        slippage_ticks: int   = 1,
        tick_size:      float = 0.25,
        point_value:    float = 20.0,
        score_threshold: float = 7.0,
        min_rr:         float = 5.0,
        cooldown_min:   int   = 30,
    ):
        self.risk_per_trade  = risk_per_trade
        self.commission      = commission
        self.slippage_dollar = slippage_ticks * tick_size * point_value
        self.tick_size       = tick_size
        self.point_value     = point_value
        self.score_threshold = score_threshold
        self.min_rr          = min_rr
        self.cooldown_min    = cooldown_min

    def _simulate_trade(
        self,
        signal: dict,
        df_1m_future: pd.DataFrame,
    ) -> TradeResult:
        """
        Walk forward through 1-minute bars after signal and find first SL/TP hit.
        """
        entry = signal["entry"]
        sl    = signal["stop_loss"]
        tp    = signal["take_profit"]
        direction = signal["direction"]

        # Slippage adjustment
        if direction == "bull":
            actual_entry = entry + self.slippage_dollar / self.point_value
        else:
            actual_entry = entry - self.slippage_dollar / self.point_value

        risk   = abs(actual_entry - sl)
        reward = abs(tp - actual_entry)

        tr = TradeResult(
            signal_ts=signal["timestamp"],
            direction=direction,
            entry=actual_entry,
            sl=sl,
            tp=tp,
            rr=signal["rr_ratio"],
            score=signal["score"],
        )

        for ts, row in df_1m_future.iterrows():
            if direction == "bull":
                if row["low"] <= sl:
                    tr.outcome    = "loss"
                    tr.exit_ts    = ts
                    tr.exit_price = sl
                    tr.r_multiple = -1.0
                    break
                if row["high"] >= tp:
                    tr.outcome    = "win"
                    tr.exit_ts    = ts
                    tr.exit_price = tp
                    tr.r_multiple = reward / risk if risk > 0 else 0
                    break
            else:
                if row["high"] >= sl:
                    tr.outcome    = "loss"
                    tr.exit_ts    = ts
                    tr.exit_price = sl
                    tr.r_multiple = -1.0
                    break
                if row["low"] <= tp:
                    tr.outcome    = "win"
                    tr.exit_ts    = ts
                    tr.exit_price = tp
                    tr.r_multiple = reward / risk if risk > 0 else 0
                    break

        if tr.outcome == "open":
            tr.r_multiple = 0.0

        tr.pnl_dollars = (tr.r_multiple * self.risk_per_trade) - self.commission
        tr.commission  = self.commission
        return tr

    def run(
        self,
        tfs: dict[str, pd.DataFrame],
        start_date: Optional[str] = None,
        end_date:   Optional[str] = None,
    ) -> BacktestMetrics:
        """
        Run a full backtest over the provided timeframe data.
        Slices data to date range, detects signals on each window,
        and simulates outcomes walk-forward.
        """
        df_1m = tfs.get("1m", pd.DataFrame())
        df_4h = tfs.get("4H", pd.DataFrame())
        if df_1m.empty:
            return BacktestMetrics()

        # Date range filter
        if start_date:
            df_1m = df_1m[df_1m.index >= pd.Timestamp(start_date, tz="UTC")]
        if end_date:
            df_1m = df_1m[df_1m.index <= pd.Timestamp(end_date, tz="UTC")]

        if len(df_1m) < 100:
            logger.warning("Too few bars for backtest")
            return BacktestMetrics()

        from app.data.fetcher import resample
        df_5m = resample(df_1m, "5min")
        df_1h = resample(df_1m, "1h")
        df_4h_bt = resample(df_1m, "4h")

        tfs_bt = {"1m": df_1m, "5m": df_5m, "1H": df_1h, "4H": df_4h_bt}

        ema_dist = 0.3  # default; will be computed below if possible
        if len(df_4h_bt) >= 20:
            ema_dist = htf_ema_distance_pct(df_4h_bt)

        # Detect all signals in window
        raw_signals = detect_signals(
            tfs_bt,
            cooldown_minutes=self.cooldown_min,
            min_rr=self.min_rr,
        )
        signals = score_all(raw_signals, ema_dist, self.score_threshold)

        trade_results: list[TradeResult] = []
        equity = 0.0
        equity_curve = [0.0]
        peak = 0.0
        max_dd = 0.0
        max_dd_r = 0.0
        dd_r_peak = 0.0
        cum_r = 0.0

        for sig in signals:
            sig_ts = pd.Timestamp(sig["timestamp"])
            # Future price data from signal onwards (walk-forward, no lookahead)
            future = df_1m[df_1m.index > sig_ts].head(500)  # Max 500 bars forward
            if future.empty:
                continue

            tr = self._simulate_trade(sig, future)
            trade_results.append(tr)

            equity += tr.pnl_dollars
            cum_r  += tr.r_multiple
            equity_curve.append(equity)

            peak = max(peak, equity)
            dd = peak - equity
            max_dd = max(max_dd, dd)

            dd_r_peak = max(dd_r_peak, cum_r)
            max_dd_r = max(max_dd_r, dd_r_peak - cum_r)

        # Compute metrics
        closed = [t for t in trade_results if t.outcome != "open"]
        wins   = [t for t in closed if t.outcome == "win"]
        losses = [t for t in closed if t.outcome == "loss"]

        total  = len(closed)
        win_n  = len(wins)
        loss_n = len(losses)

        win_rate  = win_n / total if total > 0 else 0.0
        avg_r     = np.mean([t.r_multiple for t in closed]) if closed else 0.0
        gross_win = sum(t.pnl_dollars for t in wins)
        gross_loss = abs(sum(t.pnl_dollars for t in losses))
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
        expectancy = (win_rate * np.mean([t.r_multiple for t in wins] or [0])
                      + (1 - win_rate) * np.mean([t.r_multiple for t in losses] or [0]))

        return BacktestMetrics(
            total_trades   = total,
            wins           = win_n,
            losses         = loss_n,
            win_rate       = round(win_rate, 4),
            avg_r          = round(avg_r, 3),
            expectancy     = round(expectancy, 3),
            max_drawdown   = round(max_dd, 2),
            max_drawdown_r = round(max_dd_r, 3),
            cumulative_r   = round(cum_r, 3),
            profit_factor  = round(pf, 3),
            total_pnl      = round(equity, 2),
            equity_curve   = equity_curve,
            trades         = [
                {
                    "timestamp": str(t.signal_ts),
                    "direction": t.direction,
                    "entry":     round(t.entry, 2),
                    "sl":        round(t.sl, 2),
                    "tp":        round(t.tp, 2),
                    "rr":        round(t.rr, 2),
                    "score":     round(t.score, 2),
                    "outcome":   t.outcome,
                    "r":         round(t.r_multiple, 3),
                    "pnl":       round(t.pnl_dollars, 2),
                    "exit_ts":   str(t.exit_ts) if t.exit_ts else None,
                }
                for t in trade_results
            ],
        )
