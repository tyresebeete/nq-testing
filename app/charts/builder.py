"""
app/charts/builder.py
All chart construction using Plotly.
Read-only visualization — no execution logic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Optional

BULL_COLOR   = "#00d26a"
BEAR_COLOR   = "#ff4d4d"
ACCENT_COLOR = "#7b61ff"
FIB_COLOR    = "rgba(255, 193, 7, 0.25)"
SWEEP_COLOR  = "rgba(0, 210, 255, 0.5)"
BG_COLOR     = "#0e1117"
GRID_COLOR   = "#1c2333"
TEXT_COLOR   = "#c9d1d9"


def _base_layout(title: str = "") -> dict:
    return dict(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=16)),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            showgrid=True,
            zeroline=False,
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
        margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID_COLOR),
        hovermode="x unified",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main NQ Chart
# ─────────────────────────────────────────────────────────────────────────────
def build_nq_chart(
    df: pd.DataFrame,
    signals: list[dict] = None,
    sweeps: pd.DataFrame = None,
    rbs: pd.DataFrame = None,
    htf_ema: pd.Series = None,
    title: str = "NQ — Powell Signal Chart",
    max_bars: int = 300,
) -> go.Figure:
    """
    Full NQ candlestick chart with:
    - Rejection block markers
    - Liquidity sweep markers
    - Fib zones
    - Entry/SL/TP levels for each signal
    - HTF EMA overlay
    """
    df = df.tail(max_bars).copy()
    if signals is None:
        signals = []

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.82, 0.18],
        shared_xaxes=True,
        vertical_spacing=0.02,
    )

    # ── Candlesticks ──────────────────────────────────────────────────────────
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"], high=df["high"],
            low=df["low"],   close=df["close"],
            increasing_line_color=BULL_COLOR,
            decreasing_line_color=BEAR_COLOR,
            increasing_fillcolor=BULL_COLOR,
            decreasing_fillcolor=BEAR_COLOR,
            name="NQ",
            line=dict(width=1),
        ),
        row=1, col=1,
    )

    # ── Volume ────────────────────────────────────────────────────────────────
    colors = [BULL_COLOR if c >= o else BEAR_COLOR
              for c, o in zip(df["close"], df["open"])]
    fig.add_trace(
        go.Bar(x=df.index, y=df["volume"], marker_color=colors,
               opacity=0.5, name="Volume", showlegend=False),
        row=2, col=1,
    )

    # ── HTF EMA ───────────────────────────────────────────────────────────────
    if htf_ema is not None and len(htf_ema) > 0:
        # Resample EMA to match chart timeframe
        ema_reindexed = htf_ema.reindex(df.index, method="ffill")
        fig.add_trace(
            go.Scatter(
                x=df.index, y=ema_reindexed,
                line=dict(color=ACCENT_COLOR, width=1.5, dash="dot"),
                name="4H 20 EMA",
            ),
            row=1, col=1,
        )

    # ── Liquidity Sweeps ──────────────────────────────────────────────────────
    if sweeps is not None and not sweeps.empty:
        sw_in_range = sweeps[sweeps["datetime"].isin(df.index) |
                             sweeps["datetime"].apply(lambda x: x in df.index)]
        for _, sw in sw_in_range.iterrows():
            ts = sw["datetime"]
            lvl = sw["prev_level"]
            fig.add_hline(
                y=lvl,
                line=dict(color=SWEEP_COLOR, width=1, dash="dot"),
                annotation_text=f"Prev {'High' if sw['sweep_type'] == 'high' else 'Low'}",
                annotation_font=dict(color=SWEEP_COLOR, size=10),
                row=1, col=1,
            )
            # Marker at sweep bar
            sym_y = sw["candle_high"] * 1.001 if sw["sweep_type"] == "high" else sw["candle_low"] * 0.999
            fig.add_trace(
                go.Scatter(
                    x=[ts], y=[sym_y],
                    mode="markers",
                    marker=dict(
                        symbol="triangle-up" if sw["sweep_type"] == "low" else "triangle-down",
                        size=10,
                        color=BULL_COLOR if sw["sweep_type"] == "low" else BEAR_COLOR,
                        line=dict(color="white", width=1),
                    ),
                    name=f"Sweep ({sw['sweep_type']})",
                    showlegend=False,
                    hovertemplate=(
                        f"Sweep {sw['sweep_type'].upper()}<br>"
                        f"Level: {lvl:.2f}<br>"
                        f"Excess: {sw['excess_pct']:.3f}%"
                    ),
                ),
                row=1, col=1,
            )

    # ── Rejection Blocks ──────────────────────────────────────────────────────
    if rbs is not None and not rbs.empty:
        rbs_in = rbs[rbs["datetime"].apply(lambda x: x in df.index)]
        for _, rb in rbs_in.iterrows():
            color = BULL_COLOR if rb["rb_type"] == "bull" else BEAR_COLOR
            fig.add_trace(
                go.Scatter(
                    x=[rb["datetime"]],
                    y=[rb["low"] if rb["rb_type"] == "bull" else rb["high"]],
                    mode="markers",
                    marker=dict(symbol="diamond", size=8, color=color,
                                line=dict(color="white", width=1)),
                    name=f"RB ({rb['rb_type']})",
                    showlegend=False,
                    hovertemplate=f"Rejection Block<br>Wick/Body: {rb['wick_ratio']:.2f}x",
                ),
                row=1, col=1,
            )

    # ── Signals — Fib zones, Entry, SL, TP ───────────────────────────────────
    for sig in signals:
        sig_ts = pd.Timestamp(sig["timestamp"])
        if sig_ts not in df.index and sig_ts < df.index[0]:
            continue

        color = BULL_COLOR if sig["direction"] == "bull" else BEAR_COLOR

        # Entry line
        fig.add_hline(
            y=sig["entry"],
            line=dict(color=color, width=1.5),
            annotation_text=f"ENTRY {sig['entry']:.0f}",
            annotation_font=dict(color=color, size=10),
            row=1, col=1,
        )
        # SL
        fig.add_hline(
            y=sig["stop_loss"],
            line=dict(color=BEAR_COLOR, width=1, dash="dash"),
            annotation_text=f"SL {sig['stop_loss']:.0f}",
            annotation_font=dict(color=BEAR_COLOR, size=9),
            row=1, col=1,
        )
        # TP
        fig.add_hline(
            y=sig["take_profit"],
            line=dict(color=BULL_COLOR, width=1, dash="dash"),
            annotation_text=f"TP {sig['take_profit']:.0f}",
            annotation_font=dict(color=BULL_COLOR, size=9),
            row=1, col=1,
        )
        # Fib zone shading
        fig.add_hrect(
            y0=sig["fib_low"], y1=sig["fib_high"],
            fillcolor=FIB_COLOR,
            line_width=0,
            row=1, col=1,
        )

    layout = _base_layout(title)
    layout["yaxis2"] = dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False)
    fig.update_layout(**layout)
    fig.update_xaxes(rangeslider_visible=False)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Equity Curve
# ─────────────────────────────────────────────────────────────────────────────
def build_equity_curve(
    equity_curve: list[float],
    trades: list[dict] = None,
    risk_per_trade: float = 100.0,
) -> go.Figure:
    if not equity_curve:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Equity Curve (no data)"))
        return fig

    x = list(range(len(equity_curve)))
    y = equity_curve

    # Running drawdown
    peak = pd.Series(y).cummax()
    dd   = (pd.Series(y) - peak).tolist()

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=("Equity ($)", "Drawdown ($)"),
    )

    # Equity fill
    fig.add_trace(
        go.Scatter(
            x=x, y=y,
            fill="tozeroy",
            fillcolor="rgba(123,97,255,0.15)",
            line=dict(color=ACCENT_COLOR, width=2),
            name="Equity",
        ),
        row=1, col=1,
    )

    # Win/Loss markers
    if trades:
        win_x = [i for i, t in enumerate(trades) if t["outcome"] == "win"]
        win_y = [y[i] if i < len(y) else y[-1] for i in win_x]
        loss_x = [i for i, t in enumerate(trades) if t["outcome"] == "loss"]
        loss_y = [y[i] if i < len(y) else y[-1] for i in loss_x]

        fig.add_trace(go.Scatter(
            x=win_x, y=win_y, mode="markers",
            marker=dict(color=BULL_COLOR, size=8, symbol="circle"),
            name="Win"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=loss_x, y=loss_y, mode="markers",
            marker=dict(color=BEAR_COLOR, size=8, symbol="x"),
            name="Loss"), row=1, col=1)

    # Drawdown
    fig.add_trace(
        go.Bar(x=x, y=dd, marker_color=BEAR_COLOR, opacity=0.6, name="Drawdown"),
        row=2, col=1,
    )

    fig.update_layout(**_base_layout("Backtest Equity Curve"))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Score Breakdown Radar
# ─────────────────────────────────────────────────────────────────────────────
def build_score_radar(breakdown: dict[str, float], signal_score: float) -> go.Figure:
    categories = list(breakdown.keys())
    values     = list(breakdown.values())
    maxes      = [2.5, 2.5, 2.0, 1.5, 1.5]  # match scorer max_pts

    # Normalize 0–1
    norm = [v / m for v, m in zip(values, maxes)]

    fig = go.Figure(go.Scatterpolar(
        r=norm + [norm[0]],
        theta=categories + [categories[0]],
        fill="toself",
        fillcolor=f"rgba(123,97,255,0.25)",
        line=dict(color=ACCENT_COLOR, width=2),
        name=f"Score: {signal_score}/10",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=BG_COLOR,
            radialaxis=dict(visible=True, range=[0, 1], tickfont=dict(color=TEXT_COLOR)),
            angularaxis=dict(tickfont=dict(color=TEXT_COLOR)),
        ),
        paper_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=40, r=40, t=40, b=40),
        title=dict(text=f"Setup Score: {signal_score:.1f}/10", font=dict(color=TEXT_COLOR)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Trade Distribution
# ─────────────────────────────────────────────────────────────────────────────
def build_trade_distribution(trades: list[dict]) -> go.Figure:
    if not trades:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Trade R Distribution"))
        return fig

    rs = [t["r"] for t in trades if t["outcome"] != "open"]
    colors = [BULL_COLOR if r > 0 else BEAR_COLOR for r in rs]

    fig = go.Figure(go.Bar(
        x=list(range(1, len(rs) + 1)),
        y=rs,
        marker_color=colors,
        name="R per Trade",
    ))
    fig.add_hline(y=0, line=dict(color="white", width=1))
    fig.update_layout(**_base_layout("R per Trade — Waterfall"))
    fig.update_layout(xaxis_title="Trade #", yaxis_title="R Multiple")
    return fig
