"""
NQ Powell Signal Platform — Main Streamlit App
Signal-generation, visualization, and analytics for manual execution on Tradovate.
NO AUTO-TRADING. All execution is manual.
"""
from __future__ import annotations

import os
import sys
import time
import logging
import warnings
from datetime import datetime, timedelta, date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

# ── imports ───────────────────────────────────────────────────────────────────
from app.config import (
    APP_TITLE, APP_ICON, COLORS,
    DEFAULT_SCORE_THRESH, COOLDOWN_MINUTES,
    MIN_RR, ACCOUNT_SIZE, SESSION_START_HOUR, SESSION_START_MINUTE,
    SESSION_END_HOUR, SESSION_END_MINUTE,
    BT_DEFAULT_RR, BT_COMMISSION, BT_RISK_PER_TRADE,
)
from app.data.fetcher import get_all_timeframes, resample
from app.strategy.indicators import (
    current_htf_bias, htf_ema_distance_pct, ema,
    detect_liquidity_sweeps, detect_rejection_blocks,
    consolidation_score,
)
from app.strategy.signal_detector import detect_signals
from app.scoring.engine import score_all, score_breakdown, htf_ema_distance_pct
from app.backtester.engine import BacktestEngine
from app.charts.builder import (
    build_nq_chart, build_equity_curve,
    build_score_radar, build_trade_distribution,
)
from app.ui.journal import (
    save_signal, save_backtest_trades,
    load_journal, export_csv, clear_journal,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
:root {
  --bull: #00d26a;
  --bear: #ff4d4d;
  --accent: #7b61ff;
  --bg: #0e1117;
  --surface: #1c1f26;
  --border: #2d3748;
  --text: #e8eaed;
  --muted: #9ca3af;
}
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg) !important;
  color: var(--text) !important;
}
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border);
}
.metric-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 20px;
  margin: 4px 0;
}
.metric-value { font-size: 1.6rem; font-weight: 700; margin: 4px 0; }
.metric-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
.signal-card {
  background: var(--surface);
  border-left: 4px solid var(--accent);
  border-radius: 8px;
  padding: 14px 18px;
  margin: 8px 0;
}
.signal-card.bull { border-left-color: var(--bull); }
.signal-card.bear { border-left-color: var(--bear); }
.badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 20px;
  font-size: 0.75rem;
  font-weight: 600;
  margin-left: 6px;
}
.badge-bull { background: rgba(0,210,106,0.2); color: var(--bull); }
.badge-bear { background: rgba(255,77,77,0.2); color: var(--bear); }
.badge-score { background: rgba(123,97,255,0.2); color: var(--accent); }
.section-header {
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--text);
  border-bottom: 1px solid var(--border);
  padding-bottom: 8px;
  margin: 20px 0 12px 0;
}
.disclaimer {
  background: rgba(255,193,7,0.08);
  border: 1px solid rgba(255,193,7,0.3);
  border-radius: 8px;
  padding: 12px 16px;
  font-size: 0.82rem;
  color: #fbbf24;
  margin: 10px 0;
}
.stMetric > label { color: var(--muted) !important; }
div[data-testid="metric-container"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# State helpers
# ─────────────────────────────────────────────────────────────────────────────
def _state(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"## {APP_ICON} {APP_TITLE}")
    st.markdown('<div class="disclaimer">⚠️ SIGNAL ONLY — No auto-execution.<br>All trades manual on Tradovate.</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### 🔑 Data Source")
    api_key = st.text_input(
        "Finnhub API Key",
        value=os.getenv("FINNHUB_API_KEY", ""),
        type="password",
        help="Leave blank to use realistic synthetic NQ data",
    )
    days_back = st.slider("History (days)", 1, 10, 5)
    use_synthetic = not bool(api_key)
    if use_synthetic:
        synthetic_seed = st.number_input("Synthetic seed", 1, 9999, 42, step=1)
        st.caption("🔵 Synthetic NQ data (set API key for live)")
    else:
        synthetic_seed = 42
        st.caption("🟢 Finnhub live data")

    st.divider()
    st.markdown("### ⚙️ Strategy Settings")
    score_thresh = st.slider("Min Score Threshold", 1.0, 10.0, DEFAULT_SCORE_THRESH, 0.5)
    min_rr       = st.slider("Min R:R Ratio", 2.0, 10.0, float(MIN_RR), 0.5)
    cooldown     = st.slider("Cooldown (min)", 5, 120, COOLDOWN_MINUTES, 5)
    rb_ratio     = st.slider("Min Wick/Body Ratio", 0.5, 3.0, 1.0, 0.1)
    htf_period   = st.slider("HTF EMA Period", 10, 50, 20, 1)

    st.divider()
    st.markdown("### 🏦 Prop Firm")
    account_size = st.number_input("Account Size ($)", 5000, 200000, int(ACCOUNT_SIZE), 1000)
    risk_per_r   = st.number_input("Risk per Trade ($1R)", 50, 2000, 100, 50)

    st.divider()
    page = st.radio(
        "Navigate",
        ["📡 Live Signals", "📈 Chart", "🔬 Backtest", "📒 Journal"],
        index=0,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Data loading (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=60, show_spinner=False)
def load_data(api_key: str, days_back: int, seed: int) -> dict:
    return get_all_timeframes(
        api_key=api_key,
        days_back=days_back,
        seed=seed,
    )


@st.cache_data(ttl=60, show_spinner=False)
def compute_signals(
    api_key: str, days_back: int, seed: int,
    score_thresh: float, min_rr: float, cooldown: int,
    rb_ratio: float, htf_period: int,
) -> tuple[list[dict], dict]:
    tfs = get_all_timeframes(api_key, days_back, seed)
    raw = detect_signals(
        tfs,
        htf_ema_period=htf_period,
        rb_ratio=rb_ratio,
        min_rr=min_rr,
        cooldown_minutes=cooldown,
    )
    ema_dist = 0.3
    if len(tfs.get("4H", pd.DataFrame())) >= htf_period:
        ema_dist = htf_ema_distance_pct(tfs["4H"], htf_period)
    signals = score_all(raw, ema_dist, score_thresh)
    return signals, tfs


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
header_cols = st.columns([3, 1, 1, 1])
with header_cols[0]:
    st.markdown(f"## {APP_ICON} {APP_TITLE}")
with header_cols[1]:
    st.markdown('<span style="color:#fbbf24;font-size:0.85rem">🟡 SIGNAL MODE</span>', unsafe_allow_html=True)
    st.markdown('<span style="color:#9ca3af;font-size:0.75rem">No auto-execution</span>', unsafe_allow_html=True)

with st.spinner("Fetching NQ data…"):
    try:
        signals, tfs = compute_signals(
            api_key, days_back, synthetic_seed,
            score_thresh, min_rr, cooldown, rb_ratio, htf_period,
        )
        data_ok = True
    except Exception as e:
        st.error(f"Data error: {e}")
        signals, tfs = [], {}
        data_ok = False

df_1m = tfs.get("1m", pd.DataFrame())
df_5m = tfs.get("5m", pd.DataFrame())
df_1h = tfs.get("1H", pd.DataFrame())
df_4h = tfs.get("4H", pd.DataFrame())


# ─────────────────────────────────────────────────────────────────────────────
# Top KPI bar
# ─────────────────────────────────────────────────────────────────────────────
htf_bias = current_htf_bias(df_4h, htf_period) if len(df_4h) > htf_period else 0
bias_label = {1: "🟢 BULLISH", -1: "🔴 BEARISH", 0: "⚪ NEUTRAL"}[htf_bias]
bias_color = {1: "#00d26a", -1: "#ff4d4d", 0: "#888"}[htf_bias]
struct = consolidation_score(df_1h) if len(df_1h) >= 4 else 0.5
last_price = df_1m["close"].iloc[-1] if not df_1m.empty else 0.0
now_ny = datetime.utcnow().strftime("%H:%M UTC")

kpi_cols = st.columns(5)
kpi_data = [
    ("NQ Price",      f"{last_price:,.2f}",              ""),
    ("HTF Bias",      bias_label,                         ""),
    ("Active Signals",f"{len(signals)}",                  ""),
    ("Structure",     f"{'Clean' if struct > 0.6 else 'Consolidating'}", ""),
    ("Session",       now_ny,                             ""),
]
for col, (lbl, val, _) in zip(kpi_cols, kpi_data):
    with col:
        st.metric(lbl, val)

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE SIGNALS
# ═════════════════════════════════════════════════════════════════════════════
if page == "📡 Live Signals":
    st.markdown("## 📡 Live Signal Dashboard")
    st.markdown(
        '<div class="disclaimer">🚨 These are analysis signals only. '
        'Execution is entirely manual on Tradovate. '
        'Always verify setup before entering.</div>',
        unsafe_allow_html=True,
    )

    if not signals:
        st.info(f"No signals above score {score_thresh:.1f} detected in current window. "
                "Adjust threshold or load more history.", icon="🔍")
    else:
        for i, sig in enumerate(signals):
            direction   = sig["direction"]
            dir_badge   = f'<span class="badge badge-{"bull" if direction=="bull" else "bear"}'
            dir_badge  += f'">{"▲ LONG" if direction=="bull" else "▼ SHORT"}</span>'
            score_badge = f'<span class="badge badge-score">Score: {sig["score"]}/10</span>'
            bias_icon   = "🟢" if sig["htf_bias"] == 1 else "🔴" if sig["htf_bias"] == -1 else "⚪"

            st.markdown(
                f'<div class="signal-card {direction}">'
                f'<b>Signal #{i+1}</b> {dir_badge} {score_badge} '
                f'&nbsp;·&nbsp; {bias_icon} HTF aligned'
                f'</div>',
                unsafe_allow_html=True,
            )

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Entry Zone", f"{sig['fib_low']:.2f} – {sig['fib_high']:.2f}")
                st.metric("Entry Mid", f"{sig['entry']:.2f}")
            with col2:
                st.metric("Stop Loss", f"{sig['stop_loss']:.2f}",
                          delta=f"Risk: {sig['risk']:.2f} pts",
                          delta_color="inverse")
                st.metric("Take Profit", f"{sig['take_profit']:.2f}",
                          delta=f"Reward: {sig['reward']:.2f} pts")
            with col3:
                st.metric("R:R Ratio", f"1:{sig['rr_ratio']:.1f}")
                st.metric("Wick/Body", f"{sig['rb_wick_ratio']:.2f}x")
            with col4:
                st.metric("Score", f"{sig['score']:.1f} / 10")
                ts_str = pd.Timestamp(sig["timestamp"]).strftime("%m/%d %H:%M")
                st.metric("Detected", ts_str)

            # Score breakdown expander
            with st.expander(f"📊 Score Breakdown — Signal #{i+1}"):
                bd = score_breakdown(sig)
                bd_cols = st.columns(len(bd))
                max_pts = [2.5, 2.5, 2.0, 1.5, 1.5]
                for (name, val), mx, bcol in zip(bd.items(), max_pts, bd_cols):
                    bcol.metric(name, f"{val:.2f}/{mx}")
                fig_radar = build_score_radar(bd, sig["score"])
                fig_radar.update_layout(height=300)
                st.plotly_chart(fig_radar, use_container_width=True, key=f"radar_{i}")

            # Manual journal save
            if st.button(f"💾 Save Signal #{i+1} to Journal", key=f"save_sig_{i}"):
                save_signal(sig)
                st.success("Saved to journal!")

            st.markdown("---")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: CHART
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📈 Chart":
    st.markdown("## 📈 NQ Chart — Powell Setup Visualization")

    tf_choice = st.selectbox(
        "Chart Timeframe",
        ["1m", "5m", "1H", "4H"],
        index=1,
        help="Base display timeframe (signals detected on 5m)"
    )

    df_chart = tfs.get(tf_choice, df_5m)
    max_bars  = st.slider("Bars to display", 50, 500, 200, 25)

    # Overlays toggles
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    show_sweeps  = col_t1.toggle("Liquidity Sweeps", True)
    show_rbs     = col_t2.toggle("Rejection Blocks", True)
    show_signals = col_t3.toggle("Entry/SL/TP", True)
    show_ema     = col_t4.toggle("HTF 20 EMA", True)

    # Build overlays
    sweeps = None
    if show_sweeps and len(df_1h) > 5 and len(df_1m) > 20:
        sweeps = detect_liquidity_sweeps(
            df_1h, df_chart,
            (SESSION_START_HOUR, SESSION_START_MINUTE),
            (SESSION_END_HOUR, SESSION_END_MINUTE),
        )

    rbs = None
    if show_rbs and len(df_chart) > 10:
        rbs = detect_rejection_blocks(df_chart, rb_ratio)

    htf_ema_series = None
    if show_ema and len(df_4h) >= htf_period:
        htf_ema_series = ema(df_4h["close"], htf_period)

    chart_signals = signals if show_signals else []

    with st.spinner("Building chart…"):
        fig = build_nq_chart(
            df_chart,
            signals=chart_signals,
            sweeps=sweeps,
            rbs=rbs,
            htf_ema=htf_ema_series,
            title=f"NQ ({tf_choice}) — Powell Setup",
            max_bars=max_bars,
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True, key="main_chart")

    # Stats below chart
    if sweeps is not None and not sweeps.empty:
        st.markdown(f"**Liquidity Sweeps detected:** {len(sweeps)} | "
                    f"Bull sweeps: {(sweeps['sweep_type']=='low').sum()} | "
                    f"Bear sweeps: {(sweeps['sweep_type']=='high').sum()}")

    if rbs is not None and not rbs.empty:
        st.markdown(f"**Rejection Blocks detected:** {len(rbs)} | "
                    f"Bull RBs: {(rbs['rb_type']=='bull').sum()} | "
                    f"Bear RBs: {(rbs['rb_type']=='bear').sum()}")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: BACKTEST
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Backtest":
    st.markdown("## 🔬 Backtest Engine")
    st.markdown("Walk-forward simulation | No lookahead bias | 25K prop firm optimized")

    bcol1, bcol2 = st.columns([1, 2])

    with bcol1:
        st.markdown("### Parameters")
        bt_score_thresh = st.slider("Min Score", 1.0, 10.0, score_thresh, 0.5, key="bt_score")
        bt_rr           = st.slider("Target R:R", 2.0, 10.0, BT_DEFAULT_RR, 0.5, key="bt_rr")
        bt_risk         = st.number_input("Risk per trade ($)", 50, 5000, int(BT_RISK_PER_TRADE), 50, key="bt_risk")
        bt_commission   = st.number_input("Commission ($RT)", 1.0, 20.0, BT_COMMISSION, 0.5, key="bt_comm")
        bt_cooldown     = st.slider("Cooldown (min)", 5, 120, cooldown, 5, key="bt_cool")

        today = date.today()
        start_d = st.date_input("Start Date", today - timedelta(days=days_back), key="bt_start")
        end_d   = st.date_input("End Date",   today, key="bt_end")

        run_bt = st.button("▶ Run Backtest", type="primary", use_container_width=True)

    with bcol2:
        if run_bt or _state("bt_results", None) is not None:
            if run_bt:
                with st.spinner("Running backtest…"):
                    engine = BacktestEngine(
                        risk_per_trade  = bt_risk,
                        commission      = bt_commission,
                        score_threshold = bt_score_thresh,
                        min_rr          = bt_rr,
                        cooldown_min    = bt_cooldown,
                    )
                    metrics = engine.run(
                        tfs,
                        start_date=str(start_d),
                        end_date=str(end_d),
                    )
                    st.session_state["bt_results"] = metrics

                    # Auto-save trades to journal
                    if metrics.trades:
                        save_backtest_trades(metrics.trades)
                        st.toast(f"Saved {len(metrics.trades)} backtest trades to journal")

            metrics = st.session_state.get("bt_results")
            if metrics is None:
                st.info("Run the backtest to see results.")
            else:
                # ── Metrics cards ─────────────────────────────────────────────
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Trades",  metrics.total_trades)
                m2.metric("Win Rate",      f"{metrics.win_rate*100:.1f}%",
                          delta=f"W:{metrics.wins} L:{metrics.losses}")
                m3.metric("Cumulative R",  f"{metrics.cumulative_r:.2f}R")
                m4.metric("Total P&L",     f"${metrics.total_pnl:,.2f}")

                m5, m6, m7, m8 = st.columns(4)
                m5.metric("Expectancy",    f"{metrics.expectancy:.3f}R")
                m6.metric("Profit Factor", f"{metrics.profit_factor:.2f}")
                m7.metric("Max Drawdown",  f"${metrics.max_drawdown:,.2f}")
                m8.metric("Max DD (R)",    f"{metrics.max_drawdown_r:.2f}R")

                st.markdown("---")

                # ── Equity curve ──────────────────────────────────────────────
                fig_eq = build_equity_curve(metrics.equity_curve, metrics.trades, bt_risk)
                fig_eq.update_layout(height=350)
                st.plotly_chart(fig_eq, use_container_width=True, key="equity_curve")

                # ── R distribution ────────────────────────────────────────────
                fig_dist = build_trade_distribution(metrics.trades)
                fig_dist.update_layout(height=280)
                st.plotly_chart(fig_dist, use_container_width=True, key="r_dist")

                # ── Trade table ───────────────────────────────────────────────
                if metrics.trades:
                    df_trades = pd.DataFrame(metrics.trades)
                    # Color outcome column
                    st.markdown("#### Trade Log")
                    st.dataframe(
                        df_trades[[
                            "timestamp","direction","entry","sl","tp",
                            "rr","score","outcome","r","pnl"
                        ]].style.applymap(
                            lambda v: "color: #00d26a" if v == "win"
                            else ("color: #ff4d4d" if v == "loss" else ""),
                            subset=["outcome"],
                        ).format({
                            "entry":"{:.2f}", "sl":"{:.2f}", "tp":"{:.2f}",
                            "rr":"{:.2f}", "score":"{:.1f}",
                            "r":"{:.3f}", "pnl":"${:.2f}",
                        }),
                        use_container_width=True,
                        height=300,
                    )

                    # Export
                    df_export = df_trades.copy()
                    csv_data = df_export.to_csv(index=False)
                    st.download_button(
                        "⬇ Export Backtest CSV",
                        data=csv_data,
                        file_name="nq_backtest_results.csv",
                        mime="text/csv",
                    )
        else:
            st.info("Configure parameters and click **▶ Run Backtest**", icon="🔬")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: JOURNAL
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📒 Journal":
    st.markdown("## 📒 Trade Journal")
    st.markdown("All detected signals and backtest trades saved for review.")

    df_journal = load_journal()

    jcol1, jcol2, jcol3 = st.columns([2, 1, 1])
    with jcol1:
        search = st.text_input("Search", placeholder="Filter by direction, outcome…")
    with jcol2:
        filter_outcome = st.selectbox("Outcome", ["All","win","loss","pending"])
    with jcol3:
        filter_dir = st.selectbox("Direction", ["All","bull","bear"])

    if not df_journal.empty:
        filt = df_journal.copy()
        if search:
            filt = filt[filt.astype(str).apply(lambda r: r.str.contains(search, case=False).any(), axis=1)]
        if filter_outcome != "All":
            filt = filt[filt["outcome"] == filter_outcome]
        if filter_dir != "All":
            filt = filt[filt["direction"] == filter_dir]

        # Stats row
        total_j  = len(filt)
        wins_j   = (filt["outcome"] == "win").sum()
        losses_j = (filt["outcome"] == "loss").sum()
        cum_r_j  = pd.to_numeric(filt["r_multiple"], errors="coerce").sum()
        cum_pnl  = pd.to_numeric(filt["pnl_dollars"], errors="coerce").sum()

        jm1, jm2, jm3, jm4, jm5 = st.columns(5)
        jm1.metric("Total Entries", total_j)
        jm2.metric("Wins", wins_j)
        jm3.metric("Losses", losses_j)
        jm4.metric("Cumulative R", f"{cum_r_j:.2f}R")
        jm5.metric("Total P&L", f"${cum_pnl:,.2f}")

        st.markdown("---")

        display_cols = [c for c in [
            "timestamp","direction","entry","stop_loss","take_profit",
            "rr_ratio","score","outcome","r_multiple","pnl_dollars","notes"
        ] if c in filt.columns]

        st.dataframe(
            filt[display_cols].style.applymap(
                lambda v: "color: #00d26a" if v == "win" else ("color: #ff4d4d" if v == "loss" else ""),
                subset=["outcome"] if "outcome" in display_cols else [],
            ),
            use_container_width=True,
            height=400,
        )

        dl_col, clear_col = st.columns([3, 1])
        with dl_col:
            csv_data = filt.to_csv(index=False)
            st.download_button(
                "⬇ Export Filtered Journal CSV",
                data=csv_data,
                file_name="nq_journal_export.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with clear_col:
            if st.button("🗑 Clear Journal", type="secondary", use_container_width=True):
                clear_journal()
                st.cache_data.clear()
                st.rerun()
    else:
        st.info("Journal is empty. Run the backtest or save signals from the Live Dashboard.", icon="📒")


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    '<div style="text-align:center;color:#4b5563;font-size:0.75rem;">'
    "NQ Powell Signal Platform · Educational / Analytical Use Only · "
    "No financial advice · All execution manual on Tradovate"
    "</div>",
    unsafe_allow_html=True,
)
