"""
app/ui/journal.py
Lightweight CSV-based trade journal.
Saves all detected signals and backtest results for review.
"""
from __future__ import annotations

import os
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

JOURNAL_DIR = Path(__file__).parent.parent.parent / "app" / "exports"
JOURNAL_FILE = JOURNAL_DIR / "signal_journal.csv"

COLUMNS = [
    "id", "timestamp", "direction", "entry", "stop_loss", "take_profit",
    "rr_ratio", "score", "sweep_type", "prev_level", "sweep_price",
    "fib_low", "fib_high", "rb_wick_ratio", "htf_bias",
    "session_minute", "struct_score", "excess_pct",
    "outcome", "exit_price", "r_multiple", "pnl_dollars", "notes",
]


def _ensure_journal():
    JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    if not JOURNAL_FILE.exists():
        with open(JOURNAL_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()


def save_signal(signal: dict, outcome: str = "pending",
                exit_price: float = 0.0, r_multiple: float = 0.0,
                pnl_dollars: float = 0.0, notes: str = "") -> None:
    """Append a signal to the journal CSV."""
    _ensure_journal()
    row = {col: signal.get(col, "") for col in COLUMNS}
    row["id"] = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    row["timestamp"] = str(signal.get("timestamp", ""))
    row["outcome"] = outcome
    row["exit_price"] = exit_price
    row["r_multiple"] = r_multiple
    row["pnl_dollars"] = pnl_dollars
    row["notes"] = notes
    with open(JOURNAL_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writerow(row)


def save_backtest_trades(trades: list[dict]) -> None:
    """Bulk-save backtest trade results to journal."""
    _ensure_journal()
    with open(JOURNAL_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        for t in trades:
            row = {col: "" for col in COLUMNS}
            row["id"]         = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
            row["timestamp"]  = t.get("timestamp", "")
            row["direction"]  = t.get("direction", "")
            row["entry"]      = t.get("entry", 0)
            row["stop_loss"]  = t.get("sl", 0)
            row["take_profit"]= t.get("tp", 0)
            row["rr_ratio"]   = t.get("rr", 0)
            row["score"]      = t.get("score", 0)
            row["outcome"]    = t.get("outcome", "")
            row["exit_price"] = t.get("exit_price", 0)
            row["r_multiple"] = t.get("r", 0)
            row["pnl_dollars"]= t.get("pnl", 0)
            writer.writerow(row)


def load_journal() -> pd.DataFrame:
    """Load all journal entries as a DataFrame."""
    _ensure_journal()
    try:
        df = pd.read_csv(JOURNAL_FILE)
        return df
    except Exception as e:
        logger.error("Failed to load journal: %s", e)
        return pd.DataFrame(columns=COLUMNS)


def export_csv(df: pd.DataFrame, filename: str = "nq_signals_export.csv") -> str:
    """Export DataFrame to CSV in exports dir. Returns path."""
    JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    path = JOURNAL_DIR / filename
    df.to_csv(path, index=False)
    return str(path)


def clear_journal() -> None:
    """Wipe journal and re-create header."""
    _ensure_journal()
    with open(JOURNAL_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
    logger.info("Journal cleared")
