"""
app/data/fetcher.py
Pulls OHLCV data from Finnhub for NQ futures.
Falls back to realistic synthetic data when no API key is configured.
NO execution logic — read-only market data.
"""
from __future__ import annotations

import time
import json
import logging
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Finnhub client (read-only)
# ─────────────────────────────────────────────────────────────────────────────
class FinnhubClient:
    BASE = "https://finnhub.io/api/v1"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({"X-Finnhub-Token": api_key})

    def candles(
        self,
        symbol: str,
        resolution: str,
        from_ts: int,
        to_ts: int,
    ) -> Optional[pd.DataFrame]:
        """Fetch OHLCV candles. Returns DataFrame or None on error."""
        try:
            r = self.session.get(
                f"{self.BASE}/forex/candle",
                params=dict(
                    symbol=symbol,
                    resolution=resolution,
                    from_=from_ts,
                    to=to_ts,
                ),
                timeout=10,
            )
            data = r.json()
            if data.get("s") != "ok":
                logger.warning("Finnhub returned: %s", data.get("s"))
                return None
            df = pd.DataFrame(
                {
                    "open":   data["o"],
                    "high":   data["h"],
                    "low":    data["l"],
                    "close":  data["c"],
                    "volume": data["v"],
                },
                index=pd.to_datetime(data["t"], unit="s", utc=True),
            )
            df.index.name = "datetime"
            return df.sort_index()
        except Exception as exc:
            logger.error("Finnhub fetch error: %s", exc)
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic NQ data generator (when no API key)
# ─────────────────────────────────────────────────────────────────────────────
def _generate_synthetic_nq(
    n_bars: int = 1000,
    base_price: float = 19_500.0,
    resolution_minutes: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic NQ 1-minute OHLCV data with:
    - Trending regimes
    - Intraday session patterns
    - Liquidity sweep spikes
    """
    rng = np.random.default_rng(seed)
    now = datetime.now(tz=timezone.utc).replace(second=0, microsecond=0)
    # Build index from trading-hours minutes only (Mon-Fri 13:30-20:00 UTC = 09:30-16:00 NY)
    days_needed = max(15, n_bars // 390 + 8)
    cal_start = now - timedelta(days=days_needed)
    all_min = pd.date_range(cal_start, now, freq=f"{resolution_minutes}min", tz="UTC")
    def _is_trading(ts):
        return (ts.weekday() < 5 and
                (ts.hour > 13 or (ts.hour == 13 and ts.minute >= 30)) and
                ts.hour < 20)
    idx = pd.DatetimeIndex([t for t in all_min if _is_trading(t)])[-n_bars:]
    if len(idx) == 0:
        idx = all_min[-n_bars:]

    # Regime changes every ~200 bars
    regime_len = 200
    price = base_price
    closes = []
    for i in range(n_bars):
        regime = (i // regime_len) % 4
        drift = {0: 0.0003, 1: -0.0002, 2: 0.0001, 3: -0.0001}[regime]
        vol = 0.0008
        ret = drift + vol * rng.standard_normal()
        price *= (1 + ret)
        closes.append(price)

    closes = np.array(closes)

    # Build OHLCV from closes
    opens  = np.roll(closes, 1); opens[0] = closes[0]
    noise  = closes * 0.0006 * rng.random(n_bars)
    highs  = np.maximum(opens, closes) + noise
    lows   = np.minimum(opens, closes) - noise

    # Inject liquidity sweeps (spikes beyond prev high/low)
    for i in rng.integers(50, n_bars - 10, size=25):
        direction = rng.choice([-1, 1])
        spike = closes[i] * rng.uniform(0.001, 0.003)
        if direction == 1:
            highs[i] += spike * 2
        else:
            lows[i] -= spike * 2

    volume = rng.integers(200, 2000, size=n_bars).astype(float)

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volume},
        index=idx,
    )
    df.index.name = "datetime"
    return df.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────
def fetch_ohlcv(
    symbol: str = "NQ:CBOT",
    resolution: str = "1",
    days_back: int = 5,
    api_key: str = "",
    synthetic_seed: int = 42,
) -> pd.DataFrame:
    """
    Fetch 1-minute OHLCV for NQ.
    Uses Finnhub if api_key is set, else falls back to synthetic data.
    """
    if api_key:
        client = FinnhubClient(api_key)
        to_ts   = int(time.time())
        from_ts = to_ts - days_back * 24 * 3600
        df = client.candles(symbol, resolution, from_ts, to_ts)
        if df is not None and len(df) > 50:
            return df

    # Fallback synthetic
    logger.info("Using synthetic NQ data (no API key or Finnhub error)")
    n_bars = days_back * 390  # ~390 1-min bars per trading day
    return _generate_synthetic_nq(n_bars=n_bars, seed=synthetic_seed)


def resample(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample 1-minute OHLCV to any higher timeframe."""
    ohlcv = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df_1m.resample(rule).agg(ohlcv).dropna()


def get_all_timeframes(
    api_key: str = "",
    days_back: int = 5,
    symbol: str = "NQ:CBOT",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Returns dict of DataFrames for 1m, 5m, 1H, 4H.
    All derived from 1m base data.
    """
    df_1m = fetch_ohlcv(symbol, "1", days_back, api_key, seed)
    return {
        "1m":  df_1m,
        "5m":  resample(df_1m, "5min"),
        "1H":  resample(df_1m, "1h"),
        "4H":  resample(df_1m, "4h"),
    }
