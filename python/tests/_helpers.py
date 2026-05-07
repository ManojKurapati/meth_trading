"""Shared synthetic-data builders for tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_ohlcv(n: int = 500, freq: str = "15min", start: str = "2025-01-01",
               trend: float = 0.0, vol: float = 0.005, seed: int = 1) -> pd.DataFrame:
    """Generate synthetic OHLCV with optional drift and noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    rets = rng.normal(loc=trend, scale=vol, size=n)
    price = 100.0 * np.cumprod(1 + rets)
    high = price * (1 + np.abs(rng.normal(0, vol / 2, size=n)))
    low = price * (1 - np.abs(rng.normal(0, vol / 2, size=n)))
    open_ = np.r_[price[0], price[:-1]]
    volume = rng.uniform(100, 1000, size=n)
    df = pd.DataFrame({
        "open": open_, "high": np.maximum.reduce([high, price, open_]),
        "low": np.minimum.reduce([low, price, open_]),
        "close": price, "volume": volume,
    }, index=idx)
    df.index.name = "ts"
    return df


def default_config() -> dict:
    return {
        "timeframes": {"exec_tf": "15m", "bias_tf": "1h", "lookback_days": 5},
        "risk": {
            "initial_equity": 10000, "risk_pct": 0.01, "leverage": 5,
            "atr_mult": 1.5, "tp_R": 2.0, "daily_loss_stop_R": 2.0,
            "fee_bps": 4.0, "slippage_bps": 2.0,
        },
        "strategy": {
            "ema_fast_len": 21, "ema_slow_len": 55, "ema200_len": 200,
            "rsi_len": 14, "rsi_long_thr": 55, "rsi_short_thr": 45,
            "rvol_len": 20, "rvol_thr": 1.2, "atr_len": 14,
            "use_trailing_exit": False, "allow_one_trade_at_time": True,
        },
        "symbols": ["BTC/USDT"],
    }
