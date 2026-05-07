"""Indicator engine + bias-timeframe resampling and merge.

This module is parity-critical: every formula must match the Pine v5 strategy.
We implement primitives from scratch (Wilder smoothing, UTC-anchored VWAP)
instead of relying on pandas_ta defaults, because library defaults vary.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils import tf_to_pandas_freq


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

def ema(series: pd.Series, length: int) -> pd.Series:
    """Standard EMA, matching TradingView's `ta.ema`."""
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length, min_periods=length).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI — matches TradingView's `ta.rsi`."""
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    # Wilder smoothing == EMA with alpha = 1/length.
    roll_up = up.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    roll_down = down.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    # When roll_down is 0 → infinite RS → RSI = 100.
    out = out.fillna(100.0).where(roll_down.notna(), other=np.nan)
    return out


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Wilder's ATR — matches TradingView's `ta.atr`."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def rvol(volume: pd.Series, length: int = 20) -> pd.Series:
    return volume / sma(volume, length)


def compute_vwap(df: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP, reset each UTC day.

    Matches a Pine `ta.vwap(hlc3)` plot when the chart's session is set to UTC daily.
    Mismatching this anchor is the #1 cause of Python-vs-Pine drift.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]
    day_key = df.index.tz_convert("UTC").strftime("%Y-%m-%d")
    cum_pv = pv.groupby(day_key).cumsum()
    cum_v = df["volume"].groupby(day_key).cumsum()
    vwap = cum_pv / cum_v.replace(0, np.nan)
    vwap.name = "vwap"
    return vwap


# ---------------------------------------------------------------------------
# Execution-timeframe indicators
# ---------------------------------------------------------------------------

def add_exec_indicators(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add VWAP, RSI, RVOL, ATR + previous-bar high/low to the exec DataFrame."""
    s = config["strategy"]
    out = df.copy()
    out["vwap_exec"] = compute_vwap(out)
    out["rsi"] = rsi(out["close"], s["rsi_len"])
    out["rvol"] = rvol(out["volume"], s["rvol_len"])
    out["atr"] = atr(out, s["atr_len"])
    out["prev_high"] = out["high"].shift(1)
    out["prev_low"] = out["low"].shift(1)
    return out


# ---------------------------------------------------------------------------
# Bias-timeframe resampling + indicators
# ---------------------------------------------------------------------------

def resample_bias_ohlcv(df_exec: pd.DataFrame, bias_tf: str) -> pd.DataFrame:
    """Resample exec OHLCV up to the bias timeframe.

    Drops the final (still-forming) bias bucket so we never mix incomplete
    aggregates into bias decisions.
    """
    freq = tf_to_pandas_freq(bias_tf)
    # `label='left', closed='left'` so the bar at 12:00 covers [12:00, 13:00) — matches Binance.
    agg = df_exec.resample(freq, label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open", "close"])

    if agg.empty:
        return agg

    # Drop the last bucket if its window hasn't closed yet (last exec bar lies inside it).
    last_bucket = agg.index[-1]
    bucket_end = last_bucket + pd.Timedelta(freq)
    last_exec = df_exec.index[-1]
    if last_exec + pd.Timedelta(seconds=1) < bucket_end:
        # The bias bar's window extends past the last exec bar we have → bar is still forming.
        agg = agg.iloc[:-1]
    return agg


def add_bias_indicators(df_bias: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add bias-timeframe VWAP, EMA200 (+ slope), EMA fast, EMA slow."""
    s = config["strategy"]
    out = df_bias.copy()
    out["vwap_bias"] = compute_vwap(out)
    out["ema200_bias"] = ema(out["close"], s["ema200_len"])
    out["ema_fast_bias"] = ema(out["close"], s["ema_fast_len"])
    out["ema_slow_bias"] = ema(out["close"], s["ema_slow_len"])
    out["ema200_slope_up"] = out["ema200_bias"] > out["ema200_bias"].shift(1)
    out["ema200_slope_down"] = out["ema200_bias"] < out["ema200_bias"].shift(1)

    out["long_bias"] = (
        (out["close"] > out["vwap_bias"])
        & out["ema200_slope_up"]
        & (out["ema_fast_bias"] > out["ema_slow_bias"])
    )
    out["short_bias"] = (
        (out["close"] < out["vwap_bias"])
        & out["ema200_slope_down"]
        & (out["ema_fast_bias"] < out["ema_slow_bias"])
    )
    return out


# ---------------------------------------------------------------------------
# Merge bias → exec (no-lookahead)
# ---------------------------------------------------------------------------

_BIAS_COLS = [
    "vwap_bias", "ema200_bias", "ema_fast_bias", "ema_slow_bias",
    "ema200_slope_up", "ema200_slope_down", "long_bias", "short_bias",
]


def merge_bias_to_exec(df_exec: pd.DataFrame, df_bias: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill bias indicators onto exec timestamps, *without lookahead*.

    A bias bar opens at T and closes at T+bias_tf. Its values are only valid for
    exec bars whose timestamp is >= T + bias_tf (i.e. *after* the bias bar closes).
    We achieve this by shifting the bias index forward by one bar before merging
    asof with `direction='backward'`.
    """
    if df_bias.empty:
        out = df_exec.copy()
        for col in _BIAS_COLS:
            out[col] = np.nan if col not in ("long_bias", "short_bias",
                                             "ema200_slope_up", "ema200_slope_down") else False
        return out

    # The bar at index T is "available" only at T + bias_tf.
    bias_freq = pd.infer_freq(df_bias.index)
    if bias_freq is not None:
        try:
            bias_step = pd.tseries.frequencies.to_offset(bias_freq).delta
        except (AttributeError, ValueError):
            bias_step = pd.Series(df_bias.index).diff().dropna().median()
    else:
        bias_step = pd.Series(df_bias.index).diff().dropna().median()

    bias_shifted = df_bias[_BIAS_COLS].copy()
    bias_shifted.index = bias_shifted.index + bias_step
    bias_shifted = bias_shifted.sort_index()

    # merge_asof requires sorted, monotonic indices; both are already sorted.
    left = df_exec.reset_index().rename(columns={df_exec.index.name or "index": "ts"})
    right = bias_shifted.reset_index().rename(columns={bias_shifted.index.name or "index": "ts"})

    merged = pd.merge_asof(
        left.sort_values("ts"),
        right.sort_values("ts"),
        on="ts",
        direction="backward",
    ).set_index("ts")

    # Boolean columns may come back as object dtype with NaN — coerce.
    for col in ("long_bias", "short_bias", "ema200_slope_up", "ema200_slope_down"):
        merged[col] = merged[col].fillna(False).astype(bool)

    return merged


# ---------------------------------------------------------------------------
# End-to-end helper
# ---------------------------------------------------------------------------

def build_strategy_frame(df_exec_raw: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Convenience: raw OHLCV → fully-decorated DataFrame ready for signals."""
    bias_tf = config["timeframes"]["bias_tf"]
    exec_with_ind = add_exec_indicators(df_exec_raw, config)
    bias = resample_bias_ohlcv(df_exec_raw, bias_tf)
    bias = add_bias_indicators(bias, config)
    return merge_bias_to_exec(exec_with_ind, bias)
