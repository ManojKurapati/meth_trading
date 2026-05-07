"""Indicator + bias merge correctness tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from indicators import (
    add_bias_indicators,
    add_exec_indicators,
    atr,
    compute_vwap,
    ema,
    merge_bias_to_exec,
    resample_bias_ohlcv,
    rsi,
    rvol,
)
from tests._helpers import default_config, make_ohlcv


def test_ema_matches_known_values():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ema(s, 3)
    # min_periods=length, so first two are NaN.
    assert pd.isna(out.iloc[0]) and pd.isna(out.iloc[1])
    # alpha = 2/(3+1) = 0.5; EMA[2] = mean of first 3? With adjust=False and min_periods,
    # pandas seeds with the first valid value; verify by recursion from the published value.
    expected = out.iloc[2]
    alpha = 2 / 4
    assert abs(out.iloc[3] - (alpha * 4.0 + (1 - alpha) * expected)) < 1e-12
    assert abs(out.iloc[4] - (alpha * 5.0 + (1 - alpha) * out.iloc[3])) < 1e-12


def test_rsi_extremes():
    # All-up series → RSI saturates near 100.
    s = pd.Series(np.arange(1, 50, dtype=float))
    out = rsi(s, 14).dropna()
    assert out.iloc[-1] > 99.0


def test_atr_positive_and_smooth():
    df = make_ohlcv(n=200)
    out = atr(df, 14).dropna()
    assert (out > 0).all()
    # Wilder ATR is smoother than raw TR — std should be lower.
    raw_tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1).dropna()
    assert out.std() < raw_tr.std()


def test_rvol_baseline_one():
    df = make_ohlcv(n=200, vol=0.001, seed=7)
    out = rvol(df["volume"], 20).dropna()
    # Long-run mean of (vol / SMA(vol)) is ≈ 1.
    assert 0.7 < out.mean() < 1.3


def test_vwap_resets_each_utc_day():
    df = make_ohlcv(n=96 * 2, freq="15min")  # 2 days of 15m bars.
    vwap = compute_vwap(df).dropna()
    # First bar of day 2 → cumulative volume restarts → VWAP should equal that bar's typical price.
    day2_first_idx = df.index[df.index.normalize() == df.index[-1].normalize()][0]
    typical = (df.loc[day2_first_idx, "high"] + df.loc[day2_first_idx, "low"] + df.loc[day2_first_idx, "close"]) / 3
    assert abs(vwap.loc[day2_first_idx] - typical) < 1e-9


def test_merge_bias_no_lookahead():
    """Bias values at exec time T must come from a bias bar that closed at or before T."""
    df_exec = make_ohlcv(n=96 * 3, freq="15min")
    cfg = default_config()
    df_exec = add_exec_indicators(df_exec, cfg)
    df_bias = resample_bias_ohlcv(df_exec, "1h")
    df_bias = add_bias_indicators(df_bias, cfg)
    merged = merge_bias_to_exec(df_exec, df_bias)

    # For every exec timestamp T, the bias bar used is the most recent one whose close (T_b + 1h)
    # is <= T. Since we shifted bias index forward by 1h, asof('backward') gives us that bar.
    for ts in merged.index[20:]:  # skip warm-up
        # The first 4 exec bars within an hour all have bias from the previous closed hour.
        bias_at_ts = merged.loc[ts, "ema200_bias"]
        if pd.notna(bias_at_ts):
            # Find bias bars whose close (open + 1h) is <= ts.
            valid = df_bias[df_bias.index + pd.Timedelta("1h") <= ts]
            if len(valid):
                assert abs(bias_at_ts - valid["ema200_bias"].iloc[-1]) < 1e-9


def test_bias_flatlines_within_hour():
    """4 consecutive 15m bars within the same hour share the same bias values."""
    df_exec = make_ohlcv(n=96 * 3, freq="15min")
    cfg = default_config()
    df_exec = add_exec_indicators(df_exec, cfg)
    df_bias = resample_bias_ohlcv(df_exec, "1h")
    df_bias = add_bias_indicators(df_bias, cfg)
    merged = merge_bias_to_exec(df_exec, df_bias)

    # Group by hour and check ema200_bias is constant within each hour.
    grouped = merged.dropna(subset=["ema200_bias"]).groupby(merged.dropna(subset=["ema200_bias"]).index.floor("1h"))
    for _, grp in grouped:
        if len(grp) >= 2:
            assert grp["ema200_bias"].nunique() == 1
