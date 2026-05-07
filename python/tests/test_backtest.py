"""Backtest engine tests: sizing, daily loss stop, one-position-at-a-time."""
from __future__ import annotations

import pandas as pd
import pytest

from backtest import generate_signal_masks, run_backtest
from indicators import build_strategy_frame
from tests._helpers import default_config, make_ohlcv


def test_signal_masks_columns_present():
    df = make_ohlcv(n=400)
    cfg = default_config()
    sf = build_strategy_frame(df, cfg)
    masks = generate_signal_masks(sf, cfg)
    assert "long_signal" in masks.columns
    assert "short_signal" in masks.columns
    # Masks are bool (or coerced from object NaN).
    assert masks["long_signal"].dtype == bool
    assert masks["short_signal"].dtype == bool


def test_one_position_at_a_time():
    """Even when many bars are signal-positive, at most one trade is open at a time."""
    df = make_ohlcv(n=2000, trend=0.001, vol=0.005)
    cfg = default_config()
    sf = build_strategy_frame(df, cfg)
    result = run_backtest(sf, cfg, "TEST/USDT")
    # Walk trades: each entry_time must be >= previous exit_time.
    trades = result["trades"]
    for prev, curr in zip(trades, trades[1:]):
        if prev.get("exit_time") and curr.get("entry_time"):
            assert pd.Timestamp(curr["entry_time"]) >= pd.Timestamp(prev["exit_time"])


def test_daily_loss_stop_blocks_after_2R_drawdown():
    """When realized today is <= -2R, no new entries until next UTC day."""
    cfg = default_config()
    cfg["risk"]["daily_loss_stop_R"] = 2.0
    df = make_ohlcv(n=2000, trend=-0.002, vol=0.01, seed=42)
    sf = build_strategy_frame(df, cfg)
    result = run_backtest(sf, cfg, "TEST/USDT")
    trades = result["trades"]
    # Group trades by UTC day; on any losing day the cumulative R should not drop much below -2R
    # (one trade may push us through -2R, but no further trades open that day).
    by_day: dict[str, list[float]] = {}
    for t in trades:
        d = pd.Timestamp(t["entry_time"]).strftime("%Y-%m-%d")
        by_day.setdefault(d, []).append(t["R_realized"])
    for d, rs in by_day.items():
        # Cumulative R *after* the trade that triggered the stop is allowed to be < -2R,
        # but the *next* trade in the same day is forbidden. So once cum_R hits <= -2R,
        # all subsequent entries that day must be absent.
        cum = 0.0
        triggered = False
        for r in rs:
            cum += r
            if triggered:
                pytest.fail(f"new trade opened on {d} after daily loss stop hit; cum_R={cum}")
            if cum <= -cfg["risk"]["daily_loss_stop_R"]:
                triggered = True


def test_position_size_independent_of_leverage():
    """Leverage controls margin only — risk amount must be identical."""
    cfg = default_config()
    df = make_ohlcv(n=600, trend=0.001, vol=0.005, seed=3)

    cfg["risk"]["leverage"] = 1
    sf1 = build_strategy_frame(df, cfg)
    r1 = run_backtest(sf1, cfg, "TEST/USDT")

    cfg["risk"]["leverage"] = 25
    sf2 = build_strategy_frame(df, cfg)
    r2 = run_backtest(sf2, cfg, "TEST/USDT")

    # Same trades, same qty, same R — leverage was ignored by the engine.
    assert len(r1["trades"]) == len(r2["trades"])
    for t1, t2 in zip(r1["trades"], r2["trades"]):
        assert abs(t1["qty"] - t2["qty"]) < 1e-9


def test_metrics_present_on_empty_result():
    cfg = default_config()
    df = make_ohlcv(n=100)  # too short — most indicators NaN
    sf = build_strategy_frame(df, cfg)
    result = run_backtest(sf, cfg, "TEST/USDT")
    m = result["metrics"]
    for key in ("total_return", "CAGR", "win_rate", "max_drawdown", "sharpe", "n_trades"):
        assert key in m


def test_intrabar_sl_priority():
    """If a bar's range crosses both SL and TP, SL wins (conservative)."""
    # Synthesize a single trade scenario: enter long, then a bar with high>=tp AND low<=sl.
    # Easier: assert the helper directly.
    from backtest import Trade, _check_exit
    trade = Trade(symbol="X", side="LONG", entry_time=pd.Timestamp("2025-01-01", tz="UTC"),
                  entry=100.0, sl=95.0, tp=110.0, qty=1.0, R_unit=5.0)
    bar = pd.Series({"high": 111.0, "low": 94.0, "close": 105.0, "vwap_exec": 100.0})
    price, reason = _check_exit(trade, bar, use_trail=False)
    assert reason == "SL"
    assert price == 95.0
