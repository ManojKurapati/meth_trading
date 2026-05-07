"""Utility tests: timeframe parsing, daily state, rounding."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from utils import (
    DailyLossState,
    load_daily_state,
    roll_day_if_needed,
    round_to_step,
    safe_float,
    save_daily_state,
    tf_to_minutes,
    tf_to_pandas_freq,
    utc_day_str,
)


def test_tf_to_minutes():
    assert tf_to_minutes("15m") == 15
    assert tf_to_minutes("1h") == 60
    assert tf_to_minutes("4h") == 240
    assert tf_to_minutes("1d") == 1440
    with pytest.raises(ValueError):
        tf_to_minutes("bogus")


def test_tf_to_pandas_freq():
    assert tf_to_pandas_freq("15m") == "15min"
    assert tf_to_pandas_freq("1h") == "1h"
    assert tf_to_pandas_freq("1d") == "1D"


def test_round_to_step():
    assert round_to_step(1.2345, 0.01) == pytest.approx(1.23)
    assert round_to_step(0.0099, 0.01) == 0.0
    assert round_to_step(5.0, 0.0) == 5.0  # zero step → no-op


def test_safe_float():
    assert safe_float("3.14") == 3.14
    assert safe_float(None, default=-1) == -1
    assert safe_float("nan", default=-1) == -1


def test_daily_state_roundtrip(tmp_path):
    p = tmp_path / "state.json"
    s = DailyLossState(utc_day="2025-01-01", realized_R=-1.5)
    save_daily_state(p, s)
    loaded = load_daily_state(p)
    assert loaded.utc_day == "2025-01-01"
    assert loaded.realized_R == -1.5


def test_roll_day_resets_realized():
    yesterday = (datetime.now(tz=timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")
    s = DailyLossState(utc_day=yesterday, realized_R=-2.5)
    rolled = roll_day_if_needed(s)
    assert rolled.realized_R == 0.0
    assert rolled.utc_day == utc_day_str()
