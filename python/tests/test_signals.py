"""Signal-generator tests: idempotence + FLAT diagnostics."""
from __future__ import annotations

import pandas as pd

from signals import generate_latest_signal
from tests._helpers import default_config, make_ohlcv


def test_signal_is_idempotent():
    df = make_ohlcv(n=600, trend=0.0008, vol=0.004, seed=11)
    cfg = default_config()
    a = generate_latest_signal(df, cfg, "BTC/USDT", equity=10_000)
    b = generate_latest_signal(df, cfg, "BTC/USDT", equity=10_000)
    assert a == b


def test_signal_returns_flat_on_short_history():
    df = make_ohlcv(n=50)
    cfg = default_config()
    sig = generate_latest_signal(df, cfg, "BTC/USDT", equity=10_000)
    assert sig["side"] == "FLAT"
    assert sig["reason"] == "INSUFFICIENT_DATA"


def test_flat_signal_has_diagnostics():
    df = make_ohlcv(n=400, vol=0.0005, seed=99)  # very low vol → most signals fail.
    cfg = default_config()
    sig = generate_latest_signal(df, cfg, "BTC/USDT", equity=10_000)
    if sig["side"] == "FLAT" and sig["reason"] not in ("INSUFFICIENT_DATA",):
        assert "long_failed" in sig["reason"] or "short_failed" in sig["reason"]


def test_position_size_uses_risk_pct():
    """When a signal fires, qty * R_value ≈ risk_pct * equity."""
    # Generate enough data to have a chance of a signal.
    df = make_ohlcv(n=1500, trend=0.002, vol=0.006, seed=5)
    cfg = default_config()
    equity = 10_000
    sig = generate_latest_signal(df, cfg, "BTC/USDT", equity=equity)
    if sig["side"] != "FLAT":
        risked = sig["position_size"] * sig["R_value"]
        target = cfg["risk"]["risk_pct"] * equity
        assert abs(risked - target) / target < 0.01
