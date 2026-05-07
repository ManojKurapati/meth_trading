"""Latest-signal generator. Operates on the *last closed* exec bar only."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import pandas as pd

from data import fetch_ohlcv_lookback, get_exchange
from indicators import build_strategy_frame
from utils import Side, load_config, setup_logging

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Signal scoring (PRD §12)
# ---------------------------------------------------------------------------

_SCORE_WEIGHTS = {
    "bias_alignment": 25,
    "vwap_distance": 15,
    "rsi_strength": 15,
    "rvol_strength": 20,
    "atr_quality": 15,
    "recent_volatility": 10,
}


def _confidence(score: float) -> str:
    if score >= 75:
        return "HIGH"
    if score >= 50:
        return "MEDIUM"
    return "LOW"


def _score_components(bar: pd.Series, side: str, config: dict[str, Any],
                      df: pd.DataFrame) -> dict[str, float]:
    s = config["strategy"]
    rsi_thr = s["rsi_long_thr"] if side == Side.LONG else s["rsi_short_thr"]
    rvol_thr = s["rvol_thr"]

    components: dict[str, float] = {}

    # bias_alignment: 100 if matching bias TRUE, 0 if not (binary — it gates the trade).
    bias_ok = bool(bar["long_bias"]) if side == Side.LONG else bool(bar["short_bias"])
    components["bias_alignment"] = 100.0 if bias_ok else 0.0

    # vwap_distance: scale by ATR — half an ATR away from VWAP = full score, capped.
    vwap_dist = abs(float(bar["close"]) - float(bar["vwap_exec"]))
    atr_val = float(bar["atr"]) or 1e-9
    components["vwap_distance"] = max(0.0, min(100.0, (vwap_dist / atr_val) * 200.0))

    # rsi_strength: distance from threshold.
    rsi_val = float(bar["rsi"])
    if side == Side.LONG:
        components["rsi_strength"] = max(0.0, min(100.0, (rsi_val - rsi_thr) * 5.0))
    else:
        components["rsi_strength"] = max(0.0, min(100.0, (rsi_thr - rsi_val) * 5.0))

    # rvol_strength: scale by how far above threshold (1.2 → 50pts, 2.0 → 100pts).
    rvol_val = float(bar["rvol"])
    components["rvol_strength"] = max(0.0, min(100.0,
                                               (rvol_val - rvol_thr) * 100.0 + 50.0
                                               if rvol_val >= rvol_thr else 0.0))

    # atr_quality: penalize crazy-low or crazy-high ATR vs recent.
    atr_recent = df["atr"].tail(100).dropna()
    if len(atr_recent) > 10:
        median_atr = float(atr_recent.median())
        ratio = atr_val / median_atr if median_atr > 0 else 1.0
        # Sweet spot ~ 1.0; penalize >2x or <0.5x.
        components["atr_quality"] = max(0.0, 100.0 - abs(ratio - 1.0) * 50.0)
    else:
        components["atr_quality"] = 50.0

    # recent_volatility: stable equity-friendly volatility.
    close_recent = df["close"].tail(50).pct_change().dropna()
    if len(close_recent) > 10:
        std = float(close_recent.std())
        # 1% std on 15m is high-but-tradeable; 0.2% is fine.
        components["recent_volatility"] = max(0.0, min(100.0, 100.0 - std * 5000.0))
    else:
        components["recent_volatility"] = 50.0

    return components


def _weighted_score(components: dict[str, float]) -> float:
    total_weight = sum(_SCORE_WEIGHTS.values())
    score = sum(components.get(k, 0.0) * w for k, w in _SCORE_WEIGHTS.items())
    return score / total_weight


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_latest_signal(
    df_exec_raw: pd.DataFrame,
    config: dict[str, Any],
    symbol: str,
    equity: float,
) -> dict[str, Any]:
    """Evaluate the strategy on the most recent *closed* bar.

    Caller must pass raw OHLCV with the still-forming candle already dropped
    (data.fetch_ohlcv_lookback does this by default).
    """
    if df_exec_raw.empty or len(df_exec_raw) < 250:
        return _flat(symbol, "INSUFFICIENT_DATA", equity)

    df = build_strategy_frame(df_exec_raw, config)
    df = df.dropna(subset=["atr", "vwap_exec", "rsi", "rvol", "prev_high", "prev_low"])
    if df.empty:
        return _flat(symbol, "INSUFFICIENT_DATA", equity)

    bar = df.iloc[-1]
    s = config["strategy"]
    risk = config["risk"]

    # Evaluate entry conditions.
    long_conditions = {
        "bias": bool(bar["long_bias"]),
        "above_vwap": bool(bar["close"] > bar["vwap_exec"]),
        "rsi_strong": bool(bar["rsi"] > s["rsi_long_thr"]),
        "rvol_high": bool(bar["rvol"] > s["rvol_thr"]),
        "breakout": bool(bar["close"] > bar["prev_high"]),
    }
    short_conditions = {
        "bias": bool(bar["short_bias"]),
        "below_vwap": bool(bar["close"] < bar["vwap_exec"]),
        "rsi_weak": bool(bar["rsi"] < s["rsi_short_thr"]),
        "rvol_high": bool(bar["rvol"] > s["rvol_thr"]),
        "breakdown": bool(bar["close"] < bar["prev_low"]),
    }

    if all(long_conditions.values()):
        side = Side.LONG
    elif all(short_conditions.values()):
        side = Side.SHORT
    else:
        # FLAT — return diagnostics on which conditions failed.
        failed_long = [k for k, v in long_conditions.items() if not v]
        failed_short = [k for k, v in short_conditions.items() if not v]
        reason = f"long_failed={failed_long};short_failed={failed_short}"
        return _flat(symbol, reason, equity, bar=bar)

    atr_val = float(bar["atr"])
    sl_dist = float(risk["atr_mult"]) * atr_val
    entry = float(bar["close"])
    if side == Side.LONG:
        sl = entry - sl_dist
        tp = entry + float(risk["tp_R"]) * sl_dist
    else:
        sl = entry + sl_dist
        tp = entry - float(risk["tp_R"]) * sl_dist

    R_value = abs(entry - sl)
    position_size = (float(risk["risk_pct"]) * equity) / R_value if R_value > 0 else 0.0

    components = _score_components(bar, side, config, df)
    score = _weighted_score(components)

    return {
        "symbol": symbol,
        "side": side,
        "entry": round(entry, 8),
        "sl": round(sl, 8),
        "tp": round(tp, 8),
        "position_size": round(position_size, 8),
        "R_value": round(R_value, 8),
        "expected_R_multiple": float(risk["tp_R"]),
        "atr": round(atr_val, 8),
        "signal_time": bar.name.isoformat(),
        "signal_score": round(score, 1),
        "confidence": _confidence(score),
        "score_components": {k: round(v, 1) for k, v in components.items()},
        "reason": "OK",
    }


def _flat(symbol: str, reason: str, equity: float,
          bar: pd.Series | None = None) -> dict[str, Any]:
    out = {
        "symbol": symbol,
        "side": Side.FLAT,
        "entry": 0.0,
        "sl": 0.0,
        "tp": 0.0,
        "position_size": 0.0,
        "R_value": 0.0,
        "expected_R_multiple": 0.0,
        "atr": 0.0,
        "signal_time": bar.name.isoformat() if bar is not None else None,
        "signal_score": 0.0,
        "confidence": "LOW",
        "score_components": {},
        "reason": reason,
    }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Generate latest signal")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", action="append",
                        help="Symbols (repeatable). Defaults to config.symbols.")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"),
                  config.get("logging", {}).get("file"))

    symbols = args.symbol or config["symbols"]
    exchange = get_exchange(config)
    equity = float(config["risk"]["initial_equity"])

    out: list[dict[str, Any]] = []
    for symbol in symbols:
        df_raw = fetch_ohlcv_lookback(exchange, symbol,
                                      config["timeframes"]["exec_tf"],
                                      config["timeframes"]["lookback_days"])
        sig = generate_latest_signal(df_raw, config, symbol, equity)
        out.append(sig)

    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    _cli()
