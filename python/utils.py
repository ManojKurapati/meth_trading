"""Shared utilities: config loading, logging, timeframe math, persistence helpers."""

from __future__ import annotations

import json
import logging
import logging.handlers
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config and overlay env-var secrets.

    BINANCE_API_KEY / BINANCE_API_SECRET override the YAML values when present,
    so we never have to commit live keys.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config not found at {cfg_path}. Copy config.example.yaml to config.yaml."
        )
    with cfg_path.open("r") as fh:
        cfg = yaml.safe_load(fh) or {}

    env_key = os.environ.get("BINANCE_API_KEY")
    env_secret = os.environ.get("BINANCE_API_SECRET")
    if env_key:
        cfg.setdefault("exchange", {})["api_key"] = env_key
    if env_secret:
        cfg.setdefault("exchange", {})["api_secret"] = env_secret

    return cfg


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class JsonFormatter(logging.Formatter):
    """Compact JSON log lines — easier to grep and ship."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key, val in record.__dict__.items():
            if key in ("args", "msg", "levelname", "name", "exc_info", "exc_text",
                       "stack_info", "created", "msecs", "relativeCreated",
                       "pathname", "filename", "module", "lineno", "funcName",
                       "thread", "threadName", "processName", "process",
                       "levelno", "getMessage"):
                continue
            try:
                json.dumps(val)
                payload[key] = val
            except (TypeError, ValueError):
                payload[key] = repr(val)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", file_path: str | None = None) -> logging.Logger:
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers.clear()

    stream = logging.StreamHandler()
    stream.setFormatter(JsonFormatter())
    root.addHandler(stream)

    if file_path:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        rotating = logging.handlers.RotatingFileHandler(
            file_path, maxBytes=10 * 1024 * 1024, backupCount=5
        )
        rotating.setFormatter(JsonFormatter())
        root.addHandler(rotating)

    # ccxt is verbose; pin it to WARNING.
    logging.getLogger("ccxt").setLevel(logging.WARNING)
    return root


# ---------------------------------------------------------------------------
# Timeframe math
# ---------------------------------------------------------------------------

_TF_RE = re.compile(r"^(\d+)([mhdw])$")


def tf_to_minutes(tf: str) -> int:
    """Convert "15m" / "1h" / "4h" / "1d" / "1w" → minutes."""
    m = _TF_RE.match(tf.strip().lower())
    if not m:
        raise ValueError(f"Unsupported timeframe: {tf!r}")
    n, unit = int(m.group(1)), m.group(2)
    return n * {"m": 1, "h": 60, "d": 1440, "w": 7 * 1440}[unit]


def tf_to_pandas_freq(tf: str) -> str:
    """Convert "15m" / "1h" / "1d" → pandas resample alias."""
    m = _TF_RE.match(tf.strip().lower())
    if not m:
        raise ValueError(f"Unsupported timeframe: {tf!r}")
    n, unit = int(m.group(1)), m.group(2)
    # Use lowercase 'min' / 'h' / 'D' / 'W' (pandas 2.x friendly).
    return f"{n}{ {'m': 'min', 'h': 'h', 'd': 'D', 'w': 'W'}[unit] }"


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return default
        return out
    except (TypeError, ValueError):
        return default


def round_to_step(value: float, step: float) -> float:
    """Round DOWN to the nearest multiple of `step` (e.g. lot size)."""
    if step <= 0:
        return value
    return math.floor(value / step) * step


# ---------------------------------------------------------------------------
# Daily loss stop persistence
# ---------------------------------------------------------------------------

@dataclass
class DailyLossState:
    """Tracks today's realized R so the stop survives restarts."""

    utc_day: str = ""  # YYYY-MM-DD
    realized_R: float = 0.0
    blocked_until_day: str = ""  # if set, no trades until UTC day strictly > this

    def to_dict(self) -> dict[str, Any]:
        return {"utc_day": self.utc_day, "realized_R": self.realized_R,
                "blocked_until_day": self.blocked_until_day}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DailyLossState":
        return cls(
            utc_day=data.get("utc_day", ""),
            realized_R=float(data.get("realized_R", 0.0)),
            blocked_until_day=data.get("blocked_until_day", ""),
        )


def utc_day_str(ts: datetime | None = None) -> str:
    ts = ts or datetime.now(tz=timezone.utc)
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%d")


def load_daily_state(path: str | Path) -> DailyLossState:
    p = Path(path)
    if not p.exists():
        return DailyLossState(utc_day=utc_day_str())
    with p.open("r") as fh:
        return DailyLossState.from_dict(json.load(fh))


def save_daily_state(path: str | Path, state: DailyLossState) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as fh:
        json.dump(state.to_dict(), fh)


def roll_day_if_needed(state: DailyLossState, now: datetime | None = None) -> DailyLossState:
    """Reset realized_R when the UTC day rolls over."""
    today = utc_day_str(now)
    if state.utc_day != today:
        state.utc_day = today
        state.realized_R = 0.0
    return state


# ---------------------------------------------------------------------------
# Risk-status enums (locked taxonomy from PRD §10)
# ---------------------------------------------------------------------------

class RiskStatus:
    VALID = "VALID"
    BLOCKED_DAILY_LOSS = "BLOCKED_DAILY_LOSS"
    BLOCKED_POSITION_EXISTS = "BLOCKED_POSITION_EXISTS"
    BLOCKED_NOTIONAL = "BLOCKED_NOTIONAL"
    BLOCKED_FUNDING = "BLOCKED_FUNDING"
    BLOCKED_PRECISION = "BLOCKED_PRECISION"


class Side:
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class ExitReason:
    TP = "TP"
    SL = "SL"
    VWAP_TRAIL = "VWAP_TRAIL"
    MANUAL_EXIT = "MANUAL_EXIT"
    EOD = "EOD"
    ERROR = "ERROR"
