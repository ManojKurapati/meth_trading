"""Market data: ccxt wrapper for Binance USDT-M futures with paginated OHLCV fetch."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import ccxt
import pandas as pd

from utils import tf_to_minutes

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exchange
# ---------------------------------------------------------------------------

def get_exchange(config: dict[str, Any]) -> ccxt.Exchange:
    """Build an authenticated ccxt.binance USDT-M futures client.

    Set `exchange.testnet: true` in config to point at testnet.
    """
    ex_cfg = config.get("exchange", {})
    name = ex_cfg.get("name", "binance")
    if name != "binance":
        raise ValueError(f"Only binance is supported in v1, got {name!r}")

    klass = getattr(ccxt, name)
    client: ccxt.Exchange = klass({
        "apiKey": ex_cfg.get("api_key", "") or None,
        "secret": ex_cfg.get("api_secret", "") or None,
        "enableRateLimit": True,
        "options": ex_cfg.get("options", {"defaultType": "future"}),
    })

    if ex_cfg.get("testnet"):
        # ccxt unified sandbox toggle — points at testnet.binancefuture.com.
        client.set_sandbox_mode(True)

    client.load_markets()
    log.info("exchange_ready", extra={"exchange": name, "testnet": bool(ex_cfg.get("testnet")),
                                      "markets": len(client.markets)})
    return client


# ---------------------------------------------------------------------------
# OHLCV
# ---------------------------------------------------------------------------

_OHLCV_COLS = ["open", "high", "low", "close", "volume"]


def _ohlcv_to_df(rows: list[list[float]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=_OHLCV_COLS,
                            index=pd.DatetimeIndex([], tz="UTC", name="ts"))
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[_OHLCV_COLS].astype(float)


def _drop_unclosed_last_bar(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """If the final row's bar hasn't closed yet, drop it.

    The ccxt feed sometimes returns the still-forming candle. Acting on it is
    lookahead-bias-by-stealth — strip it before signals/backtests touch the data.
    """
    if df.empty:
        return df
    bar_minutes = tf_to_minutes(timeframe)
    last_open = df.index[-1]
    bar_close = last_open + timedelta(minutes=bar_minutes)
    now = datetime.now(tz=timezone.utc)
    if now < bar_close:
        return df.iloc[:-1]
    return df


def fetch_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    since: int | None = None,
    limit: int = 1500,
    drop_unclosed: bool = True,
) -> pd.DataFrame:
    """Single-page OHLCV fetch. Returns a UTC-indexed OHLCV DataFrame."""
    rows = _retry(lambda: exchange.fetch_ohlcv(symbol, timeframe=timeframe,
                                               since=since, limit=limit))
    df = _ohlcv_to_df(rows)
    if drop_unclosed:
        df = _drop_unclosed_last_bar(df, timeframe)
    return df


def fetch_ohlcv_lookback(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    lookback_days: int,
    drop_unclosed: bool = True,
) -> pd.DataFrame:
    """Paginated OHLCV fetch covering the last `lookback_days` UTC days."""
    bar_minutes = tf_to_minutes(timeframe)
    now_ms = exchange.milliseconds()
    since = now_ms - lookback_days * 24 * 60 * 60 * 1000
    page_limit = 1500  # Binance USDT-M futures cap

    chunks: list[pd.DataFrame] = []
    cursor = since
    last_cursor = -1

    while cursor < now_ms:
        if cursor == last_cursor:
            # Defensive: ccxt returned the same window twice — bail to avoid an infinite loop.
            log.warning("ohlcv_no_progress", extra={"symbol": symbol, "cursor": cursor})
            break
        last_cursor = cursor
        rows = _retry(lambda: exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, since=cursor, limit=page_limit
        ))
        if not rows:
            break
        df = _ohlcv_to_df(rows)
        chunks.append(df)
        last_ts_ms = int(rows[-1][0])
        cursor = last_ts_ms + bar_minutes * 60 * 1000
        # Be polite with rate limits.
        time.sleep(exchange.rateLimit / 1000.0)

    if not chunks:
        return pd.DataFrame(columns=_OHLCV_COLS,
                            index=pd.DatetimeIndex([], tz="UTC", name="ts"))

    combined = pd.concat(chunks).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    if drop_unclosed:
        combined = _drop_unclosed_last_bar(combined, timeframe)

    _warn_on_gaps(combined, timeframe, symbol)
    return combined


def _warn_on_gaps(df: pd.DataFrame, timeframe: str, symbol: str) -> None:
    if df.empty or len(df) < 2:
        return
    expected = pd.Timedelta(minutes=tf_to_minutes(timeframe))
    diffs = df.index.to_series().diff().dropna()
    gap_count = int((diffs > expected).sum())
    if gap_count:
        log.warning("ohlcv_gaps_detected", extra={"symbol": symbol, "timeframe": timeframe,
                                                  "gap_count": gap_count})


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------

def _retry(fn, attempts: int = 5, base_delay: float = 1.0) -> Any:
    """Retry transient ccxt errors with exponential backoff."""
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except (ccxt.NetworkError, ccxt.RateLimitExceeded, ccxt.ExchangeNotAvailable) as exc:
            last_err = exc
            delay = base_delay * (2 ** i)
            log.warning("ccxt_retry", extra={"attempt": i + 1, "delay": delay,
                                             "err": str(exc)})
            time.sleep(delay)
    assert last_err is not None
    raise last_err
