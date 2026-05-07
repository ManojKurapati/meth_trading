"""Live trader. Two modes:

- signals_only: poll, generate signals, log/notify. No orders.
- binance_auto: place reduce-only SL/TP brackets after risk checks pass.

Daily loss stop is persisted to disk so it survives restarts.
Funding-extreme filter is a placeholder — wire `fetch_funding_rate` before live money.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ccxt
import requests

from data import fetch_ohlcv_lookback, get_exchange
from signals import generate_latest_signal
from utils import (
    DailyLossState,
    RiskStatus,
    Side,
    load_config,
    load_daily_state,
    roll_day_if_needed,
    save_daily_state,
    setup_logging,
    tf_to_minutes,
    utc_day_str,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------

def _notify(payload: dict[str, Any], cfg: dict[str, Any]) -> None:
    msg = json.dumps(payload, default=str)
    for url_key in ("telegram_webhook", "discord_webhook"):
        url = cfg.get(url_key)
        if not url:
            continue
        try:
            requests.post(url, json={"text": msg, "content": msg}, timeout=5)
        except Exception as exc:  # noqa: BLE001 — webhook errors must never crash the trader.
            log.warning("notify_failed", extra={"webhook": url_key, "err": str(exc)})


# ---------------------------------------------------------------------------
# LiveTrader
# ---------------------------------------------------------------------------

class LiveTrader:
    """Wraps a single configured exchange + strategy + symbol set."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.exchange: ccxt.Exchange = get_exchange(config)
        self.symbols: list[str] = config["symbols"]
        self.exec_tf: str = config["timeframes"]["exec_tf"]
        self.lookback_days: int = config["timeframes"]["lookback_days"]
        live_cfg = config.get("live", {})
        self.mode: str = live_cfg.get("mode", "signals_only")
        self.min_notional: float = float(live_cfg.get("min_notional_usdt", 5))
        self.poll_offset: int = int(live_cfg.get("poll_offset_seconds", 15))
        self.funding_max_abs: float = float(live_cfg.get("funding_rate_max_abs", 0.001))
        state_dir = Path(live_cfg.get("state_dir", "state"))
        state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = state_dir / "daily_state.json"
        self.daily_state: DailyLossState = load_daily_state(self.state_path)
        self.daily_state = roll_day_if_needed(self.daily_state)
        save_daily_state(self.state_path, self.daily_state)

    # ---- Polling --------------------------------------------------------------

    def run(self, max_iterations: int | None = None) -> None:
        """Forever-loop: at each exec-bar close (+offset) fetch + act."""
        log.info("live_start", extra={"mode": self.mode, "symbols": self.symbols,
                                      "exec_tf": self.exec_tf})
        i = 0
        while True:
            if max_iterations is not None and i >= max_iterations:
                return
            i += 1

            self._sleep_until_next_bar()
            self.daily_state = roll_day_if_needed(self.daily_state)
            save_daily_state(self.state_path, self.daily_state)

            for symbol in self.symbols:
                try:
                    self._tick(symbol)
                except Exception as exc:  # noqa: BLE001
                    log.exception("tick_error", extra={"symbol": symbol, "err": str(exc)})

    def _sleep_until_next_bar(self) -> None:
        bar_minutes = tf_to_minutes(self.exec_tf)
        now = datetime.now(tz=timezone.utc)
        # Next bar boundary in UTC.
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        minutes_since_epoch = (now - epoch).total_seconds() / 60.0
        next_boundary_minutes = (int(minutes_since_epoch // bar_minutes) + 1) * bar_minutes
        next_boundary = epoch + timedelta(minutes=next_boundary_minutes)
        target = next_boundary + timedelta(seconds=self.poll_offset)
        wait_s = max(0.0, (target - now).total_seconds())
        log.info("waiting_for_bar", extra={"wait_seconds": round(wait_s, 1),
                                           "next_bar": next_boundary.isoformat()})
        time.sleep(wait_s)

    # ---- Per-symbol logic -----------------------------------------------------

    def _tick(self, symbol: str) -> None:
        equity = self._current_equity()
        df_raw = fetch_ohlcv_lookback(self.exchange, symbol, self.exec_tf, self.lookback_days)
        if df_raw.empty:
            log.warning("no_data", extra={"symbol": symbol})
            return

        signal = generate_latest_signal(df_raw, self.config, symbol, equity)
        log.info("signal", extra={"symbol": symbol, **{k: signal[k] for k in
                                                       ("side", "entry", "sl", "tp",
                                                        "signal_score", "confidence",
                                                        "reason")}})
        _notify({"event": "signal", **signal}, self.config.get("live", {}))

        if signal["side"] == Side.FLAT or self.mode != "binance_auto":
            return

        risk_status, detail = self._risk_checks(symbol, signal)
        if risk_status != RiskStatus.VALID:
            log.warning("risk_block", extra={"symbol": symbol, "status": risk_status,
                                             "detail": detail})
            _notify({"event": "risk_block", "symbol": symbol, "status": risk_status,
                     "detail": detail}, self.config.get("live", {}))
            return

        self._place_bracket(symbol, signal)

    def _current_equity(self) -> float:
        """Best-effort equity. Falls back to config initial_equity if balance fails."""
        try:
            bal = self.exchange.fetch_balance()
            usdt = bal.get("total", {}).get("USDT")
            if usdt:
                return float(usdt)
        except Exception as exc:  # noqa: BLE001
            log.warning("fetch_balance_failed", extra={"err": str(exc)})
        return float(self.config["risk"]["initial_equity"])

    # ---- Risk checks ----------------------------------------------------------

    def _risk_checks(self, symbol: str, signal: dict[str, Any]) -> tuple[str, str]:
        # 1. existing position
        try:
            positions = self.exchange.fetch_positions([symbol])
        except Exception as exc:  # noqa: BLE001
            return RiskStatus.BLOCKED_POSITION_EXISTS, f"fetch_positions failed: {exc}"
        for p in positions:
            contracts = float(p.get("contracts") or 0)
            if abs(contracts) > 0:
                return RiskStatus.BLOCKED_POSITION_EXISTS, f"existing position size={contracts}"

        # 2. daily loss stop
        max_R = float(self.config["risk"]["daily_loss_stop_R"])
        if self.daily_state.realized_R <= -max_R:
            return RiskStatus.BLOCKED_DAILY_LOSS, f"realized_R={self.daily_state.realized_R}"

        # 3. min notional
        notional = signal["entry"] * signal["position_size"]
        if notional < self.min_notional:
            return RiskStatus.BLOCKED_NOTIONAL, f"notional={notional:.2f} min={self.min_notional}"

        # 4. funding filter (placeholder — refines when wired)
        try:
            funding = self.exchange.fetch_funding_rate(symbol)
            rate = float(funding.get("fundingRate") or 0)
            if abs(rate) > self.funding_max_abs:
                return RiskStatus.BLOCKED_FUNDING, f"|funding|={abs(rate):.4f}"
        except Exception as exc:  # noqa: BLE001
            log.warning("fetch_funding_failed", extra={"symbol": symbol, "err": str(exc)})
            # TODO: decide whether to block-on-fail; for now we permit.

        # 5. precision check
        try:
            qty = float(self.exchange.amount_to_precision(symbol, signal["position_size"]))
            if qty <= 0:
                return RiskStatus.BLOCKED_PRECISION, f"qty rounds to 0 from {signal['position_size']}"
        except Exception as exc:  # noqa: BLE001
            return RiskStatus.BLOCKED_PRECISION, f"amount_to_precision failed: {exc}"

        return RiskStatus.VALID, "OK"

    # ---- Order placement ------------------------------------------------------

    def _place_bracket(self, symbol: str, signal: dict[str, Any]) -> None:
        leverage = int(self.config["risk"].get("leverage", 1))
        side = signal["side"]
        opposite = "sell" if side == Side.LONG else "buy"
        entry_side = "buy" if side == Side.LONG else "sell"

        qty = float(self.exchange.amount_to_precision(symbol, signal["position_size"]))
        sl_price = float(self.exchange.price_to_precision(symbol, signal["sl"]))
        tp_price = float(self.exchange.price_to_precision(symbol, signal["tp"]))

        # Set leverage. Some accounts/symbols reject this; log + continue.
        try:
            self.exchange.set_leverage(leverage, symbol)
        except Exception as exc:  # noqa: BLE001
            log.warning("set_leverage_failed", extra={"symbol": symbol, "err": str(exc)})

        log.info("placing_market_entry", extra={"symbol": symbol, "side": entry_side, "qty": qty})
        entry_order = self.exchange.create_order(symbol, "market", entry_side, qty)

        # Place SL first — protects the position if TP submission errors.
        sl_params = {"stopPrice": sl_price, "reduceOnly": True}
        try:
            sl_order = self.exchange.create_order(symbol, "stop_market", opposite, qty,
                                                  None, sl_params)
        except Exception as exc:  # noqa: BLE001
            log.exception("sl_placement_failed", extra={"symbol": symbol, "err": str(exc)})
            # Best-effort: try a market close if SL placement failed.
            try:
                self.exchange.create_order(symbol, "market", opposite, qty,
                                            None, {"reduceOnly": True})
            except Exception:
                pass
            raise

        tp_params = {"stopPrice": tp_price, "reduceOnly": True}
        try:
            tp_order = self.exchange.create_order(symbol, "take_profit_market", opposite, qty,
                                                  None, tp_params)
        except Exception as exc:  # noqa: BLE001
            log.warning("tp_placement_failed", extra={"symbol": symbol, "err": str(exc)})
            tp_order = None

        log.info("bracket_placed", extra={
            "symbol": symbol,
            "entry_id": entry_order.get("id"),
            "sl_id": sl_order.get("id"),
            "tp_id": tp_order.get("id") if tp_order else None,
            "qty": qty, "sl": sl_price, "tp": tp_price,
        })
        _notify({"event": "order_placed", "symbol": symbol, "side": side,
                 "qty": qty, "entry": signal["entry"], "sl": sl_price, "tp": tp_price},
                self.config.get("live", {}))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run live trader")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["signals_only", "binance_auto"],
                        help="Override config.live.mode")
    parser.add_argument("--once", action="store_true",
                        help="Run one tick and exit (for testing)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.mode:
        config.setdefault("live", {})["mode"] = args.mode
    setup_logging(config.get("logging", {}).get("level", "INFO"),
                  config.get("logging", {}).get("file"))

    trader = LiveTrader(config)
    trader.run(max_iterations=1 if args.once else None)


if __name__ == "__main__":
    _cli()
