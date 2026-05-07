"""Backtest engine: single-position, ATR stop, fixed-R TP, optional VWAP trail.

Assumptions documented (and tested):
  * Bar-close entries: a signal that fires on bar B fills at B's close price.
  * Intrabar SL/TP priority: if both touched on the same bar, SL hits first
    (conservative — avoids overstating winners on volatile bars).
  * Fees: round-trip taker fee `fee_bps` applied at exit on entry notional.
  * Slippage: `slippage_bps` per side applied to entry and exit fills.
  * Daily reset: realized R is bucketed by UTC calendar day.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data import fetch_ohlcv_lookback, get_exchange
from indicators import build_strategy_frame
from utils import ExitReason, Side, load_config, setup_logging

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Signal generation (vectorized, returns boolean masks)
# ---------------------------------------------------------------------------

def generate_signal_masks(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add `long_signal` / `short_signal` boolean columns to a strategy frame."""
    s = config["strategy"]
    out = df.copy()
    out["long_signal"] = (
        out["long_bias"].fillna(False)
        & (out["close"] > out["vwap_exec"])
        & (out["rsi"] > s["rsi_long_thr"])
        & (out["rvol"] > s["rvol_thr"])
        & (out["close"] > out["prev_high"])
    )
    out["short_signal"] = (
        out["short_bias"].fillna(False)
        & (out["close"] < out["vwap_exec"])
        & (out["rsi"] < s["rsi_short_thr"])
        & (out["rvol"] > s["rvol_thr"])
        & (out["close"] < out["prev_low"])
    )
    return out


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    symbol: str
    side: str
    entry_time: pd.Timestamp
    entry: float
    sl: float
    tp: float
    qty: float
    R_unit: float          # |entry - sl|
    exit_time: pd.Timestamp | None = None
    exit: float | None = None
    exit_reason: str | None = None
    R_realized: float = 0.0
    pnl_usdt: float = 0.0
    fees_usdt: float = 0.0
    equity_after: float = 0.0


# ---------------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------------

def run_backtest(
    df_strategy: pd.DataFrame,
    config: dict[str, Any],
    symbol: str,
) -> dict[str, Any]:
    """Run a single-symbol backtest. Returns dict with trades, equity_curve, metrics."""
    risk = config["risk"]
    strat = config["strategy"]
    use_trail = bool(strat.get("use_trailing_exit", False))
    atr_mult = float(risk["atr_mult"])
    tp_R = float(risk["tp_R"])
    risk_pct = float(risk["risk_pct"])
    daily_loss_R = float(risk["daily_loss_stop_R"])
    fee_bps = float(risk.get("fee_bps", 4.0))
    slippage_bps = float(risk.get("slippage_bps", 2.0))
    fee_rate = fee_bps / 10000.0
    slip_rate = slippage_bps / 10000.0

    df = generate_signal_masks(df_strategy, config).dropna(subset=["atr", "vwap_exec", "rsi", "rvol"])
    if df.empty:
        return _empty_result(symbol, float(risk["initial_equity"]))

    equity = float(risk["initial_equity"])
    state = Side.FLAT
    open_trade: Trade | None = None
    realized_today_R = 0.0
    current_day = df.index[0].strftime("%Y-%m-%d")

    trades: list[Trade] = []
    equity_curve: list[tuple[pd.Timestamp, float]] = [(df.index[0], equity)]

    for ts, bar in df.iterrows():
        bar_day = ts.strftime("%Y-%m-%d")
        if bar_day != current_day:
            current_day = bar_day
            realized_today_R = 0.0

        # ---- Manage open position first ----------------------------------------
        if open_trade is not None:
            exit_price, reason = _check_exit(open_trade, bar, use_trail)
            if exit_price is not None:
                _close_trade(open_trade, ts, exit_price, reason, fee_rate, slip_rate)
                equity += open_trade.pnl_usdt
                open_trade.equity_after = equity
                realized_today_R += open_trade.R_realized
                trades.append(open_trade)
                state = Side.FLAT
                open_trade = None

        equity_curve.append((ts, equity))

        # ---- Daily loss stop check --------------------------------------------
        if realized_today_R <= -daily_loss_R:
            continue

        # ---- Entry logic ------------------------------------------------------
        if state != Side.FLAT or open_trade is not None:
            continue

        atr_val = float(bar["atr"])
        if not (atr_val > 0):
            continue
        sl_dist = atr_mult * atr_val

        if bool(bar["long_signal"]):
            entry = float(bar["close"]) * (1 + slip_rate)  # slip up on entry
            sl = entry - sl_dist
            tp = entry + tp_R * sl_dist
            qty = (risk_pct * equity) / sl_dist
            open_trade = Trade(symbol=symbol, side=Side.LONG, entry_time=ts,
                               entry=entry, sl=sl, tp=tp, qty=qty, R_unit=sl_dist)
            state = Side.LONG
        elif bool(bar["short_signal"]):
            entry = float(bar["close"]) * (1 - slip_rate)
            sl = entry + sl_dist
            tp = entry - tp_R * sl_dist
            qty = (risk_pct * equity) / sl_dist
            open_trade = Trade(symbol=symbol, side=Side.SHORT, entry_time=ts,
                               entry=entry, sl=sl, tp=tp, qty=qty, R_unit=sl_dist)
            state = Side.SHORT

    # ---- Force-close at end of data ------------------------------------------
    if open_trade is not None:
        last_ts = df.index[-1]
        last_close = float(df.iloc[-1]["close"])
        _close_trade(open_trade, last_ts, last_close, ExitReason.EOD, fee_rate, slip_rate)
        equity += open_trade.pnl_usdt
        open_trade.equity_after = equity
        trades.append(open_trade)
        equity_curve.append((last_ts, equity))

    eq_df = pd.DataFrame(equity_curve, columns=["ts", "equity"]).drop_duplicates("ts").set_index("ts")
    metrics = compute_metrics(trades, eq_df, initial_equity=float(risk["initial_equity"]))

    return {
        "symbol": symbol,
        "trades": [_trade_to_dict(t) for t in trades],
        "equity_curve": eq_df,
        "metrics": metrics,
        "df": df,
    }


def _check_exit(trade: Trade, bar: pd.Series, use_trail: bool) -> tuple[float | None, str | None]:
    """Decide exit price + reason for the *current* bar.

    Priority: SL first (conservative), then TP, then VWAP trail at close.
    """
    high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
    if trade.side == Side.LONG:
        if low <= trade.sl:
            return trade.sl, ExitReason.SL
        if high >= trade.tp:
            return trade.tp, ExitReason.TP
        if use_trail and close < float(bar["vwap_exec"]):
            return close, ExitReason.VWAP_TRAIL
    else:
        if high >= trade.sl:
            return trade.sl, ExitReason.SL
        if low <= trade.tp:
            return trade.tp, ExitReason.TP
        if use_trail and close > float(bar["vwap_exec"]):
            return close, ExitReason.VWAP_TRAIL
    return None, None


def _close_trade(trade: Trade, ts: pd.Timestamp, raw_exit: float, reason: str,
                 fee_rate: float, slip_rate: float) -> None:
    # Slip the exit against us.
    if trade.side == Side.LONG:
        exit_price = raw_exit * (1 - slip_rate)
        gross = (exit_price - trade.entry) * trade.qty
    else:
        exit_price = raw_exit * (1 + slip_rate)
        gross = (trade.entry - exit_price) * trade.qty
    notional_in = trade.entry * trade.qty
    notional_out = exit_price * trade.qty
    fees = (notional_in + notional_out) * fee_rate / 2.0  # fee_bps was round-trip
    pnl = gross - fees
    trade.exit_time = ts
    trade.exit = exit_price
    trade.exit_reason = reason
    trade.fees_usdt = fees
    trade.pnl_usdt = pnl
    trade.R_realized = pnl / (trade.R_unit * trade.qty) if trade.R_unit and trade.qty else 0.0


def _trade_to_dict(t: Trade) -> dict[str, Any]:
    d = asdict(t)
    for k in ("entry_time", "exit_time"):
        if d.get(k) is not None:
            d[k] = pd.Timestamp(d[k]).isoformat()
    return d


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(trades: list[Trade], equity_curve: pd.DataFrame,
                    initial_equity: float) -> dict[str, float | int]:
    if not trades or equity_curve.empty:
        return {"total_return": 0.0, "CAGR": 0.0, "win_rate": 0.0, "payoff_ratio": 0.0,
                "expectancy_R": 0.0, "max_drawdown": 0.0, "sharpe": 0.0, "MAR": 0.0,
                "avg_R": 0.0, "trades_per_month": 0.0, "n_trades": 0}

    eq = equity_curve["equity"]
    final_equity = float(eq.iloc[-1])
    total_return = (final_equity / initial_equity) - 1.0

    span_days = max((eq.index[-1] - eq.index[0]).total_seconds() / 86400.0, 1.0)
    years = span_days / 365.25
    cagr = (final_equity / initial_equity) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    pnls = np.array([t.pnl_usdt for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    win_rate = len(wins) / len(pnls) if len(pnls) else 0.0
    payoff = (wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else 0.0
    rs = np.array([t.R_realized for t in trades], dtype=float)
    expectancy_R = float(rs.mean()) if len(rs) else 0.0
    avg_R = expectancy_R

    # Daily returns from equity curve.
    daily_eq = eq.resample("1D").last().ffill()
    daily_ret = daily_eq.pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * math.sqrt(365)) if daily_ret.std() > 0 else 0.0

    rolling_max = eq.cummax()
    dd = (eq - rolling_max) / rolling_max
    max_dd = float(dd.min()) if len(dd) else 0.0
    mar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0

    months = max(span_days / 30.4375, 1.0 / 30.4375)
    trades_per_month = len(trades) / months

    return {
        "total_return": float(total_return),
        "CAGR": float(cagr),
        "win_rate": float(win_rate),
        "payoff_ratio": float(payoff),
        "expectancy_R": float(expectancy_R),
        "max_drawdown": float(max_dd),
        "sharpe": float(sharpe),
        "MAR": float(mar),
        "avg_R": float(avg_R),
        "trades_per_month": float(trades_per_month),
        "n_trades": int(len(trades)),
    }


def _empty_result(symbol: str, initial_equity: float) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "trades": [],
        "equity_curve": pd.DataFrame(columns=["equity"]),
        "metrics": compute_metrics([], pd.DataFrame(columns=["equity"]), initial_equity),
        "df": pd.DataFrame(),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_equity_curve(equity_curve: pd.DataFrame, out_path: str | Path,
                      title: str = "Equity curve") -> None:
    import matplotlib.pyplot as plt

    if equity_curve.empty:
        log.warning("plot_equity_curve_empty")
        return

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    eq = equity_curve["equity"]
    axes[0].plot(eq.index, eq.values, label="Equity")
    axes[0].set_title(title)
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    rolling_max = eq.cummax()
    dd = (eq - rolling_max) / rolling_max
    axes[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.4)
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_sample_trades(df: pd.DataFrame, trades: list[dict[str, Any]],
                       out_path: str | Path, n: int = 5) -> None:
    import matplotlib.pyplot as plt

    if df.empty or not trades:
        log.warning("plot_sample_trades_empty")
        return

    sample = trades[:n]
    fig, axes = plt.subplots(len(sample), 1, figsize=(12, 4 * len(sample)), sharex=False)
    if len(sample) == 1:
        axes = [axes]

    for ax, trade in zip(axes, sample):
        entry_ts = pd.Timestamp(trade["entry_time"])
        exit_ts = pd.Timestamp(trade["exit_time"]) if trade.get("exit_time") else entry_ts
        window_start = entry_ts - pd.Timedelta(hours=12)
        window_end = exit_ts + pd.Timedelta(hours=12)
        sl_df = df.loc[window_start:window_end]
        if sl_df.empty:
            continue
        ax.plot(sl_df.index, sl_df["close"], label="close", color="black", lw=1)
        ax.plot(sl_df.index, sl_df["vwap_exec"], label="vwap", color="blue", lw=1, alpha=0.6)
        ax.axhline(trade["entry"], color="green", ls="--", label="entry")
        ax.axhline(trade["sl"], color="red", ls="--", label="SL")
        ax.axhline(trade["tp"], color="lime", ls="--", label="TP")
        ax.axvline(entry_ts, color="green", alpha=0.3)
        if trade.get("exit_time"):
            ax.axvline(exit_ts, color="red", alpha=0.3)
        ax.set_title(f"{trade['symbol']} {trade['side']} {entry_ts}  "
                     f"reason={trade.get('exit_reason')} R={trade.get('R_realized', 0):.2f}")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run backtest")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", action="append",
                        help="Override symbols (repeatable). Defaults to config.symbols.")
    parser.add_argument("--days", type=int, help="Override lookback_days.")
    parser.add_argument("--out", default="backtest_out", help="Output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("logging", {}).get("level", "INFO"),
                  config.get("logging", {}).get("file"))

    symbols = args.symbol or config["symbols"]
    if args.days:
        config["timeframes"]["lookback_days"] = args.days

    exchange = get_exchange(config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for symbol in symbols:
        log.info("backtest_start", extra={"symbol": symbol})
        df_raw = fetch_ohlcv_lookback(
            exchange, symbol, config["timeframes"]["exec_tf"],
            config["timeframes"]["lookback_days"]
        )
        if df_raw.empty:
            log.warning("no_data", extra={"symbol": symbol})
            continue
        df_strat = build_strategy_frame(df_raw, config)
        result = run_backtest(df_strat, config, symbol)

        sym_slug = symbol.replace("/", "_")
        pd.DataFrame(result["trades"]).to_csv(out_dir / f"{sym_slug}_trades.csv", index=False)
        result["equity_curve"].to_csv(out_dir / f"{sym_slug}_equity.csv")
        plot_equity_curve(result["equity_curve"], out_dir / f"{sym_slug}_equity.png",
                          title=f"{symbol} equity")
        plot_sample_trades(result["df"], result["trades"], out_dir / f"{sym_slug}_trades.png")

        with (out_dir / f"{sym_slug}_metrics.json").open("w") as fh:
            json.dump(result["metrics"], fh, indent=2)
        summary[symbol] = result["metrics"]
        log.info("backtest_done", extra={"symbol": symbol, **result["metrics"]})

    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    _cli()
