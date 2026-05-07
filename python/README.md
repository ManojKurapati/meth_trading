# Algo Crypto Futures Trading System

Multi-timeframe trend + VWAP value + momentum + volume confirmation strategy for Binance USDT-M perpetual futures. Ships with a Pine v5 TradingView strategy, a Python backtest engine, a latest-signal generator, and a live trader (signals-only or auto).

> **This is not investment advice.** Trading futures is risky. Run testnet first. Read [§Risk warnings](#risk-warnings) before pointing this at a real exchange account.

---

## 1. Project overview

- **Pine v5 strategy** ([../pine/vwap_mtf_ema_strategy.pine](../pine/vwap_mtf_ema_strategy.pine)) — backtest in TradingView, generate alerts.
- **Python backtester** — same rules, runs over historical OHLCV from ccxt, produces trades CSV + equity curve PNG + metrics JSON.
- **Signal generator** — given the latest closed candle, returns LONG / SHORT / FLAT plus SL, TP, position size, and a 0–100 quality score.
- **Live trader** — `signals_only` (notifications) or `binance_auto` (places reduce-only SL/TP brackets after risk checks).

The Python and Pine implementations are designed to match within a few percent on the same window. Mismatches almost always trace back to VWAP session anchor or HTF bar alignment.

## 2. Strategy rules

**Bias timeframe (default 1h)** — long bias is TRUE iff *all*:
1. HTF close > HTF VWAP
2. HTF EMA200 slope is up (`EMA200[t] > EMA200[t-1]`)
3. HTF EMA fast (21) > HTF EMA slow (55)

Short bias mirrors. The fast/slow EMA cross is a regime filter on the HTF — **never** an entry trigger on the exec timeframe.

**Execution timeframe (default 15m)** — long entry on bar close iff *all*:
1. Long bias TRUE
2. Exec close > exec VWAP
3. RSI(14) > 55
4. RVOL = volume / SMA(volume, 20) > 1.2
5. Close breaks the previous bar's high

Short entry mirrors.

**Risk** — ATR(14) stop, fixed-R take profit, optional VWAP trailing exit:
- `SL = entry ± atr_mult * ATR` (default `atr_mult = 1.5`)
- `TP = entry ± tp_R * (atr_mult * ATR)` (default `tp_R = 2.0`)
- `position_size = (risk_pct * equity) / |entry - SL|` (default `risk_pct = 1%`)
- Leverage controls margin only — it does NOT change the risk amount.

**Trade management**
- One position at a time. No pyramiding.
- Daily loss stop: if cumulative realized R today ≤ −2R, no new entries until the next UTC day. Persisted to disk so it survives restarts.
- Skip trades that violate exchange min-notional or precision.
- Funding-extreme filter is a placeholder — wired but conservative. Tune before live money.

## 3. Installation

```bash
cd meth_trading
python -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt
```

## 4. Config setup

```bash
cp python/config.example.yaml python/config.yaml
```

Edit `python/config.yaml`. **Don't** put live API keys in YAML — set env vars instead:

```bash
export BINACE_API_KEY=...        # overridden by load_config
export BINANCE_API_SECRET=...
```

Keep `exchange.testnet: true` until you have validated end-to-end on Binance USDT-M futures testnet for at least a week.

## 5. Run a backtest

```bash
cd python
python backtest.py --symbol BTC/USDT --symbol ETH/USDT --days 90 --out backtest_out
```

Outputs in `backtest_out/`:
- `BTC_USDT_trades.csv` — full trade log
- `BTC_USDT_equity.csv` + `.png` — equity curve + drawdown
- `BTC_USDT_trades.png` — first 5 trades plotted on price/VWAP
- `BTC_USDT_metrics.json` — total_return, CAGR, win_rate, payoff, expectancy_R, max_drawdown, sharpe, MAR, avg_R, trades_per_month, n_trades
- `summary.json` — all symbols' metrics in one file

## 6. Generate the latest signal

```bash
python signals.py --symbol BTC/USDT
```

Returns JSON with `side`, `entry`, `sl`, `tp`, `position_size`, `signal_score` (0–100), and per-component scoring. On FLAT, the `reason` field tells you which conditions failed.

## 7. Run live

**Step 1 — signals only:**

```bash
python live.py --mode signals_only
```

Polls every exec-bar close (+15s offset), prints/notifies a signal per symbol. Configure Telegram / Discord webhooks in `config.yaml` if desired.

**Step 2 — auto-trade on testnet:**

```bash
python live.py --mode binance_auto
```

The trader will:
1. Reject if a position already exists on the symbol (`BLOCKED_POSITION_EXISTS`).
2. Reject if today's realized R ≤ −daily_loss_stop_R (`BLOCKED_DAILY_LOSS`).
3. Reject if order notional < `min_notional_usdt` (`BLOCKED_NOTIONAL`).
4. Reject on extreme funding (`BLOCKED_FUNDING`) — placeholder, refine the threshold.
5. Round qty/price via `amount_to_precision` / `price_to_precision`; reject if qty rounds to 0.
6. Set leverage (best-effort; some accounts lock it).
7. Place market entry → reduce-only stop_market → reduce-only take_profit_market.

Test for at least 30 days on testnet. Look for: partial fills, SL/TP rejects-too-close-to-mark, and reduce-only race conditions when SL fires before TP placement returns.

## 8. Risk warnings

- **You can lose 100%** of the capital on the configured account in a single day under adverse conditions.
- Backtests are not predictions. Slippage and fees in live markets diverge from your assumptions.
- Funding payments on perpetuals can flip a winning trade into a loser overnight. The funding filter in v1 is a placeholder.
- Exchange APIs go down. Network partitions happen. The trader does best-effort reconciliation but is not bullet-proof.
- This codebase has no investment-advice license, no compliance review, and is not warranted for any purpose. Use it at your own risk and consult your jurisdiction's regulations.

## 9. Pine Script usage

1. Open TradingView → Pine Editor → paste `pine/vwap_mtf_ema_strategy.pine`.
2. "Save" → "Add to chart". Configure inputs to match your `config.yaml`.
3. Set the chart's session to UTC daily so VWAP anchoring matches the Python implementation. Mismatch here is the #1 source of Pine-vs-Python drift.
4. Configure alerts on the `Long entry` / `Short entry` `alertcondition`s. The alert message is JSON ready to ship to a webhook.

## 10. Known limitations

- Single-account, single-strategy. No multi-tenancy.
- No DB persistence in v1 — trades and signals go to CSV/JSON.
- Funding filter is a stub. Wire `fetch_funding_rate` and validate before going live.
- No order-book / spread / liquidity filters yet — large symbols only (BTC, ETH).
- The reduce-only TP placement is best-effort: if it fails, the position keeps its SL but no TP. The trader logs and continues.
- ccxt's unified Binance futures interface evolves — pin a known-good version in `requirements.txt`.

## 11. Pre-real-money checklist

- [ ] 90-day backtest on BTC + ETH produces a stable equity curve (Sharpe > 0, MDD < 25%).
- [ ] Pine vs Python: same 90-day window produces trade counts within 5%.
- [ ] 30-day testnet run in `signals_only` mode without crashes or VWAP drift.
- [ ] 5+ live testnet trades in `binance_auto` mode with correct SL/TP and reduce-only flags.
- [ ] Daily-loss-stop triggers a true block: simulate by editing `state/daily_state.json` and confirm no new entries.
- [ ] Restart-mid-trade: kill the process while a position is open; on restart, the trader does not double-up.
- [ ] Funding filter threshold tuned against historical funding extremes.
- [ ] API keys are testnet-only or read-only on mainnet during the first week of monitoring.

## Tests

```bash
cd python && python -m pytest tests/ -q
```

Tests cover indicator math, no-lookahead bias merge, one-position-at-a-time, daily loss stop, leverage-vs-risk independence, and signal idempotence.
