# Task spec (English summary)

The canonical task statement is `description.md` at the repository root and is in
Russian. This page mirrors it in English so the implementation can be read without
translation; the Russian original remains authoritative if the two ever diverge.

## Datasets

Four parquet tables per symbol; `timestamp` is int64 microseconds since the UNIX
epoch (UTC) — the only time axis used anywhere. Universe: `perp:btcusdt` and
`perp:ethusdt`. The hidden test uses the same schema on different dates.

| Path | Columns |
|---|---|
| `data/binance_trades/perp_<sym>.parquet` | `timestamp, ticker, side, price, amount` |
| `data/binance_booktickers/perp_<sym>.parquet` | `timestamp, ticker, bid_price, bid_amount, ask_price, ask_amount` |
| `data/binance_liquidations/perp_<sym>.parquet` | `timestamp, ticker, side, price, amount` |
| `data/bybit_liquidations/<sym>.parquet` | `timestamp, ticker, side, price, amount` |

`side` means the **taker** side in `trades` (`buy` = taker bought, maker sold) and
the **liquidation-order** side in liquidations (`buy` = a short force-closed by
buying = upward pressure).

## Cross-exchange delay

Bybit events are available to a trader on Binance only ≥ 200 ms after the Bybit
timestamp. Any feature that uses Bybit data must shift Bybit timestamps by
**+200 ms** before comparing them to Binance times.

## Markout

For each horizon τ ∈ {30, 120, 300} s and each trade `i`:

- `p_i` — trade price.
- `m_i(τ)` — Binance BBO mid at `t_i + τ`, **forward-filled** (last observed mid
  at that instant). If `t_i + τ` lies beyond the last available BBO tick, the
  trade is excluded.
- `s_i = +1` if the taker bought (so the maker sold); `s_i = -1` if the taker sold
  (the maker bought).
- `w_i = min(notional_i, 100_000)` — sample weight (notional cap at $100k).

Maker PnL in basis points:

```
pnl_i(τ) = -s_i · (m_i(τ) - p_i) / p_i · 10_000 + 0.5
```

where the `+0.5` bps is the maker rebate.

## Signal

A binary filter per trade per horizon: `f_i(τ) ∈ {0, 1}`, with `1 = filter out`,
`0 = keep`.

## Score

```
PnL_all(τ)      = Σ_i  w_i · pnl_i(τ)            / Σ_i  w_i
PnL_kept(τ)     = Σ_i  (1 - f_i(τ)) · w_i · pnl_i(τ) / Σ_i  (1 - f_i(τ)) · w_i
PnL_filtered(τ) = Σ_i  f_i(τ) · w_i · pnl_i(τ)       / Σ_i  f_i(τ) · w_i

Score(τ) = PnL_kept(τ) − PnL_all(τ)         (higher is better)
```

## Constraint

Average daily clipped turnover on kept trades must be at least $500k per day:

```
KeptTurnoverPerDay = Σ_i (1 - f_i(τ)) · w_i / number_of_days ≥ 500_000
```

## Splits

The original spec defined train = 2025-12-01..2026-01-31, validation = 2026-02,
hidden test. The dataset shipped here covers 2025-11-01 → 2026-04-28 (179 days);
this repo splits it as train ≤ 2026-02-28, validation = 2026-03, test = 2026-04
(`config.USE_TEST = True`) with a 300 s purged-embargo at each boundary so no
trade's markout window straddles two splits. The boundary dates are configurable
in `config.py`.

## Submission

A Python function:

```python
def signal(trades, bbo, liq_binance, liq_bybit) -> {30: arr30, 120: arr120, 300: arr300}
```

Each `arr<τ>` is a `np.uint8` array the same length as `trades`, with `0` = keep
and `1` = filter out. The hidden test will call this on the same four-table
schema for unseen dates. Per the submission contract, the function is called
**per symbol** (one symbol per invocation).

## Optional: ML

The spec explicitly allows machine-learned filters (e.g. weighted-sample
classification). The shipped implementation predicts the spec markout with a
per-`(symbol, τ)` regressor and keeps trades whose predicted markout clears a
purged-CV Score-maximising threshold; see `methodology.md`.
