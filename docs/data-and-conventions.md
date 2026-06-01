# Data & conventions

## The four datasets (per symbol: `btc`, `eth`; 179 days 2025-11-01 → 2026-04-28 UTC)
| source (`config` key) | file | columns | rows (BTC / ETH) |
|---|---|---|---|
| `trades` | `data/binance_trades/perp_<sym>usdt.parquet` | timestamp, ticker, side, price, amount | 804M / 1.37B |
| `bbo` | `data/binance_booktickers/perp_<sym>usdt.parquet` | timestamp, ticker, bid_price, bid_amount, ask_price, ask_amount | 203M / 220M |
| `liq_binance` | `data/binance_liquidations/perp_<sym>usdt.parquet` | timestamp, ticker, side, price, amount | 236K / 271K |
| `liq_bybit` | `data/bybit_liquidations/<sym>usdt.parquet` | timestamp, ticker, side, price, amount | 438K / 302K |

`ticker` is `perp:btcusdt`/`perp:ethusdt` (Binance) or `btcusdt`/`ethusdt` (Bybit).
**BBO is top-of-book only** — no depth beyond level 1. No funding/OI data exists; any
feature must be computable from these four frames alone (the submission gets only these).

## The spec (from `description.md`, encoded in `config.py`)
- **Markout** for trade i, horizon τ: `m_i(τ)` = forward-filled Binance mid at `t_i+τ`;
  `s_i = +1` taker-buy / `-1` taker-sell; `w_i = min(notional_i, 100_000)`;
  `pnl_i(τ) = -s_i·(m_i(τ)-p_i)/p_i·1e4 + 0.5` (bps; +0.5 = maker rebate).
  If `t_i+τ` is beyond the last BBO tick, the trade is **excluded** (NaN).
- **Filter** `f_i(τ) ∈ {0,1}`, 1 = filter out.
- **Score** `= PnL_kept − PnL_all` (w-weighted means; maximise). Also report `PnL_filtered`.
- **Constraint** `KeptTurnoverPerDay = Σ(1-f)·w / n_days ≥ 500_000`.
- **Split (configurable in `config.py`, single source of truth in `splits.py`):** edit four
  dates + the `USE_TEST` toggle. Current default (`USE_TEST=True`): train 2025-11-01..2026-02-28
  (120 d), val 2026-03 (31 d), test 2026-04 (28 d). With `USE_TEST=False` the April test window
  folds into validation (2-way). A `SPLIT_EMBARGO_S` (= max τ = 300 s) gap is purged before each
  boundary so no trade's markout window straddles two splits (leak-safe).
- **Submission:** `signal(trades, bbo, liq_binance, liq_bybit) -> {30,120,300: 0/1 array}`,
  each length `len(trades)`. Called per symbol.

## Data semantics

Four implementation details below were verified by hand against the raw files (see
notebook §5). They are handled inside the loaders; the list documents *what the loaders
do for you*, so a reader of the code can follow why the math lines up.

1. **Timestamps = int64 microseconds since the UNIX epoch, UTC.** Divide by 1e6 for
   seconds. Sanity: `1764547200047000` → 2025-12-01 00:00:00.047. (ms-coded data would
   place these in year ~57000; ns-coded would place them in 1970.)
2. **`side` is taker-side in *trades* but liq-order-side in *liquidations*.** In trades
   a `buy` lifts the ask and prints **≥ mid 98%** of the time (the resting maker sold).
   In liquidations a `buy` is a short force-closed by buying, i.e. **upward** pressure.
   Feature and markout code signs everything to the maker's perspective.
3. **Bybit cross-exchange delay.** Bybit events are available only **+200 ms** after
   their timestamp; the shift is applied before any Binance-time comparison. The two
   clocks are otherwise aligned (no large offset), so the 200 ms is a network handicap
   that costs almost none of the (multi-minute) reversion signal.
   `io.liquidations_from_frame(..., 'bybit')` applies it.
4. **The Bybit liquidation feed is not time-sorted** (≈0.03 % backward steps, up to
   ~22 ms) and contains thousands of same-µs collisions; the loaders sort before any
   as-of join.

## Mid construction: forward-fill, not interpolation

`markout.forward_fill_mid` looks up the Binance mid at an arbitrary query time via
`np.searchsorted(side='right') - 1` over the sorted BBO timestamps. The lookup is
conservative — it returns the **last seen** mid before the query time, not an
interpolated value between two BBO ticks. Two reasons:

- The BBO grid is ~50 ms-coalesced (≈14 updates/s; ~88 % of updates are size-only).
  Interpolating between ticks would fabricate synthetic mid prices that the order
  book never quoted.
- Per the spec, a trade whose `t + τ` lies beyond the last BBO tick is **excluded**
  (NaN markout). The forward-fill rule and the invalid-before-first-tick rule make
  this a simple boundary check rather than an extrapolation policy.

The vectorised `searchsorted` path also avoids a Polars `join_asof`, which OOMs on
the ETH tape (706 M trades) under the 16 GB constraint.

## Data quality / quirks (notebook §2, §7)

Note: the quality and distribution figures below were measured by the EDA on the
original 90-day window (2025-12-01 → 2026-02-28). The data folder now spans 179 days
(2025-11-01 → 2026-04-28); `make eda` refreshes these on the full range.

- **Clean where it counts:** zero crossed/locked books, zero/negative prices, zero
  zero-size trades, zero NaN prices across 207M BBO rows and 1.1B trades.
- **BBO ~99.99% complete:** only 6 (BTC) / 9 (ETH) missing minutes in 90 days, on the
  *same* wall-clock minutes for both symbols (collector/venue outages, e.g. 2026-02-26 13:30–32).
- **Binance liquidations:** strictly monotonic, no dups/collisions.
- **Trades are bursty but never zero** (busiest minute 74–87× the median; min 29–58/min).
- **BBO feed is ~50 ms-coalesced** (≈14 updates/s; ~88% are size-only, price unchanged) —
  so trades, not BBO, set the finest time resolution; forward-filled mid has ~50 ms granularity.

## Distributions (notebook §4)
- Trade notional heavy-tailed/log-normal: median ≈$255 (BTC) / $40 (ETH); p99.99 ≈$0.5M/$0.33M.
  The $100k weight cap clips only the top ~1%.
- Spreads ≈1 tick almost always: BTC ~0.011 bps, ETH ~0.034 bps median.
- Trades ~50/50 taker buy/sell. Liquidations skew **sell-side** (long liquidations),
  Bybit most of all (~30% buy) — consistent with the BTC drawdown over the window.
- Market regime: BTC fell ~90k→~60k, ETH ~3450→~1750 over the quarter (a drawdown).
