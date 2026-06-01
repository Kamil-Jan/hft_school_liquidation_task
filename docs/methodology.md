# Methodology

This page is a single-narrative quant note describing what was built and why each
choice was made. The companion page [`results.md`](results.md) gives the unified
per-`(symbol, τ)` results table and figures; this page explains the reasoning.

## 1. Problem

Filter Binance perpetual maker trades for BTC and ETH so that the kept trades have a
better forward markout than the unfiltered baseline. The filter is binary per
`(trade, τ)` for τ ∈ {30, 120, 300} s, with `1 = filter out`. Maker PnL per trade is

```
pnl_i(τ) = -s_i · (m_i(τ) - p_i) / p_i · 1e4 + 0.5            [bps]
```

where `s_i ∈ {±1}` is the taker side, `p_i` the trade price, `m_i(τ)` the
forward-filled Binance mid at `t_i + τ`, and `+0.5` bps the maker rebate. Sample
weight is `w_i = min(notional_i, $100k)`. The scoring metric is

```
Score(τ) = PnL_kept(τ) − PnL_all(τ)             [bps; higher is better]
```

subject to a kept-turnover floor of $500k/day. The full spec is mirrored in
[`spec.md`](spec.md).

### 1.1 Why Score, not PnL_kept?

The objective is the *difference* between the kept population and the unfiltered
population, not the absolute PnL of the kept trades. Maximising `PnL_kept` alone
would prefer a tiny, ultra-selective filter that keeps a handful of very profitable
trades; it would not be penalised for *leaving in* mediocre trades. Score penalises
both errors symmetrically — it falls when the filter keeps a bad trade and falls
again when it drops a good one — so it directly optimises filter quality. The
turnover floor sets the lower-bound on selectivity; everything above it is
prediction-quality work.

In practice the turnover floor is non-binding by a wide margin (~$1 B/day kept turnover
vs the $500k/day floor on every shipped cell), so the constraint never trades off
against Score on the explored part of the threshold space.

## 2. Data

179 days of Binance perpetual data plus a Bybit liquidation feed (2025-11-01 →
2026-04-28 UTC). Four input tables per symbol: trades (~800 M – 1.4 B rows), BBO
(~200 M rows), Binance liquidations (~250 k rows), Bybit liquidations (~370 k rows).
Schemas, the `side`-means-different-things-in-different-tables convention, the
+200 ms Bybit shift, and the forward-fill mid construction are documented in
[`data-and-conventions.md`](data-and-conventions.md).

Three details are load-bearing for everything below:

- **Forward-fill, not interpolation.** The Binance BBO is ~50 ms-coalesced (~14
  updates/s), and the spec excludes trades whose `t + τ` lies beyond the last BBO
  tick. The mid lookup is therefore a `searchsorted(side='right') - 1` step over
  the sorted BBO timestamps — conservative and vectorised, and avoids Polars
  `join_asof`, which OOMs on the ETH tape at 706 M rows in 16 GB.
- **Train / val / test split with embargo.** Train ≤ 2026-02-28, val = 2026-03,
  test = 2026-04 (`config.USE_TEST = True`). A 300 s embargo is purged at each
  boundary so no trade's markout window straddles two splits. The same embargo is
  applied inside the walk-forward harness folds.
- **Sampled training panel.** Models are trained on a deterministic every-k-th
  sample (~3 M rows/symbol). Deterministic sampling preserves temporal order,
  which the purged threshold CV depends on; random sampling would break it.

## 3. Method

The signal is a per-`(symbol, τ)` regression on the spec markout, thresholded by a
purged-CV Score-max cutoff. Filter `f_i(τ) = 1` iff `predicted_markout_i(τ) < threshold(sym, τ)`.

### 3.1 Features

73 features per `(symbol, τ)`, all pure functions of the BBO and liquidation feeds
plus a 1 s mid grid and a 1 s trade-flow grid. They divide into:

- Pre-trade top-of-book (OBI, microprice tilt, price-vs-mid)
- Signed momentum into the trade (`ret_{1, 5, 30}s_signed`)
- Realised volatility / amplitude over multiple windows (regime gates)
- **Liquidation pressure per venue × window** (24 features) — the cross-exchange
  thesis lives here: `bybit_*` dominates `binance_*` in importance
- Cross-exchange divergence (`xexch_*`) and Bybit-vs-Binance basis proxy
- Tape-derived flow (TFI / VPIN-lite / intensity) from a 1 s flow grid
- Cascade dynamics (run-length, z-score, lead-lag) and acceleration
- Seasonality (hour, weekend, funding-window proximity)
- Regime descriptors (skew, variance ratio, vol term structure)

Full catalogue and rationale: [`features.md`](features.md). The model matrix is
auto-populated by `feature_columns(panel)` (everything not in
`NON_FEATURE_COLUMNS`), so new features need no registry entry.

### 3.2 Feature selection — leak-free

The first feature-selection pass ranked permutation importance on the validation
month and curated the set to maximise validation Score — a double-dip leak that
lifted validation but degraded the held-out April test (ETH τ300 test 6.00 → 2.18).
Both the ranking and the judging touched the same data, so the selection was
implicitly tuned to validation noise.

The leak-free redo separates the two jobs:

- **Ranker (MSE-HGBR).** A train-internal fit / selection split (80 / 20, with
  embargo). Permutation importance is computed on the selection block, never on
  validation. The ranker is MSE-HGBR for stability and speed; it only *orders*
  features, so the choice of loss does not propagate.
- **Judge (deployed per-cell estimator).** For each candidate N in a sweep, the
  top-N features (one per |corr| > 0.75 cluster) are fed to the cell's actual
  shipped estimator (HGBR-MAE, HGBR + recency, or LightGBM quantile, per cell),
  fitted on the train-internal fit block and scored on the selection block. N is
  picked at the parsimony knee.
- **Adoption gate.** A curated set is adopted only if the walk-forward OOS harness
  (`--specs features` = `shipped_all_features` vs `shipped_curated_features`)
  shows mean Score improvement across Feb / Mar / Apr.

Verdict: all-73 won 5/6 cells; only ETH τ30 marginally passed (+0.05 mean Score,
within noise). `config.FEATURE_SETS = {}`. The clean "BTC few / ETH many" shape
from the older validation-based sweep did not reproduce leak-free — it was
partly a val-selection artefact. The edge is genuinely *spread* across many
sign-stable features (quintile edges of +1.7 to +4.2 bps for `*_liqalign`,
sign-consistent in 5/6 months); pruning to 25 features loses signal without a
variance payoff. Details in [`features.md`](features.md).

### 3.3 Loss-function rationale (per cell)

The dispatch lives in `config.MODEL_SPECS` and `model.fit_model`. The choice is
deliberate per cell — there is no single best estimator across the (sym × τ) grid,
because the markout distribution and the regime stability differ by cell.

**HGBR with MAE loss — BTC τ30, BTC τ120, ETH τ30.** Maker markout is heavy-tailed:
a small fraction of liquidation-cascade trades dominate the L2 loss. MSE-fit trees
chase those tail observations and miss the bulk-distribution edge that the Score
metric depends on. L1 (`absolute_error`) is the standard outlier-robust
substitution and beats MSE broadly on these three cells in the walk-forward OOS
study. Sample weights `w_i = min(notional, $100k)` are passed through so the fit
target matches the Score's weighted population.

**HGBR + recency half-life 30 d — BTC τ300.** The longer horizon makes BTC τ300
more sensitive to regime drift. A 30-day exponential half-life on sample weights
downweights pre-December data so the fit leans on the most recent regime; the
walk-forward OOS shows mean Score 1.56 → 1.99. ETH τ300 does not benefit from the
same lever because the regime *flip* (March is sign-inverted) is not adjacent in
time to the test window — recency just gives the flipped regime more weight. ETH
τ300 needs a different lever (next item).

**LightGBM quantile — ETH τ120 (α = 0.50) and ETH τ300 (α = 0.60).** The pinball
(quantile) loss `ρ_α(r) = max(α·r, (α-1)·r)` is asymmetric: it predicts the α-th
conditional quantile of markout. For α = 0.5 it predicts the conditional median;
for α = 0.6 it predicts a moderately conservative lower-than-median quantile. A
trade only clears the keep threshold if its *lower* quantile of forward markout is
above the cutoff — so trades whose central prediction is high but uncertain are
filtered out. This is exactly what the ETH long-τ March regime needs: when the
edge flips sign, the median-regression cells happily predict +bps for trades that
mostly lose, while the quantile model requires confidence on the lower tail.
Result: ETH τ120 March −0.82 → **+1.02**, ETH τ300 March −7.06 → **+0.26**, both
of which were the single dominant failure of the prior shipped model.

The α = 0.60 for τ300 (vs α = 0.50 for τ120) was chosen by the walk-forward judge;
it gives a slightly stronger downside-protection bias, which the longer horizon
needs because its markout distribution is wider.

### 3.4 Threshold selection — purged k-fold Score-max

For each cell, the model predicts a continuous markout score; the keep / filter
decision needs a threshold. `analysis.fit_score_threshold` chooses the threshold
that maximises Score under purged k-fold CV on the training data, subject to the
turnover floor.

Two design choices matter:

- **Purged k-fold, not random k-fold.** Markout windows overlap: a trade's
  forward markout uses the BBO state τ seconds later, so adjacent trades share
  overlapping observation windows. Random k-fold puts overlapping trades in
  different folds, leaking the target across the fold boundary and inflating the
  CV Score estimate. Purged k-fold partitions trades into time-contiguous blocks
  and embargoes a 300 s gap (= max τ) at each fold boundary so no trade's markout
  window crosses a fold boundary.
- **Score-max, not expected-value.** A conventional "keep if predicted markout
  \> cost" rule is the right call only when the prediction is well-calibrated. The
  per-cell estimators are not all calibrated (HGBR fits absolute error, LightGBM
  pinball fits a quantile, not a mean), and recalibrating is unnecessary because
  Score is invariant to any monotone transform of the predictor. Picking the
  Score-maximising threshold directly is the parsimony choice — no calibration
  step, no extra hyperparameter.

The fitted threshold is persisted in the model joblib (`model.save(threshold=…)`)
and applied by `signal()` by default. Legacy models without a threshold fall back
to the expected-value rule.

### 3.5 Walk-forward OOS — the judge

Every model change is judged on an expanding-window walk-forward backtest
(`backtest.run_walk_forward`, `make walkforward`):

- **Fold 1:** train on all data ending 2026-01-31, score on 2026-02 (28 days OOS).
- **Fold 2:** train on all data ending 2026-02-28, score on 2026-03.
- **Fold 3:** train on all data ending 2026-03-31, score on 2026-04.

Each fold uses a 300 s embargo at the train / score boundary. The reported number
is the mean Score across the three folds; the per-month spread is the regime
diagnostic. This is the only judge used for any model choice in the shipped
config — single-month validation reads (e.g. "lift March Score") are not adopted
unless they also lift the mean OOS Score, because per-month optimism is the
failure mode the harness exists to prevent.

The harness comes with a `summarize` helper that aggregates per
`(sym, τ, spec)` and a per-month regime diagnostic (`make regime`) that pulled
out the sign-flip pattern below.

### 3.6 Regime sign-flip — what made the methodology necessary

A per-month diagnostic (`make regime`, `report.regime_by_month`) on the original
shipped model showed:

- **December 2025** had a markout sign-flip for both symbols across τ = 120, 300.
- **March 2026** had a markout sign-flip for ETH at τ = 120, 300. This is the
  failure that took ETH τ300 to a March Score of **−7.06 bps** under the prior
  MSE-fit HGBR.

The diagnostic clarified that the failure mode was not feature insufficiency or
threshold miscalibration — the edge itself was changing sign across months, so any
estimator that fit the conditional mean of markout would happily predict positive
markout on trades that lost in the flipped regime. The fix had to be either a
loss function that does not bet on the mean when the lower tail is bad
(→ quantile loss for ETH long-τ), or a sample weighting that pushes the model
toward the latest regime (→ recency half-life for BTC τ300). Both made it into the
shipped config; neither generalises to all cells, hence per-cell estimators.

## 4. Results

See [`results.md`](results.md) for the unified `(symbol, τ)` walk-forward OOS table
with mean Score, worst-month Score, keep rate, kept-turnover/day, embedded figures
(per-month bars, threshold-curve baseline vs shipped, permutation importance,
cascade-phase markout, per-trade kept-markout distribution), and a one-paragraph
per-cell rationale.

## 5. Risk and known limits

The OOS Scores are real but the following caveats constrain how widely they
should be extrapolated. The full list is in [`roadmap.md`](roadmap.md) §"Open
questions and known limits"; the three load-bearing ones:

1. **Three OOS months is a small sample.** Cell-level selection optimism is
   possible; re-judge with more data, or on a non-drawdown regime.
2. **Single drawdown regime observed.** BTC fell ~90k → ~60k and ETH ~3450 → ~1750
   over the window. The mean-reversion edge is strongest in exactly this kind of
   regime and may weaken or flip in a strong trend.
3. **No Bybit BBO or own-order data.** The cross-exchange thesis is inferred from
   forced prints only; we have no Bybit book or trade tape, and no own-order /
   queue-position information.

## Related literature

The cross-exchange / cross-impact thesis sits in the same family as the work on
price formation and order-flow imbalance from the Bouchaud–Bonart–Donier group
(*Trades, Quotes and Prices*, Cambridge UP 2018), the Schneider–Lillo line on
fragmentation and cross-impact in Bitcoin markets, and the recent literature on
liquidation-cascade dynamics in perpetual swap markets. This implementation does
not depend on any specific result from those papers; the references frame the
intuition for why a cross-venue forced-print signal would lead a venue's own
mid-reversion.
