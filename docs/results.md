# Results

What was shipped and how it scored. Per-cell rationale is grouped with the unified
walk-forward OOS table at the top; figures lifted from the story notebook
(`notebooks/03_story.ipynb`) follow with reading-instructions. The EDA highlights
that informed the design are collapsed into an appendix.

The methodology behind every choice is on [`methodology.md`](methodology.md);
this page is the evidence.

## Walk-forward OOS — the headline table

Mean Score across three held-out months (Feb / Mar / Apr 2026, expanding-window
training, 300 s embargo at each train/test boundary), per shipped cell.
Source: `artifacts/report/walkforward_shipped.parquet`.

| Symbol | τ (s) | Estimator | Feb | Mar | Apr | **Mean** | Std | Baseline (MSE all-73) | Uplift |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 30  | HGBR-MAE                  | 1.51 | 1.23 | 2.08 | **+1.61** | 0.43 | +1.30 | +0.31 |
| BTC | 120 | HGBR-MAE                  | 2.15 | 0.66 | 3.61 | **+2.14** | 1.47 | +1.32 | +0.82 |
| BTC | 300 | HGBR + recency 30 d         | 2.12 | 0.44 | 3.40 | **+1.99** | 1.49 | +1.56 | +0.43 |
| ETH | 30  | HGBR-MAE                  | 4.18 | 0.55 | 3.60 | **+2.78** | 1.95 | +2.31 | +0.46 |
| ETH | 120 | LightGBM quantile α = 0.50 | 3.73 | 1.02 | 3.43 | **+2.72** | 1.49 | +2.27 | +0.45 |
| ETH | 300 | LightGBM quantile α = 0.60 | 4.42 | 0.26 | 3.42 | **+2.70** | 2.17 | +0.46 | **+2.24** |

All cells clear the $500k/day kept-turnover floor by ~1 800–2 900× margin; the
constraint is non-binding. The worst-month column is March in every cell — the
documented ETH-regime sign-flip month — and the most dramatic improvement is
ETH τ300, where the quantile loss recovers a baseline March Score of **−7.06** to
**+0.26**.

## Per-cell rationale

**BTC τ30 — HGBR-MAE, mean +1.61.** Short-horizon BTC markout is heavy-tailed
(liquidation cascades dominate the L2 fit). MAE is the standard robust substitution
and lifts the mean +0.31 vs MSE. The cell never goes negative in any OOS month;
worst month March +1.23 — narrow envelope.

**BTC τ120 — HGBR-MAE, mean +2.14.** Same loss, larger window. Recency-weighting
was tested and roughly tied; MAE is preferred for parsimony. Std (1.47) is
dominated by the March → April swing (+0.66 → +3.61).

**BTC τ300 — HGBR + recency half-life 30 d, mean +1.99.** Longer horizons are
more sensitive to regime drift. The 30-day exponential decay on sample weights
makes the fit lean on November–February over October; lifts mean +0.43 vs the
MSE baseline. Worst month March +0.44 — still positive.

**ETH τ30 — HGBR-MAE, mean +2.78.** Mirrors BTC τ30. ETH τ30 *does not* require
the quantile lever because the March sign-flip on ETH is concentrated in the
longer horizons. Worst month March +0.55.

**ETH τ120 — LightGBM quantile α = 0.50, mean +2.72.** This is the cell where
the loss-function choice carries the most weight. Under HGBR-MSE the March score
goes to −0.82 (regime sign-flip — the conditional mean is positive on trades that
mostly lose). The α = 0.50 pinball loss predicts the conditional median, which
is more conservative on uncertain trades; March recovers to **+1.02**.

**ETH τ300 — LightGBM quantile α = 0.60, mean +2.70.** The most dramatic single
fix. Baseline March Score was **−7.06**; the α = 0.60 quantile model recovers it
to **+0.26**. The slightly more conservative α (vs τ120's 0.50) gives stronger
downside protection, which the wider τ300 markout distribution needs. Worst-month
std collapses from 6.68 (baseline) to 2.17 (shipped).

## Figures

### Per-month walk-forward OOS — baseline vs shipped

![Per-month walk-forward Score, baseline vs shipped, all six cells](figs/oos_per_month.png)

Each panel: one `(symbol, τ)` cell. Grey bars = baseline HGBR-MSE on all 73
features. Coloured bars = shipped per-cell estimator. Read along the rows:
BTC cells are tight envelopes (the baseline already works); ETH cells show the
March bar lifted from negative to positive, which is the story the per-cell
estimators were chosen to fix. The Feb and April bars stay roughly where they were
— the quantile cells "give up" a bit of upside in good months in exchange for
March downside protection, judged worth it on mean OOS.

### Threshold curves — baseline vs shipped

![Score vs kept-fraction curves, baseline vs shipped, six cells](figs/threshold_curves.png)

For each cell, the curve plots **validation Score** (y) against **kept fraction**
(x) as the keep-or-filter threshold sweeps from "keep all" (x = 1, Score = 0) to
"keep nothing" (x = 0). The dot marks the operating point — the purged-CV
Score-max threshold persisted in the model joblib and applied by `signal()`.
Two patterns to notice: the operating point sits at ~6–7 % keep rate everywhere
(the model is highly selective); and the shipped curves lift the BTC and the ETH
long-τ curves above their baselines by uniformly more than just the operating
point's gain, which is evidence the estimator change improved the underlying
ranking, not just the threshold pick.

### Permutation importance — shipped models

![Permutation importance, top-10 features for each shipped cell](figs/perm_importance_shipped.png)

Top-10 features by validation permutation importance for each shipped cell.
The cross-exchange thesis is confirmed: `bybit_*` features dominate Binance own
features, with `bybit_liqabs_*` (cascade size) and `bybit_liqalign_*`
(taker × Bybit pressure) appearing in almost every cell's top-10. The diurnal
feature `hour` is a top-5 feature for most cells (markout quality varies by hour
of day), and the long-window vol amplitude `ampl_300s` is the regime gate.
The shipped models lean on the same feature families but lift their *stability*
(error bars below the train-time importance, indicating the OOS feature
contribution is real, not in-sample noise).

### Cascade-phase markout — the regime mechanic

![Maker markout by cascade phase, two symbols × three horizons](figs/cascade_phase_markout.png)

For ~21 k clustered cascades per symbol (Binance + Bybit liquidations, gap < 10 s,
≥ 5 prints), we computed the w-mean maker `pnl_τ` over trades in each phase of the
cascade: `pre` (before onset), `begin` (first 25 %), `middle` (25–75 %), `end`
(last 25 %), `after` (the following minute). The picture is a clean sign-flip:
`pre/begin` markout is **negative** (≈ −1.5 BTC / −2.1 ETH bps at τ = 120) —
maker fills run over by the continuation — and turns **positive** in
`middle/end/after` (+0.06–0.14 BTC, +0.2–0.36 ETH) as the reversion catches up.
This is the chart the filter must read: a good signal keeps the `middle / end /
after` fills and drops the `pre / begin` ones. The features that encode the
cascade *phase* (windowed flow / liquidation pressure / volatility / accel) are
the ones the model leans on, not the simple "is there a cascade nearby?"
indicator.

### Per-trade markout distribution — held-out window

![Per-trade markout distribution, all vs kept, six cells](figs/kept_markout_distribution.png)

For each cell, the grey histogram is the unfiltered distribution of `pnl_τ` over
all trades in VAL + TEST (held out from the shipped model fit); the coloured
histogram is the subset the shipped signal keeps. The vertical lines mark each
distribution's w-mean (computed on the full untruncated data — the visible x-range
truncates the tails for display, with the truncated mass reported in the legend).
Four observations:

1. **The grey `all` distribution is centred near zero** (w-mean ≈ 0 bps in every
   cell): unfiltered maker collecting is roughly break-even, exactly the spec's
   baseline.
2. **The kept distribution is shifted right** in every cell — kept w-mean is
   strictly above all w-mean by ~1.6–2.8 bps, which is the Score.
3. **Kept tails are heavier than all tails on the *positive* side** — the
   filter does not pick the safest trades; it picks the trades where the model
   thinks the upside is larger, accepting a wider variance.
4. **ETH τ300 kept stays positive** despite the per-month March instability —
   the held-out aggregate is positive, and the per-month bars (figure 1) show
   the failure mode is March-specific.

## Appendix — EDA highlights

The full EDA narrative lives in `notebooks/01_exploration.ipynb`; this is the
short version that informed the modelling.

### Shape, quality, scale

Four input tables per symbol over the 179-day window: trades (~800 M – 1.4 B
rows), BBO (~200 M rows), Binance liquidations (~250 k rows), Bybit liquidations
(~370 k rows). Microsecond timestamps. Quality is high: zero crossed/locked
books, zero negative prices, zero NaN prices, BBO ~99.99 % complete. Trades are
heavy-tailed and bursty (busiest minute ~70–80 × the median); never zero. BBO is
~50 ms-coalesced (~14 updates/s; ~88 % of updates are size-only), which is why
the forward-fill mid has ~50 ms granularity and the spec excludes trades whose
`t + τ` lies beyond the last BBO tick.

### Diurnal

Activity peaks ~15:00 UTC (US open / macro hour), troughs ~05–10:00 UTC. ~3.8 ×
swing for trades, up to ~9 × for Bybit liquidations. The `hour` feature appears
in almost every top-10 importance list — markout quality varies strongly with
the local activity regime.

### The core cross-source event study

Around a liquidation the Binance mid (a) *runs into* the event for the prior
10–60 s (price rising into a buy-liq / falling into a sell-liq — liquidations
mark a local extreme), (b) shows a tiny same-direction continuation for ~1–2 s,
then (c) reverts over tens of seconds to minutes. Two asymmetries make this
tradeable:

- **Bybit ≫ Binance.** Bybit's own-liquidation reversion is ~10 × larger than
  Binance's own (ETH sell-liqs ≈ +15 bps at 300 s vs Binance ≈ +0.4 bps). The
  +200 ms cross-exchange delay costs ~nothing of this multi-minute move.
- **ETH ≫ BTC, sell ≫ buy.** In this falling-market sample the asymmetric
  liquidation imbalance amplifies the ETH long-side reversion.

### Cascade anatomy (notebook §6.4)

Clustering liquidations into cascades (both venues, gap < 10 s, ≥ 5 prints;
~21 k cascades per symbol, median span ≈ 13 s, ~55 % sell-driven) and tracking
the Binance microstructure phase-by-phase, the onset is a *flow + volatility
burst*: at `begin`, trade intensity ≈ 2 × baseline, signed taker flow ≈ 3–3.6 ×,
spread widens ≈ 1.5–1.6 ×. The book imbalance flips from leaning *with* the
pressure (`pre / begin`) to *against* it (`end / after`) — the microstructure
signature of the turn. Maker markout is correspondingly sign-flipped across
phases (figure above). Bybit carries ~60–65 % of cascade notional throughout —
the cross-exchange feature dominance is mechanical.

### Baselines

Unfiltered maker collecting (with the +0.5 bps rebate included) is roughly
break-even and *regime-dependent*: BTC validation PnL_all is mildly negative at
all horizons (−0.15 to −0.19 bps — this is the drawdown month), ETH mostly
positive. Adverse selection dominates at τ = 30 s; rebate + reversion make
longer horizons less adverse. Clipped turnover is ≈ $11–15 B/day vs the $500k
floor (~25 000 × headroom) — the constraint is non-binding, so the problem is
prediction quality, not turnover budgeting.

### Calibration

Predicted vs realised markout by decile is monotonic out-of-sample for every
cell; slope < 1 at the tails (the model over-predicts magnitude) but ordering
holds, which is what Score-max thresholding needs (Score is invariant to any
monotone transform of the predictor).

### Risks observed in the data

- **Regime risk is the main threat.** This is one mean-reverting drawdown
  quarter; the reversion edge could weaken in a strong trend. The per-month
  regime diagnostic (`make regime`) is the right tool to monitor this on new
  data.
- **Train CV Scores are ~10–30 × validation Scores.** That gap is real
  optimism, but the OOS table at the top of this page is the honest number — and
  it is solidly positive on every cell.
- **No order-book depth, no Bybit book, no own-order / fill data.** Caps some
  microstructure features that would otherwise be available (true OFI, VPIN,
  queue position). See [`roadmap.md`](roadmap.md) "Open questions".
