# liqsignal — liquidation-driven maker-trade filter

A research-grade signal that filters Binance perpetual maker trades (BTC & ETH) using
cross-exchange Bybit liquidation pressure, tape flow, and cascade dynamics. Per-`(symbol, τ)`
estimators chosen by walk-forward OOS over three held-out months. Score = PnL_kept − PnL_all,
in basis points, subject to a $500k/day kept-turnover floor. Full task spec:
[`docs/spec.md`](docs/spec.md) (English) or [`description.md`](description.md) (Russian original).

## TL;DR — walk-forward OOS results

Mean **Score** (bps) across three held-out months (Feb / Mar / Apr 2026) per
`(symbol, τ)`, with the shipped per-cell estimator. Worst-month is always March
(the documented ETH-regime sign-flip month, partially recovered by quantile loss).

| Symbol | τ (s) | Estimator | Mean OOS Score | Worst-month Score | Keep rate | Kept turnover/day |
|---|---:|---|---:|---:|---:|---:|
| BTC | 30  | HGBR, MAE loss              | **+1.61** | +1.23 | 7 % | ≈ $1.45 B |
| BTC | 120 | HGBR, MAE loss              | **+2.14** | +0.66 | 7 % | ≈ $1.39 B |
| BTC | 300 | HGBR + recency half-life 30 d | **+1.99** | +0.44 | 7 % | ≈ $1.24 B |
| ETH | 30  | HGBR, MAE loss              | **+2.78** | +0.55 | 6 % | ≈ $1.09 B |
| ETH | 120 | LightGBM quantile α = 0.50  | **+2.72** | +1.02 | 6 % | ≈ $1.01 B |
| ETH | 300 | LightGBM quantile α = 0.60  | **+2.70** | +0.26 | 6 % | ≈ $0.89 B |

Source: `artifacts/report/walkforward_shipped.parquet`. The kept turnover floor binds at
$500k/day; the table shows the constraint is met by ~1 800–2 900× margin (the work is
prediction quality, not turnover budgeting). Per-cell rationale and figures:
[`docs/results.md`](docs/results.md).

## Thesis

A liquidation marks the **local extreme of a fast move** → a tiny same-direction
continuation (~1–2 s) → a multi-minute **mean-reversion of the Binance mid**. A maker fill
that lands just *before* the reversion earns; one that lands into the continuation loses.
Two empirical facts make this tradeable:

1. **Bybit liquidations predict the Binance reversion ~10× more strongly than
   Binance's own**, and the edge survives the +200 ms Bybit → Binance feed delay
   — genuine cross-exchange information, not coincident timing.
2. **The edge is regime-conditional — its sign *flips* in some months** (December for
   both symbols, March for ETH). That flip — not feature count or thresholding — is the
   central modelling problem, and the reason per-cell estimators are needed.

Full narrative: [`docs/methodology.md`](docs/methodology.md).

## Quick-start — reproduce in ~30 min

```bash
make install                # editable install + dev/notebook extras
make panel                  # sampled feature panels (~20 s)
make train                  # fit per-(sym, τ) models + thresholds + report (~15 min)
make evaluate DATA_DIR=...  # run signal() on a data dir, report Score per (sym, τ)
```

`make install → panel → train` reproduces the shipped models from scratch on the
training window deterministically. `make walkforward WF_SPECS=shipped` then regenerates
the OOS table above. Detailed Make targets and memory patterns:
[`docs/workflows.md`](docs/workflows.md).

## Architecture

```
raw parquet (data/)
   │  io.load_* / *_from_frame   (sort, +200 ms Bybit shift)
   ▼
BookTop, Liquidations (sorted numpy arrays)        sample_trades / iter_trade_batches
   │                                                       │
   └────────► features.build_context ──► compute_features(ctx, trade arrays) ──┐
                                                                                ▼
                  markout.compute_markout (label) ──────────────────► panel (Polars DF)
                                                                                │
                              model.fit_model (per-(sym, τ) estimator, w-weighted)
                                                                                │
                  score = model.predict ; analysis.fit_score_threshold (purged CV)
                                                                                ▼
                  report.generate  /  signal._model_signal → 0/1 arrays per τ
```

| Module | Responsibility |
|---|---|
| `config` | Paths, universe, frozen spec constants, `MODEL_SPECS` |
| `io` / `markout` / `scoring` / `splits` | Spec-critical math (small, pure, unit-tested) |
| `features` | `FeatureContext` + `compute_features` (73 features per `(sym, τ)`) |
| `model` / `analysis` | Per-cell estimators + purged-CV Score-max thresholding |
| `backtest` / `signal` | Walk-forward OOS judge + the submission entry point |

Full module map and extension recipes: [`docs/architecture.md`](docs/architecture.md).

## Methodology overview

- **Per-cell estimator selection.** One estimator per `(symbol, τ)` (`config.MODEL_SPECS`),
  chosen by walk-forward OOS — not a single pooled model. HGBR-MAE for BTC τ30/120 and
  ETH τ30 (robust to heavy-tailed markout); HGBR + recency for BTC τ300; LightGBM
  quantile for ETH τ120/300 (sidesteps the March regime sign-flip).
- **Purged k-fold threshold selection.** Each model's keep-or-filter threshold is the
  purged-CV Score-maximiser, persisted in the model joblib. Random k-fold inflates the
  CV Score because adjacent trades share overlapping markout windows — purged
  contiguous-block folds with a 300 s embargo prevent the leak.
- **Leak-free feature selection.** Permutation importance is ranked on a *train-internal*
  selection fold (val/test never touched); N is picked by the deployed per-cell
  estimator's train-internal Score knee; adoption is gated on the OOS walk-forward.
  All-73 won 5/6 cells; the older "BTC few / ETH many" shape was partly a val-selection
  artefact.
- **Deterministic batched submission.** `signal()` infers the symbol, loads
  `model_<sym>_<τ>.joblib` per τ, streams trades in 5 M-row chunks, and writes 1 byte
  per trade. The predict path is uniform across HGBR and LightGBM.

Full methodology: [`docs/methodology.md`](docs/methodology.md).

## Engineering highlights

- **16 GB RAM on 800 M–1.4 B-row tape.** The 1.4 B-row ETH trades and the 706 M ETH BBO
  do not fit in memory; the pipeline uses `io.iter_trade_batches` (PyArrow batches → numpy)
  and `io.sample_trades` (deterministic every-k-th sampling preserves temporal order for
  purged CV).
- **`searchsorted` forward-fill in place of Polars `join_asof`.** `markout.forward_fill_mid`
  uses `np.searchsorted(side='right') - 1` over sorted BBO timestamps — `join_asof`
  OOMs on the ETH tape under the 16 GB constraint.
- **Prefix-sum + two `searchsorted` for windowed liquidation pressure.** `features.windowed_liq`
  is `O(1)` per window per trade after a one-time prefix-sum pass.
- **1 byte per trade output.** `signal._model_signal` chunks trades and frees per-batch
  feature matrices, so total memory is bounded by the input frame regardless of size.

Detailed patterns: [`docs/workflows.md`](docs/workflows.md).

## Repository layout

```
liqsignal/
  README.md            this file
  description.md       Russian task spec (canonical)
  Makefile             11 targets
  pyproject.toml       pinned deps (Polars 1.36, sklearn 1.6.1, LightGBM 4.6)
  docs/                public documentation — start at docs/index.md
  src/liqsignal/       installable package (`pip install -e .`)
  scripts/             thin runners (orchestration only; no logic)
  tests/               45 unit tests (spec math + features + thresholds + signal + model + backtest)
  notebooks/           three executed notebooks: EDA, feature selection, end-to-end story
  artifacts/           computed outputs (gitignored; reproducible via `make`)
  data/                input parquet (gitignored)
```

## For reviewers — evaluating on test data

`make evaluate` runs the submission `signal()` on a data directory, computes the spec
maker markout, and prints — per symbol and τ — `PnL_all`, `PnL_kept`,
**Score = PnL_kept − PnL_all**, the kept turnover/day, and whether the $500k/day
constraint holds. Higher Score is better.

```bash
make install                          # 1. install + put TRAIN data in data/
make panel && make train              # 2a. reproduce models from scratch (~15 min)
#                                       2b. ...or skip if artifacts/model_<sym>_<tau>.joblib exist
make evaluate DATA_DIR=data_test      # 3. put TEST data in data_test/ (same layout) and score it
```

Example row: `Score=+2.750  PnL_kept=+3.10  PnL_all=+0.35  keep=8.4% keptTurn/day=1,200,000,000 OK`.

A full 90-day symbol does not fit in 16 GB at once. Pass `--batch-size N` (e.g.
`20000000`) to score in memory-bounded chunks:
`LIQSIGNAL_DATA_DIR=data_test .venv/bin/python scripts/evaluate.py --batch-size 20000000`.

Programmatic use:

```python
from liqsignal import scoring
# build pnl, weights w, filter f (1=drop, 0=keep) ...
result = scoring.evaluate_filter(pnl, w, f, n_days=62)   # -> ScoreResult(score, pnl_kept, ...)
```

## Tests and dependencies

`make test` runs 45 unit tests covering spec-critical math (markout, scoring,
splits, threshold CV), features, the signal submission path, model dispatch, and
the walk-forward backtest. Dependencies are pinned in `pyproject.toml`:
Polars 1.36, scikit-learn 1.6.1, LightGBM 4.6. The LightGBM wheel needs an OpenMP
runtime (`libomp`); on macOS without homebrew, `make install` runs
`scripts/patch_lightgbm.py` to point it at scikit-learn's vendored copy
(idempotent).

## Further reading

- [`docs/index.md`](docs/index.md) — documentation entry point + reading order
- [`docs/methodology.md`](docs/methodology.md) — quant narrative: problem → method → results → risk
- [`docs/results.md`](docs/results.md) — unified results table + figures + per-cell rationale
- [`docs/architecture.md`](docs/architecture.md) — codebase layout + extension recipes
- [`docs/data-and-conventions.md`](docs/data-and-conventions.md) — schemas, semantics, mid construction
- [`docs/features.md`](docs/features.md) — the 73 features + leak-free selection methodology
- [`docs/workflows.md`](docs/workflows.md) — Make targets + memory patterns + reproducibility notes
- [`docs/roadmap.md`](docs/roadmap.md) — open questions + honest known limits
