# Workflows & reproducibility notes

## Environment
- **System Python 3.9** in `.venv` (no `uv`, no homebrew assumed).
  Polars 1.36, PyArrow 21, pandas 2.3, numpy 2.0, scikit-learn 1.6.1, matplotlib 3.9.
- Install: `make install` (= `pip install -e ".[dev,notebook]"`). Editable; `import liqsignal` works anywhere.
- A Jupyter kernel named `python3` is registered into the venv (for notebook execution).

## Common workflows
```bash
make test                          # fast unit tests (spec math + features + thresholds)
make panel                         # rebuild artifacts/panel_<sym>.parquet after a feature change
make train                         # refit models + thresholds + report after a panel/model change
make walkforward WF_SPECS=...      # expanding-window OOS judge (baseline|regime|objective|features|shipped)
make feature-select                # leak-free N-sweep -> FEATURE_SETS candidates (reads panels)
make baselines                     # full-data PnL_all + turnover (reference; ~4 min)
make eda                           # rebuild + execute notebooks/01_exploration.ipynb
make feature-nb                    # rebuild + execute notebooks/02_feature_selection.ipynb
make story                         # rebuild + execute notebooks/03_story.ipynb (~25 min)
.venv/bin/python -m pytest         # tests directly
```
**Order from scratch:** `make install → make panel → make train`. `baselines`/`eda` are independent.

**For `make story`** (the full-narrative notebook): assumes panels + shipped models + EDA
aggregates + `walkforward_{shipped,objective,regime}.parquet` + `regime_by_month.parquet` are
already on disk. Trigger sequence the first time:
```bash
make install panel train eda regime
make walkforward WF_SPECS=shipped
make walkforward WF_SPECS=objective
make walkforward WF_SPECS=regime
make story        # = story-precompute (~25 min: trains baseline HGBR-MSE for comparison) + story-nb
```
After that, `make story-nb` alone re-renders the notebook in seconds (the precompute parquets
under `artifacts/report/story/` are stable until you retrain). The `story-precompute` script is
the only step in this pipeline that retrains a model — it fits one baseline HGBR-MSE per
`(sym, τ)` so the notebook can show baseline-vs-shipped threshold curves and permutation
importance side by side.

## Memory patterns (16 GB constraint)

The trade files are 800 M–1.4 B rows (BBO ~200 M); the 16 GB constraint forces a chunked
I/O pattern throughout the pipeline. The patterns below are intentional engineering
choices that bypass library default behaviours which OOM at this scale.

- `io.iter_trade_batches(sym, batch_size=20M)` — PyArrow batches → numpy. Used by
  `baselines` and by the submission path.
- `io.sample_trades(sym, target_rows)` — deterministic every-k-th-row sample. Used by
  panels; the deterministic stride preserves time order, which the purged k-fold CV
  threshold fit depends on.
- `signal._model_signal` — chunks trades in 5 M-row batches; the feature matrix is
  per-batch and the output is 1 byte/trade, so total memory is bounded regardless of
  the input frame size.

**Forward-fill mid via `searchsorted`.** Polars `join_asof` is not truly streaming and
OOMs on the ETH tape (706 M rows). `markout.forward_fill_mid` uses chunked numpy
`searchsorted(side='right') - 1` over the sorted BBO timestamps instead — vectorised,
no intermediate hash table, and trivially correct under the spec's
"invalid before first / after last tick" rule. This is the right primitive for the
constraint; `join_asof` would only work after a memory upgrade.

**BBO loading.** A full BBO via `io.load_book_top` is ~2 GB and a few seconds — fine.
Both symbols at once is borderline; process one symbol at a time.

**Windowed sums.** Markout, windowed-liq, and book-state are all vectorised
`searchsorted` over sorted arrays — cheap. Per-minute / 1 s grids via Polars
group-by are seconds even on the big files.

## Reusable primitives
- **Forward-fill at arbitrary query times:** `markout.forward_fill_mid(bbo_ts, bbo_mid, query)`
  (or `last_index_at`) — `searchsorted(side='right')-1`, invalid before first / after last tick.
- **Windowed sums (liq pressure, trade flow):** prefix-sum + two `searchsorted` — see
  `features.windowed_liq`. Cheap way to add tape-flow features via a 1 s grid.
- **Turnover on a sample:** pass `turnover_scale = step` to `scoring.evaluate_filter`
  (the sample is every-k-th row; sums must be rescaled, ratios are unbiased as-is).

## Reproducibility notes
- **`NON_FEATURE_COLUMNS`** in `features.py` defines what the model treats as meta vs
  feature. A new panel column auto-enters the model unless it is added there; keep
  label/meta columns listed.
- **`seconds_since_last` defaults to NaN** (not a giant sentinel) so means and plots
  are not polluted; HistGBR treats NaN as missing, so the routing is correct without
  a sentinel.
- **`signal()` loads models from `artifacts/` by default**; if the joblib is absent
  it returns keep-all with a warning. Run `make train` first, or pass a `filter_fn`.
- **`fit_score_threshold` uses the passed `turnover_floor`** (a regression in which
  it ignored the parameter and used the hardcoded config floor was fixed and
  unit-tested — keep it that way).
- **Plots:** `report.py` forces the `Agg` backend; figures land in
  `artifacts/report/figs/`.
- `artifacts/` and `data/` are gitignored; outputs are reproducible via `make`, and
  the raw data exceeds repository size limits.
- `description.md` is in Russian; an English summary lives in `docs/spec.md`, and
  `config.py` docstrings mirror the spec constants.
