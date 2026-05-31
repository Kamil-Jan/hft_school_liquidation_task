#!/usr/bin/env python
"""Precompute small artifacts that the story notebook plots from.

Outputs land in artifacts/report/story/ as flat parquets so the notebook reads
them in milliseconds and never re-trains a model.
"""
from __future__ import annotations

import os, warnings
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import polars as pl
import joblib

from liqsignal import analysis, config, model, scoring
from liqsignal.features import feature_columns
from liqsignal.splits import TRAIN, VAL

OUT = config.ARTIFACTS_DIR / "report" / "story"
OUT.mkdir(parents=True, exist_ok=True)


def threshold_sweep(panel_val: pl.DataFrame, score: np.ndarray, tau: int, step: int,
                    n_grid: int = 50) -> pl.DataFrame:
    pnl = panel_val[f"pnl_{tau}"].to_numpy()
    w = panel_val["w"].to_numpy()
    valid = np.isfinite(score) & np.isfinite(pnl) & np.isfinite(w)
    sc = score[valid]; pn = pnl[valid]; ww = w[valid]
    n_days = max(1, panel_val["day"].n_unique())
    grid = np.unique(np.quantile(sc, np.linspace(0.0, 0.98, n_grid)))
    rows = []
    for thr in grid:
        f = (sc < thr).astype(np.int8)
        r = scoring.evaluate_filter(pn, ww, f, n_days=n_days, turnover_scale=step)
        rows.append({"threshold": float(thr), "score": r.score,
                     "keep_frac": 1.0 - r.frac_filtered_n,
                     "kept_turn_per_day": r.kept_turnover_per_day,
                     "constraint_ok": bool(r.constraint_ok)})
    return pl.DataFrame(rows)


def perm_importance(mdl, panel_val: pl.DataFrame, feats: list[str], tau: int,
                    n_sample: int = 40_000, n_repeats: int = 4) -> pl.DataFrame:
    from sklearn.inspection import permutation_importance
    va = panel_val.filter(pl.col(f"pnl_{tau}").is_finite())
    va = va.sample(min(n_sample, va.height), seed=0)
    X = va.select(feats).to_numpy().astype(np.float64)
    imp = permutation_importance(mdl, X, va[f"pnl_{tau}"].to_numpy(),
                                 sample_weight=va["w"].to_numpy(),
                                 n_repeats=n_repeats, random_state=0, n_jobs=-1)
    return pl.DataFrame({"feature": feats,
                         "importance_mean": imp.importances_mean,
                         "importance_std": imp.importances_std})


def cond_markout(train: pl.DataFrame, feat: str, tau: int) -> pl.DataFrame:
    return analysis.conditional_markout(train, feat, f"pnl_{tau}", n_quantiles=5)


def main() -> None:
    sweep_rows: list[dict] = []
    perm_rows: list[dict] = []
    quint_rows: list[dict] = []
    feat_for_quint = ["bybit_liqalign_300s", "bybit_liqabs_300s", "ret_5s_signed",
                      "px_vs_mid_bps", "rv_300s", "hour"]

    for sym in config.SYMBOLS:
        print(f"--- {sym} ---")
        panel, step = analysis.load_panel(sym)
        feats = feature_columns(panel.columns)
        tr = panel.filter(pl.col("split") == TRAIN)
        va = panel.filter(pl.col("split") == VAL)
        print(f"  train={tr.height:,}  val={va.height:,}  step={step}")

        for tau in config.TAUS:
            print(f"  tau={tau}")

            # ---------------- baseline HGBR-MSE ----------------
            base_mdl, _ = model.train_markout_model(tr, tau, features=feats)
            base_sc_val = model.predict_markout(base_mdl, va, feats)
            sw = threshold_sweep(va, base_sc_val, tau, step)
            sw = sw.with_columns(sym=pl.lit(sym), tau=pl.lit(tau), model=pl.lit("baseline_hgbr_mse"))
            sweep_rows.append(sw)
            # baseline picked threshold (train purged CV)
            base_sc_tr = model.predict_markout(base_mdl, tr, feats)
            thr_b, cv_b = analysis.fit_score_threshold(
                base_sc_tr, tr[f"pnl_{tau}"].to_numpy(), tr["w"].to_numpy(),
                tr["timestamp"].to_numpy(), step=step, min_keep_frac=0.05)
            pi = perm_importance(base_mdl, va, feats, tau)
            pi = pi.with_columns(sym=pl.lit(sym), tau=pl.lit(tau), model=pl.lit("baseline_hgbr_mse"))
            perm_rows.append(pi)
            # ev op-point + score-max op-point
            f_ev = (base_sc_val < 0).astype(np.int8)
            f_sm = (base_sc_val < thr_b).astype(np.int8)
            r_ev = scoring.evaluate_filter(va[f"pnl_{tau}"].to_numpy(), va["w"].to_numpy(),
                                           f_ev, n_days=max(1, va["day"].n_unique()),
                                           turnover_scale=step)
            r_sm = scoring.evaluate_filter(va[f"pnl_{tau}"].to_numpy(), va["w"].to_numpy(),
                                           f_sm, n_days=max(1, va["day"].n_unique()),
                                           turnover_scale=step)
            print(f"    baseline val Score: ev={r_ev.score:+.3f} (keep {1-r_ev.frac_filtered_n:.1%}) "
                  f"score-max={r_sm.score:+.3f} (keep {1-r_sm.frac_filtered_n:.1%})")

            # ---------------- shipped model ----------------
            blob = joblib.load(model.model_path(tau, sym))
            ship_mdl, ship_feats, ship_thr = blob["model"], blob["features"], blob["threshold"]
            ship_sc_val = model.predict_markout(ship_mdl, va, ship_feats)
            sw2 = threshold_sweep(va, ship_sc_val, tau, step)
            sw2 = sw2.with_columns(sym=pl.lit(sym), tau=pl.lit(tau), model=pl.lit("shipped"))
            sweep_rows.append(sw2)
            pi2 = perm_importance(ship_mdl, va, ship_feats, tau)
            pi2 = pi2.with_columns(sym=pl.lit(sym), tau=pl.lit(tau), model=pl.lit("shipped"))
            perm_rows.append(pi2)
            f_sm2 = (ship_sc_val < ship_thr).astype(np.int8)
            r_sm2 = scoring.evaluate_filter(va[f"pnl_{tau}"].to_numpy(), va["w"].to_numpy(),
                                            f_sm2, n_days=max(1, va["day"].n_unique()),
                                            turnover_scale=step)
            print(f"    shipped  val Score: score-max={r_sm2.score:+.3f} (keep {1-r_sm2.frac_filtered_n:.1%}) "
                  f"kind={blob['kind']}")

            # ---------------- op-point persistence ----------------
            sweep_rows.append(pl.DataFrame([
                {"sym": sym, "tau": tau, "model": "baseline_hgbr_mse_ops",
                 "threshold": 0.0, "score": r_ev.score,
                 "keep_frac": 1 - r_ev.frac_filtered_n,
                 "kept_turn_per_day": r_ev.kept_turnover_per_day,
                 "constraint_ok": bool(r_ev.constraint_ok)},
                {"sym": sym, "tau": tau, "model": "baseline_hgbr_mse_scoremax",
                 "threshold": float(thr_b), "score": r_sm.score,
                 "keep_frac": 1 - r_sm.frac_filtered_n,
                 "kept_turn_per_day": r_sm.kept_turnover_per_day,
                 "constraint_ok": bool(r_sm.constraint_ok)},
                {"sym": sym, "tau": tau, "model": "shipped_scoremax",
                 "threshold": float(ship_thr), "score": r_sm2.score,
                 "keep_frac": 1 - r_sm2.frac_filtered_n,
                 "kept_turn_per_day": r_sm2.kept_turnover_per_day,
                 "constraint_ok": bool(r_sm2.constraint_ok)},
            ]))

            # ---------------- quintile markout (on TRAIN) ----------------
            for ft in feat_for_quint:
                if ft not in tr.columns: continue
                q = cond_markout(tr, ft, tau)
                q = q.with_columns(sym=pl.lit(sym), tau=pl.lit(tau), feature=pl.lit(ft))
                quint_rows.append(q)

    sweeps = pl.concat(sweep_rows, how="diagonal_relaxed")
    perms = pl.concat(perm_rows, how="diagonal_relaxed")
    quints = pl.concat(quint_rows, how="diagonal_relaxed")
    sweeps.write_parquet(OUT / "threshold_curves.parquet")
    perms.write_parquet(OUT / "perm_importance.parquet")
    quints.write_parquet(OUT / "feature_quintiles.parquet")
    print(f"\nwrote {OUT/'threshold_curves.parquet'}  rows={sweeps.height}")
    print(f"wrote {OUT/'perm_importance.parquet'}  rows={perms.height}")
    print(f"wrote {OUT/'feature_quintiles.parquet'}  rows={quints.height}")


if __name__ == "__main__":
    main()
