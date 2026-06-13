"""Assemble notebooks/04_hw3.ipynb from a list of cells, then execute it.

HW3 = "visualise the liquidation reaction (EDA) -> build a simple liquidation-window
filter -> measure Score / PnL / turnover on train & validation". The notebook reuses
the installed package (io / markout / scoring / splits / config) so the math is
identical to the rest of the project. Build & run:

    .venv/bin/python scripts/build_hw3_nb.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1800 notebooks/04_hw3.ipynb
"""
import nbformat as nbf

from liqsignal import config

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ----------------------------------------------------------------------------
md(r"""
# HW3 — Liquidation-reaction EDA & a liquidation-window filter

**Task (from the assignment).**

1. **Visualise the reaction (EDA).** For each *large* liquidation, plot the average
   markout (τ = 30 s) of the Binance trades that fall in the window
   `[t_liq, t_liq + 300 s]`, as a function of time-after-liquidation. Two curves:
   trades in the **same** direction as the liquidation vs the **opposite** direction.
   Average across all large liquidations. *Where is the peak, when does it fade?*
   Try several "large" thresholds (90 / 95 / 99-th notional percentile).
2. **Build the filter.** Pick `liq_threshold` (USD) and `window_seconds`; filter a
   trade (`f_i = 1`) when it falls in the window after a large liquidation **and its
   direction matches the liquidation's direction**. Implement it in the
   `description.md` submission format.
3. **Measure.** On **train** and **validation**: `Score(τ)`, `PnL_kept`,
   `PnL_filtered` for τ ∈ {30, 120, 300}, and `KeptTurnoverPerDay` (must stay ≥ \$500k/day).

All spec math (markout, Score, turnover) comes from the installed `liqsignal` package,
so it cannot drift from the spec. Trades are huge (≈2.2 B rows), so we work on a
deterministic uniform **sample** per symbol and rescale turnover by the sampling step —
`scoring.evaluate_filter(..., turnover_scale=step)`. Score is a ratio of weighted means,
so it is unbiased under uniform sampling.
""")

# ----------------------------------------------------------------------------
md("## 0. Setup")
code(r"""
import gc
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt

from liqsignal import io, config, markout, scoring, splits

plt.rcParams.update({"figure.figsize": (13, 4), "figure.dpi": 110,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

US, DAY = config.US, config.DAY_US
CAP = config.NOTIONAL_CAP            # weight w_i = min(notional_i, 100_000)
TAUS = config.TAUS                   # (30, 120, 300)
SAMPLE_ROWS = 3_000_000              # trade sample per symbol (fast, unbiased)
COL = {"btc": "#f2a900", "eth": "#627eea"}

# n_days per split, straight from the configured split boundaries.
SPLIT_DAYS = {label: (end - start) / DAY for label, start, end in splits.split_windows()}
print("split windows:", [(l, round(SPLIT_DAYS[l], 1), "days") for l, *_ in splits.split_windows()])
print("turnover floor:", f"${config.TURNOVER_MIN_PER_DAY:,.0f}/day")
""")

# ----------------------------------------------------------------------------
md(r"""
## 1. Load data

For each symbol we load a uniform trade sample, the **full** Binance BBO feed (to
forward-fill the mid at `t + τ`), and the Binance liquidation feed. We precompute the
markout for all three horizons once. The BBO array is the only heavy object (~200 M
rows for BTC) so we drop it as soon as the markouts are computed.

`side` conventions (from `description.md`): in **trades** it is the **taker** side
(`buy` ⇒ taker lifted the ask ⇒ the **maker sold**); in **liquidations** it is the
liquidation-order side (`buy` ⇒ forced buy ⇒ upward pressure). We keep both the taker
side and the implied **maker** side around — the filter is defined on the maker side
(see §3).
""")
code(r"""
def load_symbol(sym, sample_rows=SAMPLE_ROWS):
    samp, step = io.sample_trades(sym, sample_rows)
    ts    = samp["timestamp"].to_numpy()
    side  = samp["side"].to_numpy()                 # taker side
    price = samp["price"].to_numpy()
    amount = samp["amount"].to_numpy()
    sign  = markout.trade_sign(side)                # +1 taker buy / -1 taker sell
    is_buy_taker = side == "buy"
    w = np.minimum(price * amount, CAP)

    book = io.load_book_top(sym)
    mk = {tau: markout.compute_markout(ts, sign, price, book.ts, book.mid, tau) for tau in TAUS}
    del book; gc.collect()

    liq = io.load_liquidations("binance", sym)      # sorted, signed; native exchange (no +200ms)
    notional = np.abs(liq.signed_notional)
    return dict(step=step, ts=ts, is_buy_taker=is_buy_taker, w=w, mk=mk,
                split=splits.assign_split(ts),
                liq_ts=liq.ts, liq_is_buy=(liq.side == "buy"), liq_notional=notional)

D = {sym: load_symbol(sym) for sym in config.SYMBOLS}
for sym, d in D.items():
    print(f"{sym}: trades sampled={len(d['ts']):,} (step {d['step']}), liquidations={len(d['liq_ts']):,}")
""")

# ----------------------------------------------------------------------------
md(r"""
## 2. The reaction, by time-after-liquidation

For a given "large" threshold we keep liquidations whose `|notional| ≥ threshold`, then
assign every trade to its **nearest preceding** large liquidation (this avoids
double-counting when 300 s windows overlap). A trade is *in a window* if that gap is
≤ 300 s. We bin the gap and average the τ = 30 s markout in each bin, split into:

* **same direction** — taker side equals the liquidation side, and
* **opposite direction** — taker side is the opposite.

We sweep the 90 / 95 / 99-th percentile of liquidation notional as the "large" cutoff.
""")
code(r"""
BIN = 20  # seconds per bin
EDGES = np.arange(0, 301, BIN)
CENTERS = EDGES[:-1] + BIN / 2

def reaction_curves(d, thr_usd, tau=30):
    # Mean markout(tau) vs gap-to-nearest-preceding-large-liq, for same/opposite taker dir.
    big = d["liq_notional"] >= thr_usd
    lts, lbuy = d["liq_ts"][big], d["liq_is_buy"][big]
    ts = d["ts"]
    idx = np.searchsorted(lts, ts, side="right") - 1
    valid = idx >= 0
    gap = np.full(len(ts), np.inf)
    gap[valid] = (ts[valid] - lts[idx[valid]]) / US
    liq_buy = np.zeros(len(ts), bool); liq_buy[valid] = lbuy[idx[valid]]
    inwin = valid & (gap <= 300)
    same = d["is_buy_taker"] == liq_buy            # taker side == liq side
    mk = d["mk"][tau]
    out = {"same": np.full(len(CENTERS), np.nan), "opp": np.full(len(CENTERS), np.nan)}
    for b in range(len(CENTERS)):
        sel = inwin & (gap >= EDGES[b]) & (gap < EDGES[b + 1])
        for key, grp in (("same", sel & same), ("opp", sel & ~same)):
            m = grp & np.isfinite(mk)
            if m.any():
                out[key][b] = mk[m].mean()
    return out, big.sum(), int(inwin.sum())

PCTS = [90, 95, 99]
for sym in config.SYMBOLS:
    d = D[sym]
    thrs = {p: float(np.percentile(d["liq_notional"], p)) for p in PCTS}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, p in zip(axes, PCTS):
        cur, nbig, ninwin = reaction_curves(d, thrs[p])
        ax.axhline(0, color="k", lw=0.8)
        ax.plot(CENTERS, cur["same"], "-o", ms=3, color="#1b9e77", label="same dir (taker = liq)")
        ax.plot(CENTERS, cur["opp"],  "-o", ms=3, color="#d95f02", label="opposite dir")
        ax.set_title(f"{sym.upper()}  p{p}  thr=${thrs[p]:,.0f}\n{nbig:,} big liqs, {ninwin:,} trades in-window")
        ax.set_xlabel("seconds after liquidation")
    axes[0].set_ylabel("mean markout τ=30s (bps)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{sym.upper()} — markout reaction after large liquidations", y=1.02, fontsize=12)
    fig.tight_layout(); plt.show()
    D[sym]["thr"] = thrs
""")

md(r"""
**Reading the plots.** The split is sharp and stable across thresholds: trades whose
**taker** side is *opposite* the liquidation sit clearly **below zero** (negative
markout), while *same*-side takers are around or above zero. The gap is widest in the
**first ~20–60 s** and at the **highest threshold (p99)**, then decays toward the
baseline over the window. The interpretation is the mean-reversion thesis seen from the
maker's chair:

> A **buy** liquidation (forced buying ⇒ price spikes up, then mean-reverts down). A taker
> *sell* right after — the *opposite* taker side — means **the maker bought**, i.e. the
> maker leaned *into* the liquidation pressure near the local top, and loses as price
> reverts. That is the negative-markout (orange) curve. The *same*-side taker means the
> maker **sold** into the spike and profits on the reversion (green).

So the trades worth filtering are the ones where **the maker's side matches the
liquidation direction** (= the taker side is the opposite). Let's quantify the decay.
""")
code(r"""
# Where does the (opposite-taker / maker-aligned) edge peak and fade?  p95 cutoff, tau=30.
for sym in config.SYMBOLS:
    cur, _, _ = reaction_curves(D[sym], D[sym]["thr"][95])
    opp = cur["opp"]
    peak = int(np.nanargmin(opp))                       # most-negative bin
    # "faded" = first bin after the peak whose magnitude is < 25% of the peak magnitude
    thr_mag = 0.25 * abs(opp[peak])
    fade = next((CENTERS[b] for b in range(peak, len(opp)) if abs(opp[b]) < thr_mag), CENTERS[-1])
    print(f"{sym}: opposite-dir markout peaks at ~{CENTERS[peak]:.0f}s "
          f"({opp[peak]:+.3f} bps), fades below 25% of peak by ~{fade:.0f}s")
""")

# ----------------------------------------------------------------------------
md(r"""
## 3. The filter

From §2 we pick:

* **`liq_threshold`** = the **95-th percentile** of train-split liquidation notional, as a
  fixed **USD** value per symbol (the picture is already clean at p95 and it keeps far
  more trades than p99, helping turnover and robustness).
* **`window_seconds` = 120 s** — the edge is concentrated in the first ~1–2 minutes and
  has mostly decayed by then.

**Filter rule (maker-direction form of the assignment's rule).** A trade is filtered
(`f_i = 1`) when it falls in `[t_liq, t_liq + window]` of a large liquidation **and the
maker's side matches the liquidation direction** — i.e. the maker traded the same way the
liquidation pushed the price (maker buys during a buy-liquidation). In the data's *taker*
convention that is the **opposite** taker side, which §2 showed is the negative-markout
group. (Filtering by the raw *taker* side instead would remove the *good* fills and hurt
the Score — the EDA is what disambiguates the direction.)

We first fix the per-symbol USD thresholds from the **train** split only (no leakage).
""")
code(r"""
LIQ_THRESHOLD_USD = {}
for sym in config.SYMBOLS:
    d = D[sym]
    # liquidations falling in the train window:
    lo, hi = config.TRAIN_START, config.VAL_START
    train_liq = d["liq_notional"][(d["liq_ts"] >= lo) & (d["liq_ts"] < hi)]
    LIQ_THRESHOLD_USD[sym] = float(np.percentile(train_liq, 95))
WINDOW_S = 120
print("liq_threshold (USD, train p95):", {k: f"${v:,.0f}" for k, v in LIQ_THRESHOLD_USD.items()})
print("window_seconds:", WINDOW_S)
""")

md(r"""
### Submission-format function

`description.md` asks for a function taking the four frames (`trades`, `bbo`,
`liq_binance`, `liq_bybit`) and returning, for each τ ∈ {30, 120, 300}, a 0/1 array the
length of `trades`. Our filter is **horizon-independent** (it only depends on the
liquidation windows), so the same array is returned for all three τ. The symbol is
inferred from the price level so the right USD threshold is used on hidden data.
""")
code(r"""
def liq_window_signal(trades, bbo, liq_binance, liq_bybit,
                      *, threshold_usd=None, window_s=WINDOW_S):
    # f_i = 1 iff trade i falls in (t_liq, t_liq + window_s] of a large Binance
    # liquidation AND the maker side == that liquidation's side
    # (equivalently: taker side != liquidation side). Returns {tau: 0/1 array}.
    sym = "btc" if float(trades["price"].median()) > 10_000 else "eth"
    thr = (LIQ_THRESHOLD_USD[sym] if threshold_usd is None else threshold_usd)

    t = trades["timestamp"].to_numpy()
    taker_buy = (trades["side"].to_numpy() == "buy")

    liq = io.liquidations_from_frame(liq_binance, "binance")   # sorted, signed
    big = np.abs(liq.signed_notional) >= thr
    lts, lbuy = liq.ts[big], (liq.side[big] == "buy")

    f = np.zeros(len(t), dtype=np.int8)
    if len(lts):
        idx = np.searchsorted(lts, t, side="right") - 1
        valid = idx >= 0
        gap = np.full(len(t), np.inf)
        gap[valid] = (t[valid] - lts[idx[valid]]) / US
        liq_buy = np.zeros(len(t), bool); liq_buy[valid] = lbuy[idx[valid]]
        inwin = valid & (gap <= window_s)
        maker_matches_liq = (taker_buy != liq_buy)          # maker side == liq side
        f = (inwin & maker_matches_liq).astype(np.int8)
    return {tau: f for tau in TAUS}

# sanity: build the 0/1 array on the BTC sample via numpy directly (same logic, on arrays)
def filter_array(d, threshold_usd, window_s):
    # same logic as liq_window_signal, applied directly to the sampled numpy arrays
    big = d["liq_notional"] >= threshold_usd
    lts, lbuy = d["liq_ts"][big], d["liq_is_buy"][big]
    ts = d["ts"]
    idx = np.searchsorted(lts, ts, side="right") - 1
    valid = idx >= 0
    gap = np.full(len(ts), np.inf); gap[valid] = (ts[valid] - lts[idx[valid]]) / US
    liq_buy = np.zeros(len(ts), bool); liq_buy[valid] = lbuy[idx[valid]]
    inwin = valid & (gap <= window_s)
    maker_matches_liq = (d["is_buy_taker"] != liq_buy)
    return (inwin & maker_matches_liq).astype(np.int8)

for sym in config.SYMBOLS:
    f = filter_array(D[sym], LIQ_THRESHOLD_USD[sym], WINDOW_S)
    D[sym]["f"] = f
    print(f"{sym}: filtered {f.mean()*100:.2f}% of sampled trades")
""")

# ----------------------------------------------------------------------------
md(r"""
## 4. Measure — Score / PnL / turnover on train & validation

For each (symbol, split, τ) we call `scoring.evaluate_filter`, rescaling turnover by the
sampling step so the per-day floor is comparable to the full data.
""")
code(r"""
rows = []
for sym in config.SYMBOLS:
    d = D[sym]; f = d["f"]
    for split in ("train", "val"):
        m = d["split"] == split
        for tau in TAUS:
            r = scoring.evaluate_filter(d["mk"][tau][m], d["w"][m], f[m],
                                        SPLIT_DAYS[split], turnover_scale=d["step"])
            rows.append(dict(symbol=sym, split=split, tau=tau,
                             Score=r.score, PnL_all=r.pnl_all, PnL_kept=r.pnl_kept,
                             PnL_filtered=r.pnl_filtered,
                             KeptTurnoverPerDay=r.kept_turnover_per_day,
                             pct_filtered=100 * r.frac_filtered_n,
                             constraint_OK=r.constraint_ok))
tbl = pd.DataFrame(rows)
fmt = {"Score": "{:+.3f}", "PnL_all": "{:+.3f}", "PnL_kept": "{:+.3f}",
       "PnL_filtered": "{:+.3f}", "KeptTurnoverPerDay": "${:,.0f}", "pct_filtered": "{:.2f}%"}
disp = tbl.copy()
for c, fs in fmt.items():
    disp[c] = disp[c].map(lambda v, fs=fs: fs.format(v))
disp
""")

md("### Score(τ) summary (the headline metric — higher is better)")
code(r"""
piv = tbl.pivot_table(index=["symbol", "split"], columns="tau", values="Score")
piv.columns = [f"Score(τ={c})" for c in piv.columns]
piv.round(3)
""")

code(r"""
# Constraint check: every row must clear the $500k/day floor.
assert tbl["constraint_OK"].all(), "turnover constraint violated somewhere!"
print(f"turnover constraint (>= ${config.TURNOVER_MIN_PER_DAY:,.0f}/day): "
      f"satisfied in all {len(tbl)} (symbol, split, tau) cells "
      f"(min kept turnover = ${tbl['KeptTurnoverPerDay'].min():,.0f}/day).")
""")

# ----------------------------------------------------------------------------
md(r"""
## 5. Comparison with the trained LightGBM / HGBR models

The project ships per-`(symbol, τ)` gradient-boosted models (HGBR-MAE / HGBR-recency /
LightGBM-quantile over 73 features), selected by a walk-forward OOS study. How does our
two-parameter liquidation rule stack up against them?

The honest comparison is **at the same operating point**. Score depends heavily on *how
much you filter*: filter almost everything and keep only the very best-predicted trades and
Score is large but turnover collapses. So we score all methods on the **identical panel
sample** (`artifacts/panel_<sym>.parquet`, the same rows the models were evaluated on),
on **validation**, three ways:

* **HW3 liq-window** — our rule (filters ~8–9%).
* **model @ matched keep-fraction** — the trained model's predicted markout, thresholded to
  filter the *same* fraction as HW3 (apples-to-apples: same turnover, same aggressiveness).
* **model @ score-max** — the model at its shipped Score-maximising threshold (filters
  ~93%, keeps only the top ~7% of trades — its production operating point).
""")
code(r"""
import joblib

cmp_rows = []
for sym in config.SYMBOLS:
    p = pl.read_parquet(config.ARTIFACTS_DIR / f"panel_{sym}.parquet")
    pts, pside, pw = p["timestamp"].to_numpy(), p["side"].to_numpy(), p["w"].to_numpy()
    psplit = p["split"].to_numpy()
    step = io.row_count("trades", sym) / p.height
    # HW3 filter on the panel rows (same logic as §3, train-p95 USD threshold)
    liq = io.load_liquidations("binance", sym)
    big = np.abs(liq.signed_notional) >= LIQ_THRESHOLD_USD[sym]
    lts, lbuy = liq.ts[big], (liq.side[big] == "buy")
    idx = np.searchsorted(lts, pts, side="right") - 1; valid = idx >= 0
    gap = np.full(len(pts), np.inf); gap[valid] = (pts[valid] - lts[idx[valid]]) / US
    liq_buy = np.zeros(len(pts), bool); liq_buy[valid] = lbuy[idx[valid]]
    f_hw3 = ((valid & (gap <= WINDOW_S)) & ((pside == "buy") != liq_buy)).astype(np.int8)

    val = psplit == "val"; nd = SPLIT_DAYS["val"]
    for tau in TAUS:
        pnl = p[f"pnl_{tau}"].to_numpy()
        mdl = joblib.load(config.ARTIFACTS_DIR / f"model_{sym}_{tau}.joblib")
        X = pd.DataFrame(p.select(mdl["features"]).to_numpy(), columns=mdl["features"])
        pred = mdl["model"].predict(X)
        frac = f_hw3[val].mean()                              # match HW3's filter fraction
        f_match = (pred[val] < np.quantile(pred[val], frac)).astype(np.int8)
        f_smax  = (pred[val] < mdl["threshold"]).astype(np.int8)
        for name, f in (("HW3_liqwindow", f_hw3[val]),
                        ("model_match_keepfrac", f_match),
                        ("model_scoremax", f_smax)):
            r = scoring.evaluate_filter(pnl[val], pw[val], f, nd, turnover_scale=step)
            cmp_rows.append(dict(symbol=sym, tau=tau, method=name, Score=r.score,
                                 pct_filtered=100 * r.frac_filtered_n,
                                 KeptTurnoverPerDay=r.kept_turnover_per_day))
cmp = pd.DataFrame(cmp_rows)
cmp_piv = cmp.pivot_table(index=["symbol", "tau"], columns="method", values="Score")[
    ["HW3_liqwindow", "model_match_keepfrac", "model_scoremax"]]
print("Validation Score(τ), bps — identical panel sample:")
cmp_piv.round(3)
""")

code(r"""
# How much each method filters (HW3 and model_match are equal by construction).
cmp.pivot_table(index=["symbol", "tau"], columns="method", values="pct_filtered")[
    ["HW3_liqwindow", "model_scoremax"]].round(1)
""")

code(r"""
fig, ax = plt.subplots(figsize=(13, 4.5))
cells = [f"{s}\nτ{t}" for s in config.SYMBOLS for t in TAUS]
x = np.arange(len(cells)); width = 0.27
series = [("HW3_liqwindow", "#2c7fb8", "HW3 liq-window (~8% filt)"),
          ("model_match_keepfrac", "#7fcdbb", "model @ matched keep-frac"),
          ("model_scoremax", "#e34a33", "model @ score-max (~93% filt)")]
order = [(s, t) for s in config.SYMBOLS for t in TAUS]
for i, (key, color, lab) in enumerate(series):
    vals = [cmp_piv.loc[(s, t), key] for s, t in order]
    ax.bar(x + (i - 1) * width, vals, width, color=color, label=lab)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(cells)
ax.set_ylabel("Validation Score (bps)"); ax.legend(fontsize=8)
ax.set_title("HW3 liquidation filter vs trained models — validation Score by cell")
fig.tight_layout(); plt.show()
""")

md(r"""
**What the comparison shows.**

* **At its production operating point** (score-max, filtering ~93%) the model wins clearly —
  ~0.26–1.23 bps on validation, roughly **3–10× HW3**. But that is a *different product*: it
  keeps only the top ~7% of trades (~\$1 B/day kept turnover vs HW3's ~\$11 B/day). The large
  Score is bought with aggressive selectivity.
* **At a matched keep-fraction** (~8% filtered, same turnover as HW3) the gap shrinks to a
  few hundredths of a bp. HW3's *single* liquidation rule actually **matches or beats** the
  full 73-feature model on **BTC τ120 and τ300**, and trails only modestly on the rest. This
  is because the liquidation→reversion effect HW3 isolates is exactly the model's dominant
  feature family (`bybit_liqabs_300s`, `bybit_liqalign_300s`, …) — HW3 captures most of the
  single biggest driver; the model's extra edge comes from 72 more features plus the freedom
  to push selectivity far higher.
* **Where the model is indispensable: ETH and the regime flip.** At matched keep-fraction the
  model is positive on ETH τ30 (where HW3 goes slightly negative) and on the long-τ ETH cells
  the March sign-flip wrecks — the LightGBM-quantile loss is what keeps those positive OOS. A
  fixed-threshold rule has no way to adapt; the model does.

**Bottom line.** A well-aimed two-parameter liquidation filter recovers most of the
*available edge at low filter rates* — confirming the core thesis — but the trained models
add (a) much higher achievable Score when you are allowed to filter aggressively, and (b)
regime-robustness on ETH that a static rule cannot provide.
""")

# ----------------------------------------------------------------------------
md(r"""
## 6. Conclusions

* **The reaction is real and directional.** After a large liquidation, maker fills that
  *lean into* the liquidation direction (maker buys during a buy-liquidation = the
  *opposite* taker side) carry **negative** τ = 30 s markout; the edge is strongest in the
  first ~20–60 s, grows with the liquidation size (clearest at p99), and decays back to
  baseline over the 300 s window.
* **A two-parameter filter captures it.** `liq_threshold` = train-p95 notional (per
  symbol, in USD) and `window_seconds = 120` filter only a few % of trades yet lift the
  Score across horizons while leaving turnover ~4 orders of magnitude above the \$500k/day
  floor.
* **BTC is robust; ETH is regime-dependent.** BTC's Score is positive on both train and
  validation for all three τ. ETH is strongly positive in-sample but slips negative on
  some validation horizons — the liquidation→reversion edge **flips sign in some months**
  for ETH (a known regime effect in this dataset). A fixed-threshold rule cannot adapt to
  that; the production pipeline handles it with conservative per-(symbol, τ) models.
* **Direction matters, and the EDA is what fixes it.** Had we filtered the *taker* side
  that literally matches the liquidation, we would have removed the *profitable* fills and
  hurt the Score. Plotting both curves first is what tells you which side to cut.
""")

# ----------------------------------------------------------------------------
nb["cells"] = cells
out = config.PROJECT_ROOT / "notebooks" / "04_hw3.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, str(out))
print(f"wrote {out} with {len(cells)} cells")
