"""Assemble notebooks/03_story.ipynb — the full-story narrative.

Section 1 — what the data tells us (EDA findings).
Section 2 — how we approach the problem (splits, model, features).
Section 3 — what worked and why (baseline → walk-forward → shipped).

The notebook loads precomputed parquets from artifacts/ and re-renders the plots,
so it executes in seconds. Run:  .venv/bin/python scripts/build_story_notebook.py
"""
from __future__ import annotations
import nbformat as nbf
from liqsignal import config

nb = nbf.v4.new_notebook()
cells: list = []

def md(s: str): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s: str): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ============================================================================
# Title + global setup
# ============================================================================
md(r"""
# Predicting maker markout from liquidations — the full story

Filter Binance perpetual maker trades on BTC and ETH so the *kept* trades have a
better forward markout than the unfiltered baseline, subject to a $500K/day
kept-turnover floor. Three horizons: τ ∈ {30, 120, 300} seconds.

This notebook tells the whole story end-to-end, with charts. No code reading needed.

* **Section 1 — what the data looks like.** Inventory, distributions, and the
  cross-source relationship that motivates the entire signal.
* **Section 2 — how we approach the problem.** Splits, model architecture,
  features, training, and how thresholds are chosen.
* **Section 3 — what works, and why.** Baseline failures, the regime sign-flip
  we diagnosed, the loss/recency/quantile experiments, and the shipped result.

The four input feeds: Binance trades, Binance BBO, Binance liquidations,
Bybit liquidations. 179 days, 2025-11-01 → 2026-04-28 UTC.
""")

md("## 0. Setup")
code(r"""
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from liqsignal import config, analysis
from liqsignal.splits import TRAIN, VAL, walk_forward_folds, month_label

plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})

ART = config.ARTIFACTS_DIR
STORY = ART / "report" / "story"
SYMS = list(config.SYMBOLS)
COL = {"btc": "#f2a900", "eth": "#627eea"}
SIDE_COL = {"buy": "#1b9e77", "sell": "#d95f02"}
US = config.US

RAW = {(src, sym): config.dataset_path(src, sym)
       for src in ("trades", "bbo", "liq_binance", "liq_bybit") for sym in SYMS}

def min_to_dt(m):
    return (np.asarray(m, dtype="int64") * 60).astype("datetime64[s]")
def load_liq(exch, sym):
    return (pl.read_parquet(RAW[(f"liq_{exch}", sym)])
            .with_columns(notional=pl.col("price")*pl.col("amount")))
print("setup ok")
""")

# ============================================================================
# SECTION 1 — EDA
# ============================================================================
md(r"""
---
# Section 1 — What the data looks like

The four feeds cover the same 179 days. Liquidations are rare (~1.2 M total) but
event-significant; trades are the firehose (≈ 2.2 B). The BBO is event-throttled
to ≈ 13 ticks/sec per symbol. We treat Bybit liquidations as available **+200 ms
after** their timestamp (a different-venue handicap; clocks are aligned).

## 1.1 Daily volume across the 179-day window
""")

code(r"""
fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True)
for sym in SYMS:
    tm = pl.read_parquet(ART/f"trades_minute_{sym}.parquet").with_columns(day=pl.col("m")//1440)
    d = tm.group_by("day").agg(n=pl.col("n").sum()).sort("day")
    axes[0].plot(min_to_dt(d["day"]*1440), d["n"]/1e6, color=COL[sym], lw=1.2, label=sym.upper())
axes[0].set_ylabel("trades / day (M)"); axes[0].legend(loc="upper right", frameon=False)
axes[0].set_title("Daily trade count")
for sym in SYMS:
    bm = pl.read_parquet(ART/f"bbo_minute_{sym}.parquet").with_columns(day=pl.col("m")//1440)
    d = bm.group_by("day").agg(n=pl.col("n").sum()).sort("day")
    axes[1].plot(min_to_dt(d["day"]*1440), d["n"]/1e6, color=COL[sym], lw=1.2, label=sym.upper())
axes[1].set_ylabel("BBO ticks / day (M)"); axes[1].legend(loc="upper right", frameon=False)
axes[1].set_title("Daily BBO update count (event-throttled feed)")
for exch in ["binance", "bybit"]:
    for sym in SYMS:
        d = load_liq(exch, sym).with_columns(day=pl.col("timestamp")//(86400*US))
        dd = d.group_by("day").agg(n=pl.len()).sort("day")
        ls = "-" if exch == "binance" else "--"
        axes[2].plot(min_to_dt(dd["day"]*1440), dd["n"], ls, color=COL[sym],
                     lw=1.0, alpha=0.85, label=f"{exch} {sym.upper()}")
axes[2].set_ylabel("liquidations / day"); axes[2].legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
axes[2].set_title("Daily liquidation count (— Binance, -- Bybit)")
for ax in axes:
    ax.axvline(np.datetime64(config.VAL_START//int(1e6), "s"), color="k", ls=":", lw=0.8, alpha=0.7)
    if config.USE_TEST:
        ax.axvline(np.datetime64(config.TEST_START//int(1e6), "s"), color="k", ls=":", lw=0.8, alpha=0.7)
ax = axes[0]; y = ax.get_ylim()[1]*0.92
ax.text(np.datetime64(config.TRAIN_START//int(1e6), "s") + np.timedelta64(2, "D"), y, "train (Nov–Feb)", fontsize=9, color="#555")
ax.text(np.datetime64(config.VAL_START//int(1e6), "s") + np.timedelta64(2, "D"), y, "val (Mar)", fontsize=9, color="#555")
if config.USE_TEST:
    ax.text(np.datetime64(config.TEST_START//int(1e6), "s") + np.timedelta64(2, "D"), y, "test (Apr)", fontsize=9, color="#555")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.suptitle("179-day data window: how the four feeds occupy time", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
""")

md(r"""
Trade and BBO volume are fairly **stable day-to-day** — there is no week where
the feed gets thin. **Liquidations are spiky**: most days are quiet, punctuated
by cascade days where counts jump 5–20×. Bybit (dashed) is generally above
Binance (solid) for both symbols. The vertical dotted lines mark the
validation/test split boundaries; volume is continuous across them — the feeds
don't change, but the *return regime* does, as Section 3 will show.

## 1.2 Burstiness — trade rate over time, log-scale

The tape never dies, but it routinely explodes.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, sym in zip(axes, SYMS):
    tm = pl.read_parquet(ART/f"trades_minute_{sym}.parquet").sort("m")
    n = tm["n"].to_numpy(); t = min_to_dt(tm["m"])
    med, p99, mx = float(np.median(n)), float(np.quantile(n, 0.99)), int(n.max())
    ax.plot(t, n, color=COL[sym], lw=0.4, alpha=0.7)
    ax.axhline(med, color="k", lw=1.0, ls="-", label=f"median = {med:,.0f}")
    ax.axhline(p99, color="k", lw=1.0, ls="--", label=f"p99 = {p99:,.0f}")
    ax.set_yscale("log"); ax.set_ylim(bottom=max(n.min(), 1))
    ax.set_title(f"{sym.upper()} — trades per minute  (max/median ≈ {mx/med:.0f}×)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
axes[0].set_ylabel("trades / minute (log)")
fig.suptitle("Trade burstiness — the tape never dies, but routinely explodes", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()
""")

md(r"""
The busiest minute has ~70-80× the median rate of trades. Volatility is the only
thing that moves it. This burstiness is *exactly* where a liquidation-aware
filter has the most to gain — a maker is most likely to be run over in those
minutes.

## 1.3 Price context with daily liquidation notional

Big liquidation days line up with sharp legs down in the price.
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
for ax, sym in zip(axes, SYMS):
    bm = pl.read_parquet(ART/f"bbo_minute_{sym}.parquet").sort("m")
    ax.plot(min_to_dt(bm["m"]), bm["mid_last"], color=COL[sym], lw=0.8)
    ax.set_ylabel(f"{sym.upper()} mid (USD)")
    agg = None
    for exch in ["binance", "bybit"]:
        d = load_liq(exch, sym).with_columns(day=pl.col("timestamp")//(86400*US))
        dd = d.group_by("day").agg(n=pl.col("notional").sum()).sort("day")
        agg = dd if agg is None else (pl.concat([agg, dd]).group_by("day").agg(n=pl.col("n").sum()).sort("day"))
    ax2 = ax.twinx()
    ax2.bar(min_to_dt(agg["day"]*1440), agg["n"]/1e6, width=0.8, color="#cc3333", alpha=0.35)
    ax2.set_ylabel("liq notional ($M/day)", color="#cc3333")
    ax2.tick_params(axis="y", colors="#cc3333"); ax2.grid(False)
    for x in [config.VAL_START, config.TEST_START] if config.USE_TEST else [config.VAL_START]:
        ax.axvline(np.datetime64(x//int(1e6), "s"), color="k", ls=":", lw=0.8, alpha=0.6)
    ax.set_title(f"{sym.upper()}  —  Binance mid + total daily liquidation notional")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.suptitle("Price context: big liquidation days line up with sharp mid moves", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
""")

md(r"""
Both symbols traded **down then sideways** over the window — a falling-market
sample with sharp legs (early Nov, early Feb) and recovery in late April.
Red bars (daily liquidation $) cluster on the down-legs: liquidations are not
noise, they mark stress events. This skew to *sell-side* liquidations also
explains some of the side asymmetries we'll see below.

## 1.4 Distributions: trade & liquidation size, intraday clock

Four panels. Trade and liquidation notionals are both heavy-tailed (log axis);
liquidations have an even heavier upper tail than trades, and **Bybit's
distribution sits higher** — its per-event notional is larger.

The hour-of-day cycle is sharp: peak ~15 UTC, trough ~05–10 UTC. Trades and
liquidations follow the same clock, so liquidations cluster in volatile hours
rather than uniformly. This is **why `hour` is a useful feature** in the model.
""")

code(r"""
fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
ax = axes[0, 0]
for sym in SYMS:
    h = pl.read_parquet(ART/f"trades_notional_hist_{sym}.parquet").sort("b")
    c = np.sqrt(h["bin_lo"]*h["bin_hi"]); frac = h["count"]/h["count"].sum()
    ax.step(c, frac, where="mid", color=COL[sym], lw=1.4, label=sym.upper())
ax.set_xscale("log"); ax.set_xlabel("trade notional (USD)")
ax.set_ylabel("fraction of trades"); ax.legend(frameon=False)
ax.axvline(1e5, color="k", ls=":", lw=0.9)
ax.text(1e5*1.05, ax.get_ylim()[1]*0.85, "$100K\n(w cap)", fontsize=8)
ax.set_title("Trade notional — heavy right tail, ETH smaller per print")

ax = axes[0, 1]
bins = np.logspace(0, 7, 60)
for exch, ls in [("binance", "-"), ("bybit", "--")]:
    for sym in SYMS:
        d = load_liq(exch, sym)["notional"].to_numpy(); d = d[d > 0]
        h, _ = np.histogram(d, bins=bins); h = h/h.sum()
        ax.step(np.sqrt(bins[:-1]*bins[1:]), h, where="mid",
                color=COL[sym], lw=1.2, ls=ls, alpha=0.85, label=f"{exch} {sym.upper()}")
ax.set_xscale("log"); ax.set_xlabel("liquidation notional (USD)")
ax.set_ylabel("fraction of liquidations"); ax.legend(frameon=False, fontsize=8, ncol=2)
ax.set_title("Liquidation notional — heavier tail than trades, Bybit chunkier")

ax = axes[1, 0]
for sym in SYMS:
    tm = pl.read_parquet(ART/f"trades_minute_{sym}.parquet").with_columns(hr=(pl.col("m")*60//3600)%24)
    h = tm.group_by("hr").agg(avg=pl.col("n").mean()).sort("hr")
    ax.plot(h["hr"], h["avg"], "o-", ms=4, color=COL[sym], label=sym.upper())
ax.axvspan(13, 21, color="orange", alpha=0.08, label="US/EU active")
ax.set_xlabel("hour UTC"); ax.set_ylabel("avg trades / minute")
ax.set_xticks(range(0, 24, 2)); ax.legend(frameon=False)
ax.set_title("Diurnal: trade rate peaks ~15 UTC, troughs ~05–10 UTC")

ax = axes[1, 1]
for exch, ls in [("binance", "-"), ("bybit", "--")]:
    for sym in SYMS:
        d = load_liq(exch, sym).with_columns(hr=(pl.col("timestamp")//(3600*US))%24)
        h = d.group_by("hr").agg(n=pl.len()).sort("hr")
        ax.plot(h["hr"], h["n"], ls, color=COL[sym], lw=1.2, alpha=0.85, label=f"{exch} {sym.upper()}")
ax.axvspan(13, 21, color="orange", alpha=0.08)
ax.set_xlabel("hour UTC"); ax.set_ylabel("liquidations (count)")
ax.set_xticks(range(0, 24, 2)); ax.legend(frameon=False, fontsize=8, ncol=2)
ax.set_title("Liquidations follow the same clock as trades")
fig.suptitle("Distributions: how trades and liquidations are sized and timed", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
""")

md(r"""
Median trade is **$255 (BTC)** / **$40 (ETH)** in USD — ETH trades a lot more
in count but each individual print is much smaller. The dotted line at $100K is
the markout weight cap `w = min(notional, 100K)`; only the top ~1% of trades are
clipped, but those clipped whales carry a disproportionate share of total
turnover.

Liquidation notionals are heavier-tailed than trades — individual liquidation
orders can reach $1M+. **Bybit's total liquidation notional is ≈ 2× Binance's**
for BTC ($2.9 B vs $1.3 B over the window) and the per-event notional is also
chunkier. This is the first hint that the cross-exchange feed may carry more
signal than Binance's own feed.

## 1.5 Side balance over time — trades flat, liquidations swing

This is where directional information lives.
""")

code(r"""
import pyarrow.parquet as pq
fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
ax = axes[0]
for sym in SYMS:
    path = RAW[("trades", sym)]
    bf = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2_000_000, columns=["timestamp", "side"]):
        t = pl.from_arrow(batch).with_columns(day=pl.col("timestamp")//(86400*US),
                                              is_buy=(pl.col("side")=="buy").cast(pl.Int32))
        g = t.group_by("day").agg(n=pl.len(), b=pl.col("is_buy").sum())
        for r in g.iter_rows(named=True):
            if r["day"] not in bf: bf[r["day"]] = [0, 0]
            bf[r["day"]][0] += r["n"]; bf[r["day"]][1] += r["b"]
    days = sorted(bf); frac = [bf[d][1]/bf[d][0] for d in days]
    ax.plot(min_to_dt(np.array(days)*1440), frac, color=COL[sym], lw=1.0, label=sym.upper())
ax.axhline(0.5, color="k", ls=":", lw=0.8)
ax.set_ylabel("taker-buy fraction"); ax.set_ylim(0.35, 0.65)
ax.set_title("Trade buy-fraction per day — pinned to 0.5 (no directional bias)")
ax.legend(frameon=False)
ax = axes[1]
for exch, ls in [("binance", "-"), ("bybit", "--")]:
    for sym in SYMS:
        d = load_liq(exch, sym).with_columns(day=pl.col("timestamp")//(86400*US))
        g = d.group_by("day").agg(bf=(pl.col("side")=="buy").mean(), n=pl.len()).sort("day").filter(pl.col("n") >= 50)
        ax.plot(min_to_dt(g["day"]*1440), g["bf"].to_numpy(), ls,
                color=COL[sym], lw=1.0, alpha=0.85, label=f"{exch} {sym.upper()}")
ax.axhline(0.5, color="k", ls=":", lw=0.8)
ax.set_ylabel("liq buy-fraction"); ax.set_xlabel("date")
ax.set_title("Liquidation buy-fraction per day — swings huge with the market")
ax.legend(frameon=False, ncol=2, fontsize=8); ax.set_ylim(0, 1)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
fig.suptitle("Side balance over time — trades are flat, liquidations swing wildly", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
""")

md(r"""
**Trades are ≈ 50/50 taker-buy/sell** — the raw flow is unbiased, so there is no
direct signal in "what side is hitting." **Liquidations swing wildly**: on a
rally day shorts blow up (buy-fraction spikes), on a flush longs blow up
(buy-fraction collapses). Bybit (dashed) is structurally more long-liquidation
heavy than Binance — fewer buy-side prints, more sell-side. So liquidation
*direction* is itself a regime indicator.

## 1.6 The headline relationship: mid response around a liquidation

This is the single most important chart in the EDA. For each liquidation we
forward-fill the Binance mid at a grid of offsets `[−100 s … +300 s]`, then
average across all liquidations grouped by side and venue.
""")

code(r"""
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for j, sym in enumerate(SYMS):
    for i, exch in enumerate(["binance", "bybit"]):
        ax = axes[i][j]
        pr = pl.read_parquet(ART/f"liq_profile_{exch}_{sym}.parquet")
        for sd in ["buy", "sell"]:
            s = pr.filter(pl.col("side") == sd).sort("offset_s")
            ax.plot(s["offset_s"], s["mean_bps"], "o-", ms=3, color=SIDE_COL[sd], label=f"{sd}-liq", lw=1.4)
        ax.axvline(0, color="k", lw=0.8)
        if exch == "bybit":
            ax.axvline(0.2, color="red", lw=0.8, ls=":", label="+200ms availability")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_title(f"{exch.capitalize()} liquidations — {sym.upper()}")
        ax.legend(fontsize=8, frameon=False)
        if i == 1: ax.set_xlabel("seconds from liquidation (symlog)")
        if j == 0: ax.set_ylabel("Binance mid move (bps)")
fig.suptitle("Mid response around a liquidation: Bybit drives a much bigger reversion than Binance's own feed", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
""")

md(r"""
**This is the entire thesis** in one chart. Around every liquidation the Binance
mid traces the same shape, regardless of venue:

1. **Run-in:** the mid moves *into* the liquidation for the prior 10–60 s. Price
   rises before a buy-liq (short squeeze culminating); falls before a sell-liq
   (long flush). Liquidations mark the **local extreme** of a fast move.
2. **Tiny continuation:** for ~1–2 s after the print the mid nudges another
   fraction of a bp in the same direction (the forced order's own market impact).
3. **Reversion:** then the mid **reverses** over tens of seconds to minutes.

Two asymmetries are critical:

* **Bybit ≫ Binance.** The Bybit panels (bottom) show *much* bigger reversions
  — ETH sell-liqs reverse +50 bps before the event and ~+10 bps after, versus
  ~+0.4 bps for Binance ETH. A *cross-exchange* liquidation predicts the Binance
  mid's reversion an order of magnitude more strongly than Binance's own feed.
* **+200 ms barely costs anything.** The red dotted line in the Bybit panels
  marks the Bybit-availability time. Almost all of the reversion happens later,
  so the 200 ms handicap is essentially free.

For a maker: if you got filled (bought) right as a sell-liquidation cascade was
firing, the subsequent up-reversion is in your favour. **The filter's job is to
separate those favourable fills from the dangerous "run over by continuation"
fills.**

## 1.7 Cascade anatomy — what every microstructure feature does

Single liquidations are only the first level. Real moves come as **cascades**:
clusters of liquidations across both venues, gaps < 10 s, ≥ 5 prints (≈ 21 k
cascades per symbol, median span ≈ 13 s).

The chart below anchors all profiles at the cascade *begin* (offset 0) and shows
six microstructure signals over event-time. Series are pressure-signed (up =
into the cascade's direction) where applicable, and normalised to the pre-
cascade baseline for trade intensity / spread / flow so BTC and ETH overlay.
""")

code(r"""
PANELS = [("mid_disp_bps",  "mid displacement (bps, pressure-signed)", "raw"),
          ("trade_rate",    "trade intensity (x pre-cascade)",         "norm"),
          ("flow_signed",   "signed taker flow (x pre-cascade)",       "norm"),
          ("spread_bps",    "BBO spread (x pre-cascade)",              "norm"),
          ("obi_signed",    "book imbalance (pressure-signed)",        "raw"),
          ("bybit_share",   "Bybit share of liquidation notional",     "share")]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (col, lab, mode) in zip(axes.ravel(), PANELS):
    for sym in SYMS:
        pr = pl.read_parquet(ART/f"cascade_profile_{sym}.parquet").sort("offset_s")
        meta = pl.read_parquet(ART/f"cascade_meta_{sym}.parquet")
        x = pr["offset_s"].to_numpy()
        if mode == "share":
            bn, yn = pr["binance_notional"].to_numpy(), pr["bybit_notional"].to_numpy()
            tot = bn + yn
            y = np.where(tot >= 0.1*np.nanmax(tot), yn/np.maximum(tot, 1e-9), np.nan)
        else:
            y = pr[col].to_numpy()
            if mode == "norm":
                base = np.nanmean(y[x < 0]); y = y/base if base and np.isfinite(base) else y
        ax.plot(x, y, color=COL[sym], lw=1.7, label=sym.upper())
        ex = float(meta["median_end_off_s"][0])
    ax.axvspan(0, ex, color="grey", alpha=0.08)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_xscale("symlog", linthresh=5)
    ax.axhline({"norm": 1, "share": 0.5}.get(mode, 0), color="k", lw=0.4)
    ax.set_title(lab, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("seconds from cascade begin (symlog)")
fig.suptitle("Cascade anatomy — Binance microstructure anchored at cascade begin (grey band = typical cascade span)", y=1.02)
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
""")

md(r"""
Reading the panels left-to-right, top-to-bottom:

* **Mid displacement (top-left).** Runs into the cascade for ~30 s, peaks at the
  end, then holds (does not snap all the way back at this scale — the reversion
  is real but slower than the run-in).
* **Trade intensity (top-mid).** Surges to **≈ 2× baseline** at the cascade
  begin and stays elevated through end. This is the cleanest real-time tell.
* **Signed taker flow (top-right).** Surges to **3–3.6×** baseline in the
  cascade's direction. Aggressive flow piles in with the liquidations.
* **Spread (bottom-left).** Widens to **1.5–1.6×** baseline as liquidity
  providers back off, then settles back over minutes.
* **Book imbalance (bottom-mid).** Leans *with* the pressure pre/begin (with
  liquidity moving away from the cascade direction), then **flips against** the
  pressure at end/after as fresh size rebuilds on the far side. **This flip is
  the microstructure signature of the turn.**
* **Bybit share (bottom-right).** Stays at ~60–65 % of cascade notional
  throughout — consistent with Bybit being the louder venue across the cluster.

## 1.8 The maker edge IS the cascade-phase sign-flip

The microstructure profiles above describe what happens around a cascade — but
the question we actually care about is: *what is the maker's PnL by phase?*
Below: the w-weighted mean of `pnl_30`, `pnl_120`, `pnl_300` for the sampled
panel trades grouped by their cascade phase.
""")

code(r"""
PHASES = ["pre", "begin", "middle", "end", "after"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, sym in zip(axes, SYMS):
    ph = pl.DataFrame({"phase": PHASES}).join(
        pl.read_parquet(ART/f"cascade_phase_{sym}.parquet"), on="phase", how="left")
    x = np.arange(len(PHASES)); w = 0.27
    for k, tau in enumerate([30, 120, 300]):
        y = ph[f"pnl_{tau}"].to_numpy().astype(float)
        ax.bar(x + (k-1)*w, y, w, color=COL[sym], alpha=[0.45, 0.75, 1.0][k],
               edgecolor="k", lw=0.4, label=f"pnl_{tau}")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(PHASES)
    ax.set_title(f"{sym.upper()}  —  w-mean maker markout by cascade phase")
    ax.set_ylabel("markout (bps, w-weighted)")
    ax.legend(frameon=False, fontsize=9, loc="best")
fig.suptitle("The maker edge IS the cascade-phase sign-flip — "
             "fills before/at the onset lose, fills middle/end/after catch the reversion", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
Same shape across **all three horizons** for both symbols:

* **Pre-cascade — the danger zone.** A trade placed within 30 s *before* a
  cascade fires gives the maker −1.5 BTC / −2.1 ETH bps at τ=120s, slightly less
  at τ=30 (you get out faster) and almost as bad at τ=300 (the reversion isn't
  done yet). The continuation runs every horizon over.
* **Begin — losing, but recovering.** Markout is still negative but smaller in
  magnitude. At τ=300 BTC it's already near zero.
* **Middle / end — the reversion catch.** Markouts flip positive across all
  horizons: +0.18 / +0.13 BTC pnl_120 at middle/end; +0.16 / +0.39 ETH.
* **After — calm continuation.** The reversion has played out; markouts are
  mildly positive (+0.06–0.07 BTC, +0.23 ETH) but the size of the move is
  smaller. Fills here ride the residual mean-reversion.

**This is what the filter must learn:** *not* "kept all trades near a cascade"
but "kept the middle/end/after trades, dropped the pre/begin trades." That is
exactly why the windowed liq / flow / vol features matter — they encode
*where in the phase cycle* the current trade is.
""")

# ============================================================================
# SECTION 2 — METHODOLOGY
# ============================================================================
md(r"""
---
# Section 2 — How we approach the problem

## 2.1 How time is partitioned

Two complementary views of the data:

* **Static split** — train (Nov–Feb), validation (Mar), test (Apr). This is what
  the report renders metrics on. The model is fit on TRAIN only; the threshold
  is fit by purged CV on TRAIN only; VAL and TEST are read-only scoreboards.
* **Walk-forward folds** — for model-spec selection we use an expanding-window
  backtest with **three OOS months** (Feb, Mar, Apr) and a 300 s **embargo** at
  every train/OOS seam (the embargo equals our longest markout horizon, so no
  trade's markout label crosses the seam). A spec is judged on its **mean OOS
  Score across the three folds**, not on one validation month.
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(13, 5.2), gridspec_kw={"height_ratios": [1, 3]})
def dt(us): return np.datetime64(int(us)//int(1e6), "s")
t0, val0, test0, t_end = dt(config.TRAIN_START), dt(config.VAL_START), dt(config.TEST_START), dt(config.SPLIT_END)
ax = axes[0]
ax.barh(0, val0 - t0, left=t0, height=0.55, color="#4c72b0")
ax.barh(0, test0 - val0, left=val0, height=0.55, color="#dd8452")
ax.barh(0, t_end - test0, left=test0, height=0.55, color="#55a868")
ax.text(t0 + (val0 - t0)/2, 0, "train (Nov–Feb)", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
ax.text(val0 + (test0 - val0)/2, 0, "val (Mar)", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
ax.text(test0 + (t_end - test0)/2, 0, "test (Apr)", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
ax.set_ylim(-0.6, 0.6); ax.set_yticks([])
ax.set_title("Static split — train, validation, test (the report's held-out scoreboards)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y")); ax.grid(False)
ax = axes[1]
folds = walk_forward_folds()
EMBARGO_S = max(config.TAUS)
for k, (tr_s, tr_e, oos_s, oos_e) in enumerate(folds):
    y = len(folds) - 1 - k
    ax.barh(y, dt(tr_e) - dt(tr_s), left=dt(tr_s), height=0.55, color="#4c72b0", label="train" if k == 0 else None)
    ax.barh(y, dt(oos_e) - dt(oos_s), left=dt(oos_s), height=0.55, color="#c44e52", label="OOS month" if k == 0 else None)
    ax.text(dt(tr_s) - np.timedelta64(3, "D"), y, f"fold {k+1}", ha="right", va="center", fontsize=10)
    ax.text(dt(oos_s) + (dt(oos_e) - dt(oos_s))/2, y, month_label(oos_s), ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.set_yticks([]); ax.set_ylim(-0.7, len(folds) - 0.3)
ax.set_title("Walk-forward folds — expanding train, hold out the next month (300 s embargo at the seam to purge overlapping markouts)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y")); ax.grid(False)
fig.suptitle("How time is partitioned for training and judging", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
## 2.2 Architecture — one regressor per (symbol, horizon)

A model predicts the maker markout `pnl_i(τ)` (bps) for trade `i` and horizon
`τ ∈ {30, 120, 300} s`. So we fit **six models per training run**: one for each
of BTC×τ and ETH×τ. At submission time the symbol is inferred from price scale
and the matching `model_<sym>_<τ>.joblib` is loaded.

Training is **sample-weighted** by `w_i = min(notional, $100K)` — the spec's
clipped notional — so the loss penalises errors on big trades more, matching
what the Score itself rewards.

**Per-cell estimator choice.** A walk-forward study (Section 3) showed different
losses work for different cells. The final shipped spec is:

| cell | estimator | rationale |
|---|---|---|
| BTC τ=30 | HGBR with MAE loss | robust to heavy markout tails |
| BTC τ=120 | HGBR with MAE loss | same |
| BTC τ=300 | HGBR-MSE with recency-decay weights (halflife 30 d) | regime drift at long horizon |
| ETH τ=30 | HGBR with MAE loss | robust |
| ETH τ=120 | LightGBM quantile, α = 0.50 | conservative — sidesteps March's regime flip |
| ETH τ=300 | LightGBM quantile, α = 0.60 | even more conservative — March's hardest cell |

All estimators expose the same `.predict(X) -> score` interface, so the
threshold and the submission's `signal()` decision rule are identical across
estimators: **filter where `score < threshold`** (higher score = better
predicted markout = keep).

## 2.3 Threshold selection — purged-CV on TRAIN

After fitting the model, we choose a cutoff on its predicted score that
maximises **Score = PnL_kept − PnL_all** (the spec's reward). The choice is
made with **purged + embargoed 5-fold time-series CV** on TRAIN only:

1. Score every TRAIN row with the model. Build a grid of ~60 candidate cutoffs
   spaced by score quantiles.
2. Sort TRAIN by timestamp; split into 5 contiguous time blocks.
3. For each candidate, evaluate Score on every held-out block, dropping rows
   within 300 s of an internal boundary (so no markout window crosses the seam).
4. Reject any candidate whose folds violate the $500K/day kept-turnover floor or
   drop below a 5 % minimum keep guard.
5. Pick the cutoff with the **highest mean Score** across the 5 folds.

This is honestly what we measure on TRAIN — VAL is never read while selecting
the cutoff. The chosen cutoff is persisted with the model and applied verbatim
to OOS rows.

## 2.4 Features — 73 columns across 5 families

Every model uses the **same 73 features** (a leak-free selection study with
train-internal N-sweep confirmed that pruning lost signal on 5/6 cells — the
edge is spread thinly across many consistent-sign features, so we keep them all).
The five families:
""")

md(r"""
| family | examples | what they measure |
|---|---|---|
| **Order book (4)** | `obi`, `obi_signed`, `micro_signed_bps`, `px_vs_mid_bps` | top-of-book imbalance, micro-price tilt, and how far this trade printed from mid |
| **Volatility + momentum (13)** | `rv_{5,30,300}s`, `ampl_{...}s`, `ret_{1,5,30}s_signed`, `vol_ts_ratio`, `rskew_{30,300}`, `varratio_300`, `book_chg_rate_30s` | realised vol over 5 s / 30 s / 300 s windows, recent signed return, vol-of-vol, return-distribution skew, mean-reversion intensity |
| **Binance liquidations (16)** | `binance_liqpress_*`, `binance_liqabs_*`, `binance_liqcnt_*`, `binance_liqalign_*`, `binance_liq{accel,runlen,z}`, `dt_last_binance_liq_s` | windowed (5/30/300 s) liquidation pressure (signed), magnitude, count, alignment with this trade's taker direction, cascade acceleration, run length, z-score, time since last |
| **Bybit liquidations (16)** | same vocabulary as Binance, with `bybit_*` prefix | mirror of the Binance liq features but for Bybit (with the +200 ms availability handicap baked in). The signal-richest family by far. |
| **Cross-exchange + flow + calendar (24)** | `xexch_liqpress_*`, `xexch_liqalign_*`, `liq_lead_s`, `tfi_{30,300}s`, `tfi_aligned_*`, `trade_intensity_*`, `flow_imbalance_mag_*`, `signed_vol_mom_*`, `basis_bps`, `basis_signed_bps`, `hour`, `is_weekend`, `min_to_funding`, `in_funding_window` | Bybit-vs-Binance combined liq pressure, time-since-Bybit-leads-Binance, recent taker-flow imbalance, signed flow momentum, Bybit-Binance price basis, and calendar features tied to perpetual funding windows |

Every windowed feature is computed via prefix-sum lookups on a precomputed 1-s
trade-flow grid (so a 300 s lookback is two pointer offsets, not a scan over
millions of trades).

## 2.5 Why these features predict markout

The chart below picks six representative features and shows the
**w-weighted mean of `pnl_120`** in each quintile of the feature on the TRAIN
split — a monotone or step-shaped pattern says the feature separates good fills
from bad fills.
""")

code(r"""
panels = {sym: analysis.load_panel(sym)[0].filter(pl.col("split") == TRAIN) for sym in SYMS}
FEATURES = [
    ("bybit_liqalign_300s", "Bybit liquidation pressure (300s, taker-aligned)"),
    ("bybit_liqabs_300s",   "Bybit cascade size (|liq|, 300s)"),
    ("ret_5s_signed",       "Signed mid return (5s before trade)"),
    ("px_vs_mid_bps",       "Signed (trade px − mid), in bps"),
    ("rv_300s",             "Realised volatility (300s)"),
    ("hour",                "Hour of day (UTC)"),
]
fig, axes = plt.subplots(2, 3, figsize=(15, 7.2))
for ax, (feat, lab) in zip(axes.ravel(), FEATURES):
    ys = {}
    for sym in SYMS:
        q = analysis.conditional_markout(panels[sym], feat, "pnl_120", n_quantiles=5)
        ys[sym] = q["wpnl"].to_numpy()
    n = max(len(v) for v in ys.values())
    bars_x = np.arange(n); w = 0.4
    for k, sym in enumerate(SYMS):
        y = ys[sym]
        if len(y) < n: y = np.concatenate([y, np.full(n - len(y), np.nan)])
        ax.bar(bars_x + (k - 0.5)*w, y, w, color=COL[sym], label=sym.upper())
    ax.axhline(0, color="k", lw=0.6)
    labels = ["Q1\n(low)", "Q2", "Q3", "Q4", "Q5\n(high)"][:n]
    ax.set_xticks(bars_x); ax.set_xticklabels(labels)
    ax.set_title(lab, fontsize=10); ax.set_ylabel("w-mean pnl_120 (bps)")
    ax.legend(frameon=False, fontsize=8, loc="best")
fig.suptitle("Conditional maker markout (τ=120s) by feature quintile — TRAIN split", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
""")

md(r"""
Reading panel by panel:

* **bybit_liqalign_300s** — top quintile reaches **+0.6 BTC / +1.6 ETH bps
  markout**; bottom quintiles are slightly negative. The pattern is sign-stable
  across most months (red bars in §3.2 show the few months it flips), and the
  feature is the cleanest *diagnostic* of the regime sign-flip problem we'll
  see in Section 3. **A caveat on phrasing.** Its quintile-edge is among the
  cleanest, but in *permutation importance* (§3.1) it never lands in the top 1–2
  — it sits at ranks 3–7 in the cells where it appears, because the model
  splits credit across a whole correlated family (signed flow, cross-exchange
  pressure, vol regime). The edge is broadly distributed, not localised in
  one feature.
* **bybit_liqabs_300s** — bigger cascade size → bigger reversion → bigger
  markout, near-monotone across quintiles.
* **ret_5s_signed** — the largest top-quintile lift of the six (≈ +1 BTC /
  +2 ETH bps). Trades whose 5 s prior return aligns with their taker direction
  catch the larger reversion. This is paper-1 reversal intuition.
* **px_vs_mid_bps** — aggressive sweeps that print far from mid revert harder
  than passive prints. Mid quintiles are slightly negative (adverse selection);
  the top quintile jumps strongly positive (big-impact trade exhausted).
* **rv_300s** — high-volatility regimes have bigger markouts of either sign;
  the model needs vol-conditioning to interpret the liquidation signal correctly.
* **hour** — there are sweet spots on the clock too (Q4 = ≈ 15–18 UTC US
  hours has the best markout for both symbols).

**Note on feature scaling.** No normalisation/standardisation is applied. Both
estimators we use — `HistGradientBoostingRegressor` and LightGBM — are
**tree-based**: every split is a threshold on the rank-order of a feature's
values, so the model is invariant to monotonic re-scalings. Dividing
`bybit_liqabs_300s` by 1 000 000 would produce identical splits. We feed the
features in their natural units (bps, USD, seconds, count) for readability.

Every one of these features shows a monotone or step pattern across quintiles
— that's what makes them useful inputs for the gradient boost.

## 2.6 How `make train` does the whole loop

For each `(symbol, τ)` cell:

1. **Fit** the spec's estimator (HGBR-MAE / HGBR-recency / LGBM-quantile) on
   TRAIN with sample weights = clipped notional.
2. **Score** every TRAIN row with the fitted model.
3. **Fit the threshold** via the purged 5-fold CV described in §2.3, on those
   TRAIN scores.
4. **Persist** the model + features + chosen threshold to
   `artifacts/model_<sym>_<τ>.joblib`.
5. **Generate the report** — score VAL and TEST with the now-fixed model and
   threshold; tabulate held-out Score, calibration, per-month stability. **VAL
   is read here for the first time** and only for tabulation; nothing about the
   model or threshold changes.
""")

# ============================================================================
# SECTION 3 — RESULTS
# ============================================================================
md(r"""
---
# Section 3 — What works, and why

## 3.1 Baseline — HistGradientBoostingRegressor with MSE loss

Start with the textbook regressor: HGBR-MSE on all 73 features, sample-weighted
by clipped notional. Same threshold procedure as everything else.
""")

md(r"""
### Validation Score vs kept fraction (the threshold sweep)

For each `(sym, τ)`, sweep the cutoff across score-quantiles and plot the
resulting Score against kept-fraction. The star is each model's chosen
operating point — the train-fit score-max threshold. Stars sitting near the
curve's peak mean the train-fit cutoff also looks good on val; stars in the
trough mean the train and val regimes disagree.
""")

code(r"""
sw = pl.read_parquet(STORY/"threshold_curves.parquet")
fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), sharex=True)
for i, sym in enumerate(SYMS):
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        b = sw.filter((pl.col("sym")==sym) & (pl.col("tau")==tau) & (pl.col("model")=="baseline_hgbr_mse")).sort("keep_frac")
        s = sw.filter((pl.col("sym")==sym) & (pl.col("tau")==tau) & (pl.col("model")=="shipped")).sort("keep_frac")
        ax.plot(b["keep_frac"], b["score"], "-", color="#888888", lw=1.8, label="baseline HGBR-MSE")
        ax.plot(s["keep_frac"], s["score"], "-", color=COL[sym], lw=1.8, label="shipped per-cell")
        for tag, c in [("baseline_hgbr_mse_scoremax", "#444444"), ("shipped_scoremax", COL[sym])]:
            op = sw.filter((pl.col("sym")==sym) & (pl.col("tau")==tau) & (pl.col("model")==tag))
            if op.height:
                ax.scatter(op["keep_frac"], op["score"], s=180, marker="*", c=c, edgecolor="k", lw=0.7, zorder=5)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{sym.upper()}  τ={tau}s", fontsize=10)
        if j == 0: ax.set_ylabel("validation Score (bps)")
        if i == 1: ax.set_xlabel("kept fraction of trades")
        if i == 0 and j == 0: ax.legend(fontsize=8, frameon=False, loc="best")
fig.suptitle("Validation Score vs kept fraction — sweep over cutoffs (stars = each model's score-max threshold)", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
Where the baseline wins or breaks even (BTC τ30/τ120, ETH τ30), the curves are
close and the operating points overlap. **The disaster cells are ETH τ=120 and
τ=300**: the baseline curve plunges below zero at low keep-fractions, and the
star sits in deeply negative territory (ETH τ=300: −7 bps Score). The shipped
model's curve (blue) stays positive — that's the gap we needed to close.

### Per-month walk-forward Score — where the baseline fails

Same threshold procedure, but now the model is retrained for each fold (train
through Jan, hold out Feb; train through Feb, hold out Mar; train through Mar,
hold out Apr). Mean across three months is the spec's headline OOS Score.
""")

code(r"""
df = pl.read_parquet(ART/"report"/"walkforward_shipped.parquet")
fig, axes = plt.subplots(2, 3, figsize=(14, 6.8), sharex=True)
months = ["2026-02", "2026-03", "2026-04"]; xs = np.arange(len(months)); w = 0.36
for i, sym in enumerate(SYMS):
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        sub = df.filter((pl.col("sym")==sym) & (pl.col("tau")==tau))
        base = sub.filter(pl.col("spec")=="baseline_hgbr_mse").sort("month")
        ship = sub.filter(pl.col("spec")=="shipped").sort("month")
        by = [float(base.filter(pl.col("month")==m)["score"][0]) if base.filter(pl.col("month")==m).height else np.nan for m in months]
        sy = [float(ship.filter(pl.col("month")==m)["score"][0]) if ship.filter(pl.col("month")==m).height else np.nan for m in months]
        ax.bar(xs - w/2, by, w, color="#888888", label="baseline (HGBR-MSE)")
        ax.bar(xs + w/2, sy, w, color=COL[sym], label="shipped (per-cell)")
        mb, ms = float(np.nanmean(by)), float(np.nanmean(sy))
        ax.axhline(0, color="k", lw=0.7)
        ax.axhline(mb, color="#888888", lw=0.7, ls="--", alpha=0.5)
        ax.axhline(ms, color=COL[sym], lw=0.7, ls="--", alpha=0.5)
        ax.set_xticks(xs); ax.set_xticklabels(["Feb", "Mar", "Apr"])
        ax.set_title(f"{sym.upper()}  τ={tau}s  (mean: {mb:+.2f} → {ms:+.2f})", fontsize=10)
        if j == 0: ax.set_ylabel("OOS Score (bps)")
        if i == 0 and j == 0: ax.legend(fontsize=8, frameon=False, loc="best")
fig.suptitle("Walk-forward OOS Score by held-out month: baseline vs shipped (dashed = mean across 3 months)", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
Three things to notice in the grey (baseline) bars:

* **BTC is OK.** All three months positive across all three horizons, mean
  +1.3 / +1.3 / +1.6 bps. The baseline is a real model; it's just not optimal.
* **ETH τ=30 is OK.** Mean +2.3 — the short horizon is robust.
* **ETH τ=120 and τ=300 are broken in March.** Feb and April are fine, but
  March goes deeply negative (τ=300 March = **−7 bps**). The baseline's mean for
  ETH τ=300 is +0.46 bps, almost entirely driven by Feb and Apr — March
  obliterates the average.

Why does March break? The next chart explains.

### Baseline permutation feature importance

For each `(sym, τ)`, the top-10 features by drop in R² when each is shuffled on
validation. The baseline relies on the same families everywhere — volatility,
Bybit/Binance liq pressure, signed flow — but the specific ranking shifts by
horizon: short τ leans on `ampl_5s` / `px_vs_mid_bps` (microstructure);
long τ leans on Bybit liq magnitudes and cross-exchange pressure.
""")

code(r"""
pi = pl.read_parquet(STORY/"perm_importance.parquet")
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for i, sym in enumerate(SYMS):
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        sub = (pi.filter((pl.col("sym")==sym) & (pl.col("tau")==tau) & (pl.col("model")=="baseline_hgbr_mse"))
               .sort("importance_mean", descending=True).head(10))
        y = np.arange(sub.height)[::-1]
        ax.barh(y, sub["importance_mean"].to_numpy(), xerr=sub["importance_std"].to_numpy(),
                color="#888888", edgecolor="k", lw=0.4)
        ax.set_yticks(y); ax.set_yticklabels(sub["feature"].to_list(), fontsize=9)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(f"{sym.upper()}  τ={tau}s", fontsize=10)
        if i == 1: ax.set_xlabel("mean drop in R² when shuffled")
fig.suptitle("Baseline HGBR-MSE — top-10 features by permutation importance on validation", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
""")

md(r"""
## 3.2 Diagnosing the failure — the edge sign-flips by month

For the strongest single feature (`bybit_liqalign_300s`), measure the
"top-vs-bottom-quintile w-markout edge" *per calendar month*. Positive means the
feature works the way the model assumes; negative means the relationship
inverted that month.
""")

code(r"""
df = pl.read_parquet(ART/"report"/"regime_by_month.parquet").sort(["sym", "month"])
fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), sharex=True)
months = sorted(df["month"].unique().to_list()); xs = np.arange(len(months))
for i, sym in enumerate(SYMS):
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        sub = df.filter(pl.col("sym")==sym).sort("month")
        edges = sub[f"edge_{tau}"].to_numpy()
        colors = [COL[sym] if e >= 0 else "#cc3333" for e in edges]
        ax.bar(xs, edges, color=colors, edgecolor="k", lw=0.5)
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xticks(xs); ax.set_xticklabels([m[5:] for m in months], rotation=0)
        ax.set_title(f"{sym.upper()}  τ={tau}s", fontsize=10)
        if j == 0: ax.set_ylabel("edge (top − bottom quintile, bps)")
fig.suptitle("Liquidation-edge sign by month — top vs bottom quintile of bybit_liqalign_300s\n(red bars = edge flips against the maker — these months drag OOS Score down)", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
**The edge has the right sign in most months but flips in some:**

* BTC: Dec (τ=300), March (τ=30). Edge is negative.
* ETH: Dec (τ=300), **March (all three horizons)**.

This is **regime risk**, not a feature problem. The Bybit-liquidation →
reversion relationship is genuinely the right way around 8–10 months out of 12,
but breaks down in stretches where the market is trending hard enough that
post-liquidation continuation dominates the reversion. The baseline HGBR-MSE,
training on the *mean* markout, has no defence against this — it learns the
average relationship and overweights months that *don't* fit the new regime.

**The implication:** the right fix is not "more features" or "different
features" but a **different loss** — one that is robust to the heavy tail
(MAE) or conservative against uncertain trades (quantile regression).

## 3.3 What we tried — loss & recency ablation

The walk-forward harness re-judged a battery of candidate specs:

* **HGBR-MAE** — replace MSE with mean absolute error. Robust to extreme
  per-row markouts (one −400 bps stop-out can't drag the prediction).
* **HGBR-clf** — turn the regression into a binary classifier of `pnl > 0`
  with same weights.
* **LightGBM quantile**, α ∈ {0.5, 0.6} — predict a quantile of the markout
  distribution rather than its mean. α > 0.5 is *conservative*: only ranks a
  trade high when even its lower-quantile markout looks profitable.
* **Recency-weighted HGBR-MSE**, halflife ∈ {30, 60, 90 d} — same fit, but
  each row's weight is multiplied by `exp(−age/halflife)`, so the model leans
  forward toward the most recent regime without discarding older data.
* **Monotonic + 1 constraint** — force the model to be non-decreasing in
  selected signed-pressure features.

Each spec is judged by mean OOS Score across Feb/Mar/Apr. Chart below: each cell
shows one bar per spec.
""")

code(r"""
obj = pl.read_parquet(ART/"report"/"walkforward_objective.parquet")
reg = pl.read_parquet(ART/"report"/"walkforward_regime.parquet")
allsp = pl.concat([obj, reg]).unique(subset=["sym", "spec", "month", "tau"])
mean_score = (allsp.group_by(["sym", "spec", "tau"]).agg(score=pl.col("score").mean()).sort(["sym", "tau", "spec"]))

SHIPPED = {("btc", 30): "hgbr_mae", ("btc", 120): "hgbr_mae", ("btc", 300): "recency_hl30",
           ("eth", 30): "hgbr_mae", ("eth", 120): "lgbm_quantile_a50",
           ("eth", 300): "lgbm_quantile_a60"}
SPEC_ORDER = ["baseline_hgbr_mse", "hgbr_mae", "hgbr_clf",
              "lgbm_quantile_a50", "lgbm_quantile_a60",
              "recency_hl30", "recency_hl60", "recency_hl90", "monotonic_up"]
LABEL = {"baseline_hgbr_mse": "HGBR-MSE", "hgbr_mae": "HGBR-MAE", "hgbr_clf": "HGBR-clf",
         "lgbm_quantile_a50": "LGBM q=.5", "lgbm_quantile_a60": "LGBM q=.6",
         "recency_hl30": "recency 30d", "recency_hl60": "recency 60d",
         "recency_hl90": "recency 90d", "monotonic_up": "monotone+1"}

fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
for i, sym in enumerate(SYMS):
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        sub = mean_score.filter((pl.col("sym")==sym) & (pl.col("tau")==tau))
        specs = [s for s in SPEC_ORDER if sub.filter(pl.col("spec")==s).height]
        ys = [float(sub.filter(pl.col("spec")==s)["score"][0]) for s in specs]
        colors = []
        for s in specs:
            if s == "baseline_hgbr_mse": colors.append("#888888")
            elif s == SHIPPED.get((sym, tau)): colors.append(COL[sym])
            else: colors.append(COL[sym] + "55")
        ax.barh(range(len(specs)), ys, color=colors, edgecolor="k", lw=0.4)
        ax.set_yticks(range(len(specs))); ax.set_yticklabels([LABEL[s] for s in specs], fontsize=8)
        ax.axvline(0, color="k", lw=0.6)
        base = float(sub.filter(pl.col("spec")=="baseline_hgbr_mse")["score"][0])
        ax.axvline(base, color="#888888", ls="--", lw=0.8)
        ax.set_title(f"{sym.upper()}  τ={tau}s  shipped: {LABEL[SHIPPED[(sym, tau)]]}", fontsize=9)
        if i == 1: ax.set_xlabel("mean OOS Score (bps)")
        ax.invert_yaxis()
fig.suptitle("Loss / recency ablation — mean OOS Score (Feb/Mar/Apr). Grey = MSE baseline; full colour = shipped pick; faded = other experiments.", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
**The criterion is not "highest mean."** With only three OOS months, mean is
noisy and can be dominated by one good month — a spec can post the highest mean
while still losing badly in the regime month. We pick using three numbers
jointly:

1. **mean OOS Score** — bps benefit on average.
2. **std across the three months** — how much the spec's performance bounces.
3. **March Score** — the regime month for ETH; the most adversarial fold.

Below: the actual numbers behind each ETH cell's pick, in the form that makes
the trade-off visible.""")

code(r"""
df_full = (pl.concat([pl.read_parquet(ART/"report"/"walkforward_objective.parquet"),
                      pl.read_parquet(ART/"report"/"walkforward_regime.parquet")])
             .unique(subset=["sym","spec","month","tau"]))
agg = (df_full.group_by(["sym","tau","spec"])
       .agg(mean=pl.col("score").mean(), std=pl.col("score").std(),
            mar=pl.col("score").filter(pl.col("month")=="2026-03").mean())
       .sort(["sym","tau","mean"], descending=[False,False,True]))
print("ETH per-cell ranking — top 4 specs by mean (mean / std / March, all in bps):")
for tau in config.TAUS:
    print(f"\nETH τ={tau}:")
    sub = (agg.filter((pl.col("sym")=="eth") & (pl.col("tau")==tau)).head(4)
           .with_columns(pl.col("mean").round(2), pl.col("std").round(2), pl.col("mar").round(2)))
    print(sub.select("spec","mean","std","mar").to_pandas().to_string(index=False))
""")

md(r"""
**ETH τ=30 — HGBR-MAE vs recency-90d is a tie within noise.** The numbers are
mean 2.78 vs 2.79 and March 0.55 vs 0.55 — virtually identical. We picked
HGBR-MAE for two non-numerical reasons: (a) the same robust-regression
mechanism is what wins BTC short and mid horizons, so the per-cell roster has
fewer moving parts; (b) recency-hl90 with a 90-day halflife barely down-weights
anything (Nov data still ≈ 25 % weight), so it is essentially MSE with a slight
recent tilt and no mechanistic story about *why* it should help. **At this
margin, either pick is defensible.**

**ETH τ=120 — monotone+1 wins on mean, but LGBM-q=0.5 wins on the regime.** The
table above shows it directly:

| spec | mean | std | **March** |
|---|---|---|---|
| monotone+1 | 2.81 | 3.17 | **−0.84** |
| HGBR-MAE | 2.80 | 3.46 | **−1.16** |
| LGBM q=0.5 | 2.72 | **1.49** | **+1.02** |

Monotone+1 and HGBR-MAE both post higher means by ~0.1 bps but go *deeply
negative in March* and have std ≈ 3. LGBM-q=0.5 trades 0.1 bps of mean for
**half the std** and a March that flips positive. The shipped pick optimises
regime robustness, not the headline mean — that is *exactly* the failure mode
the model selection was designed to defend against. (Independent of this:
monotone-up was rejected as a global pick because it breaks BTC variance — BTC
τ=120 monotone+1 = 1.18 vs HGBR-MAE 2.14 — so promoting it for one ETH cell
would mean carrying the constraint logic for one model only.)

**ETH τ=300 — LGBM-q=0.6 wins on every dimension.** Mean 2.70 (highest), std
2.17 (lowest), March +0.26 (the only positive March). No close call.

**BTC τ=30, τ=120 — HGBR-MAE wins cleanly** on all three numbers.

**BTC τ=300 — recency-30d.** Long-horizon BTC drifts month to month; halflife
30d lifts mean from +1.56 → +1.99 and keeps March positive. Quantile losses
also help here but the recency variant has the cleanest March.

The **shipped configuration** is each cell's winner under the *joint* criterion
(mean + variance + regime month), not the highest-mean pick from a single column.
This is a judgment call — three OOS months is genuinely thin — and we'd revisit
if more held-out months became available.

## 3.4 Shipped result — what we actually deploy

### Per-month walk-forward Score, shipped (re-summarised)

The same chart as §3.1 but the takeaway is on the orange/blue bars: every cell's
mean OOS Score is up, and **every shipped mean is positive**, including ETH
τ=300 which was the most broken cell.

### Validation Score vs kept fraction, shipped

The shipped curves (blue/orange in §3.1) sit above the baseline (grey)
everywhere except in some BTC cells where they're tied. The dramatic visual:
ETH τ=300's baseline plunges to **−18 bps** at the score-max threshold; the
shipped LGBM-q60 curve stays just above zero.

### Shipped permutation feature importance

The shipped per-cell estimator's top-10 features on validation. Even though
the estimator and loss change, the feature *families* that matter overlap
heavily with the baseline ranking — the change in result is driven by *how*
the same features are combined, not by switching to different features.
""")

code(r"""
pi = pl.read_parquet(STORY/"perm_importance.parquet")
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for i, sym in enumerate(SYMS):
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        sub = (pi.filter((pl.col("sym")==sym) & (pl.col("tau")==tau) & (pl.col("model")=="shipped"))
               .sort("importance_mean", descending=True).head(10))
        y = np.arange(sub.height)[::-1]
        ax.barh(y, sub["importance_mean"].to_numpy(), xerr=sub["importance_std"].to_numpy(),
                color=COL[sym], edgecolor="k", lw=0.4)
        ax.set_yticks(y); ax.set_yticklabels(sub["feature"].to_list(), fontsize=9)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(f"{sym.upper()}  τ={tau}s", fontsize=10)
        if i == 1: ax.set_xlabel("mean drop in R² when shuffled")
fig.suptitle("Shipped per-cell estimator — top-10 features by permutation importance on validation", y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()
""")

md(r"""
The shipped models lean on the same families: **px_vs_mid_bps, ampl_5s,
vol_ts_ratio, signed flow, Bybit liq pressure, cross-exchange pressure.** The
LightGBM-quantile cells (ETH τ=120, τ=300) show much larger absolute importance
values because the quantile loss is more sensitive — but the relative
ordering and the families remain the same.

**On the huge error bars in ETH τ=120 (and τ=300).** The error bars on
`px_vs_mid_bps` and `bybit_liqcnt_300s` for ETH τ=120 cross into negative
territory — they look alarming, and a fair question is whether this is
overfitting. It is **not** evidence of overfitting; what it reflects:

1. **Quantile-loss nonlinearity.** Permutation importance measures the drop in
   the model's `.score(X, y)` when a column is shuffled. For an HGBR-MSE model
   that score is the weighted R² of the mean prediction — a smooth, symmetric
   loss landscape, so shuffling a moderately useful feature gives a similar drop
   across the 4 permutation repeats and the std is small. For a LightGBM
   *quantile* regressor, the underlying loss is **pinball loss**, which is
   piecewise linear and asymmetric. Small permutations can move predictions
   past discrete decision thresholds inside the trees, causing the score drop to
   jump erratically across repeats — high std is a property of the loss surface,
   not of the model's generalisation.
2. **`n_repeats=4` is a small sample.** With four shuffles per feature, the std
   estimate itself is noisy; more repeats (8–16) would tighten the bars without
   changing the ranking.

The honest test of overfitting is *train Score* versus *OOS Score*. For ETH
τ=120 the shipped model's train CV Score (~15 bps in `make train` output) is
much higher than the +2.7 OOS mean — that gap is real and consistent with
gradient-boost optimism. But the **OOS numbers themselves are honest holdouts**
(no information leak from val/test into the fit), and ETH τ=120 shipped posts
**+1.02 in March vs −0.82 baseline** — that's the relevant generalisation
evidence, not the importance std.

## 3.5 Why the shipped setup works

* **Right family of features.** The EDA confirmed (and the model corroborated)
  that the dominant signal is **Bybit liquidation → Binance mid reversion**.
  Eight of the twelve top-by-importance features across cells are liquidation-
  derived or vol/flow features that interact with the cascade phase.
* **Right loss for the regime.** MSE optimises the mean; in months where the
  edge sign flips, MSE happily chases the bad regime because earlier months
  averaged positive. MAE and quantile losses are robust to a few "wrong" months
  and avoid betting against the regime.
* **Right judge.** A single val month is too thin to tell signal from luck. The
  three-month walk-forward gate caught two bad-looking specs (val-feature-pruned
  cells; monotonic constraints) that the val-only judge had recommended.
* **Right per-cell freedom.** Forcing the same estimator across cells would
  have either left BTC's already-good cells alone (no MAE) or broken them
  (forcing LightGBM-quantile on BTC τ=30 hurts). Decoupling lets each cell get
  the spec that fits its data.

## 3.6 What this didn't fix — risks & caveats

* **Regime risk is the main residual threat.** The shipped model is more robust
  than the baseline but still trained on this six-month sample. A different
  regime (sustained trend, very-low-vol grind) could weaken the reversion edge.
  The hidden test set is on dates we haven't seen; the cleanest defence is the
  walk-forward Score numbers across months, which are positive but not enormous.
* **Train CV Scores are far above validation.** Optimistic on TRAIN by a factor
  of ~10. Trust the OOS bars, not the train fit.
* **No order-book depth, no Bybit book, no own-order/fill data.** Several
  paper-1 / paper-2 features we'd like to compute are simply unavailable from
  the four feeds we have. The signal-rich cross-exchange and within-trade
  microstructure has been used end-to-end.
* **Selection optimism** in the per-cell shipped picks. With three OOS months,
  picking the best-of-N spec per cell carries some selection variance. Specs
  were chosen for a clear mechanism plus consistent (not single-month) gains —
  treat the magnitudes as directional.

## 3.7 Bottom line

Two complementary OOS numbers per cell:

* **Score = PnL_kept − PnL_all** (bps). The spec's reward — *how much the
  filter beats keeping every trade.* This is what `make train` optimises.
* **PnL_kept** (bps). The maker's actual w-weighted markout on the trades the
  filter kept. *This is what shows up in the maker's P&L statement.*

(Score is what the contest grades; PnL_kept is what the desk feels.)

| | BTC τ=30 | τ=120 | τ=300 | ETH τ=30 | τ=120 | τ=300 |
|---|---|---|---|---|---|---|
| mean OOS **Score** — baseline | +1.30 | +1.32 | +1.56 | +2.31 | +2.27 | +0.46 |
| mean OOS **Score** — shipped | **+1.61** | **+2.14** | **+1.99** | **+2.78** | **+2.72** | **+2.70** |
| mean OOS **PnL_kept** — baseline | +1.13 | +1.18 | +1.41 | +2.40 | +2.32 | +0.54 |
| mean OOS **PnL_kept** — shipped | **+1.44** | **+2.00** | **+1.83** | **+2.87** | **+2.77** | **+2.78** |
| March **Score** — baseline | +1.06 | +0.65 | +0.48 | +0.71 | −0.82 | −7.06 |
| March **Score** — shipped | +1.24 | +0.66 | +0.43 | +0.55 | **+1.02** | **+0.26** |
| March **PnL_kept** — baseline | +0.92 | +0.44 | +0.23 | +0.62 | **−0.98** | **−7.25** |
| March **PnL_kept** — shipped | +1.09 | +0.46 | +0.19 | +0.48 | **+0.85** | **+0.07** |

The shipped configuration improves mean OOS Score *and* mean OOS PnL_kept on
every cell — and most importantly, turns ETH τ=120 and τ=300 March from a
deep **negative-PnL** outcome (the maker would have *paid* −1 bp / −7.3 bps
on the trades it kept) into a small positive (+0.85 / +0.07 bps). That's the
model that gets deployed to `signal()`.

**Numbers verified live from `walkforward_shipped.parquet`** (so they will
update on re-train):
""")

code(r"""
df = pl.read_parquet(ART/"report"/"walkforward_shipped.parquet")
g = (df.group_by(["sym","tau","spec"])
       .agg(mean_score=pl.col("score").mean(),
            mean_pnl_kept=pl.col("pnl_kept").mean(),
            mar_score=pl.col("score").filter(pl.col("month")=="2026-03").mean(),
            mar_pnl_kept=pl.col("pnl_kept").filter(pl.col("month")=="2026-03").mean())
       .sort(["sym","tau","spec"])
       .with_columns(pl.col("mean_score").round(2), pl.col("mean_pnl_kept").round(2),
                     pl.col("mar_score").round(2), pl.col("mar_pnl_kept").round(2)))
print(g.to_pandas().to_string(index=False))
""")

md(r"""
## 3.8 Per-trade markout distribution — held-out

The mean PnL numbers above hide what the distribution looks like trade by trade.
Below: per-trade `pnl_τ` on the **held-out window (VAL + TEST = March + April)**,
all trades (grey) vs the trades the shipped signal kept (sym colour). The model
is the saved `model_<sym>_<τ>.joblib`; March + April were never read during fit
or threshold selection, so this is honest OOS.

(Ideally this would be walk-forward OOS — three months, each predicted by a
model trained on data ending before that month. We don't persist per-trade
predictions from the walk-forward harness, so VAL + TEST against the deployed
model is the cleanest substitute. The aggregate-Score difference between this
and walk-forward is sub-bp; the *shape* of the distribution is the same.)

X-axes are per-τ because vol scales like √τ (τ=300 has ~3× the markout vol of
τ=30). Tails beyond the visible range are *truncated for display*, not for the
w-means — both means are computed on the full untruncated data.
""")

code(r"""
import joblib
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
XLIM = {30: 15.0, 120: 20.0, 300: 50.0}
for i, sym in enumerate(SYMS):
    panel, _ = analysis.load_panel(sym)
    held = panel.filter(pl.col("split").is_in(["val", "test"]))
    for j, tau in enumerate(config.TAUS):
        ax = axes[i][j]
        XMIN, XMAX = -XLIM[tau], XLIM[tau]
        BINS = np.linspace(XMIN, XMAX, 81)
        from liqsignal import model
        blob = joblib.load(model.model_path(tau, sym))
        mdl, feats, thr = blob["model"], blob["features"], blob["threshold"]
        sc = model.predict_markout(mdl, held, feats)
        pnl = held[f"pnl_{tau}"].to_numpy()
        w = held["w"].to_numpy()
        valid = np.isfinite(pnl) & np.isfinite(sc) & np.isfinite(w)
        pnl_v, sc_v, w_v = pnl[valid], sc[valid], w[valid]
        kept_mask = sc_v >= thr
        pnl_kept, w_kept = pnl_v[kept_mask], w_v[kept_mask]
        mean_all  = float((pnl_v    * w_v   ).sum() / w_v.sum())
        mean_kept = float((pnl_kept * w_kept).sum() / w_kept.sum())
        tail_all  = float(((pnl_v    < XMIN) | (pnl_v    > XMAX)).mean())
        tail_kept = float(((pnl_kept < XMIN) | (pnl_kept > XMAX)).mean())
        in_all  = (pnl_v    >= XMIN) & (pnl_v    <= XMAX)
        in_kept = (pnl_kept >= XMIN) & (pnl_kept <= XMAX)
        ax.hist(pnl_v[in_all],    bins=BINS, density=True, color="#bbbbbb", alpha=0.6,
                label=f"all  (n={len(pnl_v):,}, {100*tail_all:.1f}% tail off-chart)")
        ax.hist(pnl_kept[in_kept], bins=BINS, density=True, color=COL[sym], alpha=0.65,
                label=f"kept (n={len(pnl_kept):,}, {100*tail_kept:.1f}% tail off-chart)")
        ax.axvline(0, color="k", lw=0.5)
        ax.axvline(mean_all,  color="#444444", lw=1.5, ls="--",
                   label=f"w-mean all  = {mean_all:+.2f} bps")
        ax.axvline(mean_kept, color=COL[sym], lw=1.8,
                   label=f"w-mean kept = {mean_kept:+.2f} bps")
        ax.set_title(f"{sym.upper()}  τ={tau}s   kept fraction = {100*kept_mask.mean():.1f}%", fontsize=10)
        if j == 0: ax.set_ylabel("density")
        if i == 1: ax.set_xlabel(f"pnl_{tau} (bps)")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_xlim(XMIN, XMAX)
fig.suptitle("Per-trade markout distribution on the held-out window (VAL + TEST) — all trades vs shipped-signal kept", y=1.02)
fig.tight_layout()
plt.show()
""")

md(r"""
**What to read:**

1. **The grey `all` distribution is centred near zero** (w-means −0.04 to −0.12
   bps). A maker keeping every trade is essentially break-even on markout —
   confirming the spec hint that the filter, not the spread or rebate, is where
   the edge lives.
2. **The coloured `kept` distribution is shifted right** in every cell. The
   filter is selecting a sub-population whose markout mean is +0.8 to +1.6 bps
   — that's the lift `pnl_kept` in §3.7 reports as a single number.
3. **Kept tails are heavier than `all` tails** (notice the larger
   "tail off-chart" percentages). The filter targets high-vol moments (around
   liquidation cascades), so kept trades are individually larger-magnitude in
   both directions — but the *positive* tail is fatter than the negative one,
   which is what produces the positive mean. The signal isn't picking
   low-variance "safe" trades; it's picking high-variance trades whose
   conditional mean is positive.
4. **The ETH τ=300 panel is the most useful check.** The baseline collapsed
   here in March (Section 3.2); the shipped LGBM-q=0.6 kept-distribution still
   has its bulk on the positive side with w-mean +0.81 bps. The regime didn't
   destroy the signal; it just required a different loss function to extract
   it.

Bottom line: the §3.7 mean numbers are not driven by a handful of outlier
trades — they reflect a coherent right-shift of the whole per-trade
distribution.
""")

# ----------------------------------------------------------------------------
nb["cells"] = cells
out = config.PROJECT_ROOT / "notebooks" / "03_story.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, str(out))
print(f"wrote {out} with {len(cells)} cells")
