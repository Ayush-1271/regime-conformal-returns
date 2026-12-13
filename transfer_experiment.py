"""
transfer_experiment.py: does regime-conditioned conformal calibration TRANSFER between India and the US?

It re-uses the frozen walk-forward predictions in results/<MKT>_<model>/predictions.csv (no retraining), so it is
fast and exactly reproducible. For each model and each TARGET market (the other one is the SOURCE) it builds
intervals  [q10 - Q*w, q90 + Q*w]  with w = q90 - q10 (width-normalised scores, so India and US volatility
scales are comparable) and five ways of choosing Q, all using only scores whose 5-day outcome was already known:

  own_global     target's own past scores, pooled over regimes
  own_regime     target's own past scores, same regime               <- the method from the main experiment
  src_global     SOURCE market's past scores, pooled                 \\ pure transfer: target uses none
  src_regime     SOURCE market's past scores, same regime label      /  of its own calibration history
  pooled_regime  own + source scores, same regime

Regime labels come in two flavours:
  relative : each market's own volatility terciles (what the main experiment used)
  absolute_fixed     : ONE common set of rv20 cut-offs fitted on pooled pre-evaluation data (2008-2011), so "High"
                       means the same volatility level in both markets (needs data/raw parquet files)
  absolute_expanding : common cut-offs recomputed each day from pooled rv20 history up to that day (no look-ahead);
                       keeps regimes balanced over time

    python transfer_experiment.py                      # uses ./results and ./data/raw
    python transfer_experiment.py --results results --models ensemble_light garch
Outputs: results_transfer/ (CSV tables, summary.md, coverage_by_method.png)
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from engine import cq
from evaluate import kupiec

ALPHA, H, LAG_DAYS, WIN, MIN_N, BURN = 0.2, 5, 7, 750, 60, 250
METHODS = ["own_global", "own_regime", "src_global", "src_regime", "pooled_regime"]
REGIMES = ["Low", "Med", "High"]


# ---------------------------------------------------------------- loading
def load_preds(results, mkt, model):
    p = pd.read_csv(f"{results}/{mkt}_{model}/predictions.csv", parse_dates=["date"])
    p = p.dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
    p["w"] = (p["q90"] - p["q10"]).clip(lower=1e-9)
    p["s"] = np.maximum(p["q10"] - p["y"], p["y"] - p["q90"]) / p["w"]
    p["regime_rel"] = p["vol_regime"]
    return p


def absolute_labels(wf_start="2012-01-03"):
    """Common rv20 terciles from pooled pre-evaluation data. Returns {mkt: Series(date -> label)} or None."""
    try:
        from data_pipeline import build_frame, download, SYMBOLS
        fr = {k: download(SYMBOLS[k], cache=True) for k in ("IN", "US")}
        df = {"IN": build_frame(fr["IN"], fr["US"], False, keep_unlabeled=True),
              "US": build_frame(fr["US"], fr["IN"], True, keep_unlabeled=True)}
    except Exception as e:
        print(f"[absolute labels skipped: {e}]")
        return None
    pre = pd.concat([d.loc[:pd.Timestamp(wf_start) - pd.Timedelta(days=1), "rv20"] for d in df.values()])
    c1, c2 = pre.quantile([1 / 3, 2 / 3]).values
    print(f"absolute_fixed rv20 cut-offs (pooled pre-{wf_start}): {c1:.3f}, {c2:.3f}")
    lab = lambda s: pd.cut(s, [-np.inf, c1, c2, np.inf], labels=REGIMES).astype(str)
    fixed = {k: lab(d["rv20"]) for k, d in df.items()}
    # expanding version: at each date the common cut-offs are the pooled rv20 terciles of data up to that date
    # (no look-ahead; keeps the regimes balanced over time instead of being fixed by the 2008-11 crisis era)
    pooled = pd.concat([d["rv20"] for d in df.values()]).sort_index()
    q1 = pooled.expanding(min_periods=500).quantile(1 / 3).groupby(level=0).last()
    q2 = pooled.expanding(min_periods=500).quantile(2 / 3).groupby(level=0).last()
    def lab_exp(s):
        a, b = q1.reindex(s.index, method="ffill"), q2.reindex(s.index, method="ffill")
        out = pd.Series("Med", index=s.index)
        out[s <= a] = "Low"; out[s > b] = "High"
        return out.where(a.notna())
    return {"absolute_fixed": fixed, "absolute_expanding": {k: lab_exp(d["rv20"]) for k, d in df.items()}}


# ---------------------------------------------------------------- core
def run_target(tgt, src, regcol):
    """Intervals for every row of `tgt` under the five calibration schemes. Uses only already-resolved scores."""
    lag = pd.Timedelta(days=LAG_DAYS)
    av_t = (tgt["date"] + lag).values.astype("datetime64[ns]")
    av_s = (src["date"] + lag).values.astype("datetime64[ns]")
    st, rt = tgt["s"].values, tgt[regcol].values
    ss, rs = src["s"].values, src[regcol].values
    out = []
    for i in range(len(tgt)):
        d = tgt["date"].values[i]
        e_t = np.searchsorted(av_t, d, side="right")
        e_s = np.searchsorted(av_s, d, side="right")
        if e_t < BURN or e_s < BURN:
            continue
        a, b = max(0, e_t - WIN), max(0, e_s - WIN)
        s_own, r_own, s_src, r_src = st[a:e_t], rt[a:e_t], ss[b:e_s], rs[b:e_s]
        r = rt[i]
        own_r = s_own[r_own == r]; src_r = s_src[r_src == r]
        Q = {"own_global": cq(s_own, ALPHA),
             "own_regime": cq(own_r if len(own_r) >= MIN_N else s_own, ALPHA),
             "src_global": cq(s_src, ALPHA),
             "src_regime": cq(src_r if len(src_r) >= MIN_N else s_src, ALPHA)}
        pr = np.concatenate([own_r, src_r])
        Q["pooled_regime"] = cq(pr if len(pr) >= MIN_N else np.concatenate([s_own, s_src]), ALPHA)
        w, q10, q90 = tgt["w"].values[i], tgt["q10"].values[i], tgt["q90"].values[i]
        row = {"date": d, "regime": r, "y": tgt["y"].values[i]}
        for m, q in Q.items():
            row[f"{m}_lo"], row[f"{m}_hi"] = q10 - q * w, q90 + q * w
        out.append(row)
    return pd.DataFrame(out)


def evaluate(rec, model, label, target):
    rows = []
    no = rec.iloc[::H]                                    # non-overlapping subset for the Kupiec test
    for m in METHODS:
        viol = ((rec["y"] < rec[f"{m}_lo"]) | (rec["y"] > rec[f"{m}_hi"])).values
        vno = ((no["y"] < no[f"{m}_lo"]) | (no["y"] > no[f"{m}_hi"])).values
        width = (rec[f"{m}_hi"] - rec[f"{m}_lo"]).values
        for reg in REGIMES:
            k, kn = (rec["regime"] == reg).values, (no["regime"] == reg).values
            if k.sum() < 30:
                continue
            rows.append({"model": model, "label": label, "target": target, "method": m, "regime": reg,
                         "n": int(k.sum()), "coverage": 1 - viol[k].mean(), "width": width[k].mean(),
                         "n_nonoverlap": int(kn.sum()),
                         "kupiec_p": kupiec(vno[kn].astype(int), ALPHA)[1] if kn.sum() else np.nan})
    return pd.DataFrame(rows)


def summarize(E):
    E = E.copy()
    E["absdev"] = (E["coverage"] - (1 - ALPHA)).abs()
    E["rej"] = E["kupiec_p"] < 0.05
    g = E.groupby(["label", "target", "method"])
    S = pd.DataFrame({"mean_abs_dev_pp": g["absdev"].mean() * 100,
                      "worst_regime_dev_pp": E.groupby(["label", "target", "method", "model"])["absdev"].max()
                                              .groupby(["label", "target", "method"]).mean() * 100,
                      "High_cov": E[E.regime == "High"].groupby(["label", "target", "method"])["coverage"].mean(),
                      "Low_cov": E[E.regime == "Low"].groupby(["label", "target", "method"])["coverage"].mean(),
                      "kupiec_rej": g["rej"].sum(), "cells": g["rej"].count(),
                      "avg_width": g["width"].mean()})
    base = S.xs("own_regime", level="method")["avg_width"]
    S["width_vs_own_regime"] = [S.loc[i, "avg_width"] / base.loc[(i[0], i[1])] for i in S.index]
    return S.reset_index()


def plot(E, outdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = sorted(E["label"].unique()); tg = ["IN", "US"]
    fig, axes = plt.subplots(len(tg), len(labels), figsize=(5.6 * len(labels), 7), squeeze=False)
    for i, t in enumerate(tg):
        for j, lb in enumerate(labels):
            ax = axes[i][j]; d = E[(E.target == t) & (E.label == lb)]
            for k, m in enumerate(METHODS):
                v = d[d.method == m].groupby("regime")["coverage"].mean().reindex(REGIMES)
                ax.bar(np.arange(3) + (k - 2) * 0.16, v.values, 0.16, label=m)
            ax.axhline(1 - ALPHA, color="k", ls="--", lw=1); ax.set_ylim(0.55, 0.95)
            ax.set_xticks(range(3)); ax.set_xticklabels([f"{r} vol" for r in REGIMES])
            ax.set_title(f"Target {t} | {lb} regime labels", fontsize=10)
            if i == 0 and j == 0: ax.legend(fontsize=7)
    fig.suptitle("Coverage by regime: own vs. transferred calibration (mean over models)")
    fig.tight_layout(); fig.savefig(f"{outdir}/coverage_by_method.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default="results_transfer")
    a = ap.parse_args()
    models = a.models or sorted({os.path.basename(p).split("_", 1)[1] for p in glob.glob(f"{a.results}/IN_*")
                                 if os.path.isdir(f"{a.results}/US_{os.path.basename(p).split('_', 1)[1]}")
                                 and not os.path.basename(p).startswith("IN_synthetic")})
    print("models:", models)
    os.makedirs(a.out, exist_ok=True)
    absl = absolute_labels()
    modes = [("relative", "regime_rel")] + ([(k, f"regime_{k}") for k in absl] if absl else [])
    allE = []
    for model in models:
        P = {m: load_preds(a.results, m, model) for m in ("IN", "US")}
        if absl:
            for m in P:
                for k in absl:
                    P[m][f"regime_{k}"] = P[m]["date"].map(absl[k][m]).fillna("Med")
        for label, col in modes:
            for tgt, src in (("IN", "US"), ("US", "IN")):
                rec = run_target(P[tgt], P[src], col)
                if len(rec) == 0:
                    continue
                allE.append(evaluate(rec, model, label, tgt))
        print(f"  done {model}", flush=True)
    E = pd.concat(allE); E.to_csv(f"{a.out}/per_cell.csv", index=False)
    S = summarize(E); S.to_csv(f"{a.out}/summary.csv", index=False)
    plot(E, a.out)
    pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print("\n=== Transfer summary (mean over models; target market | regime labels | calibration source) ===")
    print(S.drop(columns=["avg_width"]).to_string(index=False))
    with open(f"{a.out}/summary.md", "w") as f:
        f.write("# Cross-market transfer of regime-conditioned conformal calibration\n\n" + S.to_markdown(index=False))
    print(f"\nSaved to {a.out}/")
