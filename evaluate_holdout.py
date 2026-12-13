"""evaluate_holdout.py: scores the frozen-model rows (date > cutoff) of results_holdout/*/predictions.csv.
Also checks that rows before the cutoff equal the main walk-forward in results/, and compares with the
continually-retrained version over the same dates.   python evaluate_holdout.py [--cutoff 2026-06-30]"""
import argparse, glob, os
import numpy as np, pandas as pd
from evaluate import kupiec
ap = argparse.ArgumentParser(); ap.add_argument("--cutoff", default="2026-06-30"); a = ap.parse_args()
M = [("Raw band", "raw"), ("Global CQR", "global_online"), ("ACI", "aci"), ("Regime (online)", "regime_online")]
rows = []
for f in sorted(glob.glob("results_holdout/*/predictions.csv")):
    run = f.split(os.sep)[-2]
    h = pd.read_csv(f, parse_dates=["date"]).dropna(subset=["y"])
    mp = f"results/{run}/predictions.csv"
    w = pd.read_csv(mp, parse_dates=["date"]).dropna(subset=["y"]) if os.path.exists(mp) else None
    pre = h[h.date <= a.cutoff]
    same = None
    if w is not None:
        w0 = w[w.date <= a.cutoff]
        mm = pre.merge(w0, on="date", suffixes=("_h", "_w"))
        same = bool(len(pre) == len(w0) == len(mm) and (mm.q10_h - mm.q10_w).abs().max() < 1e-4)   # optimiser noise ~1e-6
    t = h[h.date > a.cutoff].reset_index(drop=True)
    r = {"run": run, "n": len(t), "nonov": len(t.iloc[::5]), "pre_cutoff_identical_to_main": same, "last_refit": h.last_refit.iloc[0]}
    for name, c in M:
        lo, hi = t[c + "_lo"], t[c + "_hi"]; mis = ((t.y < lo) | (t.y > hi)).astype(int)
        r[name + "|cov"] = 1 - mis.mean(); r[name + "|gap"] = abs(1 - mis.mean() - .8) * 100
        r[name + "|kup_p"] = kupiec(mis.iloc[::5].values, .2)[1]
        r[name + "|is"] = ((hi - lo) + 10 * np.maximum(lo - t.y, 0) + 10 * np.maximum(t.y - hi, 0)).mean()
        r[name + "|w"] = (hi - lo).mean()
    if w is not None:
        tw = w[w.date > a.cutoff]
        lo, hi = tw["regime_online_lo"], tw["regime_online_hi"]
        r["Regime retrained|cov"] = 1 - ((tw.y < lo) | (tw.y > hi)).mean()
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv("results_holdout/holdout_summary.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(R[["run", "n", "nonov", "last_refit", "pre_cutoff_identical_to_main"]])
for mk in ("IN", "US"):
    s = R[R.run.str.startswith(mk)]
    print(mk, {n: round(s[n + "|cov"].mean(), 3) for n, _ in M}, "retrained regime:", round(s["Regime retrained|cov"].mean(), 3))
print("mean |gap| pp:", {n: round(R[n + "|gap"].mean(), 2) for n, _ in M})
print("mean interval score:", {n: round(R[n + "|is"].mean(), 4) for n, _ in M})
print("Kupiec rejections (5%) of", len(R), ":", {n: int((R[n + "|kup_p"] < .05).sum()) for n, _ in M})
print("regime closer than global in", int((R["Regime (online)|gap"] < R["Global CQR|gap"]).sum()), "of", len(R))
