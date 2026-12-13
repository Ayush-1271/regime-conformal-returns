"""
run_holdout.py: out-of-time evaluation with a FROZEN model.

Same walk-forward as run_experiment.py (retrain every 126 days) up to --cutoff. After the cutoff the forecaster and the
regime cut-offs are never refitted again; only the conformal buffers and ACI state keep updating as 5-day outcomes
resolve, exactly as a deployed system would run. Forecasts after the cutoff therefore use no model information
from after the cutoff. (This is a replay on stored data, not a live feed.)

    python run_holdout.py --target IN --backend gbm --cache
Outputs: results_holdout/<target>_<backend>/predictions.csv   (full walk-forward; rows after the cutoff are the holdout)
"""
import argparse, os, time
import pandas as pd
from data_pipeline import build_frame, download, SYMBOLS
from engine import OnlineSystem, BACKENDS
from evaluate import attach_truth

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="IN", choices=["IN", "US"])
ap.add_argument("--backend", default="gbm", choices=BACKENDS)
ap.add_argument("--cutoff", default="2026-06-30")
ap.add_argument("--wf_start", default="2012-01-01")
ap.add_argument("--retrain_every", type=int, default=126)
ap.add_argument("--cache", action="store_true")
a = ap.parse_args()
H, ALPHA = 5, 0.2
fr = {k: download(SYMBOLS[k], start="2007-10-01", cache=a.cache) for k in ("IN", "US")}
t, o = ("IN", "US") if a.target == "IN" else ("US", "IN")
df = build_frame(fr[t], fr[o], same_day_ok=(a.target == "US"), horizon=H, keep_unlabeled=True)
n, t0 = len(df), int(df.index.searchsorted(pd.Timestamp(a.wf_start)))
cut = pd.Timestamp(a.cutoff)
sysm = OnlineSystem(a.backend, h=H, alpha=ALPHA, retrain_every=a.retrain_every)
tic, frozen = time.time(), False
for i in range(t0, n):
    if not frozen and df.index[i] > cut:
        sysm.retrain_every, frozen = 10 ** 9, True
        print(f"frozen at {df.index[i].date()}: last refit {df.index[sysm.last_retrain].date()}", flush=True)
    sysm.step(df, i)
    if (i - t0) % 500 == 0:
        print(f"  {i - t0}/{n - t0} retrains={sysm.n_retrains} {time.time() - tic:.0f}s", flush=True)
rec = attach_truth(sysm.records(), df)
rec["last_refit"] = [str(df.index[sysm.last_retrain].date())] * len(rec)
out = f"results_holdout/{a.target}_{a.backend}"
os.makedirs(out, exist_ok=True)
rec.to_csv(f"{out}/predictions.csv")
print(f"retrains={sysm.n_retrains}; saved {out}")
