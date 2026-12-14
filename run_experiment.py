"""
run_experiment.py: walk-forward experiment (the model keeps retraining + recalibrating as time moves on).

    python run_experiment.py --synthetic --backend gbm          # smoke test, no network
    python run_experiment.py --target IN --backend gbm          # real data, India target (run locally)
    python run_experiment.py --target US --backend torch        # CNN+Transformer
Outputs go to results/<target>_<backend>/ (CSV tables, PNG plots, summary.md, the latest forecast card in card.txt).
"""
import argparse, os, time
import pandas as pd
from data_pipeline import build_frame, download, synthetic, SYMBOLS
from engine import OnlineSystem, BACKENDS
from evaluate import attach_truth, summarize, direction_table, make_plots, stress_table

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="IN", choices=["IN", "US"])
ap.add_argument("--backend", default="gbm", choices=BACKENDS)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--start", default="2007-10-01", help="first date of downloaded history (NSEI starts 2007-09)")
ap.add_argument("--wf_start", default="2012-01-01", help="walk-forward evaluation begins here (ignored for --synthetic)")
ap.add_argument("--cache", action="store_true", help="reuse data/raw parquet (frozen snapshot) instead of re-downloading")
ap.add_argument("--retrain_every", type=int, default=63, help="days between refits; use 126 for a first pass with --backend ensemble")
ap.add_argument("--test_frac", type=float, default=0.35, help="fraction of history used as walk-forward period")
a = ap.parse_args()
H, ALPHA = 5, 0.2

if a.synthetic:
    fr = synthetic()
else:
    fr = {k: download(SYMBOLS[k], start=a.start, cache=a.cache) for k in ("IN", "US")}
t, o = ("IN", "US") if a.target == "IN" else ("US", "IN")
df = build_frame(fr[t], fr[o], same_day_ok=(a.target == "US"), horizon=H, keep_unlabeled=True)
n = len(df)
t0 = int(n * (1 - a.test_frac)) if a.synthetic else int(df.index.searchsorted(pd.Timestamp(a.wf_start)))
print(f"{a.target}: {n} rows ({df.index[0].date()} -> {df.index[-1].date()}); walk-forward from {df.index[t0].date()}")

sysm = OnlineSystem(a.backend, h=H, alpha=ALPHA, retrain_every=a.retrain_every)
tic = time.time()
for i in range(t0, n):                      # time only moves forward: prediction at i uses data <= i
    sysm.step(df, i)
    if (i - t0) % 250 == 0:
        print(f"  step {i - t0}/{n - t0}  retrains={sysm.n_retrains}  elapsed={time.time() - tic:.0f}s", flush=True)
print(f"retrains: {sysm.n_retrains}")

allrec = sysm.records()
rec = attach_truth(allrec, df)
tab, per_reg = summarize(rec, H, ALPHA)
dirt = direction_table(rec)
out = f"results/{'synthetic' if a.synthetic else a.target}_{a.backend}"
os.makedirs(out, exist_ok=True)
tab.to_csv(f"{out}/overall.csv", index=False); per_reg.to_csv(f"{out}/per_regime.csv", index=False)
dirt.to_csv(f"{out}/direction.csv", index=False); rec.to_csv(f"{out}/predictions.csv")
make_plots(rec, out, H, ALPHA, title=f"({a.target}, {a.backend})")
stress = stress_table(rec, a.target); stress.to_csv(f"{out}/stress_windows.csv", index=False)
allrec[~allrec.index.isin(rec.index)].to_csv(f"{out}/latest_forecasts.csv")   # forecasts whose outcome is not known yet
card = sysm.card(sysm.store[sysm.last_t])
with open(f"{out}/card.txt", "w") as f:
    f.write(card + "\n")

pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.3f}")
print("\n=== Overall interval quality (80% target; tests on non-overlapping 5-day samples) ===")
print(tab.drop(columns=["target"]).to_string(index=False))
print("\n=== Coverage by volatility regime ===")
print(per_reg.pivot(index="method", columns="regime", values="coverage").to_string())
print("\n=== Kupiec p-values by regime (p<0.05 => coverage rejected) ===")
print(per_reg.pivot(index="method", columns="regime", values="kupiec_p").to_string())
print("\n=== Directional accuracy: always-call vs. only-when-interval-excludes-zero ===")
print(dirt.to_string(index=False))
if len(stress):
    print("\n=== Named stress / bull windows (descriptive) ===")
    print(stress.drop(columns=["start", "end"]).to_string(index=False))
wcols = [c for c in rec.columns if c.startswith("w_")]
if wcols:
    print("\n=== Average ensemble weight by regime (who the ensemble trusted, and where) ===")
    print(rec.groupby("vol_regime")[wcols].mean().to_string())
print("\n" + card)
with open(f"{out}/summary.md", "w") as f:
    f.write(f"# Results: {a.target}, backend={a.backend}\n\n## Overall\n{tab.to_markdown(index=False)}\n\n"
            f"## Per regime\n{per_reg.to_markdown(index=False)}\n\n## Direction\n{dirt.to_markdown(index=False)}\n")
print(f"\nSaved to {out}/")
