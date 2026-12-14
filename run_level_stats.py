"""
run_level_stats.py: run-level comparison of the main experiment (Section V-A, "Run-level analysis").
For each of the 12 runs: mean over the three regimes of |coverage - 0.8| (engine intervals, whole period).
Paired differences vs global CQR and ACI: wins, mean, percentile bootstrap over runs (10,000 reps, seed 0),
one-sided Wilcoxon signed-rank and sign tests; per-market gains; width ratios; direction-gate rates.

    python run_level_stats.py      -> results_extra/run_level_stats.md
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

REG = ["Low", "Med", "High"]


def gap(P, c):
    mis = (P.y < P[c + "_lo"]) | (P.y > P[c + "_hi"])
    return 100 * np.mean([abs(1 - mis[P.vol_regime == r].mean() - 0.8) for r in REG])


rows = []
for f in sorted(glob.glob("results/*_*/predictions.csv")):
    run = os.path.basename(os.path.dirname(f))
    P = pd.read_csv(f).dropna(subset=["y"])
    rows.append({"run": run, "regime": gap(P, "regime_online"), "global": gap(P, "global_online"), "aci": gap(P, "aci"),
                 "w_regime": (P.regime_online_hi - P.regime_online_lo).mean(),
                 "w_global": (P.global_online_hi - P.global_online_lo).mean()})
D = pd.DataFrame(rows).set_index("run")
rng = np.random.default_rng(0)
out = ["# Run-level statistics (12 runs, whole walk-forward period)\n"]
for b in ("global", "aci"):
    d = (D[b] - D["regime"]).values
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append(f"- vs {b}: regime closer in {int((d > 0).sum())}/{len(d)} runs; mean reduction {d.mean():.3f} pp; "
               f"bootstrap 95% interval {lo:.2f} to {hi:.2f}; Wilcoxon p = {wilcoxon(d, alternative='greater').pvalue:.5f}; "
               f"sign test p = {binomtest(int((d > 0).sum()), len(d), 0.5, alternative='greater').pvalue:.4f}")
    for m in ("IN", "US"):
        k = D.index.str.startswith(m)
        out.append(f"    - {m}: mean reduction {d[k].mean():.3f} pp, regime closer in {int((d[k] > 0).sum())}/{int(k.sum())}")
r = D.w_regime / D.w_global
out.append(f"- width: pooled {D.w_regime.mean():.4f} vs {D.w_global.mean():.4f} (ratio {D.w_regime.mean() / D.w_global.mean():.4f}); "
           f"per-run ratio mean {r.mean():.4f}, max {r.max():.4f}")
# direction gate (Section III-E): share of days on which the gate is open and on which a trend call is made
out.append("\n# Direction gate (share of forecast days, per run)")
G = []
for f in sorted(glob.glob("results/*_*/predictions.csv")):
    P = pd.read_csv(f).dropna(subset=["y"])
    open_ = P.dir_skill.astype(str) == "True"
    strong = open_ & ((P.regime_online_lo > 0) | (P.regime_online_hi < 0))
    weak = open_ & ~strong & ((P.p_up >= 0.6) | (P.p_up <= 0.4))
    G.append({"run": os.path.basename(os.path.dirname(f)), "open": open_.mean(), "call": (strong | weak).mean(), "strong": int(strong.sum())})
G = pd.DataFrame(G)
for _, g in G.iterrows():
    out.append(f"- {g.run}: gate open {100 * g.open:.1f}%, trend call {100 * g.call:.1f}%, strong calls {g.strong}")
out.append(f"- gate open: max {100 * G.open.max():.1f}%, never open in {int((G.open == 0).sum())} runs; "
           f"trend call: {100 * G.call.min():.1f}% to {100 * G.call.max():.1f}%; strong calls in total: {int(G.strong.sum())}")
os.makedirs("results_extra", exist_ok=True)
open("results_extra/run_level_stats.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
