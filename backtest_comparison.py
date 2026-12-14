"""
backtest_comparison.py: paired comparison of the Christoffersen independence statistic (clustering of misses)
between regime-stratified and global CQR calibration, on each series' pooled non-overlapping sequence.

Panel: from results_panel/per_series[_garch|_lstm].csv (p-values of evaluate_panel.py, turned back into LR
statistics with the chi-square(1) quantile). Main study: recomputed from results/*/predictions.csv.
Two-sided Wilcoxon signed-rank test on the paired LR differences; binomial tail of the rejection counts under the
null of independence (5% per series).

    python backtest_comparison.py      -> results_extra/backtest_comparison.md
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import chi2, wilcoxon, binom
from evaluate import christoffersen

ALPHA, H = 0.2, 5
out = ["# Clustering of misses: regime-stratified vs global CQR (Christoffersen independence)\n"]


def report(tag, lr_o, lr_g):
    d = lr_o - lr_g
    p = wilcoxon(d, alternative="two-sided").pvalue if np.any(d != 0) else 1.0
    n = len(d); ro, rg = int((chi2.sf(lr_o, 1) < .05).sum()), int((chi2.sf(lr_g, 1) < .05).sum())
    out.append(f"- {tag}: n={n}; rejections at 5% ours {ro}, global {rg} (P(X>={max(ro, rg)}) under the null = "
               f"{binom.sf(max(ro, rg) - 1, n, .05):.3f}); mean LR ours {lr_o.mean():.2f}, global {lr_g.mean():.2f}; "
               f"ours larger in {int((d > 0).sum())}/{n}; two-sided Wilcoxon p = {p:.2f}")


for bk, name in (("", "GBM"), ("_garch", "GARCH-t"), ("_lstm", "LSTM")):
    f = f"results_panel/per_series{bk}.csv"
    if not os.path.exists(f):
        continue
    P = pd.read_csv(f)
    o = P[P.method == "Regime CQR (ours)"].set_index("series").chr_ind_p
    g = P[P.method == "Global CQR"].set_index("series").chr_ind_p.loc[o.index]
    report(f"panel, {name}", chi2.isf(o.clip(lower=1e-300).values, 1), chi2.isf(g.clip(lower=1e-300).values, 1))

lo, lg = [], []
for f in sorted(glob.glob("results/*_*/predictions.csv")):
    D = pd.read_csv(f).dropna(subset=["y"]).iloc[::H]
    for c, L in (("regime_online", lo), ("global_online", lg)):
        m = ((D.y < D[c + "_lo"]) | (D.y > D[c + "_hi"])).astype(int).values
        L.append(christoffersen(m, ALPHA)[0])
report("main study, 12 runs", np.array(lo), np.array(lg))
os.makedirs("results_extra", exist_ok=True)
open("results_extra/backtest_comparison.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
