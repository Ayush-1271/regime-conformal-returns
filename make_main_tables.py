"""
make_main_tables.py: LaTeX rows of Tables I-V of the paper from the result files (no hand-typed numbers).

    python make_main_tables.py    -> results_lab/T_main_rows.tex (one block per table, marked by '% TABLE <label>')
Inputs: paper_assets/tables/T1..T3 (make_paper_assets.py), results_baseline/summary.csv (schmitt_baseline.py),
        results_extra/summary.csv (extra_baselines.py).
"""
import pandas as pd

f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"
bold = lambda s, on: f"\\textbf{{{s}}}" if on else s
blocks = {}

# Table I: pooled backtests
T1 = pd.read_csv("paper_assets/tables/T1_overall_quality.csv").set_index("Method")
rows = []
for lab, k in [("Raw quantile band", "Raw"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("Regime CQR (static)", "Regime (static)"),
               ("\\textbf{Regime CQR (ours)}", "Regime (online)"), ("Regime$\\times$coupling", "Regime x coupling"),
               ("Global CQR, re-seeded", "Global CQR (re-seeded)"), ("Regime CQR, re-seeded", "Regime (re-seeded)")]:
    r = T1.loc[k]
    rows.append(f"{lab} & {f3(r['Coverage'])} & {int(r.iloc[2])} & {int(r.iloc[3])} & {int(r.iloc[4])} \\\\")
    if k == "Regime x coupling":
        rows.append("\\midrule")
blocks["tab:chr"] = rows

# Table II: coverage by regime
T2 = pd.read_csv("paper_assets/tables/T2_coverage_by_regime.csv")
rows = []
for lab, k in [("Raw", "Raw"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("Regime (static)", "Regime (static)"),
               ("Regime (ours)", "Regime (online)"), ("Regime $\\times$ coupling", "Regime x coupling"),
               ("Global CQR, re-seeded", "Global CQR (re-seeded)"), ("Regime, re-seeded", "Regime (re-seeded)")]:
    a = T2[(T2.Market == "IN") & (T2.Method == k)].iloc[0]; b = T2[(T2.Market == "US") & (T2.Method == k)].iloc[0]
    al = T2[(T2.Market == "ALL") & (T2.Method == k)].iloc[0]
    on = k == "Regime (online)"
    cells = [f3(a["Cov Low"]), f3(a["Cov Med"]), f3(a["Cov High"]), f3(b["Cov Low"]), f3(b["Cov Med"]), f3(b["Cov High"]),
             f2(al["Mean gap (pp)"]), al["Kupiec rej."]]
    rows.append(" & ".join([bold(lab, on)] + [bold(c, on) for c in cells]) + " \\\\")
    if k == "Regime x coupling":
        rows.append("\\midrule")
blocks["tab:regime"] = rows

# Table III: per forecaster, global vs regime (rolling) vs regime re-seeded
T3 = pd.read_csv("paper_assets/tables/T3_per_model.csv")
P = {}
import glob, os, numpy as np
REG = ["Low", "Med", "High"]
for f in sorted(glob.glob("results/*_*/predictions.csv")):
    run = os.path.basename(os.path.dirname(f)); D = pd.read_csv(f).dropna(subset=["y"])
    m = (D.y < D.regime_online_reseed_lo) | (D.y > D.regime_online_reseed_hi)
    P[run] = 100 * np.mean([abs(1 - m[D.vol_regime == r].mean() - 0.8) for r in REG])
key = {"GBM": "gbm", "GARCH-t": "garch", "LSTM": "lstm", "CNN-Transformer": "torch", "Ensemble (GBM+GARCH)": "ensemble_light", "Ensemble (4 models)": "ensemble"}
rows = []
for lab in ["GBM", "GARCH-t", "LSTM", "CNN-Transformer", "Ensemble (GBM+GARCH)", "Ensemble (4 models)"]:
    c = []
    for mk in ("IN", "US"):
        r = T3[(T3.Market == mk) & (T3.Model == lab)].iloc[0]
        c += [f2(r["Gap global (pp)"]), f2(r["Gap regime (pp)"]), f2(P[f"{mk}_{key[lab]}"])]
    short = {"GARCH-t": "GARCH-$t$", "Ensemble (GBM+GARCH)": "Ens. (GBM+GARCH)", "Ensemble (4 models)": "Ens. (4 models)"}.get(lab, lab)
    rows.append(f"{short} & " + " & ".join(c) + " \\\\")
blocks["tab:model"] = rows

# Table IV: calibrators on the test period (results_baseline)
B = pd.read_csv("results_baseline/summary.csv").set_index("method")
rows = []
for lab, k in [("SWC", "SWC"), ("TWC", "TWC"), ("RWC (paper tuning)", "RWC_orig"), ("RWC (regime-tuned)", "RWC_regtuned"),
               ("Global CQR", "GlobalCQR(engine)"), ("ACI", "ACI(engine)"), ("\\textbf{Regime (ours)}", "REG_ours")]:
    r = B.loc[k]; kup = int(r.kupiec_rej_Low + r.kupiec_rej_Med + r.kupiec_rej_High); on = k == "REG_ours"
    cells = [f2(r.reg_mae_pp), f2(r.reg_maxdev_pp), f2(r.q5_mae_pp), f2(r.q5_maxdev_pp), str(kup), f2(r.width_vs_REG_ours)]
    rows.append(f"{lab} & " + " & ".join(bold(c, on) for c in cells) + " \\\\")
blocks["tab:base"] = rows

# Table V: scale-normalised baselines and interval score (results_extra)
E = pd.read_csv("results_extra/summary.csv").set_index("method")
rows = []
for lab, k in [("Raw band", "Raw band"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("RWC (reg.-tuned)", "RWC (regime-tuned)"),
               ("Vol-norm. CQR", "Vol-normalised CQR"), ("Width-norm. CQR", "Width-normalised CQR"), ("\\textbf{Regime (ours)}", "Regime CQR (ours)")]:
    r = E.loc[k]; on = k == "Regime CQR (ours)"
    cells = [bold(f2(r.reg_mae_pp), on), bold(f2(r.q5_mae_pp), on), bold(str(int(r.kupiec_rej_cells)), on), f4(r.interval_score), f4(r.avg_width)]
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
blocks["tab:norm"] = rows

with open("results_lab/T_main_rows.tex", "w") as fh:
    for k, v in blocks.items():
        fh.write(f"% TABLE {k}\n" + "\n".join(v) + "\n")
print(open("results_lab/T_main_rows.tex").read())
