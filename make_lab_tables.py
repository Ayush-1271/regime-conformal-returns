"""
make_lab_tables.py: writes the LaTeX rows of the sensitivity table (Table IX) and the three-forecaster panel table
(Table VIII, GBM/GARCH-t/LSTM) from the result files, so no number in them is typed by hand.

    python make_lab_tables.py   -> results_lab/T_sensitivity_rows.tex, results_lab/T_panel2_rows.tex
Inputs: results_lab/{main,panel}_summary.csv (calibration_lab.py), results_panel/panel_summary[_garch|_lstm].csv and
        panel_inference[_garch|_lstm].csv (evaluate_panel.py --backend gbm / garch / lstm).
"""
import pandas as pd

M = pd.read_csv("results_lab/main_summary.csv", index_col=0)
P = pd.read_csv("results_lab/panel_summary.csv", index_col=0)
ORDER = [("Global CQR (post hoc)", "Global CQR"), ("\\textbf{Regime (base)}", "Regime base (K3,RV20,m750,n60)"),
         ("$K=2$ regimes", "Ablation K=2"), ("$K=4$ regimes", "Ablation K=4"), ("$K=5$ regimes", "Ablation K=5"),
         ("Window $m=250$", "Ablation m=250"), ("Window $m=500$", "Ablation m=500"),
         ("Window $m=1000$", "Ablation m=1000"), ("Window $m=1500$", "Ablation m=1500"),
         ("Fallback $n_{\\min}=30$", "Ablation min_n=30"), ("Fallback $n_{\\min}=120$", "Ablation min_n=120"),
         ("Proxy RV$_{10}$", "Ablation proxy=rv10"), ("Proxy RV$_{60}$", "Ablation proxy=rv60"),
         ("Proxy EWMA", "Ablation proxy=ewma"), ("E1 shrinkage ($k=30$)", "E1 shrink k=30"),
         ("E2 regime-ACI ($\\gamma=0.005$)", "E2 regime-ACI g=0.005"), ("E3 shock-aware label", "E3 shock-aware (max RV20,RV5)")]
lines = []
for lab, k in ORDER:
    a, b = M.loc[k], P.loc[k]
    lines.append(f"{lab} & {a.reg_gap_pp:.2f} & {a.q5_gap_pp:.2f} & {a.iscore:.4f} & "
                 f"{b.reg_gap_pp:.2f} & {b.q5_gap_pp:.2f} & {b.iscore:.4f} \\\\")
    if k in ("Regime base (K3,RV20,m750,n60)", "Ablation proxy=ewma"):
        lines.append("\\midrule")
open("results_lab/T_sensitivity_rows.tex", "w").write("\n".join(lines) + "\n")

# Table VIII: one block of rows per panel forecaster (stacked, single column)
NM = [("Raw band", "Raw band"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("Vol-norm. CQR", "Vol-normalised CQR"),
      ("Width-norm. CQR", "Width-normalised CQR"), ("\\textbf{Regime (ours)}", "Regime CQR (ours)")]
pl = []
for backend, title in (("gbm", "GBM"), ("garch", "GARCH-$t$"), ("lstm", "LSTM")):
    sfx = "" if backend == "gbm" else f"_{backend}"
    S = pd.read_csv(f"results_panel/panel_summary{sfx}.csv").set_index("method")
    I = pd.read_csv(f"results_panel/panel_inference{sfx}.csv"); I = I[I.scope == "all"].set_index("baseline")
    if pl:
        pl.append("\\midrule")
    pl.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\")
    for lab, k in NM:
        a = S.loc[k]
        c = f"{int(I.loc[k, 'ours_closer'])}/{int(I.loc[k, 'ours_closer_q5'])}" if k in I.index else "--"
        f2 = (lambda x: f"\\textbf{{{x:.2f}}}") if "ours" in k else (lambda x: f"{x:.2f}")
        pl.append(f"{lab} & {f2(a.reg_gap_pp)} & {f2(a.q5_gap_pp)} & {int(a.kupiec_rej_regimes)} & {a.iscore:.4f} & {c} \\\\")
open("results_lab/T_panel2_rows.tex", "w").write("\n".join(pl) + "\n")
print("written results_lab/T_sensitivity_rows.tex and results_lab/T_panel2_rows.tex")
