"""
make_lab_tables.py: writes the LaTeX rows of the sensitivity table (Table IX) and the two-forecaster panel table
(Table VIII) from the result files, so no number in them is typed by hand.

    python make_lab_tables.py   -> results_lab/T_sensitivity_rows.tex, results_lab/T_panel2_rows.tex
Inputs: results_lab/{main,panel}_summary.csv (calibration_lab.py), results_panel/panel_summary[_garch].csv and
        panel_inference[_garch].csv (evaluate_panel.py --backend gbm / garch).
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

S1 = pd.read_csv("results_panel/panel_summary.csv").set_index("method")
S2 = pd.read_csv("results_panel/panel_summary_garch.csv").set_index("method")
I1 = pd.read_csv("results_panel/panel_inference.csv"); I1 = I1[I1.scope == "all"].set_index("baseline")
I2 = pd.read_csv("results_panel/panel_inference_garch.csv"); I2 = I2[I2.scope == "all"].set_index("baseline")
NM = [("Raw band", "Raw band"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("Vol-norm. CQR", "Vol-normalised CQR"),
      ("Width-norm. CQR", "Width-normalised CQR"), ("\\textbf{Regime (ours)}", "Regime CQR (ours)")]
pl = []
for lab, k in NM:
    a, b = S1.loc[k], S2.loc[k]
    c1 = f"{int(I1.loc[k, 'ours_closer'])}/{int(I1.loc[k, 'ours_closer_q5'])}" if k in I1.index else "--"
    c2 = f"{int(I2.loc[k, 'ours_closer'])}/{int(I2.loc[k, 'ours_closer_q5'])}" if k in I2.index else "--"
    bold = (lambda x: f"\\textbf{{{x:.2f}}}") if "ours" in k else (lambda x: f"{x:.2f}")
    pl.append(f"{lab} & {bold(a.reg_gap_pp)} & {bold(a.q5_gap_pp)} & {int(a.kupiec_rej_regimes)} & {a.iscore:.4f} & {c1} & "
              f"{bold(b.reg_gap_pp)} & {bold(b.q5_gap_pp)} & {int(b.kupiec_rej_regimes)} & {b.iscore:.4f} & {c2} \\\\")
open("results_lab/T_panel2_rows.tex", "w").write("\n".join(pl) + "\n")
print("written results_lab/T_sensitivity_rows.tex and results_lab/T_panel2_rows.tex")
