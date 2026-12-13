"""
verify_paper.py: checks the numbers printed in paper.tex against the result files.

Each check recomputes a value from the saved results (or reads it from a generated table) and asserts that the
exact formatted string appears in paper.tex. Tables are parsed row by row. Exit code 1 if any check fails.

    python verify_paper.py            (run from the project folder after all result scripts)
"""
import glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

TEX = open("paper.tex", encoding="utf-8").read()
FLAT = re.sub(r"\s+", " ", TEX)
FAILS, N = [], [0]
REG = ["Low", "Med", "High"]


def has(desc, s):
    N[0] += 1
    if re.sub(r"\s+", " ", s) not in FLAT:
        FAILS.append(f"[text] {desc}: expected '{s}'")


def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def f4(x): return f"{x:.4f}"


def table_rows(label):
    i = TEX.index(r"\label{%s}" % label)
    a = TEX.index(r"\midrule", i); b = TEX.index(r"\bottomrule", a)
    rows = {}
    for line in TEX[a:b].split("\n"):
        if "&" not in line or r"\multicolumn" in line:
            continue
        cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).replace("\\\\", "").strip() for c in line.split("&")]
        rows[cells[0]] = cells[1:]
    return rows


def near(desc, d, lo, hi, window=80):
    """value d followed within `window` characters by '(lo to hi)', optionally prefixed by an interval label."""
    N[0] += 1
    fmt = lambda x: (f"$-{abs(x):.2f}$" if x < 0 else f"{x:.2f}")
    alts = [fmt(lo), f"${lo:.2f}$"] if lo >= 0 else [fmt(lo)]
    prefix = "(?:95\\\\% interval |bootstrap 95\\\\% interval |95\\\\% bootstrap interval over series )?"
    pat = (re.escape(f"{d:.2f}") + "[^()]{0," + str(window) + "}\\(" + prefix + "(?:" + "|".join(re.escape(a) for a in alts)
           + ") to " + re.escape(fmt(hi)) + "\\)")
    if not re.search(pat, FLAT):
        FAILS.append(f"[text] {desc}: {d:.2f} ({fmt(lo)} to {fmt(hi)}) not found")


def cmp_row(desc, got, exp):
    N[0] += 1
    if got != exp:
        FAILS.append(f"[table] {desc}: paper {got} vs files {exp}")


# ------------------------------------------------------------------ main walk-forward (engine), whole period
R = {}
for f in sorted(glob.glob("results/*_*/predictions.csv")):
    R[os.path.basename(os.path.dirname(f))] = pd.read_csv(f, parse_dates=["date"]).dropna(subset=["y"])
P = R["IN_gbm"]; Q = R["US_gbm"]
has("India days", f"{len(P):,} labelled days for India"); has("US days", f"{len(Q):,} for the US")
has("non-overlapping", f"({len(P.iloc[::5])} and {len(Q.iloc[::5])} non-overlapping)")
sh = lambda D: "/".join(str(int(round(100 * D.vol_regime.value_counts(normalize=True)[r]))) for r in REG)
has("regime shares", f"{sh(P)}\\% for India and {sh(Q)}\\% for the US")


def cov(D, c, k=None):
    m = (D.y < D[c + "_lo"]) | (D.y > D[c + "_hi"])
    return 1 - (m[k].mean() if k is not None else m.mean())


def gap(D, c):
    return 100 * np.mean([abs(cov(D, c, D.vol_regime == r) - 0.8) for r in REG])


# Table I and II from the generated tables (make_paper_assets.py), plus cells recomputed from predictions
T1 = pd.read_csv("paper_assets/tables/T1_overall_quality.csv").set_index("Method")
t = table_rows("tab:chr")
for lab, k in [("Raw quantile band", "Raw"), ("Global CQR (rolling)", "Global CQR"), ("ACI", "ACI"),
               ("Regime CQR (static)", "Regime (static)"), ("Regime CQR (online)", "Regime (online)"),
               ("Regime$\\times$coupling (online)", "Regime x coupling")]:
    r = T1.loc[k]
    cmp_row(f"Table chr {lab}", t[lab], [str(int(r.iloc[2])), str(int(r.iloc[3])), str(int(r.iloc[4]))])
has("pooled coverage", f"regime-stratified online: {f3(T1.loc['Regime (online)', 'Coverage'])}; global CQR: {f3(T1.loc['Global CQR', 'Coverage'])}")

T2 = pd.read_csv("paper_assets/tables/T2_coverage_by_regime.csv")
t = table_rows("tab:regime")
for lab, k in [("Raw", "Raw"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("Regime (static)", "Regime (static)"),
               ("Regime (online)", "Regime (online)"), ("Regime $\\times$ coupling", "Regime x coupling")]:
    a = T2[(T2.Market == "IN") & (T2.Method == k)].iloc[0]; b = T2[(T2.Market == "US") & (T2.Method == k)].iloc[0]
    g = (a["Mean gap (pp)"] + b["Mean gap (pp)"]) / 2
    kr = int(a["Kupiec rej."].split("/")[0]) + int(b["Kupiec rej."].split("/")[0])
    exp = [f3(a["Cov Low"]), f3(a["Cov Med"]), f3(a["Cov High"]), f3(b["Cov Low"]), f3(b["Cov Med"]), f3(b["Cov High"]), f2(g), f"{kr}/36"]
    cmp_row(f"Table regime {lab}", t[lab], exp)
G = {k: (T2[(T2.Market == 'IN') & (T2.Method == k)]["Mean gap (pp)"].iloc[0] + T2[(T2.Market == 'US') & (T2.Method == k)]["Mean gap (pp)"].iloc[0]) / 2
     for k in T2.Method.unique()}
has("gap sentence", f"mean gap of {f2(G['Regime (online)'])} pp over the 36 model/market/regime cells, against {f2(G['Global CQR'])} for global CQR, {f2(G['ACI'])} for ACI and {f2(G['Raw'])} for the raw band")
has("static", f"static variant (${f2(G['Regime (static)'])}$ pp)"); has("coupling", f"does not help (${f2(G['Regime x coupling'])}$ pp)")
# cell-level sign test (recomputed)
wins = tot = hw = 0
for run, D in R.items():
    for r in REG:
        k = D.vol_regime == r
        w = abs(cov(D, "regime_online", k) - .8) < abs(cov(D, "global_online", k) - .8)
        wins += w; tot += 1; hw += (w and r == "High")
p = binomtest(wins, tot, .5, alternative="greater").pvalue
has("cells", f"closer to 80\\% than global CQR in {wins} of {tot} cells (one-sided sign test $p\\approx {p:.4f}$")
has("High cells", f"including {hw} of 12 in the High regime")
# ACI / global under-coverage in calm periods (Table II values)
ig = T2[(T2.Market == "IN") & (T2.Method == "Global CQR")].iloc[0]; ia = T2[(T2.Market == "IN") & (T2.Method == "ACI")].iloc[0]
ua = T2[(T2.Market == "US") & (T2.Method == "ACI")].iloc[0]
has("calm", f"Global CQR under-covers calm periods in India ({f3(ig['Cov Low'])}) and ACI does so in both markets ({f3(ia['Cov Low'])} and {f3(ua['Cov Low'])})")

# run-level statistics
D = pd.DataFrame({run: {"reg": gap(X, "regime_online"), "glob": gap(X, "global_online"), "aci": gap(X, "aci"),
                        "wr": (X.regime_online_hi - X.regime_online_lo).mean(), "wg": (X.global_online_hi - X.global_online_lo).mean()}
                  for run, X in R.items()}).T
rng = np.random.default_rng(0)
for b, txt in (("glob", "global CQR"), ("aci", "ACI")):
    d = (D[b] - D.reg).values.astype(float)
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if b == "glob":
        has("run-level global", f"closer to 80\\% than global CQR in {int((d > 0).sum())} of 12 runs (mean reduction {f2(d.mean())} pp, bootstrap 95\\% interval {f2(lo)}--{f2(hi)}; Wilcoxon signed-rank $p={wilcoxon(d, alternative='greater').pvalue:.4f}$)")
        ins = D.index.str.startswith("IN")
        has("per market", f"Against global CQR the gain is {f2(d[ins].mean())} pp in India and {f2(d[~ins].mean())} pp in the US")
    else:
        has("run-level ACI", f"closer than ACI in {int((d > 0).sum())} of 12 runs (mean reduction {f2(d.mean())} pp, interval {f2(lo)}--{f2(hi)}; Wilcoxon $p={wilcoxon(d, alternative='greater').pvalue:.3f}$; sign test $p={binomtest(int((d > 0).sum()), 12, .5, alternative='greater').pvalue:.2f}$)")
ratio = D.wr / D.wg
has("pooled width", f"the mean width is {f4(D.wr.mean())} against {f4(D.wg.mean())} for global CQR (+{100 * (D.wr.mean() / D.wg.mean() - 1):.1f}\\%; the per-run ratio averages {f3(ratio.mean())} and never exceeds {f3(ratio.max())})")
wl = []
for r in REG:
    wl.append(np.mean([((X.regime_online_hi - X.regime_online_lo)[X.vol_regime == r].mean() /
                        (X.global_online_hi - X.global_online_lo)[X.vol_regime == r].mean()) for X in R.values()]))
has("width by regime", f"averages {f3(wl[0])}, {f3(wl[1])} and {f3(wl[2])} in the Low, Medium and High regimes")
aci_hi = np.mean([((X.aci_hi - X.aci_lo)[X.vol_regime == "High"].mean() / (X.global_online_hi - X.global_online_lo)[X.vol_regime == "High"].mean()) for X in R.values()])
has("ACI width high", f"ACI is {f3(aci_hi)} times as wide as global CQR in High volatility")
# ensemble weights
w4 = pd.concat([R[r].groupby("vol_regime")[["w_gbm", "w_cnn_tf", "w_lstm", "w_garch"]].mean() for r in ("IN_ensemble", "US_ensemble")])
w2 = pd.concat([R[r].groupby("vol_regime")[["w_gbm", "w_garch"]].mean() for r in ("IN_ensemble_light", "US_ensemble_light")])
has("ens weights", f"({f2(w4.values.min())}--{f2(w4.values.max())} per member in every regime for the four-model ensemble, {f2(w2.values.min())}--{f2(w2.values.max())} for the GBM+GARCH ensemble)")
# rolling band excursion
se = np.sqrt(.8 * .2 / 24); lo_b = .8 - 2 * se
X = R["US_ensemble_light"].set_index("date")
v = (1 - ((X.y < X.regime_online_lo) | (X.y > X.regime_online_hi)).astype(float).rolling(120).mean()).dropna()
has("rolling min", f"(minimum {f3(v.min())} for regime calibration)")

# Table III
T3 = pd.read_csv("paper_assets/tables/T3_per_model.csv")
t = table_rows("tab:model")
for lab, k in [("GBM", "GBM"), ("GARCH-t", "GARCH-t"), ("LSTM", "LSTM"), ("CNN-Transformer", "CNN-Transformer"),
               ("Ensemble (GBM+GARCH)", "Ensemble (GBM+GARCH)"), ("Ensemble (4 models)", "Ensemble (4 models)")]:
    a = T3[(T3.Market == "IN") & (T3.Model == k)].iloc[0]; b = T3[(T3.Market == "US") & (T3.Model == k)].iloc[0]
    cmp_row(f"Table model {lab}", t[lab], [f2(a["Gap global (pp)"]), f2(a["Gap regime (pp)"]), f2(b["Gap global (pp)"]), f2(b["Gap regime (pp)"])])

# Table IV (results_baseline) and its text
B = pd.read_csv("results_baseline/summary.csv").set_index("method")
t = table_rows("tab:base")
for lab, k in [("SWC", "SWC"), ("TWC", "TWC"), ("RWC (paper tuning)", "RWC_orig"), ("RWC (regime-tuned)", "RWC_regtuned"),
               ("Global CQR", "GlobalCQR(engine)"), ("ACI", "ACI(engine)"), ("Regime (ours)", "REG_ours")]:
    r = B.loc[k]; kup = int(r.kupiec_rej_Low + r.kupiec_rej_Med + r.kupiec_rej_High)
    cmp_row(f"Table base {lab}", t[lab], [f2(r.reg_mae_pp), f2(r.reg_maxdev_pp), f2(r.q5_mae_pp), f2(r.q5_maxdev_pp), str(kup), f2(r.width_vs_REG_ours)])
PR = pd.read_csv("results_baseline/per_run.csv")
pv = lambda col: PR.pivot_table(index=["mkt", "model"], columns="method", values=col)
g3, g5 = pv("reg_mae_pp"), pv("q5_mae_pp")
wn = lambda M, b: int((M["REG_ours"] < M[b]).sum())
has("RWC wins", f"Stratification has the smaller gap in {wn(g3, 'RWC_regtuned')} of 12 runs against regime-tuned RWC, {wn(g3, 'RWC_orig')} against RWC with the paper's tuning, {wn(g3, 'TWC')} against TWC and {wn(g3, 'SWC')} against SWC")
has("quintile RWC", f"({f2(B.loc['REG_ours', 'q5_mae_pp'])} versus {f2(B.loc['RWC_regtuned', 'q5_mae_pp'])} pp; {wn(g5, 'RWC_regtuned')} of 12 runs)")
has("quintile RWC orig", f"RWC with the paper's tuning ({wn(g5, 'RWC_orig')} of 12 runs)"); has("quintile global", f"against global CQR ({wn(g5, 'GlobalCQR(engine)')} of 12)")
for m, txt in (("IN", "The gain concentrates in India (regime gap "), ("US", "small in the US (")):
    s = g3.loc[m]
    has(f"RWC {m}", f"{txt}{f2(s.REG_ours.mean())} against {f2(s.RWC_regtuned.mean())}")

# protocol paragraph: engine vs post-hoc versions on the test period
E = pd.read_csv("results_extra/summary.csv").set_index("method")
re_, ro = E.loc["Regime CQR (engine)"], E.loc["Regime CQR (ours)"]
has("protocol", f"regime gap of {f2(re_.reg_mae_pp)} pp, a quintile gap of {f2(re_.q5_mae_pp)} pp and an interval score of {f4(re_.interval_score)}, against {f2(ro.reg_mae_pp)}, {f2(ro.q5_mae_pp)} and {f4(ro.interval_score)} post hoc")
has("protocol RWC", f"({f2(re_.q5_mae_pp)} against {f2(E.loc['RWC (regime-tuned)', 'q5_mae_pp'])} pp)")

# Table V (scale-normalised) and its text
t = table_rows("tab:norm")
for lab, k in [("Raw band", "Raw band"), ("Global CQR", "Global CQR"), ("ACI", "ACI"), ("RWC (reg.-tuned)", "RWC (regime-tuned)"),
               ("Vol-norm. CQR", "Vol-normalised CQR"), ("Width-norm. CQR", "Width-normalised CQR"), ("Regime (ours)", "Regime CQR (ours)")]:
    r = E.loc[k]
    cmp_row(f"Table norm {lab}", t[lab], [f2(r.reg_mae_pp), f2(r.q5_mae_pp), str(int(r.kupiec_rej_cells)), f4(r.interval_score), f4(r.avg_width)])
W = pd.read_csv("results_extra/wins.csv").set_index("vs")
has("norm wins", f"than Vol-normalised CQR in {int(W.loc['Vol-normalised CQR', 'gap_wins'])} of 12 runs and than Width-normalised CQR in {int(W.loc['Width-normalised CQR', 'gap_wins'])} of 12, and the smaller quintile gap in {int(W.loc['Vol-normalised CQR', 'quintile_wins'])} and {int(W.loc['Width-normalised CQR', 'quintile_wins'])} runs")
has("IS wins", f"in only {int(W.loc['Global CQR', 'iscore_wins'])}, {int(W.loc['Vol-normalised CQR', 'iscore_wins'])}, {int(W.loc['Width-normalised CQR', 'iscore_wins'])} and {int(W.loc['RWC (regime-tuned)', 'iscore_wins'])} of 12 runs respectively ({int(W.loc['ACI', 'iscore_wins'])} of 12 against ACI)")
BS = pd.read_csv("results_extra/bootstrap.csv")
for _, r in BS.iterrows():
    near(f"two-market bootstrap {r.market} {r.baseline}", r.gap_diff_pp, r.gap_lo, r.gap_hi)
excl = int(((BS.gap_lo > 0) | (BS.gap_hi < 0)).sum())
has("excl count", {1: "Only one of these ten intervals excludes zero"}.get(excl, f"{excl} of these ten intervals"))

# Table VI transfer
T6 = pd.read_csv("paper_assets/tables/T6_transfer_gap.csv")
t = table_rows("tab:transfer")
lab = {"relative": "Relative", "absolute_expanding": "Common (expanding)", "absolute_fixed": "Common (fixed)"}
for _, r in T6.iterrows():
    cmp_row(f"Table transfer {r['Regime labels']} {r.Target}", t[f"{lab[r['Regime labels']]}, {r.Target}"],
            [f2(r["Own regime"]), f2(r["Own global"]), f2(r["Pooled regime"]), f2(r["Other-market regime"]), f2(r["Other-market global"])])
C = pd.read_csv("results_transfer/per_cell.csv"); c = C[C.label == "absolute_expanding"]
o = c[c.method == "own_regime"].set_index(["model", "target", "regime"]).coverage; s_ = c[c.method == "src_regime"].set_index(["model", "target", "regime"]).coverage
has("transfer 32/36", f"closer to 80\\% than other-market calibration in {int(((o - .8).abs() < (s_ - .8).abs()).sum())} of 36")
hi = c[(c.method == "src_regime") & (c.regime == "High")].groupby("target").coverage.mean()
has("transfer high", f"India's High-volatility coverage is {f2(hi['IN'])}; with Indian scores, the US's is {f2(hi['US'])}")
T6b = pd.read_csv("paper_assets/tables/T6b_transfer_kupiec.csv").set_index(["Regime labels", "Target"])
has("transfer kupiec", f"with {int(T6b.loc[('absolute_expanding', 'IN'), 'Other-market regime'])} and {int(T6b.loc[('absolute_expanding', 'US'), 'Other-market regime'])} Kupiec rejections out of 18 cells")

# stress windows (Table T5)
T5 = pd.read_csv("paper_assets/tables/T5_stress_windows.csv").set_index("Window")
cv = T5.loc["COVID crash"]
has("covid", f"{f2(min(cv['Global IN'], cv['Regime IN']))}--{f2(max(cv['Global IN'], cv['Regime IN']))} in India and {f2(min(cv['Global US'], cv['Regime US']))}--{f2(max(cv['Global US'], cv['Regime US']))} in the US")
v = T5.loc[["2022 bear market", "Apr-2025 tariff shock"], ["Global IN", "Global US", "Regime IN", "Regime US"]].values
has("2022/2025", f"stays between {f2(v.min())} and {f2(v.max())}")

# Table VII direction
T7 = pd.read_csv("paper_assets/tables/T7_direction.csv")
t = table_rows("tab:dir")
for lab, k in [("GBM", "GBM"), ("GARCH-$t$", "GARCH-t"), ("LSTM", "LSTM"), ("CNN-Transformer", "CNN-Transformer"),
               ("Ens. (GBM+GARCH)", "Ensemble (GBM+GARCH)"), ("Ens. (4 models)", "Ensemble (4 models)")]:
    a = T7[(T7.Market == "IN") & (T7.Model == k)].iloc[0]; b = T7[(T7.Market == "US") & (T7.Model == k)].iloc[0]
    cmp_row(f"Table dir {lab}", t[lab], [f"{100 * a['Accuracy (median sign)']:.1f}", f4(a["Brier P(up)"]), f"{100 * b['Accuracy (median sign)']:.1f}", f4(b["Brier P(up)"])])
for m, w in (("IN", "India"), ("US", "the US")):
    x = T7[T7.Market == m]
    has(f"dir {m}", f"{100 * x['Accuracy (median sign)'].min():.1f}--{100 * x['Accuracy (median sign)'].max():.1f}\\% ")
has("brier", f"worse than the best constant forecast in all {int((T7['Brier P(up)'] > T7['Brier constant']).sum())} runs")

# panel: generated rows must be in the paper; text numbers
for f in ("results_lab/T_panel2_rows.tex", "results_lab/T_sensitivity_rows.tex"):
    N[0] += 1
    if open(f).read() not in TEX:
        FAILS.append(f"[table] {f} rows are not identical in paper.tex")
for bk, name in (("", "GBM"), ("_garch", "GARCH"), ("_lstm", "LSTM")):
    tb = pd.read_csv(f"results_panel/panel_bootstrap_time{bk}.csv").set_index("baseline")
    for base in ("Global CQR", "Vol-normalised CQR", "Width-normalised CQR", "ACI"):
        r = tb.loc[base]
        N[0] += 1
        if not (r.gap_lo > 0):
            FAILS.append(f"[claim] {name} time-bootstrap gap interval vs {base} does not exclude zero")
        near(f"{name} time bootstrap vs {base}", r.gap_diff_pp, r.gap_lo, r.gap_hi)
        if not (r.q5_lo > 0):
            FAILS.append(f"[claim] {name} quintile interval vs {base} does not exclude zero")
    r = tb.loc["Global CQR"]
    has(f"{name} q5 interval", f"{r.q5_lo:.2f} to {r.q5_hi:.2f} pp")
    has(f"{name} IS cost", f"{-r.iscore_diff:.4f}, interval {-r.is_hi:.4f} to {-r.is_lo:.4f}")
for bk, name in (("", "GBM"), ("_garch", "GARCH"), ("_lstm", "LSTM")):
    S = pd.read_csv(f"results_panel/panel_summary{bk}.csv").set_index("method")
    I = pd.read_csv(f"results_panel/panel_inference{bk}.csv"); Ia = I[I.scope == "all"].set_index("baseline")
    PS = pd.read_csv(f"results_panel/per_series{bk}.csv")
    o = PS[PS.method == "Regime CQR (ours)"].set_index("series"); g = PS[PS.method == "Global CQR"].set_index("series")
    has(f"{name} kupiec ours", f"{int(S.loc['Regime CQR (ours)', 'kupiec_rej_regimes'])} Kupiec rejection")
    wr = (o.avg_width / g.avg_width); isr = 100 * ((o.iscore / g.iscore) - 1)
    if name == "GBM":
        a = Ia.loc["Global CQR"]
        has("GBM series-level global", f"in {int(a.ours_closer)} of the 23 series (mean difference {f2(a.gap_diff_pp)} pp; 95\\% bootstrap interval over series {f2(a.gap_ci_lo)} to {f2(a.gap_ci_hi)}; Wilcoxon signed-rank $p<10^{{-3}}$)")
        assert a.wilcoxon_p < 1e-3
        for b, txt in (("Vol-normalised CQR", "volatility-normalised CQR"), ("Width-normalised CQR", "width-normalised CQR"), ("ACI", "ACI")):
            a = Ia.loc[b]
            has(f"GBM series-level {b}", f"than {txt} in {int(a.ours_closer)} ({f2(a.gap_diff_pp)} pp; {f2(a.gap_ci_lo)} to {f2(a.gap_ci_hi)})")
        has("GBM width", f"averages {f3(wr.mean())} (maximum {f3(wr.max())})")
        has("GBM IS", f"higher in all {int((isr > 0).sum())} series, by {isr.mean():.2f}\\% on average, bootstrap interval {-Ia.loc['Global CQR', 'is_ci_hi']:.2f}--{-Ia.loc['Global CQR', 'is_ci_lo']:.2f}\\%")
        has("GBM chr", f"reject independence in {int((o.chr_ind_p < .05).sum())} series for stratification and {int((g.chr_ind_p < .05).sum())} for global CQR, and conditional coverage in {int((o.chr_cc_p < .05).sum())} and {int((g.chr_cc_p < .05).sum())}")
    if name == "GARCH":
        has("GARCH gap", f"the mean gap is {f2(S.loc['Regime CQR (ours)', 'reg_gap_pp'])} pp against {f2(S.loc['Global CQR', 'reg_gap_pp'])} for global CQR")
        has("GARCH width", f"Its mean width is {100 * (wr.mean() - 1):.1f}\\% larger"); has("GARCH IS", f"higher in {int((isr > 0).sum())} of the 23 series ({isr.mean():.2f}\\% on average)")
    if name == "LSTM":
        has("LSTM gap", f"the mean gap is {f2(S.loc['Regime CQR (ours)', 'reg_gap_pp'])} pp against {f2(S.loc['Global CQR', 'reg_gap_pp'])} for global CQR")
        has("LSTM closer", f"closer in {int(Ia.loc['Global CQR', 'ours_closer'])} of the 23 series on both metrics")
        assert Ia.loc["Global CQR", "ours_closer"] == Ia.loc["Global CQR", "ours_closer_q5"]
        has("LSTM chr", f"rejects in {int((o.chr_ind_p < .05).sum())} series for stratification against {int((g.chr_ind_p < .05).sum())} for global CQR (conditional coverage: {int((o.chr_cc_p < .05).sum())} against {int((g.chr_cc_p < .05).sum())})")
        has("LSTM width", f"Widths are {100 * (wr.mean() - 1):.1f}\\% larger (maximum {100 * (wr.max() - 1):.1f}\\%)")
        has("LSTM IS", f"higher in all {int((isr > 0).sum())} series ({isr.mean():.2f}\\% on average)")
    grp = o.groupby("group").reg_gap_pp.mean(); grg = g.groupby("group").reg_gap_pp.mean()
    for gname, gl_ in (("index", "indices"), ("us_stock", "US stocks"), ("in_stock", "Indian stocks")):
        has(f"{name} group {gname}", f"{f2(grp[gname])}")
    has(f"{name} quintile", f"{f2(S.loc['Regime CQR (ours)', 'q5_gap_pp'])} against {f2(S.loc['Global CQR', 'q5_gap_pp'])}")

# lab: sensitivity ranges and E2 numbers
LM = pd.read_csv("results_lab/main_summary.csv", index_col=0); LP = pd.read_csv("results_lab/panel_summary.csv", index_col=0)
regc = [v for v in LM.index if v.startswith("Ablation") or v.startswith("Regime base")]; gl = [v for v in LM.index if v.startswith("Global")]
has("sens main", f"mean gap ({f2(LM.loc[regc].reg_gap_pp.min())}--{f2(LM.loc[regc].reg_gap_pp.max())} pp) and quintile gap ({f2(LM.loc[regc].q5_gap_pp.min())}--{f2(LM.loc[regc].q5_gap_pp.max())})")
has("sens main global", f"({f2(LM.loc[gl].reg_gap_pp.min())}--{f2(LM.loc[gl].reg_gap_pp.max())} and {f2(LM.loc[gl].q5_gap_pp.min())}--{f2(LM.loc[gl].q5_gap_pp.max())})")
has("sens panel", f"the ranges are {f2(LP.loc[regc].reg_gap_pp.min())}--{f2(LP.loc[regc].reg_gap_pp.max())} and {f2(LP.loc[regc].q5_gap_pp.min())}--{f2(LP.loc[regc].q5_gap_pp.max())} against {f2(LP.loc[gl].reg_gap_pp.min())}--{f2(LP.loc[gl].reg_gap_pp.max())} and {f2(LP.loc[gl].q5_gap_pp.min())}--{f2(LP.loc[gl].q5_gap_pp.max())}")
has("post-hoc global", f"({f2(LM.loc['Global CQR', 'reg_gap_pp'])} pp in the two-market study and {f2(LP.loc['Global CQR', 'reg_gap_pp'])} on the panel")
e2 = "E2 regime-ACI g=0.005"; base = "Regime base (K3,RV20,m750,n60)"
has("E2", f"({f2(LM.loc[e2, 'q5_gap_pp'])} against {f2(LM.loc[base, 'q5_gap_pp'])} pp for $\\gamma=0.005$, and a regime gap of {f2(LM.loc[e2, 'reg_gap_pp'])})")
has("E2 panel", f"({f2(LP.loc[e2, 'reg_gap_pp'])} against {f2(LP.loc[base, 'reg_gap_pp'])} pp with GBM")
# frozen-model holdout (engine)
HO = pd.read_csv("results_holdout/holdout_summary.csv"); HO["mkt"] = HO.run.str[:2]
mm = HO.groupby("mkt")[["Regime (online)|cov", "Global CQR|cov", "ACI|cov"]].mean()
has("holdout cov", f"Mean coverage was {f3(mm.loc['IN', 'Regime (online)|cov'])} for regime calibration and {f3(mm.loc['IN', 'Global CQR|cov'])} for global CQR in India, and {f3(mm.loc['US', 'Regime (online)|cov'])} and {f3(mm.loc['US', 'Global CQR|cov'])} in the US (ACI: {f3(mm.loc['IN', 'ACI|cov'])} and {f3(mm.loc['US', 'ACI|cov'])})")
has("holdout gap", f"{f2(HO['Regime (online)|gap'].mean())} pp for regime calibration, {f2(HO['Global CQR|gap'].mean())} for global CQR and {f2(HO['ACI|gap'].mean())} for ACI")
dg = HO["Regime (online)|gap"] - HO["Global CQR|gap"]
has("holdout wins", f"closer than global CQR in {int((dg < -1e-9).sum())} runs, equal in {int((dg.abs() <= 1e-9).sum())} and farther in {int((dg > 1e-9).sum())}")
has("holdout IS", f"Mean interval scores were {f4(HO['Regime (online)|is'].mean())} (regime), {f4(HO['Global CQR|is'].mean())} (global) and {f4(HO['ACI|is'].mean())} (ACI)")
has("holdout retrained", f"would have been {f3(HO[HO.mkt == 'US']['Regime retrained|cov'].mean())} rather than {f3(mm.loc['US', 'Regime (online)|cov'])}")


# abstract and discussion
has("abstract gap", f"from {f2(G['Global CQR'])} percentage points with global conformalized quantile regression (CQR) to {f2(G['Regime (online)'])}")
LMr = pd.read_csv("results_lab/main_per_run.csv"); LPr = pd.read_csv("results_lab/panel_per_run.csv")
B0 = "Regime base (K3,RV20,m750,n60)"
for Rr, tag, n in ((LMr, "main", 12), (LPr, "panel", 23)):
    pg = Rr.pivot(index="run", columns="variant", values="reg_gap_pp"); pq = Rr.pivot(index="run", columns="variant", values="q5_gap_pp")
    pl = Rr.pivot(index="run", columns="variant", values="lowtail_gap_pp")
    pairs = [(B0, "Global CQR")] + [(f"Ablation m={m}", f"Global m={m}") for m in (250, 500, 1000, 1500)]
    rg = [int((pg[a] < pg[b]).sum()) for a, b in pairs]; rq = [int((pq[a] < pq[b]).sum()) for a, b in pairs]
    if tag == "main":
        has("matched main", f"stratification has the smaller regime gap in {min(rg)} to {max(rg)} of the 12 runs and the smaller quintile gap in {min(rq)} to {max(rq)}")
        has("lowtail main", f"is {f2(pl[B0].mean())} pp with stratification against {f2(pl['Global CQR'].mean())} with global CQR in the two-market study (smaller in {int((pl[B0] < pl['Global CQR']).sum())} of 12 runs)")
        pi = Rr.pivot(index="run", columns="variant", values="iscore"); pw = Rr.pivot(index="run", columns="variant", values="width")
        e = "E2 regime-ACI g=0.005"
        has("E2 cost", f"its interval score was {100 * (pi[e] / pi[B0] - 1).mean():.1f}\\% higher and its intervals {100 * (pw[e] / pw[B0] - 1).mean():.1f}\\% wider")
        st = Rr.groupby("variant")["stress|COVID crash"].mean()
        has("covid post hoc", f"is {f2(st['Global CQR'])} for global CQR, {f2(st[B0])} for the base calibrator, {f2(st['E3 shock-aware (max RV20,RV5)'])} with the shock-aware label and {f2(st[e])} with per-regime ACI")
    else:
        has("matched panel", f"stratification is closer in {min(rg)} to {max(rg)} of the 23 series on the regime gap and in {min(rq)} to {max(rq)} on the quintile gap")
        has("lowtail panel", f"and {f2(pl[B0].mean())} against {f2(pl['Global CQR'].mean())} on the GBM panel ({int((pl[B0] < pl['Global CQR']).sum())} of 23 series)")
        e = "E2 regime-ACI g=0.005"
        has("E2 panel closer", f"closer in {int((pg[e] < pg[B0]).sum())} of 23 series")
        pi = Rr.pivot(index="run", columns="variant", values="iscore")
        has("E2 panel IS", f"with a {100 * (pi[e] / pi[B0] - 1).mean():.2f}\\% higher interval score with GBM")
LG = pd.read_csv("results_lab/panel_garch_summary.csv", index_col=0)
has("E2 garch", f"{f2(LG.loc['E2 regime-ACI g=0.005', 'reg_gap_pp'])} against {f2(LG.loc[B0, 'reg_gap_pp'])} with GARCH)")
for bk, name, txt in (("_garch", "GARCH", "(indices {i} against {gi} pp, US stocks {u} against {gu}, Indian stocks {n} against {gn})"),
                      ("_lstm", "LSTM", "(indices {i} against {gi} pp, with 2 of 3 series closer; US stocks {u} against {gu}, 8 of 10; Indian stocks {n} against {gn}, 9 of 10)")):
    PS = pd.read_csv(f"results_panel/per_series{bk}.csv")
    o = PS[PS.method == "Regime CQR (ours)"].set_index("series"); g = PS[PS.method == "Global CQR"].set_index("series")
    a, b = o.groupby("group").reg_gap_pp.mean(), g.groupby("group").reg_gap_pp.mean()
    has(f"{name} groups", txt.format(i=f2(a["index"]), gi=f2(b["index"]), u=f2(a["us_stock"]), gu=f2(b["us_stock"]), n=f2(a["in_stock"]), gn=f2(b["in_stock"])))
    if name == "LSTM":
        d = (g.reg_gap_pp - o.reg_gap_pp); cl = (d > 0).groupby(o.group).sum()
        assert (cl["index"], cl["us_stock"], cl["in_stock"]) == (2, 8, 9), cl
        ex = d[d < 0]
        has("LSTM exceptions", f"by {f2(-ex.max())} to {f2(-ex.min())} pp")
        assert set(ex.index) == {"AAPL", "DE_DAX", "HD", "TCS"}

S1_ = pd.read_csv("results_panel/panel_summary.csv").set_index("method"); S2_ = pd.read_csv("results_panel/panel_summary_garch.csv").set_index("method")
has("GARCH vs GBM global", f"({f2(S2_.loc['Global CQR', 'reg_gap_pp'])} pp against {f2(S1_.loc['Global CQR', 'reg_gap_pp'])} with GBM)")
has("engine vs posthoc in discussion", f"({f2(re_.reg_mae_pp)} against {f2(ro.reg_mae_pp)} pp)")
# buffer diagnostics (buffer_diagnostics.py output)
BD = open("results_extra/buffer_diagnostics.md").read()
get = lambda m, name, reg: float(re.search(re.escape(f"- {m} {name}: fallback") + r".*?" + reg + r" ([0-9.]+)", BD).group(1))
med = lambda m, name, reg: int(re.search(re.escape(f"- {m} {name}:") + r".*median same-regime scores.*?" + reg + r" ([0-9]+)", BD).group(1))
has("fallback protocol", f"on {100 * get('IN', 'engine, test 2016+', 'High'):.0f}\\% (India) and {100 * get('US', 'engine, test 2016+', 'High'):.0f}\\% (US) of High-volatility test days in the GBM runs, against {100 * get('IN', 'post hoc, test 2016+', 'High'):.0f}\\% and {100 * get('US', 'post hoc, test 2016+', 'High'):.0f}\\% for the post-hoc version")
has("posthoc medians", f"a median of {med('IN', 'post hoc, test 2016+', 'High')} (India) and {med('US', 'post hoc, test 2016+', 'High')} (US) High-volatility scores")
lo_in = min(med('IN', 'post hoc, test 2016+', r) for r in REG); hi_in = max(med('IN', 'post hoc, test 2016+', r) for r in REG)
lo_us = min(med('US', 'post hoc, test 2016+', r) for r in REG); hi_us = max(med('US', 'post hoc, test 2016+', r) for r in REG)
has("discussion medians", f"a median of {lo_in} to {hi_in} per regime in India and {lo_us} to {hi_us} in the US")
has("max buffer", f"so it holds at most {re.search(r'largest buffer ([0-9]+)', BD).group(1)} scores")
hi_t = T2[T2.Method == "Global CQR"].set_index("Market")["Cov High"]; hi_a = T2[T2.Method == "ACI"].set_index("Market")["Cov High"]
has("turbulent", f"global CQR over-covers in India ({f3(hi_t['IN'])}) and under-covers in the US ({f3(hi_t['US'])}), while ACI over-covers in both markets ({f3(hi_a['IN'])} and {f3(hi_a['US'])})")

print(f"{N[0]} checks, {len(FAILS)} failed")
for f in FAILS:
    print(" -", f)
sys.exit(1 if FAILS else 0)
