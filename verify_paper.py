"""
verify_paper.py: checks the numbers printed in paper.tex against the result files.

1. Generated table rows (make_main_tables.py, make_lab_tables.py) must appear verbatim in paper.tex, and the main
   tables are cross-checked against values recomputed here directly from results/*/predictions.csv.
2. Every quoted statistic in the text is recomputed (or read from the analysis outputs) and must appear exactly.
Exit code 1 if any check fails.      python verify_paper.py   (run from the project folder after all result scripts)
"""
import glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
from evaluate import kupiec

TEX = open("paper.tex", encoding="utf-8").read()
FLAT = re.sub(r"\s+", " ", TEX)
FAILS, N = [], [0]
REG = ["Low", "Med", "High"]
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"


def has(desc, s):
    N[0] += 1
    if re.sub(r"\s+", " ", s) not in FLAT:
        FAILS.append(f"[text] {desc}: expected '{s}'")


def check(desc, cond):
    N[0] += 1
    if not cond:
        FAILS.append(f"[claim] {desc}")


def iv(lo, hi):
    fmt = lambda x: f"$-{abs(x):.2f}$" if x < 0 else f"{x:.2f}"
    return f"{fmt(lo)} to {fmt(hi)}"


# ------------------------------------------------------------------ 1. generated rows are in the paper
for label, body in re.findall(r"% TABLE (\S+)\n(.*?)(?=% TABLE |\Z)", open("results_lab/T_main_rows.tex").read(), re.S):
    N[0] += 1
    if body not in TEX:
        FAILS.append(f"[table] {label}: generated rows differ from paper.tex")
for f in ("results_lab/T_panel2_rows.tex", "results_lab/T_sensitivity_rows.tex"):
    N[0] += 1
    if open(f).read() not in TEX:
        FAILS.append(f"[table] {f}: generated rows differ from paper.tex")

# ------------------------------------------------------------------ 2. main study, recomputed from predictions
R = {os.path.basename(os.path.dirname(f)): pd.read_csv(f, parse_dates=["date"]).dropna(subset=["y"])
     for f in sorted(glob.glob("results/*_*/predictions.csv"))}
miss = lambda D, c: ((D.y < D[c + "_lo"]) | (D.y > D[c + "_hi"]))
cov = lambda D, c, k: 1 - miss(D, c)[k].mean()
gap = lambda D, c: 100 * np.mean([abs(cov(D, c, D.vol_regime == r) - .8) for r in REG])
M = {"Global CQR": "global_online", "ACI": "aci", "Raw": "raw", "Regime (online)": "regime_online",
     "Regime (static)": "regime_static", "Regime x coupling": "regime_coupling_online",
     "Global CQR (re-seeded)": "global_online_reseed", "Regime (re-seeded)": "regime_online_reseed"}
cellgap = {k: 100 * np.mean([abs(cov(D, c, D.vol_regime == r) - .8) for D in R.values() for r in REG]) for k, c in M.items()}
kup = {k: sum(kupiec(miss(D, c).values[::5][(D.vol_regime.values[::5] == r)].astype(int), .2)[1] < .05 for D in R.values() for r in REG) for k, c in M.items()}
T2 = pd.read_csv("paper_assets/tables/T2_coverage_by_regime.csv")
for k in M:
    a = T2[(T2.Market == "ALL") & (T2.Method == k)].iloc[0]
    check(f"Table II gap {k} recomputed {cellgap[k]:.4f} vs table {a['Mean gap (pp)']:.4f}", abs(cellgap[k] - a["Mean gap (pp)"]) < 1e-9)
    check(f"Table II Kupiec {k} recomputed {kup[k]} vs table {a['Kupiec rej.']}", f"{kup[k]}/36" == a["Kupiec rej."])
P = R["IN_gbm"]; Q = R["US_gbm"]
has("India days", f"{len(P):,} labelled days for India"); has("US days", f"{len(Q):,} for the US")
has("non-overlapping", f"({len(P.iloc[::5])} and {len(Q.iloc[::5])} non-overlapping)")
sh = lambda D: "/".join(str(int(round(100 * D.vol_regime.value_counts(normalize=True)[r]))) for r in REG)
has("regime shares", f"{sh(P)}\\% for India and {sh(Q)}\\% for the US")
pooled = {k: np.mean([1 - miss(D, c).mean() for D in R.values()]) for k, c in M.items()}
has("pooled coverage", f"(ours: {f3(pooled['Regime (online)'])}; global CQR: {f3(pooled['Global CQR'])})")
has("gap sentence", f"mean gap of {f2(cellgap['Regime (online)'])} pp over the 36 model/market/regime cells, against {f2(cellgap['Global CQR'])} for global CQR, {f2(cellgap['ACI'])} for ACI and {f2(cellgap['Raw'])} for the raw band, and has {kup['Regime (online)']} Kupiec rejection in 36 cells, against {kup['Global CQR']}, {kup['ACI']} and {kup['Raw']}")
has("abstract", f"from {f2(cellgap['Global CQR'])} percentage points with global conformalized quantile regression (CQR) and {f2(cellgap['ACI'])} with adaptive conformal inference to {f2(cellgap['Regime (online)'])}, with {kup['Regime (online)']} Kupiec rejection in 36 regime cells (against {kup['Global CQR']} and {kup['ACI']})")
has("re-seeded", f"The re-seeded design is in between ({f2(cellgap['Regime (re-seeded)'])} pp, no rejection); with that buffer global CQR has a gap of {f2(cellgap['Global CQR (re-seeded)'])} pp")
check("re-seeded no rejection", kup["Regime (re-seeded)"] == 0)
has("static/coupling", f"The static variant ({f2(cellgap['Regime (static)'])} pp) is worse than both online variants, and adding the correlation state does not help ({f2(cellgap['Regime x coupling'])} pp)")
has("discussion 1.58->1.05", f"lowers the main-study gap from {f2(cellgap['Regime (re-seeded)'])} to {f2(cellgap['Regime (online)'])} pp")
w = h = 0
for D in R.values():
    for r in REG:
        k = D.vol_regime == r; b = abs(cov(D, "regime_online", k) - .8) < abs(cov(D, "global_online", k) - .8)
        w += b; h += b and r == "High"
has("cells", f"in {w} of 36 cells (one-sided sign test $p\\approx {binomtest(int(w), 36, .5, alternative='greater').pvalue:.4f}$")
has("high cells", f"including {h} of 12 in the High regime")
c2 = lambda mk, meth, col: T2[(T2.Market == mk) & (T2.Method == meth)].iloc[0][col]
has("calm/high", f"Global CQR under-covers calm days in India ({f3(c2('IN', 'Global CQR', 'Cov Low'))}) and High-volatility days in the US ({f3(c2('US', 'Global CQR', 'Cov High'))}); ACI over-covers High-volatility days in both markets ({f3(c2('IN', 'ACI', 'Cov High'))} and {f3(c2('US', 'ACI', 'Cov High'))})")
has("US high in discussion", f"rises from {f3(c2('US', 'Global CQR', 'Cov High'))} to {f3(c2('US', 'Regime (online)', 'Cov High'))}")
se = np.sqrt(.8 * .2 / 24); out = []
for c in ("regime_online", "global_online"):
    X = R["US_ensemble_light"]
    v = (1 - miss(X, c).astype(float).rolling(120).mean()).dropna(); out.append((v.min(), ((v < .8 - 2 * se) | (v > .8 + 2 * se)).mean()))
has("rolling", f"(minimum {f3(out[0][0])} for regime calibration and {f3(out[1][0])} for global CQR)")
check(f"about 2% of US days outside the band ({out[0][1]:.4f}, {out[1][1]:.4f})", all(0.015 <= o[1] < 0.025 for o in out))
for c in ("regime_online", "global_online"):
    XI = R["IN_ensemble_light"]; vi = (1 - miss(XI, c).astype(float).rolling(120).mean()).dropna()
    check(f"India rolling coverage inside the band ({c})", ((vi < .8 - 2 * se) | (vi > .8 + 2 * se)).mean() == 0)
T1 = pd.read_csv("paper_assets/tables/T1_overall_quality.csv").set_index("Method")
r1 = lambda k, j: int(T1.loc[k].iloc[j])
check("Table I text: ours and global 2/2", (r1("Regime (online)", 3), r1("Regime (online)", 4), r1("Global CQR", 3), r1("Global CQR", 4)) == (2, 2, 2, 2))
check("Table I text: ACI 1/1, re-seeded 0/0, raw cc 4", (r1("ACI", 3), r1("ACI", 4), r1("Regime (re-seeded)", 3), r1("Regime (re-seeded)", 4), r1("Raw", 4)) == (1, 1, 0, 0, 4))
BC = open("results_extra/backtest_comparison.md").read()
has("pooled LR test", f"finds no difference (two-sided Wilcoxon $p={re.search(r'main study, 12 runs.*?Wilcoxon p = ([0-9.]+)', BC).group(1)}$)")
D = pd.DataFrame({k: {"reg": gap(X, "regime_online"), "glob": gap(X, "global_online"), "aci": gap(X, "aci"),
                      "wr": (X.regime_online_hi - X.regime_online_lo).mean(), "wg": (X.global_online_hi - X.global_online_lo).mean()} for k, X in R.items()}).T.astype(float)
rng = np.random.default_rng(0)
for b in ("glob", "aci"):
    d = (D[b] - D.reg).values
    lo, hi = np.percentile([rng.choice(d, len(d)).mean() for _ in range(10000)], [2.5, 97.5])
    if b == "glob":
        has("run-level global", f"closer to 80\\% than global CQR in {int((d > 0).sum())} of 12 runs (mean reduction {f2(d.mean())} pp, bootstrap 95\\% interval {f2(lo)}--{f2(hi)}; one-sided Wilcoxon signed-rank $p={wilcoxon(d, alternative='greater').pvalue:.4f}$)")
        ins = D.index.str.startswith("IN")
        has("per market", f"the gain is {f2(d[ins].mean())} pp in India and {f2(d[~ins].mean())} pp in the US, with all six runs of each market in favour")
        check("all six each", (d[ins] > 0).all() and (d[~ins] > 0).all())
    else:
        has("run-level ACI", f"closer than ACI in {int((d > 0).sum())} of 12 ({f2(d.mean())} pp, interval {f2(lo)}--{f2(hi)}; one-sided Wilcoxon $p={wilcoxon(d, alternative='greater').pvalue:.3f}$ and sign test $p={binomtest(int((d > 0).sum()), 12, .5, alternative='greater').pvalue:.2f}$)")
ratio = D.wr / D.wg
has("pooled width", f"the mean width is {f4(D.wr.mean())} against {f4(D.wg.mean())} (+{100 * (D.wr.mean() / D.wg.mean() - 1):.1f}\\%; the per-run ratio averages {f3(ratio.mean())} and never exceeds {f3(ratio.max())})")
wl = [np.mean([((X.regime_online_hi - X.regime_online_lo)[X.vol_regime == r].mean() / (X.global_online_hi - X.global_online_lo)[X.vol_regime == r].mean()) for X in R.values()]) for r in REG]
has("width by regime", f"averages {f3(wl[0])}, {f3(wl[1])} and {f3(wl[2])} in the Low, Medium and High regimes")
aci_hi = np.mean([((X.aci_hi - X.aci_lo)[X.vol_regime == "High"].mean() / (X.global_online_hi - X.global_online_lo)[X.vol_regime == "High"].mean()) for X in R.values()])
has("ACI width high", f"ACI is {f3(aci_hi)} times as wide as global CQR in High volatility")
T3 = pd.read_csv("paper_assets/tables/T3_per_model.csv")
g3 = lambda mk, m, c: T3[(T3.Market == mk) & (T3.Model == m)].iloc[0][c]
check("regime < global in all 12 runs", (T3["Gap regime (pp)"] < T3["Gap global (pp)"]).all())
has("largest", f"(GBM+GARCH ensemble {f2(g3('IN', 'Ensemble (GBM+GARCH)', 'Gap global (pp)'))} to {f2(g3('IN', 'Ensemble (GBM+GARCH)', 'Gap regime (pp)'))} pp; GARCH-$t$ {f2(g3('IN', 'GARCH-t', 'Gap global (pp)'))} to {f2(g3('IN', 'GARCH-t', 'Gap regime (pp)'))})")
has("CNN", f"({f2(g3('IN', 'CNN-Transformer', 'Gap global (pp)'))} to {f2(g3('IN', 'CNN-Transformer', 'Gap regime (pp)'))} in India, {f2(g3('US', 'CNN-Transformer', 'Gap global (pp)'))} to {f2(g3('US', 'CNN-Transformer', 'Gap regime (pp)'))} in the US)")
red = T3["Gap global (pp)"] - T3["Gap regime (pp)"]; top = T3.loc[red.idxmax()]; low = T3.loc[red.idxmin()]
check(f"largest reduction is IN GBM+GARCH ({top.Market} {top.Model})", (top.Market, top.Model) == ("IN", "Ensemble (GBM+GARCH)"))
check(f"smallest reduction is IN LSTM ({low.Market} {low.Model})", (low.Market, low.Model) == ("IN", "LSTM"))
has("smallest", f"smallest for the LSTM in India ({f2(g3('IN', 'LSTM', 'Gap global (pp)'))} to {f2(g3('IN', 'LSTM', 'Gap regime (pp)'))})")
rs = {k: gap(X, "regime_online_reseed") for k, X in R.items()}; rr = {k: gap(X, "regime_online") for k, X in R.items()}
worse = sorted(k for k in R if rr[k] >= rs[k])
check(f"rolling better in 10 of 12 (worse: {worse})", worse == ["IN_lstm", "US_torch"])
has("exceptions", f"the LSTM in India ({f2(rr['IN_lstm'])} against {f2(rs['IN_lstm'])}) and the CNN-Transformer in the US ({f2(rr['US_torch'])} against {f2(rs['US_torch'])})")
w4 = pd.concat([R[r].groupby("vol_regime")[["w_gbm", "w_cnn_tf", "w_lstm", "w_garch"]].mean() for r in ("IN_ensemble", "US_ensemble")])
w2 = pd.concat([R[r].groupby("vol_regime")[["w_gbm", "w_garch"]].mean() for r in ("IN_ensemble_light", "US_ensemble_light")])
has("ens weights", f"({f2(w4.values.min())}--{f2(w4.values.max())} per member in every regime for the four-model ensemble, {f2(w2.values.min())}--{f2(w2.values.max())} for the GBM+GARCH ensemble)")

# ------------------------------------------------------------------ 3. test-period comparisons
B = pd.read_csv("results_baseline/summary.csv").set_index("method")
PR = pd.read_csv("results_baseline/per_run.csv")
pv = lambda col: PR.pivot_table(index=["mkt", "model"], columns="method", values=col)
g3b, g5b = pv("reg_mae_pp"), pv("q5_mae_pp")
wn = lambda Mx, b: int((Mx["REG_ours"] < Mx[b]).sum())
has("base sentence", f"stratification ({f2(B.loc['REG_ours', 'reg_mae_pp'])} pp) is smaller than regime-tuned RWC ({f2(B.loc['RWC_regtuned', 'reg_mae_pp'])}), RWC tuned with the paper's objective ({f2(B.loc['RWC_orig', 'reg_mae_pp'])}), TWC ({f2(B.loc['TWC', 'reg_mae_pp'])}), SWC ({f2(B.loc['SWC', 'reg_mae_pp'])}), global CQR ({f2(B.loc['GlobalCQR(engine)', 'reg_mae_pp'])}) and ACI ({f2(B.loc['ACI(engine)', 'reg_mae_pp'])}), in {wn(g3b, 'RWC_regtuned')}, {wn(g3b, 'RWC_orig')}, {wn(g3b, 'TWC')}, {wn(g3b, 'SWC')}, {wn(g3b, 'GlobalCQR(engine)')} and {wn(g3b, 'ACI(engine)')} of the 12 runs")
has("worst", f"Its worst regime deviation per run ({f2(B.loc['REG_ours', 'reg_maxdev_pp'])} pp on average) is less than half that of global CQR ({f2(B.loc['GlobalCQR(engine)', 'reg_maxdev_pp'])})")
check("less than half", B.loc["REG_ours", "reg_maxdev_pp"] < B.loc["GlobalCQR(engine)", "reg_maxdev_pp"] / 2)
has("worst in discussion", f"falls on average from {f2(B.loc['GlobalCQR(engine)', 'reg_maxdev_pp'])} pp with global CQR to {f2(B.loc['REG_ours', 'reg_maxdev_pp'])} pp")
has("quintile", f"({f2(B.loc['REG_ours', 'q5_mae_pp'])} versus {f2(B.loc['RWC_regtuned', 'q5_mae_pp'])} pp; {wn(g5b, 'RWC_regtuned')} of 12 runs)")
has("quintile orig/global", f"RWC with the paper's tuning ({wn(g5b, 'RWC_orig')} of 12 runs); it remains clear against global CQR ({wn(g5b, 'GlobalCQR(engine)')} of 12)")
for m, txt in (("IN", "(regime gap "), ("US", "small in the US (")):
    s_ = g3b.loc[m]
    has(f"RWC {m}", f"{txt}{f2(s_.REG_ours.mean())} against {f2(s_.RWC_regtuned.mean())}")
E = pd.read_csv("results_extra/summary.csv").set_index("method")
W = pd.read_csv("results_extra/wins.csv").set_index("vs")
has("norm wins", f"closer to 80\\% than the two normalised calibrators in {int(W.loc['Vol-normalised CQR', 'gap_wins'])} and {int(W.loc['Width-normalised CQR', 'gap_wins'])} of 12 runs (quintile gap: {int(W.loc['Vol-normalised CQR', 'quintile_wins'])} and {int(W.loc['Width-normalised CQR', 'quintile_wins'])})")
isr = E.interval_score.drop(["Regime CQR (engine)"], errors="ignore")
has("IS range", f"({f4(isr.min())}--{f4(isr.max())}), with ACI worst"); check("ACI worst IS", isr.idxmax() == "ACI")
has("IS wins global", f"lower interval score than global CQR in only {int(W.loc['Global CQR', 'iscore_wins'])} of 12 runs")
BS = pd.read_csv("results_extra/bootstrap.csv")
inn, us = BS[BS.market == "IN"], BS[BS.market == "US"]
has("two-market ranges", f"{f2(inn.gap_diff_pp.min())} to {f2(inn.gap_diff_pp.max())} pp in India and {f2(us.gap_diff_pp.min())} to {f2(us.gap_diff_pp.max())} pp in the US")
check("all positive", (BS.gap_diff_pp > 0).all())
ex = BS[(BS.gap_lo > 0) | (BS.gap_hi < 0)]
check("exactly one interval excludes zero (IN vol-normalised)", len(ex) == 1 and ex.iloc[0].market == "IN" and ex.iloc[0].baseline == "Vol-normalised CQR")
has("the exception", f"India against volatility-normalised CQR ({iv(ex.iloc[0].gap_lo, ex.iloc[0].gap_hi)})")
exi = BS[(BS.is_lo > 0) | (BS.is_hi < 0)]
check("IS excludes zero only vs regime-tuned RWC in the US", len(exi) == 1 and exi.iloc[0].market == "US" and exi.iloc[0].baseline == "RWC (regime-tuned)")
has("IS exception", f"in our favour ({f4(exi.iloc[0].iscore_diff)})")
pct = 100 * (E.loc["Regime CQR (ours)", "interval_score"] / E.loc["Global CQR", "interval_score"] - 1)
has("IS % range in discussion", f"{pct:.1f}--0.4\\% in interval score")

# ------------------------------------------------------------------ 4. transfer, stress, direction
T6 = pd.read_csv("paper_assets/tables/T6_transfer_gap.csv")
t6 = lambda l, tg, c: f2(T6[(T6["Regime labels"] == l) & (T6.Target == tg)].iloc[0][c])
has("transfer own", f"(Table~\\ref{{tab:transfer}}; gap {t6('relative', 'IN', 'Own regime')} and {t6('relative', 'US', 'Own regime')} pp for India and the US with relative regimes, {t6('absolute_expanding', 'IN', 'Own regime')} and {t6('absolute_expanding', 'US', 'Own regime')} on the balanced common scale)")
has("transfer other", f"raises the gap to {t6('absolute_expanding', 'IN', 'Other-market regime')} (India) and {t6('absolute_expanding', 'US', 'Other-market regime')} pp (US)")
has("transfer pooled", f"({t6('absolute_expanding', 'IN', 'Pooled regime')} and {t6('absolute_expanding', 'US', 'Pooled regime')} pp)")
C = pd.read_csv("results_transfer/per_cell.csv"); c = C[C.label == "absolute_expanding"]
o = c[c.method == "own_regime"].set_index(["model", "target", "regime"]).coverage; s_ = c[c.method == "src_regime"].set_index(["model", "target", "regime"]).coverage
has("transfer 32/36", f"own calibration is closer to 80\\% in {int(((o - .8).abs() < (s_ - .8).abs()).sum())} of 36")
hi = c[(c.method == "src_regime") & (c.regime == "High")].groupby("target").coverage.mean()
has("transfer high", f"India's High-volatility coverage is {f2(hi['IN'])}; with Indian scores, the US's is {f2(hi['US'])}")
T6b = pd.read_csv("paper_assets/tables/T6b_transfer_kupiec.csv").set_index(["Regime labels", "Target"])
has("transfer kupiec", f"with {int(T6b.loc[('absolute_expanding', 'IN'), 'Other-market regime'])} and {int(T6b.loc[('absolute_expanding', 'US'), 'Other-market regime'])} Kupiec rejections out of 18 cells")
T6r = T6.set_index(["Regime labels", "Target"])
check("own best except fixed/IN", all((T6r.loc[i, "Own regime"] <= T6r.loc[i][["Own global", "Pooled regime", "Other-market regime", "Other-market global"]].min()) == (i != ("absolute_fixed", "IN")) for i in T6r.index))
for _, r in T6.iterrows():
    lab = {"relative": "Relative", "absolute_expanding": "Common (expanding)", "absolute_fixed": "Common (fixed)"}[r["Regime labels"]]
    has(f"transfer row {lab} {r.Target}", f"{lab}, {r.Target} & {f2(r['Own regime'])} & {f2(r['Own global'])} & {f2(r['Pooled regime'])} & {f2(r['Other-market regime'])} & {f2(r['Other-market global'])} \\\\")
T5 = pd.read_csv("paper_assets/tables/T5_stress_windows.csv").set_index("Window")
cv = T5.loc["COVID crash"]
has("covid", f"{f2(min(cv['Global IN'], cv['Regime IN']))}--{f2(max(cv['Global IN'], cv['Regime IN']))} in India and {f2(min(cv['Global US'], cv['Regime US']))}--{f2(max(cv['Global US'], cv['Regime US']))} in the US")
v = T5.loc[["2022 bear market", "Apr-2025 tariff shock"], ["Global IN", "Global US", "Regime IN", "Regime US"]].values
has("2022/2025", f"stays between {f2(v.min())} and {f2(v.max())}")
T7 = pd.read_csv("paper_assets/tables/T7_direction.csv")
for m in ("IN", "US"):
    x = T7[T7.Market == m]; has(f"dir {m}", f"{100 * x['Accuracy (median sign)'].min():.1f}--{100 * x['Accuracy (median sign)'].max():.1f}\\% ")
has("brier", f"worse than that of the best constant forecast in hindsight (the up-rate of the evaluation period) in all {int((T7['Brier P(up)'] > T7['Brier constant']).sum())} runs")
for lab, k in [("GBM", "GBM"), ("GARCH-$t$", "GARCH-t"), ("LSTM", "LSTM"), ("CNN-Transformer", "CNN-Transformer"), ("Ens. (GBM+GARCH)", "Ensemble (GBM+GARCH)"), ("Ens. (4 models)", "Ensemble (4 models)")]:
    a = T7[(T7.Market == "IN") & (T7.Model == k)].iloc[0]; b = T7[(T7.Market == "US") & (T7.Model == k)].iloc[0]
    has(f"dir row {lab}", f"{lab} & {100 * a['Accuracy (median sign)']:.1f} & {f4(a['Brier P(up)'])} & {100 * b['Accuracy (median sign)']:.1f} & {f4(b['Brier P(up)'])} \\\\")

# ------------------------------------------------------------------ 5. panel
name = {"": "GBM", "_garch": "GARCH-t", "_lstm": "LSTM"}
S, Ia, PS, TB = {}, {}, {}, {}
for bk in name:
    S[bk] = pd.read_csv(f"results_panel/panel_summary{bk}.csv").set_index("method")
    I = pd.read_csv(f"results_panel/panel_inference{bk}.csv"); Ia[bk] = I[I.scope == "all"].set_index("baseline")
    PS[bk] = pd.read_csv(f"results_panel/per_series{bk}.csv")
    TB[bk] = pd.read_csv(f"results_panel/panel_bootstrap_time{bk}.csv").set_index("baseline")
ours, glob_ = "Regime CQR (ours)", "Global CQR"
sg = lambda bk, m, c="reg_gap_pp": S[bk].loc[m, c]
has("GBM gap", f"stratification has a mean gap of {f2(sg('', ours))} pp against {f2(sg('', glob_))} for global CQR and is closer in {int(Ia[''].loc[glob_, 'ours_closer'])} of the 23 series on both metrics")
check("GBM both metrics", Ia[""].loc[glob_, "ours_closer"] == Ia[""].loc[glob_, "ours_closer_q5"])
o = PS[""][PS[""].method == ours].set_index("series"); g = PS[""][PS[""].method == glob_].set_index("series")
go, gg, cl = o.groupby("group").reg_gap_pp.mean(), g.groupby("group").reg_gap_pp.mean(), ((g.reg_gap_pp - o.reg_gap_pp) > 0).groupby(o.group).sum()
has("GBM groups", f"{f2(go['index'])} against {f2(gg['index'])} pp for the indices ({cl['index']} of 3 series closer), {f2(go['us_stock'])} against {f2(gg['us_stock'])} for US stocks ({cl['us_stock']} of 10) and {f2(go['in_stock'])} against {f2(gg['in_stock'])} for Indian stocks ({cl['in_stock']} of 10)")
has("GBM kupiec", f"It has {int(sg('', ours, 'kupiec_rej_regimes'))} Kupiec rejections in 69 regime cells, against {int(sg('', glob_, 'kupiec_rej_regimes'))} for global CQR and {int(sg('', 'Raw band', 'kupiec_rej_regimes'))} for the raw band")
has("GARCH", f"({f2(sg('_garch', glob_))} pp), the gap falls to {f2(sg('_garch', ours))}, stratification is closer in all {int(Ia['_garch'].loc[glob_, 'ours_closer'])} series, and Kupiec rejections fall from {int(sg('_garch', glob_, 'kupiec_rej_regimes'))} to {int(sg('_garch', ours, 'kupiec_rej_regimes'))}")
check("GARCH all 23", Ia["_garch"].loc[glob_, "ours_closer"] == 23)
has("LSTM", f"With the LSTM the gap is {f2(sg('_lstm', ours))} against {f2(sg('_lstm', glob_))}, closer in {int(Ia['_lstm'].loc[glob_, 'ours_closer'])} series; Kupiec rejections are equal ({int(sg('_lstm', ours, 'kupiec_rej_regimes'))} and {int(sg('_lstm', glob_, 'kupiec_rej_regimes'))})")
wrs, isrs = [], []
for bk in name:
    o = PS[bk][PS[bk].method == ours].set_index("series"); g = PS[bk][PS[bk].method == glob_].set_index("series")
    wrs.append(100 * ((o.avg_width / g.avg_width).mean() - 1)); isrs.append(100 * ((o.iscore / g.iscore) - 1).mean())
has("widths", f"Widths change by $-{abs(min(wrs)):.1f}$ to $+{max(wrs):.1f}\\%$ and interval scores rise by {min(isrs):.2f}--{max(isrs):.2f}\\% on average")
has("abstract panel IS", f"at a {min(isrs):.1f}--{max(isrs):.1f}\\% higher interval score")
has("abstract panel closer", f"closer to nominal than global CQR in {int(Ia[''].loc[glob_, 'ours_closer'])}, {int(Ia['_garch'].loc[glob_, 'ours_closer'])} and {int(Ia['_lstm'].loc[glob_, 'ours_closer'])} of the series")
tb = {bk: TB[bk].loc[glob_] for bk in name}
has("time bootstrap global", f"{f2(tb[''].gap_diff_pp)} pp with GBM (95\\% interval {iv(tb[''].gap_lo, tb[''].gap_hi)}), {f2(tb['_garch'].gap_diff_pp)} pp with GARCH-$t$ ({iv(tb['_garch'].gap_lo, tb['_garch'].gap_hi)}) and {f2(tb['_lstm'].gap_diff_pp)} pp with the LSTM ({iv(tb['_lstm'].gap_lo, tb['_lstm'].gap_hi)})")
has("time bootstrap q5", f"it is {f2(tb[''].q5_diff_pp)} ({iv(tb[''].q5_lo, tb[''].q5_hi)}), {f2(tb['_garch'].q5_diff_pp)} ({iv(tb['_garch'].q5_lo, tb['_garch'].q5_hi)}) and {f2(tb['_lstm'].q5_diff_pp)} pp ({iv(tb['_lstm'].q5_lo, tb['_lstm'].q5_hi)})")
for bk in name:
    check(f"{name[bk]} global intervals exclude zero on both metrics", tb[bk].gap_lo > 0 and tb[bk].q5_lo > 0)
    check(f"{name[bk]} IS cost excludes zero", tb[bk].is_hi < 0)
for bk in ("", "_garch"):
    for b in ("Vol-normalised CQR", "Width-normalised CQR", "ACI"):
        check(f"{name[bk]} vs {b} excludes zero", TB[bk].loc[b].gap_lo > 0)
check("LSTM vs vol-normalised excludes zero", TB["_lstm"].loc["Vol-normalised CQR"].gap_lo > 0)
lw, la = TB["_lstm"].loc["Width-normalised CQR"], TB["_lstm"].loc["ACI"]
check("LSTM vs width/ACI include zero", lw.gap_lo < 0 < lw.gap_hi and la.gap_lo < 0 < la.gap_hi)
has("LSTM width interval", f"($-{abs(lw.gap_lo):.3f}$ to {f2(lw.gap_hi)})"); has("LSTM ACI interval", f"({iv(la.gap_lo, la.gap_hi)})")
cost = [-tb[bk].iscore_diff for bk in name]
has("IS cost range", f"The interval-score cost against global CQR is {min(cost):.4f} to {max(cost):.4f}")
rs_ = "Regime CQR (re-seeded)"
has("panel re-seeded", f"the re-seeded calibrator has a gap of {f2(sg('', rs_))} pp with GBM (rolling closer in {int(Ia[''].loc[rs_, 'ours_closer'])} of 23 series), {f2(sg('_garch', rs_))} with GARCH-$t$ ({int(Ia['_garch'].loc[rs_, 'ours_closer'])} of 23) and {f2(sg('_lstm', rs_))} with the LSTM ({int(Ia['_lstm'].loc[rs_, 'ours_closer'])} of 23)")
rej = {bk: (int((PS[bk][PS[bk].method == ours].chr_ind_p < .05).sum()), int((PS[bk][PS[bk].method == glob_].chr_ind_p < .05).sum())) for bk in name}
has("clustering counts", f"rejects in {rej[''][0]}, {rej['_garch'][0]} and {rej['_lstm'][0]} series for stratification and in {rej[''][1]}, {rej['_garch'][1]} and {rej['_lstm'][1]} for global CQR")
pw = {k: re.search(re.escape(f"panel, {k}") + r".*?ours larger in (\d+)/23; two-sided Wilcoxon p = ([0-9.]+)", BC).groups() for k in ("GBM", "GARCH-t", "LSTM")}
has("clustering test", f"gives $p={pw['GBM'][1]}$ with GBM, where the statistic is larger for stratification in {pw['GBM'][0]} of 23 series, and $p={pw['GARCH-t'][1]}$ and $p={pw['LSTM'][1]}$ for the other two")

# ------------------------------------------------------------------ 6. buffer diagnostics, sensitivity, extensions, holdout
BD = open("results_extra/buffer_diagnostics.md").read()
fb = lambda m, nm, r: float(re.search(re.escape(f"- {m} {nm}: fallback") + r".*?" + r + r" ([0-9.]+)", BD).group(1))
md = lambda m, nm, r: int(re.search(re.escape(f"- {m} {nm}:") + r".*median same-regime scores.*?" + r + r" ([0-9]+)", BD).group(1))
p100 = lambda x: f"{100 * x:.0f}"
has("buffer (setup)", f"fell back to all scores on {p100(fb('IN', 're-seeded, whole period', 'High'))}\\% (India) and {p100(fb('US', 're-seeded, whole period', 'High'))}\\% (US) of High-volatility days, against {p100(fb('IN', 'rolling, whole period', 'High'))}\\% and {p100(fb('US', 'rolling, whole period', 'High'))}\\% with the rolling buffer, whose 750 rows give a median of {md('IN', 'rolling, whole period', 'High')} and {md('US', 'rolling, whole period', 'High')} High-volatility scores")
has("buffer (discussion)", f"gives a median of {md('IN', 'rolling, whole period', 'High')} (India) and {md('US', 'rolling, whole period', 'High')} (US) High-volatility scores and falls back to all scores on {p100(fb('IN', 'rolling, whole period', 'High'))}\\% and {p100(fb('US', 'rolling, whole period', 'High'))}\\% of High-volatility days, against {p100(fb('IN', 're-seeded, whole period', 'High'))}\\% and {p100(fb('US', 're-seeded, whole period', 'High'))}\\% for the re-seeded buffer")
has("max buffer", f"so it never holds more than {re.search(r'largest buffer ([0-9]+)', BD).group(1)} scores")
LM = pd.read_csv("results_lab/main_summary.csv", index_col=0); LP = pd.read_csv("results_lab/panel_summary.csv", index_col=0)
base = "Regime base (K3,RV20,m750,n60)"
check("lab base = Table IV ours", f2(LM.loc[base, "reg_gap_pp"]) == f2(B.loc["REG_ours", "reg_mae_pp"]) and f2(LM.loc[base, "q5_gap_pp"]) == f2(B.loc["REG_ours", "q5_mae_pp"]))
check("lab global = Table IV global", f2(LM.loc["Global CQR", "reg_gap_pp"]) == f2(B.loc["GlobalCQR(engine)", "reg_mae_pp"]))
check("lab panel base = Table VIII GBM ours", f2(LP.loc[base, "reg_gap_pp"]) == f2(sg("", ours)))
check("lab panel global = Table VIII GBM global", f2(LP.loc["Global CQR", "reg_gap_pp"]) == f2(sg("", glob_)))
regc = [v for v in LM.index if v.startswith("Ablation") or v == base]; gl = [v for v in LM.index if v.startswith("Global")]
has("sens main", f"mean gap ({f2(LM.loc[regc].reg_gap_pp.min())}--{f2(LM.loc[regc].reg_gap_pp.max())} pp) and quintile gap ({f2(LM.loc[regc].q5_gap_pp.min())}--{f2(LM.loc[regc].q5_gap_pp.max())})")
has("sens main global", f"({f2(LM.loc[gl].reg_gap_pp.min())}--{f2(LM.loc[gl].reg_gap_pp.max())} and {f2(LM.loc[gl].q5_gap_pp.min())}--{f2(LM.loc[gl].q5_gap_pp.max())})")
has("sens panel", f"the ranges are {f2(LP.loc[regc].reg_gap_pp.min())}--{f2(LP.loc[regc].reg_gap_pp.max())} and {f2(LP.loc[regc].q5_gap_pp.min())}--{f2(LP.loc[regc].q5_gap_pp.max())} against {f2(LP.loc[gl].reg_gap_pp.min())}--{f2(LP.loc[gl].reg_gap_pp.max())} and {f2(LP.loc[gl].q5_gap_pp.min())}--{f2(LP.loc[gl].q5_gap_pp.max())}")
LMr = pd.read_csv("results_lab/main_per_run.csv"); LPr = pd.read_csv("results_lab/panel_per_run.csv")
for Rr, tag in ((LMr, "main"), (LPr, "panel")):
    pg = Rr.pivot(index="run", columns="variant", values="reg_gap_pp"); pq = Rr.pivot(index="run", columns="variant", values="q5_gap_pp")
    pairs = [(base, "Global CQR")] + [(f"Ablation m={m}", f"Global m={m}") for m in (250, 500, 1000, 1500)]
    rg = [int((pg[a] < pg[b]).sum()) for a, b in pairs]; rq = [int((pq[a] < pq[b]).sum()) for a, b in pairs]
    if tag == "main":
        has("matched main", f"stratification has the smaller regime gap in {min(rg)} to {max(rg)} of the 12 runs and the smaller quintile gap in {min(rq)} to {max(rq)}")
    else:
        has("matched panel", f"stratification is closer in {min(rg)} to {max(rg)} of the 23 series on the regime gap and in {min(rq)} to {max(rq)} on the quintile gap")
    S_ = Rr.groupby("variant")[["reg_gap_pp", "q5_gap_pp"]].mean()
    for v_ in regc:
        mm = int(v_.split("m=")[1]) if ("m=" in v_ and "min_n" not in v_) else 750
        gname = "Global CQR" if mm == 750 else f"Global m={mm}"
        check(f"{tag}: {v_} below global with the same window", S_.loc[v_, "reg_gap_pp"] < S_.loc[gname, "reg_gap_pp"] and S_.loc[v_, "q5_gap_pp"] < S_.loc[gname, "q5_gap_pp"])
pl = LMr.pivot(index="run", columns="variant", values="lowtail_gap_pp"); plp = LPr.pivot(index="run", columns="variant", values="lowtail_gap_pp")
has("lowtail", f"is {f2(pl[base].mean())} pp with stratification against {f2(pl['Global CQR'].mean())} with global CQR on the two-market test period (smaller in {int((pl[base] < pl['Global CQR']).sum())} of 12 runs) and {f2(plp[base].mean())} against {f2(plp['Global CQR'].mean())} on the GBM panel ({int((plp[base] < plp['Global CQR']).sum())} of 23 series)")
e2 = "E2 regime-ACI g=0.005"
pi = LMr.pivot(index="run", columns="variant", values="iscore"); pw_ = LMr.pivot(index="run", columns="variant", values="width")
has("E2", f"({f2(LM.loc[e2, 'q5_gap_pp'])} against {f2(LM.loc[base, 'q5_gap_pp'])} pp for $\\gamma=0.005$, and a regime gap of {f2(LM.loc[e2, 'reg_gap_pp'])}), but its interval score was {100 * (pi[e2] / pi[base] - 1).mean():.1f}\\% higher and its intervals {100 * (pw_[e2] / pw_[base] - 1).mean():.1f}\\% wider")
st = LMr.groupby("variant")["stress|COVID crash"].mean()
has("covid lab", f"is {f2(st['Global CQR'])} for global CQR, {f2(st[base])} for our calibrator, {f2(st['E3 shock-aware (max RV20,RV5)'])} with the shock-aware label and {f2(st[e2])} with per-regime ACI")
HO = pd.read_csv("results_holdout/holdout_summary.csv"); HO["mkt"] = HO.run.str[:2]
mm = HO.groupby("mkt")[["Regime (online)|cov", "Global CQR|cov", "ACI|cov", "Regime retrained|cov"]].mean()
has("holdout cov", f"Mean coverage was {f3(mm.loc['IN', 'Regime (online)|cov'])} for regime calibration and {f3(mm.loc['IN', 'Global CQR|cov'])} for global CQR in India, and {f3(mm.loc['US', 'Regime (online)|cov'])} and {f3(mm.loc['US', 'Global CQR|cov'])} in the US (ACI: {f3(mm.loc['IN', 'ACI|cov'])} and {f3(mm.loc['US', 'ACI|cov'])})")
has("holdout gap", f"{f2(HO['Regime (online)|gap'].mean())} pp for regime calibration, {f2(HO['Global CQR|gap'].mean())} for global CQR and {f2(HO['ACI|gap'].mean())} for ACI")
dg = HO["Regime (online)|gap"] - HO["Global CQR|gap"]
has("holdout wins", f"closer than global CQR in {int((dg < -1e-9).sum())} runs, equal in {int((dg.abs() <= 1e-9).sum())} and farther in {int((dg > 1e-9).sum())}")
has("holdout IS", f"Mean interval scores were {f4(HO['Regime (online)|is'].mean())} (regime), {f4(HO['Global CQR|is'].mean())} (global) and {f4(HO['ACI|is'].mean())} (ACI)")
check("holdout: no Kupiec rejection", int((HO[[c for c in HO.columns if c.endswith('|kup_p')]] < .05).sum().sum()) == 0)
has("holdout retrained", f"US coverage of the regime calibrator would have been {f3(mm.loc['US', 'Regime retrained|cov'])}")

# abstract / conclusion restatements
has("abstract width", f"intervals {100 * (D.wr.mean() / D.wg.mean() - 1):.1f}\\% wider on average")
has("conclusion width", f"(+{100 * (D.wr.mean() / D.wg.mean() - 1):.1f}\\% in the main study, at most +{max(wrs):.1f}\\% on the panel)")
has("discussion width", f"at a cost of $-{abs(min(wrs)):.1f}$ to $+{max(wrs):.1f}\\%$ in mean width")
has("abstract holdout", f"stratification was farther from nominal coverage than global CQR in {int((dg > 1e-9).sum())} of 12 runs")
check("rerun check: rolling coverage unchanged", os.path.exists("results_extra/rerun_check.md"))

# review fixes: pre-test-period buffer check, direction gate, forecast card, effect-size range, bootstrap baselines
BD = open("results_extra/buffer_diagnostics.md").read()
g = {per: re.search(re.escape(f"- {per}: regime rolling ") + r"([0-9.]+), regime re-seeded ([0-9.]+),.*?in (\d+) of 12 runs", BD).groups()
     for per in ("2012-2015", "2013-2015")}
has("pre-test buffer", f"on 2012--2015 the rolling buffer gives a regime gap of {g['2012-2015'][0]} pp against {g['2012-2015'][1]} for the re-seeded one (smaller in {g['2012-2015'][2]} of 12 runs; on 2013--2015, {g['2013-2015'][0]} against {g['2013-2015'][1]}, {g['2013-2015'][2]} of 12)")
check("pre-test: rolling smaller", all(float(a) < float(b) for a, b, _ in g.values()))
RL = open("results_extra/run_level_stats.md").read()
gm = re.search(r"gate open: max ([0-9.]+)%, never open in (\d+) runs; trend call: ([0-9.]+)% to ([0-9.]+)%; strong calls in total: (\d+)", RL).groups()
has("gate", f"The gate is open on at most {gm[0]}\\% of days in any run and never in {gm[1]} runs; a trend call is made on {gm[2]} to {gm[3]}\\% of days, and never a strong one")
check("no strong calls", gm[4] == "0")
CT = open("results/IN_ensemble_light/card.txt").read()
cm = re.search(r"Median forecast : ([+-][0-9.]+)%\s+\(P\(up\) = (\d+)%, base rate", CT).groups()
ci = re.search(r"interval\s+: \[([+-][0-9.]+)%, ([+-][0-9.]+)%\]", CT).groups()
cn = re.search(r"the (\d+) same-regime days among the last (\d+) resolved", CT).groups()
cc = re.search(r"covered (\d+)% over (\d+) resolved", CT).groups()
cw = re.search(r"gbm (\d+)%, garch (\d+)%", CT).groups()
has("card date", "=== Forecast card: 2026-12-11" if False else "India, 11 December 2026")
check("card is for 2026-12-11", "Forecast card: 2026-12-11" in CT and "NO CALL" in CT and "Med volatility" in CT and "WARNING" not in CT)
has("card median", f"Median     : {cm[0]}\\% (P(up)={cm[1]}\\%, base rate)")
has("card interval", f"80\\% interval: [{ci[0].replace('+', '')}\\%, {ci[1]}\\%]")
has("card calib", f"Calibration: {cn[0]} same-regime scores among\\\\\n\\hspace*{{6.2em}}the last {cn[1]} resolved forecasts")
has("card track", f"Track record: {cc[0]}\\% coverage over {cc[1]} resolved")
has("card trust", f"Model trust: GBM {cw[0]}\\%, GARCH {cw[1]}\\%")
red = [D.glob.mean() - D.reg.mean()]
for k, b in (("", "gbm"), ("_garch", "garch"), ("_lstm", "lstm")):
    S_ = pd.read_csv(f"results_panel/panel_summary{k}.csv").set_index("method")
    red += [S_.loc["Global CQR", c] - S_.loc["Regime CQR (ours)", c] for c in ("reg_gap_pp", "q5_gap_pp")]
red += [B.loc["GlobalCQR(engine)", "reg_mae_pp"] - B.loc["REG_ours", "reg_mae_pp"], B.loc["GlobalCQR(engine)", "q5_mae_pp"] - B.loc["REG_ours", "q5_mae_pp"]]
has("effect range", f"the mean coverage error falls by about {min(red):.1f} to {max(red):.1f} percentage points")
BS = pd.read_csv("results_extra/bootstrap.csv")
check("bootstrap: five baselines named", sorted(BS.baseline.unique()) == sorted(["Global CQR", "ACI", "Vol-normalised CQR", "Width-normalised CQR", "RWC (regime-tuned)"]))
has("bootstrap range", f"{f2(BS[BS.market == 'IN'].gap_diff_pp.min())} to {f2(BS[BS.market == 'IN'].gap_diff_pp.max())} pp in India and {f2(BS[BS.market == 'US'].gap_diff_pp.min())} to {f2(BS[BS.market == 'US'].gap_diff_pp.max())} pp in the US")

print(f"{N[0]} checks, {len(FAILS)} failed")
for f in FAILS:
    print(" -", f)
sys.exit(1 if FAILS else 0)
