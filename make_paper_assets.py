"""
make_paper_assets.py: builds every table, figure and headline number for the paper from the FROZEN result folders.
Nothing is recomputed from models: it only reads files, so it is deterministic and fast.

    python make_paper_assets.py
    python make_paper_assets.py --results results --transfer results_transfer --baseline results_baseline --live live

Inputs : results/ (12 walk-forward runs), results_transfer/, results_baseline/, live/ (optional)
Outputs: paper_assets/tables/*.csv + *.tex, paper_assets/figures/*.png + *.pdf, paper_assets/key_numbers.md
Every number quoted in the text should be copied from key_numbers.md or a table file, never typed by hand.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ALPHA, H = 0.2, 5
REGS = ["Low", "Med", "High"]
SHORT = {"Raw quantile band": "Raw", "Global CQR (rolling)": "Global CQR", "ACI (Gibbs-Candes)": "ACI",
         "Regime CQR (static)": "Regime (static)", "Regime CQR (online)": "Regime (online)",
         "Regime x coupling CQR (online)": "Regime x coupling",
         "Global CQR (re-seeded)": "Global CQR (re-seeded)", "Regime CQR (re-seeded)": "Regime (re-seeded)"}
MODELS = {"gbm": "GBM", "garch": "GARCH-t", "torch": "CNN-Transformer", "lstm": "LSTM",
          "ensemble_light": "Ensemble (GBM+GARCH)", "ensemble": "Ensemble (4 models)"}
MKT = {"IN": "India (Nifty 50)", "US": "US (S&P 500)"}


# ------------------------------------------------------------------ helpers
def tex(df, path, caption, label, fmt="%.3f"):
    body = df.to_latex(index=False, escape=True, float_format=lambda x: fmt % x)
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\\small\n" + body + f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")


def save_table(df, name, outdir, caption, label, fmt="%.3f"):
    df.to_csv(f"{outdir}/tables/{name}.csv", index=False)
    tex(df, f"{outdir}/tables/{name}.tex", caption, label, fmt)


def savefig(fig, name, outdir):
    fig.savefig(f"{outdir}/figures/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{outdir}/figures/{name}.pdf", bbox_inches="tight")


def sign_p(w, n):
    return binomtest(int(w), int(n), 0.5, alternative="greater").pvalue


INDIA_ONLY = {"Demonetisation (India) Nov-Dec 2016"}      # shown for India only (not meaningful for the US panel)


def drop_india_only(S):
    return S[~((S["mkt"] == "US") & S["window"].isin(INDIA_ONLY))]


def load_main(results):
    O, P, D, S = [], [], [], []
    for d in sorted(glob.glob(f"{results}/*_*")):
        nm = os.path.basename(d)
        mkt, model = nm.split("_", 1)
        if mkt not in ("IN", "US") or model.startswith("synthetic") or not os.path.exists(f"{d}/overall.csv"):
            continue
        for lst, f in ((O, "overall"), (P, "per_regime"), (D, "direction"), (S, "stress_windows")):
            if os.path.exists(f"{d}/{f}.csv"):
                x = pd.read_csv(f"{d}/{f}.csv"); x["mkt"], x["model"] = mkt, model; lst.append(x)
    return [pd.concat(l, ignore_index=True) for l in (O, P, D, S)]


# ------------------------------------------------------------------ tables
def tables(O, P, D, S, T, B, outdir, K):
    # T1 overall interval quality
    O = O.copy(); O["method"] = O["method"].map(SHORT)
    t1 = O.groupby("method", sort=False).agg(coverage=("coverage", "mean"), width=("avg_width", "mean"),
                                             kup=("kupiec_p", lambda s: int((s < .05).sum())),
                                             ind=("christoffersen_ind_p", lambda s: int((s < .05).sum())),
                                             cc=("christoffersen_cc_p", lambda s: int((s < .05).sum()))).reset_index()
    n = O[["mkt", "model"]].drop_duplicates().shape[0]
    t1.columns = ["Method", "Coverage", "Avg width", f"Kupiec rej. (/{n})", f"Christoff. ind. rej. (/{n})", f"Christoff. CC rej. (/{n})"]
    save_table(t1, "T1_overall_quality", outdir, f"Pooled interval quality, nominal 80\\%. Mean over {n} model/market runs; "
               "rejections counted at the 5\\% level on non-overlapping 5-day samples.", "tab:overall")

    # T2 coverage by regime
    P = P.copy(); P["method"] = P["method"].map(SHORT); P["gap"] = (P["coverage"] - (1 - ALPHA)).abs() * 100
    P["rej"] = P["kupiec_p"] < .05
    rows = []
    for mk in ["IN", "US", "ALL"]:
        q = P if mk == "ALL" else P[P.mkt == mk]
        for m, g in q.groupby("method", sort=False):
            r = {"Market": mk, "Method": m}
            for reg in ["High", "Med", "Low"]:
                r[f"Cov {reg}"] = g[g.regime == reg]["coverage"].mean()
            r["Mean gap (pp)"] = g["gap"].mean(); r["Kupiec rej."] = f"{int(g['rej'].sum())}/{len(g)}"
            r["Width"] = g["avg_width"].mean(); rows.append(r)
    save_table(pd.DataFrame(rows), "T2_coverage_by_regime", outdir,
               "Empirical coverage by volatility regime (mean over models). Gap = mean absolute deviation from 80\\% in percentage points.",
               "tab:regime")

    # T3 per model
    g = P[P.method.isin(["Global CQR", "Regime (online)"])]
    a = g.pivot_table(index=["mkt", "model"], columns="method", values="gap")
    w = g.pivot_table(index=["mkt", "model"], columns="method", values="avg_width")
    mx = g.groupby(["mkt", "model", "method"])["gap"].max().unstack()
    t3 = pd.DataFrame({"Market": a.index.get_level_values(0), "Model": [MODELS.get(m, m) for m in a.index.get_level_values(1)],
                       "Gap global (pp)": a["Global CQR"].values, "Gap regime (pp)": a["Regime (online)"].values,
                       "Worst global (pp)": mx.loc[a.index, "Global CQR"].values, "Worst regime (pp)": mx.loc[a.index, "Regime (online)"].values,
                       "Width ratio": (w["Regime (online)"] / w["Global CQR"]).values})
    save_table(t3, "T3_per_model", outdir, "Per model and market: regime gap (mean and worst over the three regimes) for global versus "
               "regime-stratified online calibration; width ratio is regime/global.", "tab:permodel", "%.2f")

    # T4 baseline
    if B is not None:
        b = B.copy()
        names = {"SWC": "SWC", "TWC": "TWC", "RWC_orig": "RWC (Schmitt tuning)", "RWC_regtuned": "RWC (tuned on regime gap)",
                 "REG_ours": "Regime (ours)", "ACI(engine)": "ACI", "GlobalCQR(engine)": "Global CQR", "REG_engine": "Regime (ours, engine)"}
        b["Method"] = b["method"].map(names)
        b["Kupiec rej. (/36)"] = b[["kupiec_rej_Low", "kupiec_rej_Med", "kupiec_rej_High"]].sum(axis=1).astype(int)
        t4 = b[["Method", "coverage", "avg_width", "reg_mae_pp", "reg_maxdev_pp", "q5_mae_pp", "q5_maxdev_pp",
                "Kupiec rej. (/36)", "width_vs_REG_ours"]]
        t4.columns = ["Method", "Coverage", "Width", "Regime gap (pp)", "Worst regime (pp)", "Quintile gap (pp)",
                      "Worst quintile (pp)", "Kupiec rej. (/36)", "Width vs ours"]
        save_table(t4, "T4_baselines", outdir, "Comparison with regime-weighted conformal calibration (Schmitt, 2026) and other calibrators, "
                   "test period 2016 onward, mean over 12 runs. RWC hyper-parameters tuned on 2013--2015.", "tab:baselines", "%.2f")

    # T5 stress windows
    if len(S):
        S = drop_india_only(S)
        s = S.groupby(["mkt", "window"]).agg(n=("n_days", "first"), raw=("cov_raw", "mean"), glob=("cov_global_online", "mean"),
                                             reg=("cov_regime_online", "mean")).reset_index()
        t5 = s.pivot(index="window", columns="mkt", values=["raw", "glob", "reg"])
        t5.columns = [f"{'Raw' if a == 'raw' else 'Global' if a == 'glob' else 'Regime'} {b}" for a, b in t5.columns]
        t5 = t5.reset_index().rename(columns={"window": "Window"})
        save_table(t5, "T5_stress_windows", outdir, "Coverage inside named stress and bull windows (mean over models; windows are approximate and short).",
                   "tab:stress", "%.2f")

    # T6 transfer
    if T is not None:
        t = T.copy()
        gp = t.pivot_table(index=["label", "target"], columns="method", values="mean_abs_dev_pp")[
            ["own_regime", "own_global", "pooled_regime", "src_regime", "src_global"]].reset_index()
        gp.columns = ["Regime labels", "Target", "Own regime", "Own global", "Pooled regime", "Other-market regime", "Other-market global"]
        save_table(gp, "T6_transfer_gap", outdir, "Cross-market transfer of calibration: mean gap from 80\\% coverage (pp), mean over models.",
                   "tab:transfer", "%.2f")
        kp = t.pivot_table(index=["label", "target"], columns="method", values="kupiec_rej")[
            ["own_regime", "own_global", "pooled_regime", "src_regime", "src_global"]].reset_index()
        kp.columns = gp.columns
        save_table(kp, "T6b_transfer_kupiec", outdir, "Kupiec rejections (of 18 model/regime cells) under each calibration source.",
                   "tab:transferk", "%.0f")

    # T7 direction
    d = D[D.regime == "ALL"].copy()
    t7 = pd.DataFrame({"Market": d["mkt"], "Model": d["model"].map(lambda m: MODELS.get(m, m)),
                       "Accuracy (median sign)": d["acc_always_call"], "Always-up baseline": d["base_rate_up"],
                       "Brier P(up)": d["brier_p_cal"] if "brier_p_cal" in d else d["brier_p_up"],   # calibrated, before the gate
                       "Brier P(up) after gate": d["brier_p_up"], "Brier constant": d["brier_const"]})
    save_table(t7.sort_values(["Market", "Model"]), "T7_direction", outdir,
               "Directional skill: no model beats the always-up baseline or the constant-probability Brier score.", "tab:direction")


# ------------------------------------------------------------------ figures
def figures(O, P, D, S, T, B, results, outdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    P = P.copy(); P["m"] = P["method"].map(SHORT)

    # F1 coverage by regime
    meths = ["Raw", "Global CQR", "ACI", "Regime (online)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, mk in zip(axes, ["IN", "US"]):
        for k, m in enumerate(meths):
            g = P[(P.mkt == mk) & (P.m == m)].groupby("regime")["coverage"]
            mean, lo, hi = g.mean().reindex(REGS), g.min().reindex(REGS), g.max().reindex(REGS)
            ax.bar(np.arange(3) + (k - 1.5) * 0.2, mean, 0.2, yerr=[mean - lo, hi - mean], capsize=2, label=m, error_kw={"lw": .8})
        ax.axhline(1 - ALPHA, color="k", ls="--", lw=1); ax.set_ylim(0.6, 0.95)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{r} vol" for r in REGS]); ax.set_title(MKT[mk])
    axes[0].set_ylabel("Empirical coverage"); axes[0].legend(fontsize=7)   # caption: bars = mean, whiskers = min-max over 6 models
    fig.tight_layout(); savefig(fig, "F1_coverage_by_regime", outdir); plt.close(fig)

    # F2 per-model gap
    g = P[P.m.isin(["Global CQR", "Regime (online)"])].copy(); g["gap"] = (g.coverage - 0.8).abs() * 100
    a = g.groupby(["mkt", "model", "m"])["gap"].mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, mk in zip(axes, ["IN", "US"]):
        x = a.loc[mk]; idx = np.arange(len(x))
        ax.bar(idx - .18, x["Global CQR"], .36, label="Global CQR"); ax.bar(idx + .18, x["Regime (online)"], .36, label="Regime (online)")
        ax.set_xticks(idx); ax.set_xticklabels([MODELS.get(m, m).replace(" (", "\n(") for m in x.index], fontsize=7); ax.set_title(MKT[mk])
    axes[0].set_ylabel("Mean gap from 80% coverage (pp)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); savefig(fig, "F2_gap_by_model", outdir); plt.close(fig)

    # F3 rolling coverage and F7 recent forecasts (headline model: ensemble_light)
    fig3, ax3 = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=False)
    fig7, ax7 = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for i, mk in enumerate(["IN", "US"]):
        f = f"{results}/{mk}_ensemble_light/predictions.csv"
        if not os.path.exists(f):
            continue
        p = pd.read_csv(f, parse_dates=["date"]).dropna(subset=["y"]).set_index("date")
        for col, lab in (("global_online", "Global CQR"), ("regime_online", "Regime (online)")):
            v = ((p.y < p[f"{col}_lo"]) | (p.y > p[f"{col}_hi"])).astype(float)
            ax3[i].plot(p.index, 1 - v.rolling(120).mean(), lw=1, label=lab)
        ax3[i].axhline(.8, color="k", ls="--", lw=1)
        se = np.sqrt(.8 * .2 / (120 / H))          # 120 overlapping 5-day outcomes ~ 24 independent ones
        ax3[i].axhspan(.8 - 2 * se, .8 + 2 * se, color="C2", alpha=.08, label="approx. 95% sampling band")
        for a_, b_ in (("2020-02-20", "2020-04-30"), ("2022-01-03", "2022-10-31")):
            ax3[i].axvspan(pd.Timestamp(a_), pd.Timestamp(b_), color="grey", alpha=.15)
        ax3[i].set_ylabel("Rolling 120-day coverage"); ax3[i].set_title(MKT[mk]); ax3[i].legend(fontsize=7)
        r = p.iloc[-150:]
        miss = (r.y < r.regime_online_lo) | (r.y > r.regime_online_hi)
        ax7[i].fill_between(r.index, r.regime_online_lo, r.regime_online_hi, alpha=.25, label="Calibrated 80% interval")
        ax7[i].plot(r.index, r.q50, lw=1, label="Median forecast")
        ax7[i].plot(r.index[~miss], r.y[~miss], "k.", ms=3, label="Realised 5-day return")
        ax7[i].plot(r.index[miss], r.y[miss], "r.", ms=5, label="Outside interval")
        ax7[i].axhline(0, color="grey", lw=.5); ax7[i].set_title(MKT[mk]); ax7[i].tick_params(axis="x", rotation=30)
    ax7[0].legend(fontsize=6)
    fig3.tight_layout(); savefig(fig3, "F3_rolling_coverage", outdir); plt.close(fig3)
    fig7.tight_layout(); savefig(fig7, "F7_recent_forecasts", outdir); plt.close(fig7)

    # F4 stress windows
    if len(S):
        S = drop_india_only(S)
        s = S.groupby(["mkt", "window"])[["cov_raw", "cov_global_online", "cov_regime_online"]].mean()
        order = ["China deval. / Aug-2015 selloff", "Demonetisation (India) Nov-Dec 2016", "Feb-2018 vol spike",
                 "IL&FS / NBFC crisis", "COVID crash", "Post-COVID bull", "SVB / banking stress", "2022 bear market",
                 "Aug-2024 yen-carry spike", "Election-result crash Jun-2024", "Apr-2025 tariff shock"]   # chronological
        fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.9), sharey=True)
        for ax, mk in zip(axes, ["IN", "US"]):
            x = s.loc[mk]; x = x.loc[[w for w in order if w in x.index] + [w for w in x.index if w not in order]]
            idx = np.arange(len(x))
            for k, (c, l) in enumerate((("cov_raw", "Raw"), ("cov_global_online", "Global CQR"), ("cov_regime_online", "Regime (online)"))):
                ax.bar(idx + (k - 1) * .27, x[c], .27, label=l)
            ax.axhline(.8, color="k", ls="--", lw=1); ax.set_xticks(idx)
            ax.set_xticklabels(x.index, fontsize=6.5, rotation=15, ha="right")
            ax.set_ylim(.4, 1.0); ax.set_ylabel("Coverage", fontsize=7); ax.set_title(MKT[mk], fontsize=8, pad=2)
            ax.tick_params(axis="y", labelsize=7)
        h_, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=.6); savefig(fig, "F4_stress_windows", outdir); plt.close(fig)

    # F5 transfer
    if T is not None:
        labs = [l for l in ["relative", "absolute_expanding", "absolute_fixed"] if l in set(T.label)]
        fig, axes = plt.subplots(2, len(labs), figsize=(4 * len(labs), 6), squeeze=False, sharey=True)
        order = [("own_regime", "Own regime"), ("pooled_regime", "Pooled"), ("src_regime", "Other mkt, regime"),
                 ("src_global", "Other mkt, global"), ("own_global", "Own global")]
        for i, tg in enumerate(["IN", "US"]):
            for j, lb in enumerate(labs):
                d = T[(T.target == tg) & (T.label == lb)].set_index("method")["mean_abs_dev_pp"]
                axes[i][j].bar(range(len(order)), [d[o] for o, _ in order], color=["C2", "C1", "C3", "C3", "C0"])
                axes[i][j].set_xticks(range(len(order))); axes[i][j].set_xticklabels([n for _, n in order], rotation=40, ha="right", fontsize=7)
                axes[i][j].set_title(f"Target {tg} | {lb}", fontsize=9)
        axes[0][0].set_ylabel("Mean gap from 80% (pp)"); axes[1][0].set_ylabel("Mean gap from 80% (pp)")
        fig.tight_layout(); savefig(fig, "F5_transfer", outdir); plt.close(fig)

    # F6 baselines
    if B is not None:
        names = {"SWC": "SWC", "TWC": "TWC", "RWC_orig": "RWC\n(Schmitt)", "RWC_regtuned": "RWC\n(regime-tuned)", "REG_ours": "Regime\n(ours)",
                 "ACI(engine)": "ACI", "GlobalCQR(engine)": "Global\nCQR"}
        b = B[B.method.isin(names)].set_index("method").loc[list(names)]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for ax, c, t_ in zip(axes, ["reg_mae_pp", "q5_mae_pp"], ["3 regimes (ours)", "5 volatility quintiles (Schmitt-style)"]):
            ax.bar(range(len(b)), b[c], color=["C0" if m != "REG_ours" else "C2" for m in b.index])
            ax.set_xticks(range(len(b))); ax.set_xticklabels([names[m] for m in b.index], fontsize=7); ax.set_title(t_, fontsize=9)
        axes[0].set_ylabel("Mean gap from 80% (pp), 2016+")
        fig.tight_layout(); savefig(fig, "F6_baselines", outdir); plt.close(fig)


# ------------------------------------------------------------------ live
def live_summary(live, outdir):
    """Prospective coverage from the live logs, with outcomes resolved from live/prices_*.parquet."""
    rows = []
    for mk in ("IN", "US"):
        lf, pf = f"{live}/predictions_log_{mk}_ensemble_light.csv", f"{live}/prices_{mk}.parquet"
        if not (os.path.exists(lf) and os.path.exists(pf)):
            continue
        lg = pd.read_csv(lf, parse_dates=["date"]).sort_values("logged_at").drop_duplicates("date", keep="first")
        px = pd.read_parquet(pf)["close"]; px.index = pd.to_datetime(px.index)
        lg = lg[lg["date"] >= pd.Timestamp("2026-12-11")]          # first genuinely prospective forecast (made before its outcome)
        n_live = len(lg)
        pos = px.index.get_indexer(lg["date"])
        fut = np.where((pos >= 0) & (pos + H < len(px)), pos + H, -1)
        ok = fut >= 0
        y = np.full(len(lg), np.nan)
        y[ok] = np.log(px.values[fut[ok]] / px.values[pos[ok]])
        lg = lg.assign(y=y).dropna(subset=["y"])
        for v in ["raw", "global_online", "regime_online"]:
            hit = ((lg.y >= lg[f"{v}_lo"]) & (lg.y <= lg[f"{v}_hi"])).mean() if len(lg) else np.nan
            rows.append({"Market": mk, "Method": v, "Live forecasts logged": int(n_live),
                         "Resolved": int(len(lg)), "Coverage": hit})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ key numbers
def key_numbers(O, P, D, S, T, B, live_df, results, outdir):
    L = ["# Key numbers (generated; copy from here, never type by hand)\n"]
    n = O[["mkt", "model"]].drop_duplicates().shape[0]
    p0 = pd.read_csv(sorted(glob.glob(f"{results}/IN_*/predictions.csv"))[0], parse_dates=["date"])
    L.append(f"- Runs: {n} model/market combinations; walk-forward evaluation {p0.date.min().date()} to {p0.date.max().date()} (India).")
    P = P.copy(); P["gap"] = (P.coverage - .8).abs() * 100; P["rej"] = P.kupiec_p < .05
    L.append("\n## Calibration by regime (mean gap from 80%, pp; Kupiec rejections over all cells)")
    L.append(P.groupby("method")[["gap"]].mean().join(P.groupby("method")["rej"].sum().rename("rejections")).round(2).to_markdown())
    pv = P.pivot_table(index=["mkt", "model", "regime"], columns="method", values="gap")
    for b in ["Global CQR (rolling)", "ACI (Gibbs-Candes)", "Raw quantile band"]:
        w, nn = int((pv["Regime CQR (online)"] < pv[b]).sum()), len(pv)
        L.append(f"- Regime(online) closer to 80% than {b}: {w}/{nn} cells (one-sided sign test p={sign_p(w, nn):.4f}; cells are correlated, indicative only)")
        for reg in REGS:
            q = pv.xs(reg, level="regime"); w2 = int((q["Regime CQR (online)"] < q[b]).sum())
            L.append(f"    - {reg}: {w2}/{len(q)} (p={sign_p(w2, len(q)):.3f})")
    wd = P[P.method.isin(["Global CQR (rolling)", "Regime CQR (online)", "ACI (Gibbs-Candes)"])].pivot_table(
        index=["mkt", "model", "regime"], columns="method", values="avg_width")
    L.append("- Mean width ratio regime/global by regime: " + ", ".join(f"{r}={(wd['Regime CQR (online)'] / wd['Global CQR (rolling)']).xs(r, level='regime').mean():.3f}" for r in REGS))
    L.append("- Mean width ratio ACI/global by regime: " + ", ".join(f"{r}={(wd['ACI (Gibbs-Candes)'] / wd['Global CQR (rolling)']).xs(r, level='regime').mean():.3f}" for r in REGS))
    d = D[D.regime == "ALL"]
    L.append(f"\n## Direction\n- Runs where median-sign accuracy beats always-up: {int((d.acc_always_call > d.base_rate_up).sum())}/{len(d)}; "
             f"runs where P(up) Brier beats the constant: {int((d.brier_p_up < d.brier_const).sum())}/{len(d)}")
    if T is not None:
        L.append("\n## Transfer (mean gap pp by label/target/method)")
        L.append(T.pivot_table(index=["label", "target"], columns="method", values="mean_abs_dev_pp").round(2).to_markdown())
    if B is not None:
        L.append("\n## Baselines (2016+; mean over runs)")
        L.append(B.set_index("method")[["avg_width", "reg_mae_pp", "reg_maxdev_pp", "q5_mae_pp", "q5_maxdev_pp"]].round(3).to_markdown())
    if live_df is not None and len(live_df):
        L.append("\n## Live (prospective)\n" + live_df.round(3).to_markdown(index=False))
    open(f"{outdir}/key_numbers.md", "w").write("\n".join(L) + "\n")


def baseline_wins(baseline, outdir):
    """Win counts REG_ours vs each baseline per metric, appended to key_numbers.md."""
    f = f"{baseline}/per_run.csv"
    if not os.path.exists(f):
        return
    R = pd.read_csv(f); out = ["\n## Baseline win counts (REG_ours has the smaller gap; sign-test p, correlated runs)"]
    for metric in ["reg_mae_pp", "reg_maxdev_pp", "q5_mae_pp", "q5_maxdev_pp"]:
        pv = R.pivot_table(index=["mkt", "model"], columns="method", values=metric)
        out.append(f"- {metric}: " + "; ".join(
            f"vs {b}: {int((pv['REG_ours'] < pv[b]).sum())}/{len(pv)} (p={sign_p((pv['REG_ours'] < pv[b]).sum(), len(pv)):.3f})"
            for b in ["RWC_regtuned", "RWC_orig", "TWC", "SWC", "ACI(engine)", "GlobalCQR(engine)"]))
    pv = R.pivot_table(index=["mkt", "model"], columns="method", values="reg_mae_pp")
    for m in ("IN", "US"):
        s = pv.loc[m]
        out.append(f"- {m}: REG_ours beats RWC_regtuned in {int((s.REG_ours < s.RWC_regtuned).sum())}/6 runs "
                   f"(mean gap {s.REG_ours.mean():.2f} vs {s.RWC_regtuned.mean():.2f} pp)")
    with open(f"{outdir}/key_numbers.md", "a") as fh:
        fh.write("\n".join(out) + "\n")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--transfer", default="results_transfer")
    ap.add_argument("--baseline", default="results_baseline"); ap.add_argument("--live", default="live")
    ap.add_argument("--out", default="paper_assets")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/tables", exist_ok=True); os.makedirs(f"{a.out}/figures", exist_ok=True)
    O, P, D, S = load_main(a.results)
    T = pd.read_csv(f"{a.transfer}/summary.csv") if os.path.exists(f"{a.transfer}/summary.csv") else None
    B = pd.read_csv(f"{a.baseline}/summary.csv") if os.path.exists(f"{a.baseline}/summary.csv") else None
    B = B.rename(columns={B.columns[0]: "method"}) if B is not None else None
    for nm, x in (("transfer", T), ("baseline", B)):
        if x is None:
            print(f"[{nm} results not found, those tables/figures are skipped]")
    live_df = live_summary(a.live, a.out) if os.path.isdir(a.live) else None
    if live_df is not None and len(live_df):
        save_table(live_df, "T8_live", a.out, "Prospective (live) coverage of forecasts made before their outcome was known.", "tab:live")
    tables(O, P, D, S, T, B, a.out, None)
    figures(O, P, D, S, T, B, a.results, a.out)
    key_numbers(O, P, D, S, T, B, live_df, a.results, a.out)
    baseline_wins(a.baseline, a.out)
    print("wrote:"); [print("  ", p) for p in sorted(glob.glob(f"{a.out}/**/*.*", recursive=True))]
