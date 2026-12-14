"""
evaluate_panel.py: summarise results_panel/ (run_panel.py): calibration by regime, Kupiec/Christoffersen, Winkler score,
scale-normalised baselines, and PANEL-LEVEL inference with the series as the unit (paired differences, Wilcoxon,
bootstrap over series). Everything is computed from the saved predictions; nothing is hand-typed.

    python evaluate_panel.py
Outputs: results_panel/per_series.csv, panel_summary.csv, panel_inference.csv, panel_summary.md, T9_panel.tex
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
from evaluate import kupiec, christoffersen

ALPHA, H, BURN, M_ROLL, MIN_WIN = 0.2, 5, 250, 750, 100
REG = ["Low", "Med", "High"]
GROUP = lambda n: ("synthetic" if n.startswith("SYN") else "index" if n in ("UK_FTSE", "JP_N225", "DE_DAX")
                   else "in_stock" if n in ("RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "ITC", "LT", "SBIN",
                                            "HINDUNILVR", "BHARTIARTL") else "us_stock")


def winkler(y, lo, hi, a=ALPHA):
    return (hi - lo) + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0)


def norm_c(S, sig, positions):
    z = S / sig
    out = np.full(len(positions), np.nan)
    for j, t in enumerate(positions):
        hi = t - H; lo = max(0, hi - M_ROLL + 1)
        if hi - lo + 1 < MIN_WIN:
            continue
        s = np.sort(z[lo:hi + 1]); k = int(np.ceil((len(s) + 1) * (1 - ALPHA)))
        out[j] = s[-1] if k > len(s) else s[max(k, 1) - 1]
    return out


def metrics(P, name, lo, hi, pos):
    T = P.iloc[pos]; y = T["y"].values; reg = T["vol_regime"].values
    mis = ((y < lo) | (y > hi)).astype(float)
    row = {"coverage": 1 - mis.mean(), "avg_width": float(np.mean(hi - lo)), "iscore": float(np.mean(winkler(y, lo, hi)))}
    devs, rej = [], 0
    no = np.arange(len(T))[::H]
    for r in REG:
        k = reg == r
        if k.sum() < 30:
            continue
        devs.append(abs(1 - mis[k].mean() - (1 - ALPHA)))
        kn = no[reg[no] == r]
        if len(kn) >= 20 and kupiec(mis[kn].astype(int), ALPHA)[1] < 0.05:
            rej += 1
    row["reg_gap_pp"] = 100 * np.mean(devs); row["kupiec_rej_regimes"] = rej
    if T["rv21"].notna().all():                 # neutral metric: five quintiles of RV21 over the evaluation period
        q = pd.qcut(T["rv21"].values, 5, labels=False, duplicates="drop")
        d5 = [abs(1 - mis[q == k].mean() - (1 - ALPHA)) for k in np.unique(q) if (q == k).sum() >= 30]
        row["q5_gap_pp"] = 100 * np.mean(d5)
    else:
        row["q5_gap_pp"] = np.nan
    row["kupiec_pooled_p"] = kupiec(mis[no].astype(int), ALPHA)[1]
    _, p_ind, p_cc = christoffersen(mis[no].astype(int), ALPHA)
    row["chr_ind_p"], row["chr_cc_p"] = p_ind, p_cc
    return row


def rv21_by_name():
    """21-day realised volatility (annualised) of each panel series, from the cached closes (neutral quintile metric)."""
    import run_panel as rp
    out = {}
    for name, sym in {**rp.INDICES, **rp.US_STOCKS, **rp.IN_STOCKS}.items():
        try:
            c = rp.download(sym)
            out[name] = np.log(c).diff().rolling(21).std() * np.sqrt(252)
        except Exception as e:                      # keep going; the quintile column is then NaN for that series
            print(f"rv21 unavailable for {name}: {e}")
    return out


def per_series(results, backend="gbm"):
    rows = []
    rv21 = rv21_by_name()
    for d in sorted(glob.glob(f"{results}/*_{backend}")):
        name = os.path.basename(d)[:-(len(backend) + 1)]
        P = pd.read_csv(f"{d}/predictions.csv", parse_dates=["date"]).dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
        pos = np.arange(BURN, len(P))
        P["rv21"] = rv21[name].reindex(P["date"].values).values if name in rv21 else np.nan
        S = np.maximum(P["q10"].values - P["y"].values, P["y"].values - P["q90"].values)
        sv = np.maximum(P["rv20"].values * np.sqrt(H / 252), 1e-9); sw = np.maximum(P["q90"].values - P["q10"].values, 1e-9)
        q10, q90 = P["q10"].values, P["q90"].values
        T = P.iloc[pos]
        cv, cw = norm_c(S, sv, pos), norm_c(S, sw, pos)
        ok = ~np.isnan(cv) & ~np.isnan(cw)
        pos, T, cv, cw = pos[ok], T[ok], cv[ok], cw[ok]
        iv = {"Raw band": (T["raw_lo"].values, T["raw_hi"].values),
              "Global CQR": (T["global_online_lo"].values, T["global_online_hi"].values),
              "ACI": (T["aci_lo"].values, T["aci_hi"].values),
              "Regime CQR (ours)": (T["regime_online_lo"].values, T["regime_online_hi"].values),
              "Vol-normalised CQR": (q10[pos] - cv * sv[pos], q90[pos] + cv * sv[pos]),
              "Width-normalised CQR": (q10[pos] - cw * sw[pos], q90[pos] + cw * sw[pos])}
        if "regime_online_reseed_lo" in T:          # earlier design of the engine, kept for comparison
            iv["Regime CQR (re-seeded)"] = (T["regime_online_reseed_lo"].values, T["regime_online_reseed_hi"].values)
        for m, (lo, hi) in iv.items():
            rows.append({"series": name, "group": GROUP(name), "method": m, "n_eval": len(pos), **metrics(P, m, lo, hi, pos)})
    return pd.DataFrame(rows)


def main(results, backend="gbm"):
    per = per_series(results, backend)
    if per.empty:
        raise SystemExit(f'No predictions found under {results}/*_{backend} - run run_panel.py first (check {results}/panel_log.txt).')
    sfx = "" if backend == "gbm" else f"_{backend}"
    per.to_csv(f"{results}/per_series{sfx}.csv", index=False)
    ns = per.series.nunique()
    summ = per.groupby("method").agg(reg_gap_pp=("reg_gap_pp", "mean"), q5_gap_pp=("q5_gap_pp", "mean"),
                                     kupiec_rej_regimes=("kupiec_rej_regimes", "sum"),
                                     iscore=("iscore", "mean"), width=("avg_width", "mean"), coverage=("coverage", "mean"),
                                     chr_ind_rej=("chr_ind_p", lambda x: int((x < .05).sum())),
                                     chr_cc_rej=("chr_cc_p", lambda x: int((x < .05).sum()))).sort_values("reg_gap_pp")
    summ.to_csv(f"{results}/panel_summary{sfx}.csv")
    ours = per[per.method == "Regime CQR (ours)"].set_index("series")
    rng = np.random.default_rng(0); inf = []
    for scope, sel in [("all", ours.index)] + [(g, ours.index[ours.group == g]) for g in sorted(ours.group.unique())]:
        for m in summ.index:
            if m == "Regime CQR (ours)":
                continue
            o = per[per.method == m].set_index("series").loc[sel]
            dg = (o.reg_gap_pp - ours.loc[sel].reg_gap_pp).values                    # >0: ours closer to 80%
            di = 100 * (o.iscore - ours.loc[sel].iscore).values / o.iscore.values   # >0: ours lower interval score (%)
            if len(dg) < 3:
                continue
            bm = [rng.choice(dg, len(dg)).mean() for _ in range(10000)]
            bi = [rng.choice(di, len(di)).mean() for _ in range(10000)]
            try:
                pw = wilcoxon(dg, alternative="greater").pvalue
            except ValueError:
                pw = np.nan
            inf.append({"scope": scope, "n_series": len(dg), "baseline": m, "gap_diff_pp": dg.mean(),
                        "gap_ci_lo": np.percentile(bm, 2.5), "gap_ci_hi": np.percentile(bm, 97.5),
                        "ours_closer": int((dg > 0).sum()), "wilcoxon_p": pw,
                        "ours_closer_q5": int((o.q5_gap_pp.values - ours.loc[sel].q5_gap_pp.values > 0).sum()),
                        "iscore_gain_pct": di.mean(), "is_ci_lo": np.percentile(bi, 2.5), "is_ci_hi": np.percentile(bi, 97.5)})
    inf = pd.DataFrame(inf); inf.to_csv(f"{results}/panel_inference{sfx}.csv", index=False)
    with open(f"{results}/panel_summary{sfx}.md", "w") as f:
        f.write(f"# Panel results ({ns} series; {backend}; walk-forward from 2012)\n\n" + summ.round(4).to_markdown() +
                "\n\n## Paired inference with the series as the unit (diff = baseline - ours; positive favours ours)\n\n" +
                inf.round(4).to_markdown(index=False) + "\n")
    # LaTeX snippet for the paper (all series pooled)
    a = inf[inf.scope == "all"].set_index("baseline")
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Calibrator & Gap (pp) & Kupiec rej. & Interval score & Ours closer \\\\", "\\midrule"]
    for m, r in summ.iterrows():
        lines.append(f"{m} & {r.reg_gap_pp:.2f} & {int(r.kupiec_rej_regimes)} & {r.iscore:.4f} & "
                     + ("--" if m == "Regime CQR (ours)" else f"{int(a.loc[m, 'ours_closer'])}/{ns}") + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(f"{results}/T9_panel{sfx}.tex", "w").write("\n".join(lines) + "\n")
    print(open(f"{results}/panel_summary{sfx}.md").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results_panel")
    ap.add_argument("--backend", default="gbm")
    a = ap.parse_args(); main(a.results, a.backend)
