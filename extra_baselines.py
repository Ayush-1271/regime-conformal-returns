"""
extra_baselines.py: reviewer-requested additions, computed on the FROZEN walk-forward predictions (no re-training).

  1. Scale-normalised (locally adaptive) CQR baselines, same 750-score rolling protocol as global CQR:
        SCQR_vol   : score / sigma_t with sigma_t = RV21_t * sqrt(5/252)   (volatility-normalised)
        SCQR_width : score / (q90 - q10)                                    (band-width-normalised)
     interval = [q10 - c_t * sigma_t, q90 + c_t * sigma_t], c_t = finite-sample quantile of the last 750 RESOLVED
     normalised scores (indices <= t-5), exactly as in schmitt_baseline.reg_ours.
  2. Winkler interval score (alpha = 0.2; lower is better) for every calibrator, next to coverage/width/gaps.
  3. Moving-block bootstrap (blocks of 20 days, days resampled JOINTLY across the 6 forecasters of a market, so the
     independent unit is the market history) for the differences in the three-regime gap and the interval score.

Test period = 2016 onward (same as schmitt_baseline). RWC/TWC/SWC use the frozen tuned parameters in
results_baseline/tuned_params.csv (not re-tuned).

    python extra_baselines.py            # needs results/, results_baseline/tuned_params.csv, data/raw (cached prices)
Outputs: results_extra/per_run.csv, summary.csv, bootstrap.csv, summary.md
"""
import argparse, glob, os
import numpy as np
import pandas as pd
from schmitt_baseline import (features, load, q_series, reg_ours, evaluate, ALPHA, H, BURN, VAL_END, REGIMES)

M_ROLL, MIN_WIN = 750, 100
BOOT_REPS, BLOCK, SEED = 2000, 20, 0


def winkler(y, lo, hi, a=ALPHA):
    return (hi - lo) + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0)


def norm_c(S, sig, positions, m=M_ROLL):
    """Rolling finite-sample quantile of normalised scores S/sig using only scores resolved by t (index <= t-H)."""
    z = S / sig
    out = np.full(len(positions), np.nan)
    for j, t in enumerate(positions):
        hi = t - H
        lo = max(0, hi - m + 1)
        if hi - lo + 1 < MIN_WIN:
            continue
        s = np.sort(z[lo:hi + 1])
        k = int(np.ceil((len(s) + 1) * (1 - ALPHA)))
        out[j] = s[-1] if k > len(s) else s[max(k, 1) - 1]
    return out


def intervals(P, test, tuned):
    """Return {method: (lo, hi)} on the test positions."""
    S, Zm = P["s"].values, P[["z1", "z2"]].values
    q10, q90 = P["q10"].values, P["q90"].values
    T = P.iloc[test]
    out = {"Raw band": (T["raw_lo"].values, T["raw_hi"].values),
           "Global CQR": (T["global_online_lo"].values, T["global_online_hi"].values),
           "ACI": (T["aci_lo"].values, T["aci_hi"].values),
           "Regime CQR (engine)": (T["regime_online_lo"].values, T["regime_online_hi"].values)}
    c = reg_ours(S, P["vol_regime"].values, 750, test)          # same protocol/definition as Table IV (REG_ours)
    out["Regime CQR (ours)"] = (q10[test] - c, q90[test] + c)
    sv = (P["rv21"].values * np.sqrt(H / 252))
    c = norm_c(S, sv, test); out["Vol-normalised CQR"] = (q10[test] - c * sv[test], q90[test] + c * sv[test])
    sw = np.maximum(q90 - q10, 1e-9)
    c = norm_c(S, sw, test); out["Width-normalised CQR"] = (q10[test] - c * sw[test], q90[test] + c * sw[test])
    for name, lab in (("RWC_regtuned", "RWC (regime-tuned)"), ("RWC_orig", "RWC (paper tuning)"),
                      ("TWC", "TWC"), ("SWC", "SWC")):
        t = tuned[tuned.method == name]
        if len(t):
            r = t.iloc[0]
            c = q_series(S, Zm, int(r.m), float(r.lam), float(r.h), test)
            out[lab] = (q10[test] - c, q90[test] + c)
    return out


def main(results, tuned_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    feats = features()
    tuned_all = pd.read_csv(tuned_path)
    models = sorted({os.path.basename(p).split("_", 1)[1] for p in glob.glob(f"{results}/IN_*")
                     if os.path.isdir(f"{results}/US_{os.path.basename(p).split('_', 1)[1]}") and "synthetic" not in p})
    rows, store = [], {}
    for mkt in ("IN", "US"):
        for model in models:
            P = load(results, mkt, model, feats)
            dates = P["date"]
            pos_all = np.arange(BURN, len(P))
            test = pos_all[(dates.iloc[pos_all] > pd.Timestamp(VAL_END)).values]
            tuned = tuned_all[(tuned_all.mkt == mkt) & (tuned_all.model == model)]
            T = P.iloc[test]
            for name, (lo, hi) in intervals(P, test, tuned).items():
                ok = ~np.isnan(lo)
                r = evaluate(T, lo, hi, name, {"mkt": mkt, "model": model})
                r["interval_score"] = float(np.nanmean(winkler(T["y"].values, lo, hi)))
                rows.append(r)
                miss = ((T["y"].values < lo) | (T["y"].values > hi)).astype(float)
                miss[~ok] = np.nan
                store[(mkt, model, name)] = (miss, winkler(T["y"].values, lo, hi), T["vol_regime"].values, T["date"].values)
    per = pd.DataFrame(rows)
    per.to_csv(f"{outdir}/per_run.csv", index=False)
    summ = per.groupby("method")[["coverage", "avg_width", "reg_mae_pp", "reg_maxdev_pp", "q5_mae_pp", "interval_score"]].mean()
    summ["kupiec_rej_cells"] = per.groupby("method").apply(
        lambda g: int(sum((g[f"kupiec_p_{r}"] < 0.05).sum() for r in REGIMES)))
    summ = summ.sort_values("reg_mae_pp"); summ.to_csv(f"{outdir}/summary.csv")

    # wins of our method against each baseline (per run, on the 3-regime gap and on the interval score)
    base = per[per.method == "Regime CQR (ours)"].set_index(["mkt", "model"])
    wins = []
    for m in summ.index:
        if m == "Regime CQR (ours)":
            continue
        o = per[per.method == m].set_index(["mkt", "model"])
        wins.append({"vs": m, "gap_wins": int((base.reg_mae_pp < o.reg_mae_pp).sum()),
                     "quintile_wins": int((base.q5_mae_pp < o.q5_mae_pp).sum()),
                     "iscore_wins": int((base.interval_score < o.interval_score).sum()), "runs": len(o)})
    wins = pd.DataFrame(wins); wins.to_csv(f"{outdir}/wins.csv", index=False)

    # ---------------- moving-block bootstrap at market level (days resampled jointly over forecasters)
    rng = np.random.default_rng(SEED)
    comps = [("Global CQR", "Regime CQR (ours)"), ("ACI", "Regime CQR (ours)"),
             ("Vol-normalised CQR", "Regime CQR (ours)"), ("Width-normalised CQR", "Regime CQR (ours)"),
             ("RWC (regime-tuned)", "Regime CQR (ours)")]
    boot = []
    for mkt in ("IN", "US"):
        n = len(store[(mkt, models[0], "Global CQR")][0])
        keys = {m: [store[(mkt, mod, m)] for mod in models] for m in {a for c in comps for a in c}}
        nb = int(np.ceil(n / BLOCK))
        def stat(idx):
            res = {}
            for m, lst in keys.items():
                gaps, isc = [], []
                for miss, ws, reg, _ in lst:
                    mi, rg = miss[idx], reg[idx]
                    g = []
                    for r in REGIMES:
                        k = (rg == r) & ~np.isnan(mi)
                        if k.sum() >= 30:
                            g.append(abs(1 - mi[k].mean() - (1 - ALPHA)))
                    gaps.append(100 * np.mean(g)); isc.append(np.nanmean(ws[idx]))
                res[m] = (np.mean(gaps), np.mean(isc))
            return res
        point = stat(np.arange(n))
        reps = {c: [] for c in comps}
        for _ in range(BOOT_REPS):
            starts = rng.integers(0, n - BLOCK + 1, nb)
            idx = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]
            s = stat(idx)
            for a, b in comps:
                reps[(a, b)].append((s[a][0] - s[b][0], s[a][1] - s[b][1]))
        for a, b in comps:
            arr = np.array(reps[(a, b)])
            boot.append({"market": mkt, "baseline": a, "ours": b,
                         "gap_diff_pp": point[a][0] - point[b][0],
                         "gap_boot_mean": arr[:, 0].mean(),
                         "gap_lo": point[a][0] - point[b][0] + np.percentile(arr[:, 0] - arr[:, 0].mean(), 2.5),
                         "gap_hi": point[a][0] - point[b][0] + np.percentile(arr[:, 0] - arr[:, 0].mean(), 97.5),
                         "iscore_diff": point[a][1] - point[b][1],
                         "is_lo": point[a][1] - point[b][1] + np.percentile(arr[:, 1] - arr[:, 1].mean(), 2.5),
                         "is_hi": point[a][1] - point[b][1] + np.percentile(arr[:, 1] - arr[:, 1].mean(), 97.5)})
    boot = pd.DataFrame(boot); boot.to_csv(f"{outdir}/bootstrap.csv", index=False)
    with open(f"{outdir}/summary.md", "w") as f:
        f.write("# Extra baselines (test 2016+, mean over 12 runs)\n\n" + summ.round(4).to_markdown() +
                "\n\n## Wins of regime CQR over each baseline (out of 12 runs)\n\n" + wins.to_markdown(index=False) +
                f"\n\n## Moving-block bootstrap ({BOOT_REPS} reps, block {BLOCK} days; difference = baseline - ours; "
                "positive = ours better; intervals are bias-centred percentile intervals)\n\n" + boot.round(4).to_markdown(index=False) + "\n")
    print(open(f"{outdir}/summary.md").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tuned", default="results_baseline/tuned_params.csv")
    ap.add_argument("--out", default="results_extra")
    a = ap.parse_args()
    main(a.results, a.tuned, a.out)
