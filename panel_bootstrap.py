"""
panel_bootstrap.py: dependence-aware inference for the 23-series panel.

The series-level bootstrap in evaluate_panel.py treats the 23 series as independent, but stocks share market-wide
shocks. Here CALENDAR TIME is resampled instead: a moving-block bootstrap over the union of all trading dates
(blocks of 20 dates, 2,000 replicates), applied JOINTLY to every series, so cross-sectional correlation and serial
dependence inside a block are both preserved. Statistics: mean over series of the three-regime gap, of the
RV21-quintile gap (neutral metric) and of the Winkler interval score; difference = baseline - ours (positive favours ours); bias-centred percentile intervals,
as in extra_baselines.py.

    python panel_bootstrap.py [--backend garch]   -> results_panel/panel_bootstrap_time[_garch].csv
"""
import glob, os
import numpy as np
import pandas as pd
from evaluate_panel import norm_c, rv21_by_name, BURN, H, ALPHA

REG, BLOCK, REPS, SEED = ["Low", "Med", "High"], 20, 2000, 0


def series_arrays(results="results_panel", backend="gbm"):
    out = {}
    rv21 = rv21_by_name()
    for d in sorted(glob.glob(f"{results}/*_{backend}")):
        P = pd.read_csv(f"{d}/predictions.csv", parse_dates=["date"]).dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
        pos = np.arange(BURN, len(P))
        y, q10, q90 = P["y"].values, P["q10"].values, P["q90"].values
        S = np.maximum(q10 - y, y - q90)
        sv = np.maximum(P["rv20"].values * np.sqrt(H / 252), 1e-9); sw = np.maximum(q90 - q10, 1e-9)
        cv, cw = norm_c(S, sv, pos), norm_c(S, sw, pos)
        ok = ~np.isnan(cv) & ~np.isnan(cw)
        pos, cv, cw = pos[ok], cv[ok], cw[ok]
        T = P.iloc[pos]
        iv = {"Raw band": (T.raw_lo.values, T.raw_hi.values),
              "Global CQR": (T.global_online_lo.values, T.global_online_hi.values),
              "ACI": (T.aci_lo.values, T.aci_hi.values),
              "Regime (ours)": (T.regime_online_lo.values, T.regime_online_hi.values),
              "Vol-normalised CQR": (q10[pos] - cv * sv[pos], q90[pos] + cv * sv[pos]),
              "Width-normalised CQR": (q10[pos] - cw * sw[pos], q90[pos] + cw * sw[pos])}
        yy = y[pos]
        mis = {m: ((yy < lo) | (yy > hi)).astype(float) for m, (lo, hi) in iv.items()}
        isc = {m: (hi - lo) + (2 / ALPHA) * (np.maximum(lo - yy, 0) + np.maximum(yy - hi, 0)) for m, (lo, hi) in iv.items()}
        name = os.path.basename(d)[:-(len(backend) + 1)]
        q5 = pd.qcut(rv21[name].reindex(T["date"].values).values, 5, labels=False, duplicates="drop")   # neutral metric
        out[name] = dict(date=T["date"].values, reg=T["vol_regime"].values, q5=q5, mis=mis, isc=isc)
    return out


def stat(arrs, uidx, w_all):
    """Mean over series of the 3-regime gap and of the interval score, with date weights w_all (counts)."""
    gaps, iss, q5g = {}, {}, {}
    for name, a in arrs.items():
        w = w_all[uidx[name]]
        for m in a["mis"]:
            g = []
            for r in REG:
                k = a["reg"] == r
                wk = w[k].sum()
                if wk >= 30:
                    g.append(abs(1 - (w[k] * a["mis"][m][k]).sum() / wk - (1 - ALPHA)))
            gaps.setdefault(m, []).append(100 * np.mean(g))
            g5 = []
            for k_ in range(5):
                k = a["q5"] == k_
                wk = w[k].sum()
                if wk >= 30:
                    g5.append(abs(1 - (w[k] * a["mis"][m][k]).sum() / wk - (1 - ALPHA)))
            q5g.setdefault(m, []).append(100 * np.mean(g5))
            iss.setdefault(m, []).append((w * a["isc"][m]).sum() / w.sum())
    return {m: (np.mean(gaps[m]), np.mean(iss[m]), np.mean(q5g[m])) for m in gaps}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--backend", default="gbm"); A = ap.parse_args()
    arrs = series_arrays(backend=A.backend)
    grid = np.unique(np.concatenate([a["date"] for a in arrs.values()]))
    uidx = {n: np.searchsorted(grid, a["date"]) for n, a in arrs.items()}
    N = len(grid); nb = int(np.ceil(N / BLOCK))
    point = stat(arrs, uidx, np.ones(N))
    rng = np.random.default_rng(SEED)
    base = "Regime (ours)"
    comps = [m for m in point if m != base]
    reps = {m: [] for m in comps}
    for _ in range(REPS):
        starts = rng.integers(0, N - BLOCK + 1, nb)
        idx = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:N]
        s = stat(arrs, uidx, np.bincount(idx, minlength=N).astype(float))
        for m in comps:
            reps[m].append((s[m][0] - s[base][0], s[m][1] - s[base][1], s[m][2] - s[base][2]))
    rows = []
    for m in comps:
        a = np.array(reps[m]); d0, d1 = point[m][0] - point[base][0], point[m][1] - point[base][1]
        rows.append({"baseline": m, "n_series": len(arrs), "gap_baseline_pp": point[m][0], "gap_ours_pp": point[base][0],
                     "gap_diff_pp": d0,
                     "gap_lo": d0 + np.percentile(a[:, 0] - a[:, 0].mean(), 2.5),
                     "gap_hi": d0 + np.percentile(a[:, 0] - a[:, 0].mean(), 97.5),
                     "share_reps_ours_better": float((a[:, 0] > 0).mean()),
                     "iscore_diff": d1,
                     "is_lo": d1 + np.percentile(a[:, 1] - a[:, 1].mean(), 2.5),
                     "is_hi": d1 + np.percentile(a[:, 1] - a[:, 1].mean(), 97.5),
                     "q5_baseline_pp": point[m][2], "q5_ours_pp": point[base][2], "q5_diff_pp": point[m][2] - point[base][2],
                     "q5_lo": point[m][2] - point[base][2] + np.percentile(a[:, 2] - a[:, 2].mean(), 2.5),
                     "q5_hi": point[m][2] - point[base][2] + np.percentile(a[:, 2] - a[:, 2].mean(), 97.5)})
    R = pd.DataFrame(rows)
    R.to_csv("results_panel/panel_bootstrap_time" + ("" if A.backend == "gbm" else "_" + A.backend) + ".csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(arrs)} series, {N} calendar dates, {nb} blocks of {BLOCK}, {REPS} replicates")
    print(R.round(4).to_string(index=False))
