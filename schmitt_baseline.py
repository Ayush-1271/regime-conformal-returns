"""
schmitt_baseline.py: benchmark against Schmitt (2026), "Taming Tail Risk in Financial Markets: Conformal
Calibration for Nonstationary Portfolio VaR" (arXiv 2602.03903): regime-weighted conformal calibration (RWC),
its time-weighted special case (TWC) and sliding-window conformal (SWC).

Faithful parts (from the paper's Section 4 / Algorithm 1):
  * weights  w_i(t) = exp(-lambda (t-i)) * exp(-||z_i - z_t||^2 / (2 h^2)),  z = (RV21, MAR5) standardised on
    pre-evaluation data  (h = inf -> TWC;  h = inf and lambda = 0 -> SWC)
  * corrected weighted quantile at level rho_t = min{1, (1-alpha)(1 + 1/W_t)},  W_t = sum of weights
  * effective-sample-size floor: if n_eff < n_min the kernel is dropped for that step (TWC weights)
  * hyper-parameters (m, lambda, h) tuned on a VALIDATION period with their objective
    |Exc - alpha| + 0.5 * max(0, RollMax - alpha); then frozen for the TEST period
Adaptations (stated in the paper, please keep them): the paper calibrates a one-sided VaR bound; here the same
machinery calibrates OUR two-sided interval [q10 - c, q90 + c] with CQR scores max(q10-y, y-q90). n_min = 30 and
the 250-day rolling window for RollMax are my choices (not given in the text I read). Our own method (REG_ours)
is NOT tuned here, which is conservative for us. An extra variant "RWC_regtuned" tunes RWC on the regime-stability
metric directly, to avoid a strawman baseline.

Uses frozen results/<MKT>_<model>/predictions.csv and cached prices in data/raw (for the regime features).
    python schmitt_baseline.py
Outputs: results_baseline/ (summary.csv, per_run.csv, tuned_params.csv, summary.md)
"""
import argparse, glob, itertools, os
import numpy as np
import pandas as pd
from evaluate import kupiec, christoffersen

ALPHA, H, BURN, N_MIN, MIN_WIN = 0.2, 5, 250, 30, 100
# grid extended after the first run: the best settings sat on the grid edge (h=0.5 in 9/12 runs, lambda=0.01 in 6/12)
M_GRID, LAM_GRID, H_GRID = [250, 500, 750], [0.0, 0.002, 0.005, 0.01, 0.02], [0.25, 0.5, 1.0, 2.0, np.inf]
VAL_END, WF_START = "2015-12-31", "2012-01-03"
REGIMES = ["Low", "Med", "High"]


# ---------------------------------------------------------------- data
def features():
    """RV21 and MAR5 per market, standardised on pre-WF_START data. {mkt: DataFrame(date -> z1,z2,rv21)}."""
    from data_pipeline import build_frame, download, SYMBOLS
    fr = {k: download(SYMBOLS[k], cache=True) for k in ("IN", "US")}
    df = {"IN": build_frame(fr["IN"], fr["US"], False, keep_unlabeled=True),
          "US": build_frame(fr["US"], fr["IN"], True, keep_unlabeled=True)}
    out = {}
    for m, d in df.items():
        r = d["ret"]
        f = pd.DataFrame({"rv21": r.rolling(21).std() * np.sqrt(252), "mar5": r.abs().rolling(5).mean()}).dropna()
        pre = f.loc[:pd.Timestamp(WF_START) - pd.Timedelta(days=1)]
        z = (f - pre.mean()) / pre.std()
        out[m] = pd.DataFrame({"z1": z["rv21"], "z2": z["mar5"], "rv21": f["rv21"]})
        out[m].index = pd.to_datetime(out[m].index).tz_localize(None).normalize()
        out[m].index.name = "date"          # whatever the price index was called ("Date", unnamed, ...)
    return out


def load(results, mkt, model, feats):
    p = pd.read_csv(f"{results}/{mkt}_{model}/predictions.csv", parse_dates=["date"])
    p = p.dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
    p = p.merge(feats[mkt].reset_index(), on="date", how="inner")
    p["s"] = np.maximum(p["q10"] - p["y"], p["y"] - p["q90"])
    return p


# ---------------------------------------------------------------- calibrators
def wquant(s, w, alpha=ALPHA):
    """Weighted conformal quantile with Schmitt's corrected level rho = min(1, (1-a)(1+1/W))."""
    W = w.sum()
    rho = min(1.0, (1 - alpha) * (1 + 1.0 / W))
    o = np.argsort(s, kind="stable")
    cw = np.cumsum(w[o]) / W
    k = np.searchsorted(cw, rho, side="left")
    return float(s[o][min(k, len(s) - 1)])


def q_series(S, Z, m, lam, h, positions):
    """c_t for each position t using only scores resolved by t (indices <= t-H), window m, weights as in Eq. (3)."""
    out = np.full(len(positions), np.nan)
    for j, t in enumerate(positions):
        hi = t - H
        lo = max(0, hi - m + 1)
        if hi - lo + 1 < MIN_WIN:
            continue
        s = S[lo:hi + 1]
        age = t - np.arange(lo, hi + 1)
        w = np.exp(-lam * age) if lam > 0 else np.ones(len(s))
        if np.isfinite(h):
            wk = w * np.exp(-((Z[lo:hi + 1] - Z[t]) ** 2).sum(1) / (2 * h * h))
            wn = wk / wk.sum()
            if 1.0 / (wn ** 2).sum() >= N_MIN:       # ESS safeguard: otherwise drop the kernel (TWC weights)
                w = wk
        out[j] = wquant(s, w)
    return out


def reg_ours(S, R, m, positions, min_n=60):
    """Our method, recomputed under the SAME protocol: same-regime scores in the last m resolved rows."""
    out = np.full(len(positions), np.nan)
    for j, t in enumerate(positions):
        hi = t - H
        lo = max(0, hi - m + 1)
        if hi - lo + 1 < MIN_WIN:
            continue
        s, r = S[lo:hi + 1], R[lo:hi + 1]
        ss = s[r == R[t]]
        ss = ss if len(ss) >= min_n else s
        k = int(np.ceil((len(ss) + 1) * (1 - ALPHA)))
        srt = np.sort(ss)
        out[j] = srt[-1] if k > len(ss) else srt[max(k, 1) - 1]
    return out


# ---------------------------------------------------------------- metrics
def miss(y, lo, hi):
    return ((y < lo) | (y > hi)).astype(float)


def tuning_objectives(y, lo, hi, reg):
    mis = miss(y, lo, hi)
    roll = pd.Series(mis).rolling(250, min_periods=100).mean().max()
    orig = abs(mis.mean() - ALPHA) + 0.5 * max(0.0, roll - ALPHA)       # Schmitt's validation objective
    regmae = np.mean([abs(mis[reg == r].mean() - ALPHA) for r in REGIMES if (reg == r).sum() >= 20])
    return orig, regmae


def evaluate(df, lo, hi, label, run):
    y, reg = df["y"].values, df["vol_regime"].values
    mis = miss(y, lo, hi)
    keep = ~np.isnan(mis)
    no = np.arange(len(df))[keep][::H]                            # non-overlapping subset for the tests
    row = {**run, "method": label, "n": int(keep.sum()), "coverage": 1 - np.nanmean(mis),
           "avg_width": float(np.nanmean(hi - lo))}
    devs = []
    for r in REGIMES:
        k = keep & (reg == r)
        if k.sum() < 30:
            continue
        cov = 1 - mis[k].mean(); devs.append(abs(cov - (1 - ALPHA)))
        row[f"cov_{r}"] = cov
        kn = no[reg[no] == r]
        row[f"kupiec_p_{r}"] = kupiec(mis[kn].astype(int), ALPHA)[1] if len(kn) else np.nan
    row["reg_mae_pp"], row["reg_maxdev_pp"] = 100 * np.mean(devs), 100 * np.max(devs)
    row["christoffersen_ind_p"] = christoffersen(mis[no].astype(int), ALPHA)[1]
    q = pd.qcut(df["rv21"].values, 5, labels=False, duplicates="drop")      # Schmitt-style RV quintile stability
    d5 = [abs(1 - mis[keep & (q == k)].mean() - (1 - ALPHA)) for k in np.unique(q) if (keep & (q == k)).sum() >= 30]
    row["q5_mae_pp"], row["q5_maxdev_pp"] = 100 * np.mean(d5), 100 * np.max(d5)
    return row


# ---------------------------------------------------------------- one run
def one_run(P, mkt, model):
    S, Zm, R = P["s"].values, P[["z1", "z2"]].values, P["vol_regime"].values
    q10, q90, y = P["q10"].values, P["q90"].values, P["y"].values
    dates = P["date"]
    pos_all = np.arange(BURN, len(P))
    val = pos_all[(dates.iloc[pos_all] <= pd.Timestamp(VAL_END)).values]
    test = pos_all[(dates.iloc[pos_all] > pd.Timestamp(VAL_END)).values]
    if len(val) < 300 or len(test) < 500:
        return [], []
    run = {"mkt": mkt, "model": model}
    # ---- tuning grid on validation
    grid = [(m, 0.0, np.inf) for m in M_GRID] + [(m, l, np.inf) for m in M_GRID for l in LAM_GRID[1:]] + \
           [(m, l, hh) for m in M_GRID for l in LAM_GRID for hh in H_GRID[:-1]]
    res = []
    for (m, l, hh) in grid:
        c = q_series(S, Zm, m, l, hh, val)
        ok = ~np.isnan(c)
        if ok.sum() < 200:
            continue
        o, r = tuning_objectives(y[val][ok], (q10[val] - c)[ok], (q90[val] + c)[ok], R[val][ok])
        res.append((m, l, hh, o, r))
    res = pd.DataFrame(res, columns=["m", "lam", "h", "orig", "regmae"])
    swc = res[(res.lam == 0) & np.isinf(res.h)].sort_values("orig").iloc[0]
    twc = res[np.isinf(res.h)].sort_values("orig").iloc[0]
    rwc = res[np.isfinite(res.h)].sort_values("orig").iloc[0]
    rwr = res[np.isfinite(res.h)].sort_values("regmae").iloc[0]
    tuned = [{**run, "method": n, "m": r_.m, "lam": r_.lam, "h": r_.h} for n, r_ in
             (("SWC", swc), ("TWC", twc), ("RWC_orig", rwc), ("RWC_regtuned", rwr))]
    # ---- test
    rows = []
    T = P.iloc[test]
    for name, prm in (("SWC", swc), ("TWC", twc), ("RWC_orig", rwc), ("RWC_regtuned", rwr)):
        c = q_series(S, Zm, int(prm.m), prm.lam, prm.h, test)
        rows.append(evaluate(T, q10[test] - c, q90[test] + c, name, run))
    c = reg_ours(S, R, 750, test)
    rows.append(evaluate(T, q10[test] - c, q90[test] + c, "REG_ours", run))
    for col, name in (("aci", "ACI(engine)"), ("global_online", "GlobalCQR(engine)"), ("regime_online", "REG_engine")):
        rows.append(evaluate(T, T[f"{col}_lo"].values, T[f"{col}_hi"].values, name, run))
    return rows, tuned


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default="results_baseline")
    a = ap.parse_args()
    models = a.models or sorted({os.path.basename(p).split("_", 1)[1] for p in glob.glob(f"{a.results}/IN_*")
                                 if os.path.isdir(f"{a.results}/US_{os.path.basename(p).split('_', 1)[1]}")
                                 and "synthetic" not in p})
    os.makedirs(a.out, exist_ok=True)
    feats = features()
    allrows, alltuned = [], []
    for model in models:
        for mkt in ("IN", "US"):
            r, t = one_run(load(a.results, mkt, model, feats), mkt, model)
            allrows += r; alltuned += t
        print(f"  done {model}", flush=True)
    R = pd.DataFrame(allrows); R.to_csv(f"{a.out}/per_run.csv", index=False)
    pd.DataFrame(alltuned).to_csv(f"{a.out}/tuned_params.csv", index=False)
    order = ["SWC", "TWC", "RWC_orig", "RWC_regtuned", "REG_ours", "ACI(engine)", "GlobalCQR(engine)", "REG_engine"]
    cols = ["coverage", "avg_width", "reg_mae_pp", "reg_maxdev_pp", "q5_mae_pp", "q5_maxdev_pp", "cov_High", "cov_Low"]
    S = R.groupby("method")[cols].mean().reindex(order)
    for r in REGIMES:
        S[f"kupiec_rej_{r}"] = R.assign(rej=R[f"kupiec_p_{r}"] < 0.05).groupby("method")["rej"].sum().reindex(order)
    S["christoffersen_ind_rej"] = R.assign(rej=R["christoffersen_ind_p"] < 0.05).groupby("method")["rej"].sum().reindex(order)
    S["width_vs_REG_ours"] = S["avg_width"] / S.loc["REG_ours", "avg_width"]
    S.to_csv(f"{a.out}/summary.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(f"\n=== Test period {pd.Timestamp(VAL_END).year + 1}+ ; mean over {R[['mkt', 'model']].drop_duplicates().shape[0]} model/market runs ===")
    print(S.to_string())
    pv = R.pivot_table(index=["mkt", "model"], columns="method", values="reg_mae_pp")
    for b in ["RWC_orig", "RWC_regtuned", "TWC", "ACI(engine)"]:
        print(f"REG_ours has lower Reg-MAE than {b} in {int((pv['REG_ours'] < pv[b]).sum())}/{len(pv)} runs")
    with open(f"{a.out}/summary.md", "w") as f:
        f.write("# Schmitt-style baseline vs regime-stratified calibration\n\n" + S.to_markdown() + "\n")
    print(f"\nSaved to {a.out}/")
