"""
calibration_lab.py: sensitivity analysis and in-gap extensions of regime-conditional conformal calibration.

All calibrators are applied POST HOC to the frozen walk-forward forecasts (q10, q90), with the protocol of the
baseline comparison (Table IV): at forecast row t the calibration set is the CQR scores of the m most recent
RESOLVED forecast rows (indices <= t-5). Regime labels are recomputed from prices with thresholds refitted at every
retraining of the original run, on data available at that retraining (rows up to t-260, as in engine.retrain).

Variants
  global              all scores in the window
  regime(K, proxy)    same-label scores; fall back to all scores if fewer than min_n   (base: K=3, RV20, m=750, n=60)
  shrink(k)           c = (n_r c_r + k c_g) / (n_r + k)                                  extension E1
  regime_aci(gamma)   per-regime adaptive alpha, updated when a score of that regime resolves   extension E2
  shock               label = max(tercile label of RV20, tercile label of RV5)          extension E3
See results_lab/PRESPECIFICATION.md for the selection rule fixed before this file was run.

    python calibration_lab.py --mode main            # 12 development runs  -> results_lab/main_*.csv
    python calibration_lab.py --mode panel [--backend garch]   # 23-series panel -> results_lab/panel[_garch]_*.csv
    python calibration_lab.py --mode holdout         # frozen model, Jul-Dec 2026 -> results_lab/holdout_*.csv
"""
import argparse, glob, os
import numpy as np
import pandas as pd

ALPHA, H, BURN, MIN_WIN, ERA_GAP = 0.2, 5, 250, 100, 260
VAL_END = pd.Timestamp("2015-12-31")
EVAL_REG = ["Low", "Med", "High"]
STRESS = {"COVID crash": ("2020-02-20", "2020-04-30"), "2022 bear market": ("2022-01-03", "2022-10-31"),
          "Apr-2025 tariff shock": ("2025-04-01", "2025-05-15")}


# ------------------------------------------------------------------ volatility proxies (past-only, annualised)
def add_proxies(d):
    r = d["ret"]
    out = pd.DataFrame(index=d.index)
    for w in (5, 10, 20, 60):
        out[f"rv{w}"] = r.rolling(w).std() * np.sqrt(252)
    out["ewma"] = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean() * 252)        # RiskMetrics lambda=0.94
    out["rv21"] = r.rolling(21).std() * np.sqrt(252)                                    # neutral quintile metric
    return out


def era_labels(P, prox, proxy, K):
    """Integer labels 0..K-1 per forecast row; thresholds = K-quantiles of `proxy` on rows before each retraining."""
    lab = np.full(len(P), -1)
    idx = prox.index
    for rd, rows in P.groupby("retrain_date").groups.items():
        t = idx.get_loc(pd.Timestamp(rd))
        hist = prox[proxy].iloc[:max(t - ERA_GAP + 1, 1)].dropna()
        cuts = hist.quantile([k / K for k in range(1, K)]).values
        v = P.loc[rows, proxy].values
        lab[np.asarray(rows)] = np.searchsorted(cuts, v, side="left")
    return lab


# ------------------------------------------------------------------ conformal quantiles
def cq(s, a=ALPHA):
    n = len(s)
    if n == 0:
        return np.nan
    k = int(np.ceil((n + 1) * (1 - a)))
    if k > n:
        return float(s.max())
    return float(np.partition(s, k - 1)[k - 1])


def corrections(S, L, positions, kind="regime", m=750, min_n=60, kappa=None, gamma=None, q10=None, q90=None, y=None):
    """Correction c_t for each t in `positions` (ascending). Uses only scores with index <= t-H."""
    c = np.full(len(S), np.nan)
    alpha_r = {}
    for t in positions:
        if kind == "regime_aci":                       # resolve row t-H: update the alpha of ITS regime
            r = t - H
            if r >= 0 and not np.isnan(c[r]):
                err = float(not (q10[r] - c[r] <= y[r] <= q90[r] + c[r]))
                a = alpha_r.get(L[r], ALPHA)
                alpha_r[L[r]] = float(np.clip(a + gamma * (ALPHA - err), 0.001, 0.999))
        hi = t - H
        lo = max(0, hi - m + 1)
        if hi - lo + 1 < MIN_WIN:
            continue
        s = S[lo:hi + 1]
        if kind == "global":
            c[t] = cq(s)
            continue
        ss = s[L[lo:hi + 1] == L[t]]
        a = alpha_r.get(L[t], ALPHA) if kind == "regime_aci" else ALPHA
        if len(ss) < min_n:
            c[t] = cq(s, a)
        elif kind == "shrink":
            cr, cg = cq(ss), cq(s)
            c[t] = (len(ss) * cr + kappa * cg) / (len(ss) + kappa)
        else:
            c[t] = cq(ss, a)
    return c


# ------------------------------------------------------------------ metrics
def kupiec_p(mis, a=ALPHA):
    from evaluate import kupiec
    return kupiec(mis.astype(int), a)[1]


def metrics(T, lo, hi):
    y = T["y"].values
    mis = ((y < lo) | (y > hi)).astype(float)
    reg = T["vol_regime"].values
    no = np.arange(len(T))[::H]
    row = {"coverage": 1 - mis.mean(), "width": float(np.mean(hi - lo)),
           "iscore": float(np.mean((hi - lo) + (2 / ALPHA) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))))}
    devs, rej = [], 0
    for r in EVAL_REG:
        k = reg == r
        if k.sum() < 30:
            continue
        devs.append(abs(1 - mis[k].mean() - (1 - ALPHA)))
        kn = no[reg[no] == r]
        if len(kn) >= 20 and kupiec_p(mis[kn]) < 0.05:
            rej += 1
    row["reg_gap_pp"] = 100 * np.mean(devs) if devs else np.nan
    row["reg_worst_pp"], row["kupiec_rej"] = (100 * np.max(devs) if devs else np.nan), rej
    q = pd.qcut(T["rv21"].values, 5, labels=False, duplicates="drop")
    d5 = [abs(1 - mis[q == k].mean() - (1 - ALPHA)) for k in np.unique(q) if (q == k).sum() >= 30]
    row["q5_gap_pp"] = 100 * np.mean(d5) if d5 else np.nan
    row["q5_worst_pp"] = 100 * np.max(d5) if d5 else np.nan
    # lower-tail (VaR-style) breach rate by evaluation regime: target ALPHA/2 = 10%
    lb = (y < lo).astype(float)
    tails = [abs(lb[reg == r].mean() - ALPHA / 2) for r in EVAL_REG if (reg == r).sum() >= 30]
    row["lowtail_gap_pp"] = 100 * np.mean(tails) if tails else np.nan
    for r in EVAL_REG:
        if (reg == r).sum() >= 30:
            row[f"lowtail_{r}"] = lb[reg == r].mean()
            row[f"cov_{r}"] = 1 - mis[reg == r].mean()
    dates = T["date"]
    for nm, (a_, b_) in STRESS.items():
        k = ((dates >= a_) & (dates <= b_)).values
        row[f"stress|{nm}"] = 1 - mis[k].mean() if k.sum() >= 5 else np.nan
    return row


# ------------------------------------------------------------------ variants
def variant_specs():
    V = {"Global CQR": dict(kind="global"),
         "Regime base (K3,RV20,m750,n60)": dict(kind="regime", K=3, proxy="rv20")}
    for K in (2, 4, 5):
        V[f"Ablation K={K}"] = dict(kind="regime", K=K, proxy="rv20")
    for m in (250, 500, 1000, 1500):
        V[f"Ablation m={m}"] = dict(kind="regime", K=3, proxy="rv20", m=m)
        V[f"Global m={m}"] = dict(kind="global", m=m)
    for n in (30, 120):
        V[f"Ablation min_n={n}"] = dict(kind="regime", K=3, proxy="rv20", min_n=n)
    for p in ("rv10", "rv60", "ewma"):
        V[f"Ablation proxy={p}"] = dict(kind="regime", K=3, proxy=p)
    for k in (30, 100, 300):
        V[f"E1 shrink k={k}"] = dict(kind="shrink", K=3, proxy="rv20", kappa=k)
    for g in (0.005, 0.01, 0.02):
        V[f"E2 regime-ACI g={g}"] = dict(kind="regime_aci", K=3, proxy="rv20", gamma=g)
    V["E3 shock-aware (max RV20,RV5)"] = dict(kind="regime", K=3, proxy="shock")
    return V


def run_variants(P, prox, eval_mask, specs):
    """P: forecast rows (sorted, labelled) with q10,q90,y,vol_regime,retrain_date,date; prox: proxies on the frame."""
    P = P.copy()
    for c in prox.columns:
        P[c] = prox[c].reindex(P["date"].values).values
    S = np.maximum(P["q10"].values - P["y"].values, P["y"].values - P["q90"].values)
    q10, q90, y = P["q10"].values, P["q90"].values, P["y"].values
    positions = np.arange(BURN, len(P))
    cache, rows = {}, []
    # K=3 / RV20 labels: use the engine's own labels (exact thresholds of each retraining); others are recomputed
    eng = P["vol_regime"].map({"Low": 0, "Med": 1, "High": 2})
    if eng.notna().all():
        cache[("rv20", 3)] = eng.values.astype(int)
    for name, sp in specs.items():
        K, proxy = sp.get("K", 3), sp.get("proxy", "rv20")
        if sp["kind"] == "global":
            L = np.zeros(len(P), int)
        elif proxy == "shock":
            a = cache.setdefault(("rv20", 3), era_labels(P, prox, "rv20", 3))
            b = cache.setdefault(("rv5", 3), era_labels(P, prox, "rv5", 3))
            L = np.maximum(a, b)
        else:
            L = cache.setdefault((proxy, K), era_labels(P, prox, proxy, K))
        c = corrections(S, L, positions, kind=sp["kind"], m=sp.get("m", 750), min_n=sp.get("min_n", 60),
                        kappa=sp.get("kappa"), gamma=sp.get("gamma"), q10=q10, q90=q90, y=y)
        k = eval_mask(P) & ~np.isnan(c)
        T = P[k]
        rows.append({"variant": name, "n_eval": int(k.sum()), **metrics(T, q10[k] - c[k], q90[k] + c[k])})
    # sanity check: K=3 RV20 labels recomputed from prices vs the engine's labels
    lab = era_labels(P, prox, "rv20", 3)
    agree = float(np.mean(np.array(["Low", "Med", "High"])[lab] == P["vol_regime"].values)) if lab is not None else np.nan
    return rows, agree


# ------------------------------------------------------------------ data loaders
def main_runs(results="results"):
    from data_pipeline import build_frame, download, SYMBOLS
    fr = {k: download(SYMBOLS[k], cache=True) for k in ("IN", "US")}
    frames = {"IN": build_frame(fr["IN"], fr["US"], False, keep_unlabeled=True),
              "US": build_frame(fr["US"], fr["IN"], True, keep_unlabeled=True)}
    for f in sorted(glob.glob(f"{results}/*_*/predictions.csv")):
        run = os.path.basename(os.path.dirname(f))
        mkt = run.split("_")[0]
        if mkt not in frames:
            continue
        P = pd.read_csv(f, parse_dates=["date", "retrain_date"]).dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
        yield run, mkt, P, add_proxies(frames[mkt])


def panel_runs(results="results_panel", backend="gbm"):
    from data_pipeline import build_frame, SYMBOLS
    import run_panel as rp
    us, nifty = rp.download(SYMBOLS["US"]), rp.download(SYMBOLS["IN"])
    spec = {**{n: (s, us, False) for n, s in rp.INDICES.items()},
            **{n: (s, nifty, True) for n, s in rp.US_STOCKS.items()},
            **{n: (s, us, False) for n, s in rp.IN_STOCKS.items()}}
    for f in sorted(glob.glob(f"{results}/*_{backend}/predictions.csv")):
        name = os.path.basename(os.path.dirname(f))[:-(len(backend) + 1)]
        if name not in spec:
            continue
        sym, other, same = spec[name]
        d = build_frame(rp.download(sym), other, same, keep_unlabeled=True)
        P = pd.read_csv(f, parse_dates=["date", "retrain_date"]).dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
        yield name, name, P, add_proxies(d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="main", choices=["main", "panel", "holdout"])
    ap.add_argument("--variants", nargs="*", default=None, help="subset of variant names (default: all)")
    ap.add_argument("--backend", default="gbm", help="panel forecaster (panel mode only)")
    a = ap.parse_args()
    specs = variant_specs()
    if a.variants:
        specs = {k: v for k, v in specs.items() if k in a.variants}
    if a.mode == "main":
        it, mask = main_runs(), (lambda P: (P["date"] > VAL_END).values)
    elif a.mode == "holdout":
        it, mask = main_runs("results_holdout"), (lambda P: (P["date"] > pd.Timestamp("2026-06-30")).values)
    else:
        it, mask = panel_runs(backend=a.backend), (lambda P: np.ones(len(P), bool))
    os.makedirs("results_lab", exist_ok=True)
    allrows = []
    for run, grp, P, prox in it:
        rows, agree = run_variants(P, prox, mask, specs)
        for r in rows:
            r.update(run=run, group=grp, label_agreement=agree)
        allrows += rows
        print(f"{run}: label agreement with engine = {agree:.4f}", flush=True)
    R = pd.DataFrame(allrows)
    tag = a.mode if (a.mode != "panel" or a.backend == "gbm") else f"panel_{a.backend}"
    R.to_csv(f"results_lab/{tag}_per_run.csv", index=False)
    cols = ["reg_gap_pp", "q5_gap_pp", "kupiec_rej", "iscore", "width", "coverage", "lowtail_gap_pp"]
    summ = R.groupby("variant", sort=False)[cols].mean()
    summ["kupiec_rej"] = R.groupby("variant", sort=False)["kupiec_rej"].sum()
    summ.to_csv(f"results_lab/{tag}_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
