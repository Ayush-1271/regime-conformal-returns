"""evaluate.py: accuracy, coverage, Kupiec/Christoffersen tests, abstention, plots."""
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2

VARIANT_LABELS = {"raw": "Raw quantile band", "global_online": "Global CQR (rolling)", "aci": "ACI (Gibbs-Candes)",
                  "regime_static": "Regime CQR (static)", "regime_online": "Regime CQR (online)",
                  "regime_coupling_online": "Regime x coupling CQR (online)",
                  "global_online_reseed": "Global CQR (re-seeded)", "regime_online_reseed": "Regime CQR (re-seeded)"}


def _ll(p, n, x):  # log-likelihood of x violations in n trials at rate p (safe at 0 and 1)
    p = min(max(p, 1e-12), 1 - 1e-12)
    return (n - x) * np.log(1 - p) + x * np.log(p)


def kupiec(viol, p):
    """Unconditional coverage (POF) test. viol = 0/1 array of interval violations, p = nominal violation rate."""
    n, x = len(viol), int(np.sum(viol))
    if n == 0:
        return np.nan, np.nan
    lr = -2 * (_ll(p, n, x) - _ll(x / n, n, x))
    return float(lr), float(1 - chi2.cdf(lr, 1))


def christoffersen(viol, p):
    """Independence and conditional-coverage tests on a time-ordered violation sequence."""
    v = np.asarray(viol, int)
    if len(v) < 3:
        return np.nan, np.nan, np.nan
    a, b = v[:-1], v[1:]
    n00, n01, n10, n11 = [int(np.sum((a == i) & (b == j))) for i in (0, 1) for j in (0, 1)]
    pi01 = n01 / max(n00 + n01, 1); pi11 = n11 / max(n10 + n11, 1); pi = (n01 + n11) / max(len(a), 1)
    def ll(pr, n0, n1): return n0 * np.log(max(1 - pr, 1e-12)) + n1 * np.log(max(pr, 1e-12))
    lr_ind = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi01, n00, n01) - ll(pi11, n10, n11))
    lr_pof, _ = kupiec(v, p)
    lr_cc = lr_pof + lr_ind
    return float(lr_ind), float(1 - chi2.cdf(lr_ind, 1)), float(1 - chi2.cdf(lr_cc, 2))


def attach_truth(rec, df):
    """Join realised 5-day returns from the data frame; keep only rows whose label is known."""
    r = rec.copy()
    r["y"] = df["y"].iloc[r["pos"].values].values
    return r.dropna(subset=["y"])


def summarize(rec, h=5, alpha=0.2):
    rows, per_regime = [], []
    no = rec.iloc[::h]                                    # non-overlapping subset for the tests
    for v, label in VARIANT_LABELS.items():
        if f"{v}_lo" not in rec:                          # older prediction files have no re-seeded columns
            continue
        lo, hi = rec[f"{v}_lo"], rec[f"{v}_hi"]
        viol_all = ((rec["y"] < lo) | (rec["y"] > hi)).astype(int)
        viol_no = ((no["y"] < no[f"{v}_lo"]) | (no["y"] > no[f"{v}_hi"])).astype(int).values
        _, p_k = kupiec(viol_no, alpha)
        _, p_i, p_cc = christoffersen(viol_no, alpha)
        rows.append({"method": label, "coverage": 1 - viol_all.mean(), "target": 1 - alpha,
                     "avg_width": float((hi - lo).mean()), "n_nonoverlap": len(no),
                     "kupiec_p": p_k, "christoffersen_ind_p": p_i, "christoffersen_cc_p": p_cc})
        for reg in ["Low", "Med", "High"]:
            m = rec["vol_regime"] == reg
            if m.sum() == 0:
                continue
            mn = no["vol_regime"] == reg
            vn = ((no.loc[mn, "y"] < no.loc[mn, f"{v}_lo"]) | (no.loc[mn, "y"] > no.loc[mn, f"{v}_hi"])).astype(int).values
            per_regime.append({"method": label, "regime": reg, "n": int(m.sum()),
                               "coverage": 1 - viol_all[m].mean(), "avg_width": float((hi - lo)[m].mean()),
                               "n_nonoverlap": int(mn.sum()), "kupiec_p": kupiec(vn, alpha)[1] if len(vn) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(per_regime)


def direction_table(rec, variant="regime_online"):
    """Directional accuracy: always-call (sign of median) vs. calibrated call (only when interval excludes 0)."""
    out = []
    for reg in ["ALL", "Low", "Med", "High"]:
        r = rec if reg == "ALL" else rec[rec["vol_regime"] == reg]
        if len(r) == 0:
            continue
        up = r["y"] > 0
        always = ((r["q50"] > 0) == up).mean()
        called = (r[f"{variant}_lo"] > 0) | (r[f"{variant}_hi"] < 0)
        acc_called = (((r[f"{variant}_lo"] > 0) == up)[called]).mean() if called.sum() else np.nan
        row = {"regime": reg, "n": len(r), "acc_always_call": always,
               "call_rate": called.mean(), "acc_when_called": acc_called, "base_rate_up": up.mean()}
        if "p_up" in r:                                   # confidence-thresholded calls using P(up)
            conf = (r["p_up"] >= 0.6) | (r["p_up"] <= 0.4)
            if "dir_skill" in r:                          # calls are only made while the direction gate is open
                conf = conf & (r["dir_skill"].astype(str) == "True")
            row["call_rate_p60"] = conf.mean()
            row["acc_p60"] = (((r["p_up"] > 0.5) == up)[conf]).mean() if conf.sum() else np.nan
            row["brier_p_up"] = float(((r["p_up"] - up.astype(float)) ** 2).mean())      # reported P(up) (after the gate)
            if "p_up_ungated" in r:                       # calibrated P(up) before the gate replaces it by the base rate
                row["brier_p_cal"] = float(((r["p_up_ungated"] - up.astype(float)) ** 2).mean())
            row["brier_const"] = float(up.mean() * (1 - up.mean()))      # best constant forecast in hindsight
        out.append(row)
    return pd.DataFrame(out)


def make_plots(rec, outdir, h=5, alpha=0.2, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    _, pr = summarize(rec, h, alpha)
    regs = [r for r in ["Low", "Med", "High"] if r in set(pr["regime"])]
    shown = [(v, lab) for v, lab in VARIANT_LABELS.items() if f"{v}_lo" in rec]
    fig, ax = plt.subplots(figsize=(9, 4.5)); w = 0.8 / len(shown)
    for i, (v, lab) in enumerate(shown):
        vals = [pr[(pr.method == lab) & (pr.regime == r)]["coverage"].values[0] for r in regs]
        ax.bar(np.arange(len(regs)) + (i - (len(shown) - 1) / 2) * w, vals, w, label=lab)
    ax.axhline(1 - alpha, color="k", ls="--", lw=1, label=f"target {1 - alpha:.0%}")
    ax.set_xticks(range(len(regs))); ax.set_xticklabels([f"{r} vol" for r in regs]); ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Empirical coverage"); ax.set_title(f"Coverage by volatility regime {title}")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(f"{outdir}/coverage_by_regime.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for v in ["raw", "global_online", "regime_online"]:
        viol = ((rec["y"] < rec[f"{v}_lo"]) | (rec["y"] > rec[f"{v}_hi"])).astype(int)
        ax.plot(rec.index, 1 - viol.rolling(120).mean(), label=VARIANT_LABELS[v])
    ax.axhline(1 - alpha, color="k", ls="--", lw=1); ax.set_ylabel("Rolling 120-day coverage"); ax.legend(fontsize=8)
    ax.set_title(f"Coverage over time {title}"); fig.tight_layout(); fig.savefig(f"{outdir}/rolling_coverage.png", dpi=150); plt.close(fig)

    r = rec.iloc[-150:]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(r.index, r["regime_online_lo"], r["regime_online_hi"], alpha=0.25, label="Calibrated interval")
    ax.plot(r.index, r["q50"], lw=1, label="Median forecast"); ax.plot(r.index, r["y"], "k.", ms=3, label="Realised 5d return")
    ax.axhline(0, color="grey", lw=0.5); ax.legend(fontsize=8); ax.set_title(f"Recent forecasts {title}")
    fig.tight_layout(); fig.savefig(f"{outdir}/recent_forecasts.png", dpi=150); plt.close(fig)


# Named stress / bull windows. DATES ARE MY APPROXIMATIONS: verify against a news/index source before publishing.
WINDOWS = {
    "ALL": [("China deval. / Aug-2015 selloff", "2015-08-10", "2015-09-30"),
            ("Demonetisation (India) Nov-Dec 2016", "2016-11-08", "2016-12-31"),
            ("Feb-2018 vol spike", "2018-01-26", "2018-04-30"),
            ("COVID crash", "2020-02-20", "2020-04-30"),
            ("Post-COVID bull", "2020-05-01", "2021-12-31"),
            ("2022 bear market", "2022-01-03", "2022-10-31"),
            ("Aug-2024 yen-carry spike", "2024-07-31", "2024-08-15"),
            ("Apr-2025 tariff shock", "2025-04-02", "2025-05-15")],
    "IN": [("IL&FS / NBFC crisis", "2018-09-01", "2018-11-30"),
           ("Election-result crash Jun-2024", "2024-06-03", "2024-06-21")],
    "US": [("SVB / banking stress", "2023-03-08", "2023-04-15")],
}


def stress_table(rec, target, alpha=0.2):
    """Coverage / width / direction inside named windows (descriptive; n is small, so no formal tests here)."""
    rows = []
    for name, a, b in WINDOWS["ALL"] + WINDOWS.get(target, []):
        r = rec.loc[a:b]
        if len(r) < 5:
            continue
        up = r["y"] > 0
        row = {"window": name, "start": a, "end": b, "n_days": len(r)}
        for v in ["raw", "global_online", "regime_online"]:
            row[f"cov_{v}"] = 1 - ((r["y"] < r[f"{v}_lo"]) | (r["y"] > r[f"{v}_hi"])).mean()
        row["width_regime"] = float((r["regime_online_hi"] - r["regime_online_lo"]).mean())
        row["dir_acc_median"] = float(((r["q50"] > 0) == up).mean())
        if "p_up" in r:
            conf = (r["p_up"] >= 0.6) | (r["p_up"] <= 0.4)
            if "dir_skill" in r:                          # calls are only made while the direction gate is open
                conf = conf & (r["dir_skill"].astype(str) == "True")
            row["call_rate_p60"] = float(conf.mean())
            row["dir_acc_p60"] = float((((r["p_up"] > 0.5) == up)[conf]).mean()) if conf.sum() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
