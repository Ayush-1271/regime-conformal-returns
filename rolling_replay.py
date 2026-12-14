"""
rolling_replay.py: adds the rolling-buffer calibrators of engine.py to prediction files written by the earlier
engine version (which only had the re-seeded buffer), without retraining any forecaster.

The forecasts (q10, q50, q90), regime labels and the re-seeded intervals do not depend on the calibrator, so the
rolling calibrators can be replayed exactly, step by step, in the order the engine computes them:
  * at forecast row t, the row t-5 resolves first: its score max(q10-y, y-q90) enters the rolling buffer (750 rows,
    kept across retrainings) and the rolling ACI level is updated with the miss of the ACI interval issued at t-5;
  * then, if at least 100 scores have resolved, global CQR, ACI, regime and regime x coupling use the rolling buffer
    (same-regime scores, fallback to all scores below 60); otherwise they keep the re-seeded values (warm start).
The previous intervals are kept under the *_reseed names. test_replay() checks the replay against a fresh run.

    python rolling_replay.py results results_panel results_holdout       (rewrites predictions.csv in place,
                                                                          after copying it to predictions_reseed.csv)
    python rolling_replay.py --outputs results                           (only rewrites the summary files and plots)
"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from engine import cq

ALPHA, H, M, MIN_N, MIN_ROLL, GAMMA = 0.2, 5, 750, 60, 100, 0.01
VARS = ["global_online", "aci", "regime_online", "regime_coupling_online"]


def q_sub(buf_reg, buf_s, key, a):
    s = buf_s[buf_reg == key]
    if len(s) < MIN_N:
        s = buf_s
    return cq(s, a), len(s)


def replay(P):
    """P: predictions of one run (all rows, sorted by pos) with the re-seeded columns under the plain names."""
    P = P.sort_values("pos").reset_index(drop=True).copy()
    if "regime_online_reseed_lo" in P:                               # already replayed (new engine output)
        return P
    for v in VARS:
        P[f"{v}_reseed_lo"], P[f"{v}_reseed_hi"] = P[f"{v}_lo"], P[f"{v}_hi"]
    P["n_calib_regime_reseed"], P["n_calib_stratum_reseed"] = P["n_calib_regime"], P["n_calib_stratum"]
    P["aci_alpha_reseed"] = P["aci_alpha"]
    q10, q90, y = P.q10.values, P.q90.values, P.y.values
    reg, strat = P.vol_regime.values.astype(str), P.stratum.values.astype(str)
    out = {f"{v}_{s}": np.empty(len(P)) for v in VARS for s in ("lo", "hi")}
    n_reg, n_rc, a_used, warm = np.empty(len(P), int), np.empty(len(P), int), np.empty(len(P)), np.empty(len(P), bool)
    b_reg, b_str, b_s = [], [], []
    alpha_roll = ALPHA
    for t in range(len(P)):
        r = t - H
        if r >= 0 and not np.isnan(y[r]):
            b_reg.append(reg[r]); b_str.append(strat[r]); b_s.append(max(q10[r] - y[r], y[r] - q90[r]))
            if len(b_s) > M:
                b_reg.pop(0); b_str.pop(0); b_s.pop(0)
            err = float(not (out["aci_lo"][r] <= y[r] <= out["aci_hi"][r]))
            alpha_roll = float(np.clip(alpha_roll + GAMMA * (ALPHA - err), 0.001, 0.999))
        warm[t] = len(b_s) < MIN_ROLL
        if warm[t]:
            for v in VARS:
                out[f"{v}_lo"][t], out[f"{v}_hi"][t] = P[f"{v}_reseed_lo"].iat[t], P[f"{v}_reseed_hi"].iat[t]
            n_reg[t], n_rc[t], a_used[t] = P.n_calib_regime_reseed.iat[t], P.n_calib_stratum_reseed.iat[t], P.aci_alpha_reseed.iat[t]
            continue
        s, br, bs = np.array(b_s), np.array(b_reg), np.array(b_str)
        c = {"global_online": cq(s, ALPHA), "aci": cq(s, alpha_roll)}
        c["regime_online"], n_reg[t] = q_sub(br, s, reg[t], ALPHA)
        c["regime_coupling_online"], n_rc[t] = q_sub(bs, s, strat[t], ALPHA)
        a_used[t] = alpha_roll
        for v in VARS:
            out[f"{v}_lo"][t], out[f"{v}_hi"][t] = q10[t] - c[v], q90[t] + c[v]
    for k, v in out.items():
        P[k] = v
    P["n_calib_regime"], P["n_calib_stratum"], P["aci_alpha"], P["calib_warmup"] = n_reg, n_rc, a_used, warm
    sigma = np.maximum((P.regime_online_hi - P.regime_online_lo) / (2 * 1.2816), 1e-9)
    P["p_up_norm"] = norm.cdf(P.q50 / sigma)
    return P


def write_outputs(d, Q, target=None):
    """Summary files of one run from its (replayed) predictions, as run_experiment.py writes them."""
    from evaluate import summarize, stress_table, direction_table, make_plots
    lab = Q.dropna(subset=["y"]).set_index("date")
    tab, per = summarize(lab, H, ALPHA)
    tab.to_csv(f"{d}/overall.csv", index=False); per.to_csv(f"{d}/per_regime.csv", index=False)
    if target in ("IN", "US"):                                       # main runs only (panel/holdout write fewer files)
        stress_table(lab, target).to_csv(f"{d}/stress_windows.csv", index=False)
        dirt = direction_table(lab); dirt.to_csv(f"{d}/direction.csv", index=False)
        backend = os.path.basename(d).split("_", 1)[1]
        make_plots(lab, d, H, ALPHA, title=f"({target}, {backend})")
        with open(f"{d}/summary.md", "w") as f:
            f.write(f"# Results: {target}, backend={backend}\n\n## Overall\n{tab.to_markdown(index=False)}\n\n"
                    f"## Per regime\n{per.to_markdown(index=False)}\n\n## Direction\n{dirt.to_markdown(index=False)}\n")


def rewrite_run(d, target=None, outputs_only=False):
    f = f"{d}/predictions.csv"
    P = pd.read_csv(f, parse_dates=["date", "retrain_date"])
    if "regime_online_reseed_lo" in P:
        if outputs_only:
            write_outputs(d, P.sort_values("pos").reset_index(drop=True), target)
        return False
    if not os.path.exists(f"{d}/predictions_reseed.csv"):
        P.to_csv(f"{d}/predictions_reseed.csv", index=False)
    Q = replay(P)
    Q.to_csv(f, index=False)
    write_outputs(d, Q, target)
    return True


def test_replay(old_csv, new_csv, tol=1e-9):
    """old_csv: predictions of the earlier engine; new_csv: predictions of a fresh run of the current engine."""
    A = replay(pd.read_csv(old_csv, parse_dates=["date", "retrain_date"]))
    B = pd.read_csv(new_csv, parse_dates=["date", "retrain_date"]).sort_values("pos").reset_index(drop=True)
    cols = [f"{v}_{s}" for v in VARS + [f"{v}_reseed" for v in VARS] for s in ("lo", "hi")] + ["n_calib_regime", "n_calib_stratum", "aci_alpha", "p_up_norm"]
    worst = {c: float(np.nanmax(np.abs(A[c].values - B[c].values))) for c in cols}
    return worst, len(A) == len(B) and all(w <= tol for w in worst.values())


if __name__ == "__main__":
    args = sys.argv[1:]
    outputs_only = "--outputs" in args                                 # also rewrite summaries of already-replayed runs
    for root in [a for a in args if a != "--outputs"]:
        for f in sorted(glob.glob(f"{root}/*/predictions.csv")):
            d = os.path.dirname(f); name = os.path.basename(d)
            main = os.path.basename(root.rstrip("/\\")) == "results"
            done = rewrite_run(d, target=name.split("_")[0] if main else None, outputs_only=outputs_only)
            print(f"{d}: {'replayed' if done else 'already has rolling calibrators'}", flush=True)
