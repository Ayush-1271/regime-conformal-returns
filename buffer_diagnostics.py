"""
buffer_diagnostics.py: how many same-regime scores the regime calibrator actually uses, and how often it falls back
to the pooled scores (fewer than 60 of the current regime), for the engine and the post-hoc versions.

Engine (engine.OnlineSystem): at every retraining the buffer is re-seeded with the 250 calibration-day scores of the
refitted model (regimes from the new cut-offs); resolved scores of the current era are then appended. Post hoc
(schmitt_baseline.reg_ours): the 750 most recent resolved forecast rows, no re-seeding.

    python buffer_diagnostics.py      -> results_extra/buffer_diagnostics.md   (GBM runs; the labels are shared by all forecasters)
"""
import numpy as np
import pandas as pd
from data_pipeline import build_frame, download, SYMBOLS

H, CAL, MIN_N, M_POSTHOC, BURN = 5, 250, 60, 750, 250
TEST_START = pd.Timestamp("2016-01-01")


def engine_counts(P_all, df):
    lab = dict(zip(P_all.pos, P_all.vol_regime))
    rows = []
    for _, g in P_all.groupby("retrain_date"):
        t = g.pos.min(); le = t - H
        cal = np.arange(le - CAL + 1, le + 1)
        cuts = df.rv20.iloc[:le - CAL - H + 1].quantile([1 / 3, 2 / 3]).values      # thresholds on the training rows
        v = df.rv20.iloc[cal].values
        seed = np.where(v <= cuts[0], "Low", np.where(v <= cuts[1], "Med", "High"))
        for j, rg, d, y in zip(g.pos, g.vol_regime, g.date, g.y):
            res = [lab[p] for p in range(t, j - H + 1) if p in lab]               # resolved forecasts of this era
            n = int((seed == rg).sum() + sum(x == rg for x in res))
            rows.append({"regime": rg, "date": d, "n": n, "buffer": CAL + len(res), "labelled": pd.notna(y)})
    D = pd.DataFrame(rows)
    return D[D.labelled]


def posthoc_counts(P):
    R = P.vol_regime.values
    rows = []
    for t in range(BURN, len(P)):
        lo = max(0, t - H - M_POSTHOC + 1)
        rows.append({"regime": R[t], "date": P.date.iloc[t], "n": int((R[lo:t - H + 1] == R[t]).sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    fr = {k: download(SYMBOLS[k], cache=True) for k in ("IN", "US")}
    frames = {"IN": build_frame(fr["IN"], fr["US"], False, keep_unlabeled=True),
              "US": build_frame(fr["US"], fr["IN"], True, keep_unlabeled=True)}
    out = ["# Calibration-buffer diagnostics (GBM runs)\n", "fallback = share of forecast days whose regime has fewer than 60 scores (pooled scores used)\n"]
    for m in ("IN", "US"):
        A = pd.read_csv(f"results/{m}_gbm/predictions.csv", parse_dates=["date"])
        E = engine_counts(A, frames[m])
        P = A.dropna(subset=["y"]).sort_values("date").reset_index(drop=True)
        Q = posthoc_counts(P)
        for name, D in (("engine, whole period", E), ("engine, test 2016+", E[E.date >= TEST_START]), ("post hoc, test 2016+", Q[Q.date >= TEST_START])):
            fb = D.groupby("regime").n.apply(lambda x: (x < MIN_N).mean())
            med = D.groupby("regime").n.median()
            out.append(f"- {m} {name}: fallback " + ", ".join(f"{r} {fb[r]:.3f}" for r in ("Low", "Med", "High"))
                       + "; median same-regime scores " + ", ".join(f"{r} {med[r]:.0f}" for r in ("Low", "Med", "High")))
        out.append(f"- {m} engine: largest buffer {int(E.buffer.max())} scores")
    open("results_extra/buffer_diagnostics.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
