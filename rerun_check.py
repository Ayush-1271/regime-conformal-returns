"""Compare a fresh walk-forward run of the engine with the saved (replayed) results.

Usage:
    python rerun_check.py FRESH_RESULTS_DIR [SAVED_RESULTS_DIR] [RUN ...]

FRESH_RESULTS_DIR is the results folder of a fresh `run_experiment.py` run
(for example in a scratch copy of the project); SAVED_RESULTS_DIR defaults to
./results. For each run name it reports the largest absolute difference of the
forecast quantiles and of every calibrated bound, and the largest difference in
per-regime coverage, and writes results_extra/rerun_check.md.
"""
import os
import sys

import numpy as np
import pandas as pd

ROLLING = ["global_online", "aci", "regime_online", "regime_coupling_online"]
RESEED = [v + "_reseed" for v in ROLLING]


def _maxdiff(a, b, cols):
    return max(float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in cols)


def compare(fresh_dir, saved_dir, run):
    a = pd.read_csv(os.path.join(fresh_dir, run, "predictions.csv"))
    b = pd.read_csv(os.path.join(saved_dir, run, "predictions.csv"))
    if len(a) != len(b) or not (a["date"].astype(str).values == b["date"].astype(str).values).all():
        raise ValueError(f"{run}: dates differ between fresh and saved runs")
    out = {"run": run, "rows": len(a)}
    out["forecast q10/q50/q90"] = _maxdiff(a, b, ["q10", "q50", "q90"])
    out["rolling bounds"] = _maxdiff(a, b, [f"{v}_{s}" for v in ROLLING for s in ("lo", "hi")])
    out["re-seeded bounds"] = _maxdiff(a, b, [f"{v}_{s}" for v in RESEED for s in ("lo", "hi")])
    ra = pd.read_csv(os.path.join(fresh_dir, run, "per_regime.csv"))
    rb = pd.read_csv(os.path.join(saved_dir, run, "per_regime.csv"))
    m = ra.merge(rb, on=["method", "regime"], suffixes=("_f", "_s"))
    m["d"] = (m["coverage_f"] - m["coverage_s"]).abs()
    reseed = m["method"].str.contains("re-seeded")
    static = m["method"].str.contains("static")
    raw = m["method"].str.startswith("Raw")
    out["coverage diff, rolling calibrators"] = float(m.loc[~reseed & ~static & ~raw, "d"].max())
    out["coverage diff, re-seeded calibrators"] = float(m.loc[reseed, "d"].max())
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    fresh = sys.argv[1]
    saved = sys.argv[2] if len(sys.argv) > 2 else "results"
    runs = sys.argv[3:] or sorted(d for d in os.listdir(fresh) if os.path.isdir(os.path.join(fresh, d)))
    rows = [compare(fresh, saved, r) for r in runs]
    df = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda x: f"{x:.3g}")
    print(df.to_string(index=False))
    os.makedirs("results_extra", exist_ok=True)
    with open(os.path.join("results_extra", "rerun_check.md"), "w") as f:
        f.write("# Fresh walk-forward run vs saved (replayed) results\n\n")
        f.write("Largest absolute differences. Forecast differences come from the model fits "
                "(software environment); calibrator differences follow from them.\n\n")
        f.write(df.to_markdown(index=False, floatfmt=".3g"))
        f.write("\n")
    print("wrote results_extra/rerun_check.md")


if __name__ == "__main__":
    main()
