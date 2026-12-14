"""
live.py: daily live loop. The model keeps learning as new closes arrive.

    python live.py --target IN --backend gbm --once      # one update now (cron-friendly)
    python live.py --target IN --backend gbm --loop      # runs forever, one update every 24h
    python live.py --synthetic --once                    # smoke test, no network

Each run: refresh prices -> rebuild features (latest rows have no label yet) -> for every new day call
OnlineSystem.step() (same code as the backtest) -> append to live/predictions_log.csv -> print forecast card.
State (model, calibration buffers, pending predictions) is pickled to live/state_<target>_<backend>.pkl.
Run it after BOTH relevant markets have closed (e.g. ~22:30 UTC) so the latest rows are complete.
"""
import argparse, os, pickle, time
import pandas as pd
from data_pipeline import build_frame, download, synthetic, SYMBOLS
from engine import OnlineSystem, BACKENDS


def realign(sysm, df):
    """If yfinance revised history (a day added/dropped), the integer positions stored in the saved state no
    longer match df. Map every stored position to its new position via its date; drop rows whose date vanished."""
    old = {p: r["date"] for p, r in sysm.store.items()}
    newpos = df.index.get_indexer(pd.DatetimeIndex(list(old.values())))
    if all(int(n) == p for p, n in zip(old, newpos)):
        return
    print("history changed since the last run: re-aligning saved state by date")
    mapping = {p: int(n) for p, n in zip(old, newpos) if n >= 0}
    sysm.store = {mapping[p]: {**r, "pos": mapping[p]} for p, r in sysm.store.items() if p in mapping}
    sysm.last_t = max(sysm.store)
    rd = sysm.store[sysm.last_t]["retrain_date"]
    sysm.last_retrain = sysm.era_start = int(df.index.get_indexer([pd.Timestamp(rd)])[0])


def update(a):
    os.makedirs("live", exist_ok=True)
    fr = synthetic() if a.synthetic else {k: download(SYMBOLS[k], cache=False, save=False) for k in ("IN", "US")}
    if not a.synthetic:      # keep the latest prices next to the live log, to resolve outcomes later (paper assets)
        for k, s in fr.items():
            s.to_frame().to_parquet(f"live/prices_{k}.parquet")
    t, o = ("IN", "US") if a.target == "IN" else ("US", "IN")
    df = build_frame(fr[t], fr[o], same_day_ok=(a.target == "US"), horizon=5, keep_unlabeled=True)
    state = f"live/state_{a.target}_{a.backend}.pkl"
    first_run = not os.path.exists(state)
    if os.path.exists(state):
        sysm = pickle.load(open(state, "rb"))
        realign(sysm, df)        # positions can shift if the downloaded history was revised: re-key by date
        last_date = sysm.store[sysm.last_t]["date"]
        start = int(df.index.searchsorted(last_date, side="right"))   # first row strictly after the last logged date
    else:
        sysm = OnlineSystem(a.backend)
        start = len(df) - a.bootstrap_days            # walk through recent history once to warm up
    new = []
    stamp = pd.Timestamp.now().isoformat(timespec="seconds")
    for i in range(start, len(df)):
        r = sysm.step(df, i)
        if r is not None:
            r = {k: v for k, v in r.items() if k != "members"}
            r["logged_at"] = stamp
            # first run replays recent history to warm up: those rows are a backtest, NOT live forecasts.
            # Only rows with backfill=False were made before their outcome was known.
            r["backfill"] = bool(first_run)
            new.append(r)
    pickle.dump(sysm, open(state, "wb"))
    if not new:
        print("No new rows yet (or not enough history to train)."); return
    log = f"live/predictions_log_{a.target}_{a.backend}.csv"
    rows = pd.DataFrame(new)
    if os.path.exists(log) and list(pd.read_csv(log, nrows=0).columns) != list(rows.columns):
        # the engine gained columns (e.g. the *_reseed calibrators): rewrite the log once with the union of columns
        pd.concat([pd.read_csv(log), rows], ignore_index=True, sort=False).to_csv(log, index=False)
    else:
        rows.to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    print(sysm.card(new[-1]))
    print(f"\nlogged {len(new)} row(s) -> {log}; retrains so far: {sysm.n_retrains}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="IN", choices=["IN", "US"])
    ap.add_argument("--backend", default="gbm", choices=BACKENDS)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--once", action="store_true"); ap.add_argument("--loop", action="store_true")
    ap.add_argument("--bootstrap_days", type=int, default=700)
    a = ap.parse_args()
    if a.loop:
        while True:
            try:
                update(a)
            except Exception as e:           # network hiccups must not kill the loop
                print("update failed:", e)
            time.sleep(24 * 3600)
    else:
        update(a)
