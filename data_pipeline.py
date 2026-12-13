"""
data_pipeline.py: cross-market (India <-> US) data module for regime-conditioned conformal prediction.

Design rules (these are what keep the paper valid):
  1. Forecast time = close of the TARGET market on day t. Only information available then is used.
  2. The OTHER market's value is the last session that had CLOSED before the target's close.
       target=India (NSE closes ~10:00 UTC): US session of the same date has NOT happened -> strictly earlier US date.
       target=US   (closes ~21:00 UTC):      India session of the same date HAS closed    -> same-date India allowed.
  3. Regime / correlation thresholds are fit on TRAIN ONLY and frozen.
  4. Splits are chronological with an embargo of `horizon` days (targets overlap by horizon-1 days).
  5. Evaluate Kupiec/Christoffersen on the non-overlapping subset (every `horizon`-th row).

Usage:
    python data_pipeline.py --synthetic            # self-test, no network
    python data_pipeline.py --target IN            # real data via yfinance (run locally)
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

HORIZON = 5
SYMBOLS = {"IN": "^NSEI", "US": "^GSPC", "VIX": "^VIX", "INDIAVIX": "^INDIAVIX", "USDINR": "INR=X"}
RAW_DIR = "data/raw"


# ---------------------------------------------------------------- download / cache
def download(symbol, start="2007-10-01", end=None, cache=True, save=True):
    """Adjusted close as a Series indexed by LOCAL trade date. Cached to parquet (reproducibility)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, symbol.replace("^", "").replace("=", "_") + ".parquet")
    if cache and os.path.exists(path):
        return pd.read_parquet(path)["close"]
    import yfinance as yf  # pip install yfinance pyarrow
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    s = df["Close"].squeeze().dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s.name = "close"
    if save:                      # live runs pass save=False so the frozen experiment snapshot is never overwritten
        s.to_frame().to_parquet(path)
    return s


def snapshot_hash(frames: dict) -> str:
    """Hash of the raw data used, so the paper can state exactly which snapshot it ran on."""
    h = hashlib.sha256()
    for k in sorted(frames):
        h.update(k.encode()); h.update(frames[k].to_csv().encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- alignment + features
def align_other(target_idx, other_ret, same_day_ok):
    """Value of `other_ret` as known at the target's close.
    same_day_ok=False -> last other-market date strictly BEFORE the target date (India target)
    same_day_ok=True  -> last other-market date on or before the target date (US target)"""
    left = pd.DataFrame({"date": target_idx})
    right = other_ret.rename("other").reset_index()
    right.columns = ["date", "other"]
    m = pd.merge_asof(left.sort_values("date"), right.sort_values("date"),
                      on="date", direction="backward", allow_exact_matches=same_day_ok)
    return pd.Series(m["other"].values, index=target_idx)


def build_frame(target_close, other_close, same_day_ok, horizon=HORIZON, corr_win=60, vol_win=20,
                keep_unlabeled=False):
    t_ret = np.log(target_close).diff()
    o_ret = np.log(other_close).diff()
    df = pd.DataFrame(index=target_close.index)
    df["ret"] = t_ret
    for k in (1, 2, 3, 5):
        df[f"ret_lag{k}"] = t_ret.shift(k)
    df["rv20"] = t_ret.rolling(vol_win).std() * np.sqrt(252)           # past-only
    df["other_ret"] = align_other(df.index, o_ret, same_day_ok)        # leakage-safe
    df["other_rv20"] = align_other(df.index, o_ret.rolling(vol_win).std() * np.sqrt(252), same_day_ok)

    # Coupling state: rolling corr of SAME-DATE returns, shifted one day so only completed pairs are used.
    both = pd.concat([t_ret.rename("t"), o_ret.rename("o")], axis=1, sort=True).dropna()
    corr_same = both["t"].rolling(corr_win).corr(both["o"])
    df["corr60"] = corr_same.reindex(df.index, method="ffill").shift(1)

    # Target: forward `horizon`-day log return from the target's close (future, label only)
    df["y"] = np.log(target_close).shift(-horizon) - np.log(target_close)
    feat_cols = [c for c in df.columns if c != "y"]
    df = df.dropna(subset=feat_cols)
    # keep_unlabeled=True keeps the most recent `horizon` rows (label not yet known): needed for live prediction
    return df if keep_unlabeled else df.dropna(subset=["y"])


# ---------------------------------------------------------------- regimes (frozen on train)
def split_chrono(df, frac=(0.6, 0.2, 0.2), embargo=HORIZON):
    n = len(df); a = int(n * frac[0]); b = int(n * (frac[0] + frac[1]))
    train = df.iloc[:a - embargo]
    calib = df.iloc[a:b - embargo]
    test = df.iloc[b:]
    return train, calib, test


def fit_regime_thresholds(train):
    return {"vol_q": train["rv20"].quantile([1/3, 2/3]).tolist(),
            "corr_med": float(train["corr60"].median())}


def apply_regimes(df, th):
    d = df.copy()
    d["vol_regime"] = pd.cut(d["rv20"], [-np.inf, th["vol_q"][0], th["vol_q"][1], np.inf],
                             labels=["Low", "Med", "High"]).astype(str)
    d["coupling"] = np.where(d["corr60"] >= th["corr_med"], "HighCoupling", "LowCoupling")
    d["stratum"] = d["vol_regime"] + "|" + d["coupling"]
    return d


def prepare(target="IN", horizon=HORIZON, frames=None):
    if frames is None:
        frames = {k: download(v) for k, v in SYMBOLS.items() if k in ("IN", "US")}
    t, o = ("IN", "US") if target == "IN" else ("US", "IN")
    df = build_frame(frames[t], frames[o], same_day_ok=(target == "US"), horizon=horizon)
    train, calib, test = split_chrono(df, embargo=horizon)
    th = fit_regime_thresholds(train)
    out = {k: apply_regimes(v, th) for k, v in dict(train=train, calib=calib, test=test).items()}
    out["test_nonoverlap"] = out["test"].iloc[::horizon]     # use this for Kupiec/Christoffersen
    out["thresholds"] = th
    out["snapshot"] = snapshot_hash(frames)
    return out


# ---------------------------------------------------------------- synthetic self-test
def synthetic(n=3500, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2012-01-02", periods=n)
    vol = np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.2) * 0.01
    z = rng.normal(size=(n, 2)); us_r = vol * z[:, 0]
    in_r = vol * (0.4 * np.roll(z[:, 0], 1) + 0.9 * z[:, 1])   # India reacts to prior-day US
    us = pd.Series(100 * np.exp(np.cumsum(us_r)), index=days)
    ind = pd.Series(100 * np.exp(np.cumsum(in_r)), index=days)
    drop_in = rng.choice(n, 80, replace=False); drop_us = rng.choice(n, 80, replace=False)  # holidays differ
    return {"IN": ind.drop(ind.index[drop_in]), "US": us.drop(us.index[drop_us])}


def self_test():
    fr = synthetic()
    res = prepare("IN", frames=fr)
    d = res["train"]
    # Leakage check: for each India date, other_ret must equal US return on last US date strictly earlier.
    us_ret = np.log(fr["US"]).diff()
    for dt in d.index[100:110]:
        prev = us_ret.index[us_ret.index < dt][-1]
        assert abs(d.loc[dt, "other_ret"] - us_ret[prev]) < 1e-12, "LEAKAGE: alignment wrong"
    # Chronology + embargo check
    assert res["train"].index.max() < res["calib"].index.min() < res["test"].index.min()
    print("alignment OK, no leakage; chronological split OK")
    print({k: len(res[k]) for k in ("train", "calib", "test", "test_nonoverlap")})
    print("thresholds:", json.dumps(res["thresholds"]))
    print(res["calib"]["stratum"].value_counts().to_string())
    print("snapshot:", res["snapshot"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--target", default="IN", choices=["IN", "US"])
    a = ap.parse_args()
    if a.synthetic:
        self_test()
    else:
        r = prepare(a.target)
        print({k: len(r[k]) for k in ("train", "calib", "test", "test_nonoverlap")}, r["snapshot"])
        print(r["calib"]["stratum"].value_counts())
