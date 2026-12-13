"""
run_panel.py: replicate the walk-forward experiment on (a) three further equity INDICES and (b) a panel of large-cap
STOCKS, with the GBM forecaster (fast, CPU-only), the same OnlineSystem / regimes / calibrators as the main study.

  Indices (other market = S&P 500, strictly earlier US session, i.e. the India convention; all three close before the US):
      UK ^FTSE, JP ^N225, DE ^GDAXI
  Stocks (10 US: other market = Nifty 50 with same-date India allowed, the US convention;
          10 India: other market = S&P 500, strictly earlier US session, the India convention)

NOTE (disclose in the paper): the stock list is today's large caps, so it is subject to survivorship bias.

    python run_panel.py                 # real data via yfinance (run locally, needs internet); resumable
    python run_panel.py --synthetic     # smoke test, no network
Outputs: results_panel/<name>_gbm/{predictions.csv, overall.csv, per_regime.csv}; names that fail are skipped and logged.
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
from data_pipeline import build_frame, download as _download, synthetic, SYMBOLS


def download(sym):
    """Cached/fresh closes with a nanosecond DatetimeIndex (pandas 3 mixes s/ms/us resolutions, which breaks merge_asof)."""
    x = _download(sym).copy()
    x.index = pd.DatetimeIndex(x.index).tz_localize(None).astype('datetime64[ns]')
    return x

from engine import OnlineSystem
from evaluate import attach_truth, summarize

H, ALPHA = 5, 0.2
INDICES = {"UK_FTSE": "^FTSE", "JP_N225": "^N225", "DE_DAX": "^GDAXI"}
US_STOCKS = {"AAPL": "AAPL", "MSFT": "MSFT", "JPM": "JPM", "XOM": "XOM", "JNJ": "JNJ",
             "PG": "PG", "KO": "KO", "WMT": "WMT", "CAT": "CAT", "HD": "HD"}
IN_STOCKS = {"RELIANCE": "RELIANCE.NS", "TCS": "TCS.NS", "HDFCBANK": "HDFCBANK.NS", "INFY": "INFY.NS",
             "ICICIBANK": "ICICIBANK.NS", "ITC": "ITC.NS", "LT": "LT.NS", "SBIN": "SBIN.NS",
             "HINDUNILVR": "HINDUNILVR.NS", "BHARTIARTL": "BHARTIARTL.NS"}


def jobs(synth):
    """(name, group, target series, other series, same_day_ok)"""
    if synth:
        out = []
        for k in range(4):
            fr = synthetic(seed=10 + k)
            out.append((f"SYN{k}", "synthetic", fr["IN"], fr["US"], False))
        return out
    us, nifty = download(SYMBOLS["US"]), download(SYMBOLS["IN"])
    out = []
    for n, sym in INDICES.items():
        out.append((n, "index", download(sym), us, False))
    for n, sym in US_STOCKS.items():
        out.append((n, "us_stock", download(sym), nifty, True))
    for n, sym in IN_STOCKS.items():
        out.append((n, "in_stock", download(sym), us, False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--wf_start", default="2012-01-01")
    ap.add_argument("--retrain_every", type=int, default=126)
    ap.add_argument("--out", default="results_panel")
    ap.add_argument("--redo", action="store_true", help="ignore existing outputs")
    ap.add_argument("--backend", default="gbm", help="forecaster: gbm (paper panel), garch, lstm, torch, ensemble_light, ensemble")
    ap.add_argument("--only", nargs="*", default=None, help="run only these series names")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = open(f"{a.out}/panel_log.txt", "a")
    for name, group, tgt, oth, same_day in jobs(a.synthetic):
        if a.only and name not in a.only:
            continue
        out = f"{a.out}/{name}_{a.backend}"
        if os.path.exists(f"{out}/overall.csv") and not a.redo:
            print(f"skip {name} (done)"); continue
        try:
            df = build_frame(tgt, oth, same_day_ok=same_day, horizon=H, keep_unlabeled=True)
            t0 = (len(df) // 2 if a.synthetic else int(df.index.searchsorted(pd.Timestamp(a.wf_start))))
            if len(df) - t0 < 1500 or t0 < 700:
                raise RuntimeError(f"too little history (rows={len(df)}, start index={t0})")
            sysm = OnlineSystem(a.backend, h=H, alpha=ALPHA, retrain_every=a.retrain_every)
            tic = time.time()
            for i in range(t0, len(df)):
                sysm.step(df, i)
            rec = attach_truth(sysm.records(), df)
            rec["rv20"] = df["rv20"].iloc[rec["pos"].values].values   # for the volatility-normalised baseline
            tab, per = summarize(rec, H, ALPHA)
            os.makedirs(out, exist_ok=True)
            rec.to_csv(f"{out}/predictions.csv"); tab.to_csv(f"{out}/overall.csv", index=False)
            per.to_csv(f"{out}/per_regime.csv", index=False)
            msg = f"{name} ({group}, {a.backend}): rows={len(df)}, eval days={len(rec)}, retrains={sysm.n_retrains}, {time.time()-tic:.0f}s"
        except Exception as e:                       # keep going; the failure is logged, never silently dropped
            msg = f"{name} ({group}, {a.backend}): FAILED {type(e).__name__}: {e}"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()


if __name__ == "__main__":
    main()
