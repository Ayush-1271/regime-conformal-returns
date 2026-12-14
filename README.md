# regime-conformal-returns

Code and result files for the paper

> **Regime-Conditioned Conformal Prediction for Uncertainty-Aware Stock Return Forecasting: A Cross-Market Study on Indian and US Equities**
> Ayush Ranjan and Trapti Sharma, VIT Bhopal University.

Any quantile forecaster is wrapped in an online conformal layer that calibrates each forecast only on the scores of recent forecasts made in the same volatility regime (Mondrian conformal prediction with the regime as the taxonomy). The scores come from a rolling buffer of the 750 most recent resolved forecasts, kept across retrainings. The repository evaluates this against global CQR, ACI, scale-normalised CQR and regime-weighted conformal calibration on 5-day returns of the Nifty 50 and S&P 500 (2012–2026), on a panel of 23 further series with three forecasters, across 13 configurations of the calibrator, and in a frozen-model check on July–December 2026.

## Layout

| File | Purpose |
|---|---|
| `data_pipeline.py` | Downloads daily closes (yfinance), caches them to `data/raw/*.parquet`, builds time-aligned features |
| `engine.py` | Forecasters (GBM, GARCH-t, LSTM, CNN-Transformer, two ensembles) and the online calibrators. Rolling-buffer calibrators are written under the plain names (`regime_online_lo`, ...); the earlier re-seeded buffer is kept under `*_reseed` |
| `evaluate.py` | Coverage, Kupiec and Christoffersen tests, direction table, plots |
| `run_experiment.py` | Main walk-forward run for one market and one forecaster; also writes the latest forecast card (`card.txt`) and the forecasts whose outcome is not yet known (`latest_forecasts.csv`) |
| `rolling_replay.py` | Adds the rolling-buffer calibrators to prediction files written by the earlier engine (re-seeded buffer only), without retraining; keeps the original as `predictions_reseed.csv`. Files already written by the current engine are left unchanged (`--outputs` only rewrites their summaries and plots) |
| `rerun_check.py` | Compares a fresh walk-forward run with the saved results (`results_extra/rerun_check.md`) |
| `transfer_experiment.py` | Cross-market transfer of calibration (reuses saved predictions) |
| `schmitt_baseline.py` | SWC / TWC / RWC baselines (Schmitt, arXiv:2602.03903), tuned on 2013–2015, tested 2016+ |
| `extra_baselines.py` | Scale-normalised CQR, Winkler interval score, market-level block bootstrap |
| `run_level_stats.py` | Run-level paired tests of the main experiment (wins, bootstrap interval, one-sided Wilcoxon and sign tests, widths) and how often the direction gate is open |
| `buffer_diagnostics.py` | Same-regime buffer sizes and fallback rates, and the regime gap by period, rolling vs re-seeded buffer |
| `backtest_comparison.py` | Paired comparison of the Christoffersen independence statistic (clustering of misses), regime vs global CQR |
| `run_panel.py`, `evaluate_panel.py` | 23-series panel (3 indices, 10 US and 10 Indian stocks; `--backend gbm`, `garch` or `lstm`) |
| `panel_bootstrap.py` | Calendar-time block bootstrap over all panel series (keeps cross-sectional dependence) |
| `calibration_lab.py` | Sensitivity analysis (regimes, window, fallback, volatility proxy) and the three pre-specified extensions |
| `results_lab/PRESPECIFICATION.md` | Selection rule for the extensions, written before the lab results, and its outcome |
| `run_holdout.py`, `evaluate_holdout.py` | Frozen-model evaluation: no refit after 30 June 2026 |
| `make_paper_assets.py` | Tables and figures of the paper from the saved results (`paper_assets/`) |
| `make_main_tables.py`, `make_lab_tables.py` | LaTeX rows of Tables I–V and of the panel and sensitivity tables, generated from the result files |
| `verify_paper.py` | Checks every table row and quoted statistic in `paper.tex` against the result files (exit code 1 on any mismatch) |
| `live.py`, `run_daily.bat` | Daily live loop (prospective forecasts; not used for the paper's results) |
| `results*/` | Saved predictions and summaries behind the paper's numbers |
| `paper.tex`, `paper_assets/` | Paper source, tables and figures |

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

The paper's results were produced with Python 3.13.3, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.15.0, arch 9.0.0 and yfinance 1.8.0. `requirements.txt` does not pin versions. In a different software environment the GARCH fits can differ very slightly (forecast quantiles by less than 1e-4 in our check); GBM runs reproduce exactly.

## Reproducing the paper

Price data are not included (Yahoo Finance terms). The first run downloads them to `data/raw/`; later runs with `--cache` reuse that snapshot. Yahoo may revise past prices, so a fresh download can differ slightly from the snapshot used in the paper.

```bash
# 1. main walk-forward: 2 markets x 6 forecasters, retraining every 126 trading days
for t in IN US; do
  for b in gbm garch lstm torch ensemble_light ensemble; do
    python run_experiment.py --target $t --backend $b --retrain_every 126 --cache
  done
done
# (drop --cache on the very first run so the data are downloaded)

# 2. 23-series panel (three forecasters) and frozen-model check
python run_panel.py --backend gbm
python run_panel.py --backend garch
python run_panel.py --backend lstm
for t in IN US; do for b in gbm garch lstm torch ensemble_light ensemble; do
  python run_holdout.py --target $t --backend $b --cache
done; done

# (only for prediction files from the earlier engine version: add the rolling-buffer calibrators)
# python rolling_replay.py results results_panel results_holdout

# 3. analyses that reuse the saved predictions (no retraining)
python transfer_experiment.py
python schmitt_baseline.py
python extra_baselines.py
python run_level_stats.py
python buffer_diagnostics.py
for b in gbm garch lstm; do
  python evaluate_panel.py --backend $b && python panel_bootstrap.py --backend $b
done
python backtest_comparison.py
python evaluate_holdout.py
python calibration_lab.py --mode main
python calibration_lab.py --mode panel
python calibration_lab.py --mode panel --backend garch --variants "Global CQR" "Regime base (K3,RV20,m750,n60)" "E2 regime-ACI g=0.005"

# 4. tables and figures, then check the paper against the results
python make_paper_assets.py
python make_main_tables.py
python make_lab_tables.py
python verify_paper.py
```

On Windows PowerShell, run the loops one command at a time. If GBM runs are very slow on a machine with few cores, set `OMP_NUM_THREADS=1`.

Seeds are fixed (GBM `random_state=0`, PyTorch seed 0 at every fit, GARCH simulations seed 12345). Each run uses a single seed; robustness across seeds was not measured.

## Notes

- The calibrator first used a re-seeded buffer (reset at every retraining). The rolling buffer was adopted after those results were known; the paper reports both, and the re-seeded intervals remain in the prediction files (`*_reseed` columns). On the data before the test period alone (2012–2015) the rolling buffer also has the smaller regime gap (`results_extra/buffer_diagnostics.md`).
- The rolling buffer is better on average but not uniformly: it does worse than the re-seeded buffer for the LSTM, which is fine-tuned at every retraining.
- Effects are modest: against global CQR the mean coverage error falls by about 0.3–1.8 percentage points, depending on forecaster, sample and metric. In the July–December 2026 frozen-model check stratification was farther from nominal than global CQR in 9 of 12 runs. See the paper's limitations section.
- The panel's stock list is today's large caps, so it is subject to survivorship bias.
- The July–December 2026 evaluation is a replay on stored data with a frozen model, not a live feed.
- `live.py` uses the same engine. Saved states from the earlier version are upgraded in place (the rolling buffer is rebuilt from the resolved forecasts stored in the state), and the prediction log is rewritten with the new columns added.
