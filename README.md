# regime-conformal-returns

Code and result files for the paper

> **Regime-Conditioned Conformal Prediction for Uncertainty-Aware Stock Return Forecasting: A Cross-Market Study on Indian and US Equities**
> Ayush Ranjan and Trapti Sharma, VIT Bhopal University.

Any quantile forecaster is wrapped in an online conformal layer that keeps one calibration buffer per volatility regime (Mondrian conformal prediction with the regime as the taxonomy). The repository evaluates this against global CQR, ACI, scale-normalised CQR and regime-weighted conformal calibration on 5-day returns of the Nifty 50 and S&P 500 (2012–2026), on a panel of 23 further series with three forecasters, across 13 configurations of the calibrator, and in a frozen-model check on July–December 2026.

## Layout

| File | Purpose |
|---|---|
| `data_pipeline.py` | Downloads daily closes (yfinance), caches them to `data/raw/*.parquet`, builds time-aligned features |
| `engine.py` | Forecasters (GBM, GARCH-t, LSTM, CNN-Transformer, two ensembles) and the online calibrators |
| `evaluate.py` | Coverage, Kupiec and Christoffersen tests, direction table, plots |
| `run_experiment.py` | Main walk-forward run for one market and one forecaster |
| `transfer_experiment.py` | Cross-market transfer of calibration (reuses saved predictions) |
| `schmitt_baseline.py` | SWC / TWC / RWC baselines (Schmitt, arXiv:2602.03903), tuned on 2013–2015, tested 2016+ |
| `extra_baselines.py` | Scale-normalised CQR, Winkler interval score, market-level block bootstrap |
| `run_level_stats.py` | Run-level paired tests of the main experiment (wins, bootstrap interval, Wilcoxon, sign test, widths) |
| `buffer_diagnostics.py` | Same-regime buffer sizes and fallback rates of the engine and post-hoc regime calibrators |
| `verify_paper.py` | Checks every table and quoted statistic in `paper.tex` against the result files (exit code 1 on any mismatch) |
| `run_panel.py`, `evaluate_panel.py` | 23-series panel (3 indices, 10 US and 10 Indian stocks; `--backend gbm`, `garch` or `lstm`) |
| `panel_bootstrap.py` | Calendar-time block bootstrap over all panel series (keeps cross-sectional dependence) |
| `calibration_lab.py` | Sensitivity analysis (regimes, window, fallback, volatility proxy) and the three pre-specified extensions |
| `make_lab_tables.py` | LaTeX rows of the sensitivity and two-forecaster panel tables from the result files |
| `results_lab/PRESPECIFICATION.md` | Selection rule for the extensions, written before the lab results, and its outcome |
| `run_holdout.py`, `evaluate_holdout.py` | Frozen-model evaluation: no refit after 30 June 2026 |
| `make_paper_assets.py` | Builds every table and figure of the paper from the saved results |
| `live.py`, `run_daily.bat` | Daily live loop (prospective forecasts; not used for the paper's results) |
| `results*/` | Saved predictions and summaries behind the paper's numbers |
| `paper.tex`, `paper_assets/` | Paper source, tables and figures |

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

The paper's results were produced with Python 3.13.3, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.15.0, arch 9.0.0 and yfinance 1.8.0. `requirements.txt` does not pin versions.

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

# 2. analyses that reuse the saved predictions (no retraining)
python transfer_experiment.py
python schmitt_baseline.py
python extra_baselines.py
python run_level_stats.py
python buffer_diagnostics.py

# 3. 23-series panel (two forecasters), dependence-aware bootstrap, sensitivity analysis
python run_panel.py --backend gbm   && python evaluate_panel.py --backend gbm   && python panel_bootstrap.py --backend gbm
python run_panel.py --backend garch && python evaluate_panel.py --backend garch && python panel_bootstrap.py --backend garch
python run_panel.py --backend lstm  && python evaluate_panel.py --backend lstm  && python panel_bootstrap.py --backend lstm
python calibration_lab.py --mode main
python calibration_lab.py --mode panel
python calibration_lab.py --mode panel --backend garch --variants "Global CQR" "Regime base (K3,RV20,m750,n60)" "E2 regime-ACI g=0.005"
python make_lab_tables.py

# frozen-model check
for t in IN US; do for b in gbm garch lstm torch ensemble_light ensemble; do
  python run_holdout.py --target $t --backend $b --cache
done; done
python evaluate_holdout.py

# 4. tables and figures, then check the paper against the results
python make_paper_assets.py
python make_lab_tables.py
python verify_paper.py
```

On Windows PowerShell, run the loops one command at a time. If GBM runs are very slow on a machine with few cores, set `OMP_NUM_THREADS=1`.

Seeds are fixed (GBM `random_state=0`, PyTorch seed 0 at every fit, GARCH simulations seed 12345). Each run uses a single seed; robustness across seeds was not measured.

## Notes

- The panel's stock list is today's large caps, so it is subject to survivorship bias.
- The July–December 2026 evaluation is a replay on stored data with a frozen model, not a live feed.
- Effects are modest (about 0.6–1 percentage point of coverage error); see the paper's limitations section.
