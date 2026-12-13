# Key numbers (generated; copy from here, never type by hand)

- Runs: 12 model/market combinations; walk-forward evaluation 2012-01-03 to 2026-12-04 (India).

## Calibration by regime (mean gap from 80%, pp; Kupiec rejections over all cells)
| method                         |   gap |   rejections |
|:-------------------------------|------:|-------------:|
| ACI (Gibbs-Candes)             |  3.2  |            5 |
| Global CQR (rolling)           |  2.59 |            3 |
| Raw quantile band              |  4.03 |           12 |
| Regime CQR (online)            |  1.58 |            0 |
| Regime CQR (static)            |  2.36 |            3 |
| Regime x coupling CQR (online) |  1.95 |            1 |
- Regime(online) closer to 80% than Global CQR (rolling): 28/36 cells (one-sided sign test p=0.0006; cells are correlated, indicative only)
    - Low: 9/12 (p=0.073)
    - Med: 9/12 (p=0.073)
    - High: 10/12 (p=0.019)
- Regime(online) closer to 80% than ACI (Gibbs-Candes): 29/36 cells (one-sided sign test p=0.0002; cells are correlated, indicative only)
    - Low: 10/12 (p=0.019)
    - Med: 10/12 (p=0.019)
    - High: 9/12 (p=0.073)
- Regime(online) closer to 80% than Raw quantile band: 28/36 cells (one-sided sign test p=0.0006; cells are correlated, indicative only)
    - Low: 11/12 (p=0.003)
    - Med: 7/12 (p=0.387)
    - High: 10/12 (p=0.019)
- Mean width ratio regime/global by regime: Low=1.020, Med=0.991, High=1.011
- Mean width ratio ACI/global by regime: Low=0.966, Med=1.016, High=1.116

## Direction
- Runs where median-sign accuracy beats always-up: 0/12; runs where P(up) Brier beats the constant: 0/12

## Transfer (mean gap pp by label/target/method)
|                              |   own_global |   own_regime |   pooled_regime |   src_global |   src_regime |
|:-----------------------------|-------------:|-------------:|----------------:|-------------:|-------------:|
| ('absolute_expanding', 'IN') |         2.81 |         1.16 |            1.64 |         3.44 |         3.12 |
| ('absolute_expanding', 'US') |         2.02 |         1.17 |            2.9  |         4.65 |         5.58 |
| ('absolute_fixed', 'IN')     |         4.5  |         3.43 |            2.45 |         4.69 |         4.17 |
| ('absolute_fixed', 'US')     |         3.9  |         2.05 |            3.35 |         5.63 |         5.85 |
| ('relative', 'IN')           |         3.04 |         1.39 |            2.26 |         3.89 |         3.63 |
| ('relative', 'US')           |         2.12 |         1.22 |            2.78 |         4.5  |         6.08 |

## Baselines (2016+; mean over runs)
| method            |   avg_width |   reg_mae_pp |   reg_maxdev_pp |   q5_mae_pp |   q5_maxdev_pp |
|:------------------|------------:|-------------:|----------------:|------------:|---------------:|
| SWC               |       0.052 |        2.596 |           4.4   |       2.79  |          5.885 |
| TWC               |       0.054 |        2.827 |           4.366 |       2.875 |          5.261 |
| RWC_orig          |       0.055 |        2.794 |           4.57  |       2.779 |          5.346 |
| RWC_regtuned      |       0.054 |        1.977 |           3.377 |       2.209 |          4.474 |
| REG_ours          |       0.052 |        1.073 |           1.961 |       1.824 |          3.671 |
| ACI(engine)       |       0.054 |        3.193 |           4.494 |       3.105 |          6.038 |
| GlobalCQR(engine) |       0.052 |        2.645 |           4.229 |       2.667 |          5.527 |
| REG_engine        |       0.053 |        1.255 |           2.272 |       2.069 |          3.904 |

## Live (prospective)
| Market   | Method        |   Live forecasts logged |   Resolved |   Coverage |
|:---------|:--------------|------------------------:|-----------:|-----------:|
| IN       | raw           |                       1 |          0 |        nan |
| IN       | global_online |                       1 |          0 |        nan |
| IN       | regime_online |                       1 |          0 |        nan |
| US       | raw           |                       1 |          0 |        nan |
| US       | global_online |                       1 |          0 |        nan |
| US       | regime_online |                       1 |          0 |        nan |

## Baseline win counts (REG_ours has the smaller gap; sign-test p, correlated runs)
- reg_mae_pp: vs RWC_regtuned: 10/12 (p=0.019); vs RWC_orig: 10/12 (p=0.019); vs TWC: 11/12 (p=0.003); vs SWC: 11/12 (p=0.003); vs ACI(engine): 9/12 (p=0.073); vs GlobalCQR(engine): 12/12 (p=0.000)
- reg_maxdev_pp: vs RWC_regtuned: 9/12 (p=0.073); vs RWC_orig: 10/12 (p=0.019); vs TWC: 11/12 (p=0.003); vs SWC: 12/12 (p=0.000); vs ACI(engine): 9/12 (p=0.073); vs GlobalCQR(engine): 11/12 (p=0.003)
- q5_mae_pp: vs RWC_regtuned: 9/12 (p=0.073); vs RWC_orig: 7/12 (p=0.387); vs TWC: 8/12 (p=0.194); vs SWC: 8/12 (p=0.194); vs ACI(engine): 9/12 (p=0.073); vs GlobalCQR(engine): 11/12 (p=0.003)
- q5_maxdev_pp: vs RWC_regtuned: 9/12 (p=0.073); vs RWC_orig: 8/12 (p=0.194); vs TWC: 9/12 (p=0.073); vs SWC: 10/12 (p=0.019); vs ACI(engine): 9/12 (p=0.073); vs GlobalCQR(engine): 12/12 (p=0.000)
- IN: REG_ours beats RWC_regtuned in 6/6 runs (mean gap 0.81 vs 2.39 pp)
- US: REG_ours beats RWC_regtuned in 4/6 runs (mean gap 1.34 vs 1.56 pp)
