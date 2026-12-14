# Fresh walk-forward run vs saved (replayed) results

Largest absolute differences. Forecast differences come from the model fits (software environment); calibrator differences follow from them.

| run               |   rows |   forecast q10/q50/q90 |   rolling bounds |   re-seeded bounds |   coverage diff, rolling calibrators |   coverage diff, re-seeded calibrators |
|:------------------|-------:|-----------------------:|-----------------:|-------------------:|-------------------------------------:|---------------------------------------:|
| IN_gbm            |   3664 |                0       |         2.08e-16 |           0        |                                    0 |                                0       |
| IN_ensemble_light |   3664 |                7.1e-05 |         5.53e-05 |           0.000919 |                                    0 |                                0.00124 |
