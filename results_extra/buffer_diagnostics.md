# Calibration-buffer diagnostics (GBM runs)

fallback = share of forecast days whose regime has fewer than 60 scores (pooled scores used)

- IN re-seeded, whole period: fallback Low 0.028, Med 0.286, High 0.470; median same-regime scores Low 209, Med 76, High 64
- IN re-seeded, test 2016+: fallback Low 0.042, Med 0.240, High 0.415; median same-regime scores Low 201, Med 79, High 72
- IN rolling, whole period: fallback Low 0.001, Med 0.025, High 0.268; median same-regime scores Low 517, Med 154, High 87
- IN rolling, test 2016+: fallback Low 0.000, Med 0.000, High 0.192; median same-regime scores Low 541, Med 169, High 95
- IN re-seeded: largest buffer 371 scores
- US re-seeded, whole period: fallback Low 0.065, Med 0.189, High 0.337; median same-regime scores Low 192, Med 117, High 84
- US re-seeded, test 2016+: fallback Low 0.113, Med 0.127, High 0.312; median same-regime scores Low 128, Med 129, High 87
- US rolling, whole period: fallback Low 0.000, Med 0.051, High 0.079; median same-regime scores Low 475, Med 237, High 246
- US rolling, test 2016+: fallback Low 0.000, Med 0.000, High 0.044; median same-regime scores Low 480, Med 275, High 248
- US re-seeded: largest buffer 371 scores

# Regime gap (mean |coverage - 0.8| over the three regimes, pp), rolling vs re-seeded buffer, 12 main runs
- 2012-2015: regime rolling 3.36, regime re-seeded 4.48, global rolling 4.66, global re-seeded 4.56; rolling better than re-seeded in 9 of 12 runs
- 2013-2015: regime rolling 3.66, regime re-seeded 4.09, global rolling 4.67, global re-seeded 4.36; rolling better than re-seeded in 8 of 12 runs
- 2016+: regime rolling 1.07, regime re-seeded 1.26, global rolling 2.56, global re-seeded 2.64; rolling better than re-seeded in 8 of 12 runs
