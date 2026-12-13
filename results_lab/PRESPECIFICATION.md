# Pre-specification (written 2026-12-13T21:57:06Z, before any lab result was computed)

Development data: the 12 main walk-forward runs (Nifty 50, S&P 500 x 6 forecasters), test period 2016 onward,
post-hoc protocol of Table IV (window of the 750 most recent resolved forecast rows).

Candidate EXTENSIONS (all stay within regime-conditional conformal calibration):
  E1 shrinkage of the regime quantile toward the global quantile, c = (n_r c_r + k c_g)/(n_r + k), k in {30, 100, 300}
  E2 per-regime adaptive conformal inference (Mondrian ACI), gamma in {0.005, 0.01, 0.02}
  E3 shock-aware label: regime = max(tercile of RV20, tercile of RV5)

Selection rule (fixed now): choose the extension with the lowest mean volatility-QUINTILE gap (the neutral metric,
not the three-regime metric our method is aligned with) on the development runs, provided its mean interval score
is at most 0.5% above that of the base regime calibrator. If no extension has a lower quintile gap than the base,
the base (K=3, m=750, min_n=60, RV20) is kept.

Confirmation: the chosen variant (and the base) is then run ONCE on the 23-series panel and the frozen-model
July-December 2026 holdout. All panel results for all variants are saved, not only the chosen one.

Ablations (K, m, min_n, volatility proxy) are reported as sensitivity analysis only; they are not used for selection.

## Outcome of the selection rule (recorded 2026-12-13T21:58:48Z, before any panel run of the lab)
Base: quintile gap 1.8245 pp, interval score 0.077988 (limit for extensions: 0.078378).
E1 (shrinkage): quintile gap 1.876-2.234, not lower than base -> not eligible.
E2 (per-regime ACI): quintile gap 1.489-1.765 (lower), but interval score 0.0785-0.0805, above the limit -> not eligible.
E3 (shock-aware label): quintile gap 1.883, not lower than base -> not eligible.
=> No extension satisfies the rule. The base calibrator remains the method of the paper.
E2 is reported as an EXPLORATORY variant only; its panel results are not confirmatory.
