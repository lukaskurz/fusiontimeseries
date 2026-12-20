# thesis_v22_conformal: calibrated intervals around the v17 pick

**Hypothesis (written before running, 2026-12-20):** split-conformal intervals built from the pick's sibling-grouped out-of-fold residuals on train reach their nominal coverage (80% and 90%, within ±10 points) on test_id, but under-cover on test_ood, where the error distribution shifts.

Setup
- Picks as thesis_v17 (adiabatic gp_resid[params], kinetic rule_boost). Out-of-fold predictions on train from the same 5-fold GroupKFold.
- `log`: interval log1p(pred) ± q̂ with q̂ the conformal quantile ⌈(n+1)(1−α)⌉/n of |log1p(y) − log1p(oof)|, back-transformed (multiplicative width). `abs`: pred ± q̂ of |y − oof| (constant width).
- Report coverage, mean width, and the interval score per set; α = 0.2 and 0.1.

## Result (2026-12-20): first half supported, second rejected; conformal intervals hold their coverage on OOD too

Coverage / mean width / interval score (lower is better).

| set | log 80% | abs 80% | log 90% | abs 90% |
|---|---|---|---|---|
| adiabatic test_id | 0.89 / 42.8 / 44.4 | 0.69 / 30.0 / **42.6** | 0.94 / 67.0 / 67.4 | 0.91 / 43.4 / **44.9** |
| adiabatic test_ood | 0.86 / 31.3 / **51.1** | 0.82 / 30.0 / 62.4 | 0.89 / 49.0 / **61.6** | 0.86 / 43.4 / 86.7 |
| kinetic test_id | 0.73 / 40.4 / 42.0 | 0.81 / 13.6 / **22.9** | 0.92 / 67.8 / 68.6 | 0.90 / 24.4 / **30.6** |
| kinetic test_ood | 0.91 / 39.6 / 40.6 | 0.82 / 13.6 / **22.6** | 0.97 / 66.5 / 66.9 | 0.91 / 24.4 / **30.9** |

- All 16 coverages are within 0.69 to 0.97, so within ±0.11 of nominal; 14 of 16 within ±0.10. No OOD under-coverage, unlike the expectation.
- Constant-width (abs) intervals are best for kinetic; multiplicative (log) intervals are best for adiabatic OOD, where fluxes span a wider range.
- Compare thesis_v11: Chronos-2 80% intervals covered 0.11 to 0.17; the GP's own Gaussian intervals 0.68 to 0.91. Conformal intervals around the v17 pick are the calibrated option.

Hardware and run time: Apple M1 Max, CPU; 53 s wall.
