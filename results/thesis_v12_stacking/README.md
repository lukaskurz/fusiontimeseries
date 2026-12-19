# thesis_v12_stacking: does the TSFM add information in an ensemble?

**Hypothesis (written before running, 2026-12-19):** a stacked ensemble that includes the t = 0 Chronos-2 prediction has a lower RMSE on Q̄ than the same stack without it, on test_id and test_ood, adiabatic and kinetic. This is the most lenient test of "the TSFM adds information beyond the cheap features".

Setup
- Base predictors, all from cheap inputs: `boost` (histogram boosting on params + lin, log1p target, fixed hyperparameters lr 0.1 / min_samples_leaf 20), `gp` (the thesis_v8 CV pick), `knn` (Q̄ mean of 10 nearest on γ + parameters), `tsfm` (base Chronos-2, t = 0, k = 5 pool runs nearest in |log Q̄| to the `boost` prediction).
- Train-set predictions are out-of-fold (5-fold for boost / gp, leave-one-out for kNN, TSFM with the out-of-fold boost level and the query and its siblings removed from the pool), so the stack is fitted without leakage.
- Stacker: non-negative least squares on log1p predictions (with intercept), fitted on train only. `stack_all` uses all four, `stack_cheap` uses boost, gp, knn.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon `stack_all` vs `stack_cheap`.

## Result (2026-12-19): hypothesis rejected, the stack gives the TSFM zero weight

NNLS weights fitted on train out-of-fold predictions (log1p space): adiabatic boost 0.82 / gp 0.17 / knn 0.04 / **tsfm 0.00**; kinetic boost 0.60 / gp 0.32 / knn 0.14 / **tsfm 0.00**. So `stack_all` is identical to `stack_cheap` (Δ 0.00 everywhere).

| RMSE | boost | gp | knn | tsfm | stack_cheap = stack_all |
|---|--:|--:|--:|--:|--:|
| adiabatic test_id | 13.2 | 13.7 | 13.3 | 19.7 | 12.5 |
| adiabatic test_ood | 24.5 | 20.8 | 24.1 | 26.7 | 23.6 |
| kinetic test_id | 8.3 | 16.7 | 10.0 | 7.7 | 11.6 |
| kinetic test_ood | 5.6 | 25.9 | 10.0 | 7.0 | 11.9 |

Train out-of-fold RMSE: adiabatic tsfm 22.6 vs 13.3 to 14.7 for the cheap predictors; kinetic tsfm 22.1 vs 19.4 to 23.8.
- On train, the TSFM's out-of-fold errors carry no information the cheap predictors lack, so it gets weight 0.
- On kinetic test the TSFM (7.7 / 7.0) and boost (8.3 / 5.6) are better than on train, and the stack is worse than boost alone (+3.3 / +6.4, n.s.): the kinetic train and test sets behave differently (test runs come from separate campaigns rv1t / rv1teps).

Hardware and run time: Apple M1 Max, MPS + CPU; 186 s wall, about 1 core, peak RSS 2.8 GB.
