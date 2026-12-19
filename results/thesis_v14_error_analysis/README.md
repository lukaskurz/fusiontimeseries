# thesis_v14_error_analysis: what makes the test sets hard

**Question and expectation (written before the analysis, 2026-12-19):** the test_ood runs are expected to lie outside the train parameter range, and errors of all predictors should grow with the distance of a run to the train set in parameter space.

Inputs: thesis_v12 predictions (boost, gp, knn, tsfm; train out-of-fold, test from the full-train fit), summary tables. No new model runs.

## Findings

**Adiabatic.** The test_ood runs are not outside the train box: every parameter range overlaps (q 1.9 to 8.8, ŝ 0.6 to 4.7, R/L_n 0.7 to 6.5 inside the train ranges); all grid settings and ε are identical. What differs is density: the median standardized distance (q, ŝ, R/L_T, R/L_n) to the nearest train run is 0.65 for test_ood vs 0.27 for test_id (train leave-one-out: 0.35), and R/L_T is shifted up (test_ood median 9.25, 10th percentile 6.6 vs 4.7 in train). So "OOD" here means sparsely sampled interior regions with steep temperature gradients, not extrapolation. This fits the result that a smooth GP (14.1 to 20.8 OOD) beats neighbour averaging (24 to 31): it interpolates across the gaps.

**Kinetic.** test_ood is a real extrapolation in one parameter: ε = 0.19 to 0.30 for all 34 rv1teps runs vs ≤ 0.19 in train; it also has no collisions. test_id mixes the train campaigns (ranges_v1, isambard) with a separate campaign (rv1t, 22 of 52 runs). Train has more stable runs (49% with Q̄ < 1, median Q̄ 1.3) than test_id (40%, 2.0) and test_ood (41%, 4.2). This explains why kinetic train out-of-fold errors and test errors rank the predictors differently (thesis_v12).

**Error vs distance.** The expectation is not met: the absolute error does not grow with the distance to train in either kind (Spearman ρ between −0.17 and +0.08 for boost, gp, knn and tsfm). The largest errors are single high-flux runs (e.g. iteration_8, Q̄ 135, predicted 75 to 99 by all methods) and stable runs that a predictor calls turbulent (iteration_31: GP 39.6 vs 0).

Consequence for the thesis: "OOD" should be described precisely (sparse interior for adiabatic, ε extrapolation for kinetic), and per-run error tables are more informative than one RMSE, because a few runs dominate it.
