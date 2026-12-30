# thesis_v34_guided_curve: fix the end level first, then fill in the flux curve

**Hypothesis (written before running, 2026-12-30):** (A) adding the largest and the summed growth rate to the GP correction lowers the benchmark-target RMSE of the t = 0 pick. (B) Curves of similar training runs, scaled to the predicted Q̄, describe the flux over time (CRPS, rise time, overshoot, fluctuation size) better than the same curves unscaled, and the t = 0 finetuned Chronos-2 with the same fixed end level describes the mean curve better than the scaled curves.

Known before running: an exploratory look at these 59 test runs already showed that scaling the median curve to the pick lowers the trace RMSE (24.5 to 22.7), so that part of (B) is not a blind test. Nothing else was looked at.

Setup
- Adiabatic runs, benchmark target (mean of the last 80 of 266 points), same split; 59 turbulent test runs; siblings excluded from the examples; no nonlinear data of the query.
- (A) candidates gp_resid on params+lin (current), params+lin+growth, params+growth (growth = log largest γ, log summed γ over unstable modes, log Q_QL), scored by 5-fold sibling-grouped CV on the training runs; the lowest CV RMSE is the choice, test reported for all.
- (B) neighbours on γ(k_y) + parameters (thesis_v6 weights). Number of curves k in {3, 5, 10} and time stretch (γ_max ratio)^p, p in {0, 0.35, 1}, chosen on the training runs by CRPS, with out-of-fold level predictions. End level on test: the thesis_v32 pick.
- Chronos-2: thesis_v18 checkpoint, t = 0 rollout, the chosen scaled curves as examples, output rescaled to the end level. It gives one mean curve, so its fluctuation size is not comparable.
- Metrics per run: CRPS over the 266 points, RMSE of the median curve, absolute errors of rise time (first smoothed crossing of half the final mean), overshoot (smoothed peak / final mean) and relative fluctuation size (SD / mean of the last 80 points). `const` = median of the statistic over the training runs. 95% bootstrap CI (10k), paired bootstrap and Wilcoxon.

## Result (2026-12-30): A rejected, B partly supported

**(A)** Extra growth-rate inputs do not help. CV RMSE 17.4 with and without them; test (59) 18.4 vs 18.3 (+0.1 [−0.1, 0.3]). Replacing the γ and W curves by the two numbers is worse (CV 18.4, test 20.2). On the third of the test runs with the highest flux the bias stays at −18. The pick does not change.

**(B)** Chosen on the training runs: 3 curves, no time stretch (all settings within 0.4 CRPS).

| mean over 59 runs | unscaled | scaled to our Q̄ | scaled to the true Q̄ | Chronos-2, fixed end level | training median |
|---|--:|--:|--:|--:|--:|
| CRPS | 11.7 | **10.8** | 10.5 | 16.6 (one curve) | |
| RMSE of the middle curve | 26.4 | 23.4 | 23.3 | **22.0** | |
| rise time, error in time units | 13.4 | 13.4 | 13.4 | 13.2 | 16.4 |
| overshoot, error | 0.18 | **0.18** | 0.18 | 0.42 | 0.23 |
| fluctuation size, error | 0.07 | **0.07** | 0.07 | 0.09 | 0.08 |

- Fixing the end level improves the middle curve (−2.9 [−4.8, −1.3], Wilcoxon 0.004). The CRPS gain is not significant (−0.9 [−2.6, 0.4]). Knowing the true Q̄ would add almost nothing (23.3), so the level is no longer the bottleneck.
- The last three rows cannot change with scaling, because they are relative to the level.
- The scaled curves know something about the shape: Spearman with the truth 0.66 (rise time), 0.57 (overshoot), 0.44 (fluctuation size). They beat the training median on rise time and overshoot, not significantly on fluctuation size.
- The truth lies between the lowest and highest of the 3 curves 48% of the time; 50% is expected if the truth behaves like one more curve.
- Chronos-2 has the lowest RMSE (−1.5 [−2.7, −0.3] vs the median of the 3 curves), but that is mostly smoothing: against their plain mean the gain is not significant (−1.1 [−2.5, 0.2], checked afterwards). It misses the overshoot (median 1.06 predicted, 1.43 true) and has no information about it (Spearman 0.08). Its CRPS is that of one curve, so it is not a fair comparison with an ensemble.

Conclusion: a realistic flux curve from linear runs is possible by scaling the curves of similar runs to the predicted Q̄. Fixing the end point does not make the TSFM add anything beyond a smooth mean curve. To give it a fair chance it would have to generate whole sample curves.

Hardware and run time: Apple M1 Max, MPS for Chronos-2; 42 s wall.

Known flaw (seen in the plots, not fixed): in the three plotted runs the Chronos-2 curve drops suddenly at t ≈ 307, where the last short forecast block starts. This probably costs it some accuracy, also through the rescaling to the end level.
