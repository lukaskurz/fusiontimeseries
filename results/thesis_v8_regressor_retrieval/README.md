# thesis_v8_regressor_retrieval: regressor-guided example retrieval for the t = 0 TSFM, adiabatic and kinetic

**Hypothesis (written before running, 2026-12-19):** when the t = 0 Chronos-2 forecast gets the k = 5 pool runs whose Q̄ is closest to a learned regressor's prediction, its RMSE on Q̄ is lower than the regressor's own prediction, on test_id and test_ood, for adiabatic and kinetic data.

Setup
- Regressor: chosen per data kind by 5-fold CV RMSE on train only, among the 9 thesis_v7 candidates (ridge / GP / boosting × params / lin / params+lin). Its test predictions are the level proxy.
- TSFM: base Chronos-2, mean decoding, t = 0 (no query data), k = 5 retrieved full traces (first 266 points on the dt 1.2 grid), nearest-in-|log Q̄| last. Pool: train runs with ≥ 266 points; sibling exclusion on. Queries: all test runs (no query trace needed at t = 0). Oracle retrieval (true Q̄) as diagnostic.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs the regressor alone.

## Result (2026-12-19): holds for kinetic against the CV-picked regressor, not for adiabatic; ties a strong regressor

CV picks (train only): adiabatic gp[params+lin] (CV 13.3), kinetic gp[lin] (CV 19.4). RMSE on `Qi_fluxavg` [95% CI]; Δ vs the regressor (paired bootstrap).

| set | regressor | t=0 Chronos-2, examples at regressor level | Δ, boot p | kNN of the same examples | t=0 Chronos-2, oracle |
|---|--:|--:|--:|--:|--:|
| adiabatic test_id | 13.7 | 20.8 | +7.1, 0.011 | 13.9 | 21.6 |
| adiabatic test_ood | 20.8 | 24.4 | +3.7, 0.012 | 20.7 | 13.0 |
| kinetic test_id | 16.7 | **14.5** | −2.3 [−4.2, −0.4], 0.015 | 19.0 | 2.3 |
| kinetic test_ood | 25.9 | **14.7** | −11.2 [−17.7, −0.6], 0.001 | 22.5 | 5.9 |

Check that the kinetic gain is not just copying what the examples show: averaging the visible last 80 points of the same 5 examples gives 17.8 / 22.0 on kinetic, so the TSFM beats it by −3.4 (p 0.02) and −7.3 (p < 0.001). On adiabatic the TSFM is worse than that copy (+6.9 / +3.7).

Post hoc, kinetic with the strongest test-set regressor from thesis_v7, boost[params+lin] (`metrics_forced_boost_paramslin.json`): regressor 8.3 / 5.6, TSFM at its level 7.7 / 7.0 (Δ −0.7, p 0.62 / +1.4, p 0.17). So the TSFM corrects a weak regressor's large errors (mostly overestimates on rv1teps runs) but adds nothing significant to a strong one.

Hardware and run time: Apple M1 Max, MPS + CPU; 757 s wall (mostly GP cross-validation), 7.7 cores average, peak RSS 2.7 GB, 1490 model calls; post-hoc run 52 s, 860 calls.
