# thesis_v15_physics_residual: learn the correction to the quasilinear estimate

**Hypothesis (written before running, 2026-12-19):** modelling the residual of the quasilinear estimate, r = log((Q̄ + 1) / (C·Q_QL + 1)), with a GP or boosting on the cheap features lowers the RMSE on Q̄ compared with predicting log1p(Q̄) directly with the same model and features, especially on test_ood, because the physics estimate carries the scaling and the model only learns a smoother correction.

Setup
- Data, splits, features as thesis_v7 (adiabatic and kinetic). C fitted on train (thesis_v1 rule).
- Pairs (direct vs residual), same model and features: gp[params+lin], gp[params], boost[params+lin] (lr 0.1, min_samples_leaf 20). Also `gp[params+logql]`: direct GP on the four (or nine) parameters plus log Q_QL only.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon residual vs direct.

## Result (2026-12-19): partly supported, the residual helps the GP on kinetic ID only

RMSE direct → residual, Δ [95% CI], paired bootstrap p / Wilcoxon p.

| set | gp[params+lin] | gp[params] | boost[params+lin] | C·Q_QL | gp[params+logql] |
|---|---|---|---|--:|--:|
| adiabatic test_id | 13.7 → 11.4 (−2.3 [−6.2, 0.8], 0.25 / 0.08) | 18.5 → 12.5 (−6.0, 0.40 / 0.37) | 13.2 → 13.7 (+0.5, n.s.) | 15.5 | 24.6 |
| adiabatic test_ood | 20.8 → 20.6 (−0.2, n.s.) | **14.1** → 16.4 (+2.4, n.s.) | 24.5 → 27.3 (+2.8 [0.4, 6.6], 0.021 / 0.40) | 30.8 | 14.7 |
| kinetic test_id | 10.9 → 8.7 (−2.1 [−3.8, −0.4], **0.016** / 0.27) | 16.0 → 9.8 (−6.3 [−11.6, −0.8], **0.028 / 0.045**) | 8.3 → **7.5** (−0.9, n.s.) | 12.7 | 12.9 |
| kinetic test_ood | 6.5 → 6.6 (+0.1, n.s.) | 11.1 → 6.6 (−4.5 [−9.4, 0.4], 0.08 / 0.09) | **5.6** → 7.2 (+1.6, n.s.) | 10.0 | 9.9 |

- Using C·Q_QL as the base helps the GP on kinetic ID (significant for both feature sets) and points the same way on kinetic OOD and adiabatic ID (n.s.). It does not help on adiabatic OOD, and it hurts boosting there.
- The residual mostly rescues weak models (gp[params] gains 4.5 to 6.3 on three sets); it does not lift the best model per set.
- Note: the test RMSE of gp[params+lin] direct on kinetic test_id is 10.9 here vs 16.7 for the thesis_v8 CV-picked gp[lin]; the feature set matters more for the GP than the residual trick.

Hardware and run time: Apple M1 Max, CPU; 9 s wall, 2.4 cores average, peak RSS 2.5 GB.
