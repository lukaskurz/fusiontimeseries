# thesis_v17_honest_pick: one model per dataset, chosen on train only

**Hypothesis (written before running, 2026-12-19):** when the model is picked by 5-fold group cross-validation on train (groups = identical operating parameters, so siblings never straddle folds) and the test sets are scored once, the cheap-feature predictor still beats C·Q_QL on all four test sets, and its test RMSE is within 3 of the best-of-candidates test RMSE (the optimistic number thesis_v7 reported).

Setup
- Candidates (all from linear data and parameters, no nonlinear data): ridge[params+lin], boost[params], boost[params+lin], gp[params], gp[params+lin], gp[lin], gp_resid[params], gp_resid[params+lin] (GP on log((Q̄+1)/(C·Q_QL+1)), thesis_v15), rule_boost (thesis_v16), C·Q_QL. Hyperparameters as in thesis_v7/v15/v16 (boost: fixed lr 0.1, min_samples_leaf 20, to keep the CV cheap).
- Selection: lowest out-of-fold RMSE on Q̄ (`Qi_fluxavg`) over train, per dataset (adiabatic, kinetic). The same pick serves test_id and test_ood.
- Report: CV table, the pick's test RMSE with 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs C·Q_QL, and the best-on-test candidate for comparison (labelled optimistic).

## Result (2026-12-19): mostly supported; these are the honest headline numbers

Train CV picks (5-fold, sibling-grouped): adiabatic **gp_resid[params]** (CV 12.6; next gp[params+lin] 13.2), kinetic **rule_boost** (CV 16.3; next gp[lin] 19.6).

| set | pick, test RMSE [95% CI] | C·Q_QL | Δ vs QL (boot p / Wilcoxon p) | best on test (optimistic) |
|---|--:|--:|--:|--:|
| adiabatic test_id (35) | 12.5 [10.3, 14.5] | 15.5 | −3.0 (0.059 / 0.10) | 11.4 gp_resid[params+lin] |
| adiabatic test_ood (28) | 16.4 [8.4, 23.5] | 30.8 | −14.3 (< 0.001 / < 0.001) | 14.1 gp[params] |
| kinetic test_id (52) | 6.3 [4.4, 8.1] | 12.7 | −6.5 (< 0.001 / 0.006) | 6.3 (same) |
| kinetic test_ood (34) | 5.7 [3.3, 7.8] | 10.0 | −4.3 (0.004 / 0.053) | 5.6 boost[params+lin] |

- The honest pick is within 1.1 to 2.3 of the best-on-test number, so the optimism of thesis_v7 was small.
- It beats C·Q_QL clearly on three sets; on adiabatic test_id the gain (−3.0) is not significant.
- Both picks use the quasilinear physics: the adiabatic one models the correction to C·Q_QL, the kinetic one is a per-mode saturation rule.

Hardware and run time: Apple M1 Max, CPU; 110 s wall, 7.2 cores average, peak RSS 2.5 GB.
