# thesis_v19_ft_level: the t = 0 finetuned model with examples at the regressor's level

**Hypothesis (written before running, 2026-12-20):** if the 5 examples of the thesis_v18 finetuned Chronos-2 are the train runs whose Q̄ is nearest (in log) to the thesis_v17 regressor prediction, instead of the nearest on γ + parameters, its Q̄ beats the regressor alone on adiabatic test_id and test_ood (the TSFM corrects the level, as base Chronos-2 did for a weak regressor on kinetic data in thesis_v8).

Setup: checkpoint outputs/thesis-t0-ft-0 (thesis_v18), conditioned on the query's parameters; base Chronos-2 for comparison; level proxy = v17 pick gp_resid[params] (fitted on all train, so its train-run predictions are in-sample, but only test runs are queries); pool = train runs with ≥ 266 points, siblings excluded; plain t = 0 rollout, Q̄ = mean of the last 80 points; also `tails5` = the mean of the 5 examples' last-80 means (copying the examples). Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs the v17 pick.

## Result (2026-12-20): hypothesis rejected; the finetuned TSFM now ties the regressor but does not beat it

| RMSE on Q̄ | v17 pick | tails5 (copy examples) | base t0 | ft t0 |
|---|--:|--:|--:|--:|
| adiabatic test_id (35) | **12.5** | 15.7 (+3.2, boot p 0.047) | 23.8 (+11.3, p < 0.001) | 14.6 (+2.1 [−0.6, 4.5], p 0.13) |
| adiabatic test_ood (28) | 16.4 | **15.3** (−1.1, n.s.) | 20.7 (+4.3, p 0.03) | 16.6 (+0.2 [−1.5, 2.2], p 0.80) |

- With level-matched examples the finetuned model is much better than base Chronos-2 (14.6 vs 23.8 ID, 16.6 vs 20.7 OOD) and its best Q̄ so far, but it only ties the regressor that chose its examples. Finetuning on the t = 0 task fixed the base model's tendency to wreck a good level (thesis_v4), without adding information.
- Simply copying the examples' levels is as good (OOD) or slightly worse (ID).

Hardware and run time: Apple M1 Max, MPS; 59 s wall.
