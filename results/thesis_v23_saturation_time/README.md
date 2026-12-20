# thesis_v23_saturation_time: how long must a run go before it saturates?

**Hypothesis (written before running, 2026-12-20):** the saturation time t_sat (dataset column `saturation_time`) is predictable from linear data: a fit log t_sat = a + b·log γ_max (linear growth sets the time to reach saturation) beats the train median, and a GP / boosting model on parameters + linear features beats both, on test_id and test_ood, adiabatic and kinetic.

Setup
- Runs with a saturation time (turbulent runs). Target log t_sat. Same features and splits as thesis_v7; siblings handled as in thesis_v17 (group CV for model choice not needed here: fixed candidates).
- Models: `const` (train median), `gamma` (least squares on log γ_max, γ_max = max over k_y of γ), `knn` (median t_sat of the 10 nearest train runs on γ + parameters, sibling exclusion on), `gp[params+lin]`, `boost[params+lin]` (lr 0.1, min_samples_leaf 20).
- Metric: RMSE of log t_sat and median |Δt| in time units; 95% bootstrap CI (10k) on the log RMSE; paired bootstrap and Wilcoxon of each model vs `const` and vs `gamma`.

## Result (2026-12-20): first half mostly supported, second rejected; t_sat is only weakly predictable

RMSE of log t_sat (median |Δt| in time units in brackets). Δ vs `const`: paired bootstrap p / Wilcoxon p.

| set | const | gamma | knn | gp[params+lin] | boost[params+lin] |
|---|---|---|---|---|---|
| adiabatic test_id (31) | 0.44 (24) | 0.38 (29), p 0.02 / 0.06 | 0.51 (50) | **0.35** (30), p 0.008 / 0.13 | 0.41 (29) |
| adiabatic test_ood (28) | 0.76 (39) | 0.72 (57) | 0.64 (54) | 0.61 (60), p 0.06 | **0.61** (56) |
| kinetic test_id (37) | 0.70 (54) | **0.52** (38), p 0.01 / 0.004 | 0.62 (37) | 0.57 (46), p 0.05 / 0.02 | 0.53 (33) |
| kinetic test_ood (22) | 0.52 (30) | 0.39 (28), p 0.03 | **0.32** (21), p 0.03 | 0.44 (35) | 0.49 (24) |

- Fitted law: log t_sat = 4.5 − 0.35·log γ_max (adiabatic, correlation −0.42) and 4.2 − 0.35·log γ_max (kinetic, −0.51). Faster growth means earlier saturation, but much more weakly than t ∝ 1/γ.
- The one-line γ_max law beats the median on three of four sets (significant on adiabatic ID by bootstrap and on both kinetic sets). No learned model beats the γ law significantly anywhere.
- Errors stay large: a log RMSE of 0.35 to 0.7 is a factor of 1.4 to 2. On adiabatic the median |Δt| of the median guess (24 / 39) is even smaller than that of every model, so the gains come from fewer large misses, not from typical runs.
- Practical reading: linear data gives a rough run-length estimate (γ_max law), not a precise one.

Hardware and run time: Apple M1 Max, CPU; 4 s wall.
