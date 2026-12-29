# thesis_v31_large_eval: the GyroSwin target on larger test sets and on all adiabatic runs

**Hypothesis (written before running, 2026-12-29):** with 63 and 343 test runs instead of 11, on the benchmark target (last 80 of 266 snapshots, t <= 320), the t = 0 model beats both C·Q_QL and the Practical Work's 80-step methods significantly, and its error grows clearly when a whole region of parameter space is held out.

Setup
- Target `qbar_pw` for training and scoring. 343 adiabatic runs have it (280 train, 35 test_id, 28 test_ood).
- Three schemes: `split` (dataset splits), `cv` (5-fold over all 343 runs, siblings in one fold), `cluster` (5 k-means regions of the 4 standardized parameters, each held out in turn = extrapolation).
- t = 0 models: v30 candidates, picked by inner 5-fold CV inside every training set (nested, so no selection on test runs); TabICLv2 residual; C·Q_QL; kNN on γ (k = 10); constant.
- Practical Work methods (80 nonlinear steps, k = 5, median decoding = their calibrated choice): Chronos-Bolt-Tiny + level retrieval, + shape (MMR) retrieval, on all schemes; finetuned Chronos-2 @512 + no examples / shape / level, on `split` only (its 241 training runs are in the other folds). Example pool = same training runs, turbulent ones only (tail flux >= 1, as in the Practical Work).
- Report: RMSE with 95% bootstrap CI (10k), paired bootstrap and Wilcoxon, all runs and turbulent runs (target >= 1), error by flux level.

## Added while running (2026-12-29)

- **Bug found in earlier thesis code.** `make_example` (thesis_v2, also used by thesis_v5) keeps only 64 points after the 80-step context, so in-context examples stopped at t = 173. The Practical Work used whole traces. First v31 numbers with cut examples were discarded; the 80-step methods here use whole traces. The `t0_*` experiments were not affected (they always used whole traces).
- Added `*_pwpool`: the Practical Work's exact example pool (245 traces, offset [0::3]). It reproduces the report's numbers on the 6 / 5 runs exactly (Bolt level 39.29 / 22.45, ft shape 18.77 / 29.64, ft level 36.24 / 26.84), so the comparison is faithful.
- Added γ retrieval and an oracle (nearest true target; not usable in practice).

## Result (2026-12-29): mostly supported; the t = 0 model wins overall, but extrapolation removes its lead over Q_QL

RMSE [95% CI] on the benchmark target.

| method | nonlinear input | test_id (35) | test_ood (28) | both (63) | pick minus method, both |
|---|---|--:|--:|--:|--:|
| **t = 0 pick, gp_resid[params+lin]** | none | 15.1 [11, 19] | 20.5 [12, 27] | **17.7 [13, 22]** | |
| TabICLv2 residual | none | 18.0 | 20.6 | 19.2 | −1.5 [−4.1, 1.0], n.s. |
| kNN on γ | none | 14.2 | 29.6 | 22.4 | −4.7 [−9.6, 0.0], n.s. |
| C·Q_QL | none | 19.7 | 27.1 | 23.3 | −5.6 [−8.7, −2.4], Wilcoxon 0.003 |
| ft Chronos-2, no examples | 80 steps | 21.5 | 25.0 | 23.1 | −5.4 [−10.0, −1.2], 0.02 |
| ft + level (PW pool) | 80 steps | 22.1 | 24.6 | 23.3 | −5.6 [−9.5, −1.7], 0.02 |
| ft + shape (PW pool), old ID headline | 80 steps | 27.5 | 26.8 | 27.2 | −9.5 [−14.4, −5.1], 3e-4 |
| Bolt + level (PW pool), old OOD headline | 80 steps | 32.4 | 23.7 | 28.8 | −11.1 [−17.7, −4.7], 0.003 |
| ft + oracle examples (diagnostic) | 80 steps + answer | 11.6 | 12.1 | 11.8 | +5.8 |

On test_ood alone the pick does not differ significantly from ft (no examples or level) or Bolt + level.

- The old headline numbers do not hold on more runs: 18.8 ID becomes 27.5, and random 6-run subsets of the 35 give 15 to 38 for that method (12% are at or below 18.8).
- Examples add nothing to the finetuned model: ft + level minus ft without examples −0.3 [−3.4, 2.8].
- γ retrieval does not help the TSFMs (Bolt +5.0 [−2.3, 12.9], ft +1.1 [−2.0, 4.5] vs level retrieval), so H1 stays unsupported for them. With oracle examples both reach about 12, so choosing examples is the bottleneck. This corrects thesis_v2, which blamed the forecast itself.

| all adiabatic runs (343) | 5-fold CV | held-out parameter regions |
|---|--:|--:|
| pick | 17.0 [15, 19] | 22.5 [20, 25] |
| TabICLv2 residual | 16.9 [15, 19] | **19.7 [17, 22]** |
| kNN on γ | 20.2 | 28.5 |
| C·Q_QL | 21.3 | 22.7 |
| Bolt + level | 25.9 | 23.6 |
| Bolt + shape | 27.4 | 31.4 |
| constant | 51.2 | 64.9 |

- Interpolation (CV): pick beats C·Q_QL by 4.3 [2.8, 5.8] (Wilcoxon 2e-8) and Bolt + level by 8.9 [6.6, 11.2].
- Extrapolation: the pick's lead over C·Q_QL is gone by RMSE (−0.3 [−2.3, 1.9]). TabICLv2 is better than the pick by 2.8 [1.1, 4.6] (Wilcoxon 0.01).
- By flux level (CV, turbulent runs, terciles with mean 41 / 93 / 142): pick 11.0 / 16.0 / 24.2, bias +4 / +5 / −12. High-flux runs are underpredicted. Stable runs (35, target < 1) are predicted almost exactly.
- Target noise: on the 143 turbulent runs that continue past t = 900, the mean over one 80-point window varies by about 14.5 (SD) between later windows of the same run. Part of the remaining error is therefore noise in the target.

Limits: the finetuned model is left out of CV (its training runs are in the folds). CV mixes test_ood into the folds, so it measures interpolation. The five regions are one k-means split. The GyroSwin models have predictions only for the 6 / 5 runs.

Hardware and run time: Apple M1 Max; t = 0 models 13 to 53 s per scheme (CPU), Bolt 103 s and ft 179 s (MPS), run in parallel.
