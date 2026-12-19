# thesis_v18_t0_finetune: finetune Chronos-2 on the t = 0 task

**Hypothesis (written before running, 2026-12-19):** a Chronos-2 BilinearLoRA finetuned on the t = 0 task itself (context = k retrieved full train traces + the first c points of the query, c often 0, conditioned on the query's q, ŝ, R/L_T, R/L_n) predicts Q̄ from t = 0 better than base Chronos-2 and better than the median of the same 5 retrieved traces, on adiabatic test_id and test_ood. Stretch goal: it reaches the honest regressor pick of thesis_v17 (12.5 / 16.4).

Setup
- Data: adiabatic train runs with ≥ 266 points on the dt 1.2 grid; 10% of parameter groups held out for early stopping. Test sets untouched.
- Training samples: retrieval on γ(k_y) + parameters (thesis_v6 weights, siblings and the query excluded); k ∈ {3, 5} drawn from the 8 nearest, nearest last; cutoff c = 0 with probability 0.4, else uniform in [1, 202]; target = the next 64 points. Context and target are z-scored with the demo concatenation's mean and std (exactly as the t = 0 rollout at evaluation). Recipe of the Practical Work ICF run otherwise: BilinearLoRA, lr 1e-4 linear, window 2048, batch 32, best checkpoint by validation loss (eval every 200 steps), 2000 steps. No noise augmentation.
- Evaluation: t = 0 rollout to 266 points with the 5 nearest on γ + parameters, plain and seeded with the first 10 points of the median trace (thesis_v10); Q̄ = mean of the last 80 points; target `Qi_fluxavg`. Same queries for base Chronos-2, median5 and the thesis_v17 pick.
- Metric: RMSE with 95% bootstrap CI (10k), paired bootstrap and Wilcoxon finetuned vs base, vs median5 and vs the v17 pick.

## Result (2026-12-19): hypothesis rejected; finetuning fixes the trace shape but not Q̄

Training: 259 fit runs, 28 validation runs, 2000 steps (about 5 epochs), 28.4 min on the M1 Max (MPS). Validation loss went from 5.7 (step 0) to 3.33 at step 600 (best checkpoint), then flat around 3.35 to 3.40.

| RMSE on Q̄ | median5 | base t0 | base seeded | **ft t0** | **ft seeded** | v17 pick |
|---|--:|--:|--:|--:|--:|--:|
| adiabatic test_id (35) | 17.3 | 20.3 | 18.0 | 18.2 | 17.7 | **12.5** |
| adiabatic test_ood (28) | 29.2 | 29.4 | **19.7** | 28.2 | 28.7 | **16.4** |

| mean trace RMSE | median5 | base t0 | base seeded | ft t0 | ft seeded |
|---|--:|--:|--:|--:|--:|
| test_id | 27.1 | 32.4 | 27.5 | **25.8** | **25.7** |
| test_ood | 18.1 | 25.6 | 20.2 | **17.2** | **17.1** |

- Q̄: the finetuned model is a little better than base t0 (−2.2 ID, −1.2 OOD; Wilcoxon p 0.046 / 0.018, bootstrap n.s.) and ties median5. It is clearly worse than the v17 regressor (+5.7 ID, +11.8 OOD; OOD p 0.04).
- Trace: for the first time a TSFM forecast of the whole t ≤ 320 trace beats the median of its examples (25.8 vs 27.1 ID, 17.2 vs 18.1 OOD; not tested for significance here). Seeding is no longer needed.
- Base seeded OOD (19.7) stays the best TSFM Q̄ on OOD; as in thesis_v10, its gain over median5 is not significant.
- Conclusion: training on the task teaches the model the growth-and-saturation shape, but its level still comes from the retrieved examples, so it cannot beat a regressor that predicts the level directly.

Hardware and run time: Apple M1 Max, MPS; training 28.4 min, evaluation 130 s, peak RSS 1.4 GB (eval).
