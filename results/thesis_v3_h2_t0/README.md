# thesis_v3_h2_t0: prediction from t = 0 with linear-feature retrieval (H2)

**Hypothesis (written before running, 2026-12-19):** predicting Q̄ (`Qi_fluxavg`) from t = 0, with no nonlinear data of the query, using in-context examples retrieved on linear features gets an RMSE that is no worse than the 80-step-context TSFM of thesis_v2 (same model, same retriever, paired comparison), on test_id and test_ood.

Setup
- Same data, splits, pool, sibling exclusion and model as thesis_v2_h1_retrieval (Chronos-Bolt-Tiny, mean decoding).
- t = 0 rollout: the k retrieved traces (first 266 points each) are concatenated, nearest last; one scaler is fit on that concatenation (the query has no data); the model forecasts 266 points in 64-step chunks, as if continuing with "one more run like these". Prediction: mean of the last 80 forecast points.
- k ∈ {3, 5} (Chronos-Bolt keeps at most 2048 context points, k = 5 is 1330 plus the growing forecast).
- Retrievers: lin_gamma, lin_weight, lin_qql, random (5 seeds), oracle (diagnostic). Context retrievers are impossible at t = 0.
- References: thesis_v2 TSFM with 80 steps (same retriever and k = 5), the kNN mean from thesis_v2 (t = 0, model-free), and C·Q_QL from thesis_v1.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon.

## Result (2026-12-19): H2 holds on test_id, not on test_ood

RMSE on `Qi_fluxavg` [95% bootstrap CI], k = 5, Chronos-Bolt-Tiny. Δ vs 80-step = paired difference to the thesis_v2 TSFM with 80 nonlinear steps and the same retriever (k = 5).

| k=5 | test_id t=0 TSFM | Δ vs 80-step [CI], boot p / Wilcoxon p | test_ood t=0 TSFM | Δ vs 80-step [CI], boot p / Wilcoxon p |
|---|--:|--:|--:|--:|
| random | 40.7 [28.1, 51.5] | −3.6 [−16.9, 10.0], 0.57 / 0.003 | 52.9 [44.7, 60.2] | +16.2 [1.9, 32.4], 0.03 / 0.02 |
| lin_gamma | 27.9 [20.2, 35.2] | −6.1 [−14.4, 1.3], 0.11 / 0.12 | 39.8 [21.6, 55.1] | +6.5 [−9.4, 23.3], 0.43 / 1.0 |
| lin_weight | 24.0 [16.7, 31.1] | −7.0 [−15.7, 2.2], 0.12 / 0.06 | 43.3 [22.3, 64.1] | +9.9 [−15.0, 37.0], 0.51 / 0.31 |
| lin_qql | 25.5 [20.0, 30.6] | −6.6 [−12.8, −0.1], 0.046 / 0.007 | 45.0 [30.3, 57.6] | +9.9 [−4.3, 27.8], 0.20 / 0.31 |
| oracle (diagnostic) | 27.2 [16.7, 36.9] | −4.8, n.s. | 13.1 [7.0, 18.3] | −14.6 [−24.7, −5.3], <0.001 / 0.004 |

k = 3 is worse everywhere (ID 34 to 44, OOD 51 to 59); full numbers in `metrics_chronos_bolt.json`.

- test_id: with linear retrieval, the t = 0 TSFM is at least as good as the 80-step TSFM and better for lin_qql. H2 holds.
- test_ood: the t = 0 TSFM is worse by 6 to 10 RMSE (not significant, wide CIs). With oracle examples it reaches 13.1, so the t = 0 rollout works when the examples are right; the OOD gap is retrieval quality.
- Neither TSFM beats the model-free baselines: kNN mean on γ 12.8 / 29.2, C·Q_QL 15.5 / 30.8 (t = 0 TSFM vs Q_QL: +8 to +12 on ID, p ≤ 0.02).

Hardware and run time: Apple M1 Max, MPS; 194 s wall, 175 s CPU (about 1 core), peak RSS 1.2 GB, 5670 model calls.

## Correction (2026-12-29, see thesis_v31_large_eval)

The 80-step reference numbers (thesis_v2) used cut examples. Corrected, Chronos-Bolt at 80 steps gets 26.7 to 28.7 on ID, so the t = 0 TSFM (24 to 28) ties it instead of beating it. The t = 0 numbers are unaffected. Old numbers above are kept for the record.
