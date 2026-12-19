# thesis_v9_trajectory: the whole trace from t = 0

**Hypothesis (written before running, 2026-12-19):** from t = 0, the Chronos-2 forecast with k = 5 retrieved traces predicts the whole transient (first 266 points, t ≤ 320) better than simple trajectory baselines built from the same 5 runs (their pointwise mean, their pointwise median, the single nearest run): lower per-run trace RMSE, and smaller errors in onset time, overshoot peak time and peak height. Adiabatic and kinetic.

Setup
- Retrieval: kNN on standardized γ(k_y) and operating parameters (block weights 0.5 / 1.0 per dimension, from thesis_v6 train LOO), sibling exclusion on. Pool: train runs with ≥ 266 points. Queries: test runs with ≥ 266 points.
- TSFM: base Chronos-2, mean decoding, t = 0 rollout of thesis_v3 (no query data).
- Baselines: `mean5`, `median5` (pointwise over the 5 traces), `nn1` (nearest run's trace).
- Scores per run: trace RMSE over the 266 points and normalized trace RMSE (/ max(true trace)); onset time = first t where the trace exceeds 10% of its max; peak time and height = argmax / max of the trace smoothed with a 5-point moving mean.
- Metric: mean over runs with 95% bootstrap CI (10k), paired bootstrap and Wilcoxon (TSFM vs each baseline) on the per-run errors.

## Result (2026-12-19): hypothesis rejected, the t = 0 TSFM trajectory is worse than averaging the retrieved traces

Mean per-run error [paired Δ TSFM − best baseline, boot p / Wilcoxon p]. Runs with ≥ 266 points: adiabatic 35 / 28, kinetic 37 / 32.

| set | trace RMSE: TSFM / mean5 / median5 / nn1 | onset error (t) | peak-time error (t) | peak-height error |
|---|---|---|---|---|
| adiabatic test_id | 32.4 / **27.0** / 27.1 / 34.3 (+5.5, 0.006 / 0.004) | 13.5 vs **8.0** (+5.5, 0.11 / <0.001) | 87.8 vs **56.2** (+31.6, 0.02) | 61.5 vs **42.4** (+19.1, 0.015) |
| adiabatic test_ood | 25.6 / **16.3** / 18.1 / 22.9 (+9.3, <0.001) | 22.1 vs **6.1** (+16.0, <0.001) | 91.3 vs **51.4** (+39.9, 0.02) | 30.3 vs **24.5** (+5.8, 0.21) |
| kinetic test_id | 16.9 / **14.3** / 14.6 / 16.7 (+2.6, 0.07) | 45.6 vs **31.4** (+14.2, <0.001) | 130 vs **89.7** (+40.1, 0.055) | 21.8 vs **17.4** (+4.4, 0.01) |
| kinetic test_ood | 16.1 / 15.3 / **13.0** / 17.0 (+3.2, 0.035) | 26.9 vs **25.2** (+1.7, 0.27) | 174 vs **113** (+60.5, 0.003) | 17.1 vs **14.3** (+2.8, 0.21) |

- On every set and every score the pointwise mean or median of the 5 retrieved traces is at least as good as the TSFM, usually significantly.
- The onset error is the clearest failure: after the last example ends saturated, the model does not "restart" a growth phase; it continues near the saturated level, so the forecast has no proper linear phase.

Hardware and run time: Apple M1 Max, MPS; 32 s wall, about 1 core, peak RSS 2.8 GB.
