# thesis_v11_uncertainty: calibrated uncertainty for Q̄

**Hypothesis (written before running, 2026-12-19):** the t = 0 Chronos-2 forecast, read as a distribution over Q̄, gives better-calibrated uncertainty than the cheap probabilistic baselines: its 80% interval coverage is closer to 0.8 and its mean pinball loss over q = 0.1 … 0.9 is lower than those of a GP, quantile boosting and kNN quantiles, on test_id and test_ood, adiabatic and kinetic.

Setup
- `gp`: the CV-picked GP of thesis_v8 (adiabatic gp[params+lin], kinetic gp[lin]), fitted on log1p(Q̄); quantiles from its Gaussian predictive distribution, back-transformed.
- `qboost`: histogram gradient boosting with quantile loss, one model per level, params+lin features, log1p target (learning rate 0.1, min_samples_leaf 20).
- `knn`: empirical quantiles of the Q̄ of the 10 nearest train runs on γ + parameters (thesis_v6 weights), sibling exclusion on.
- `tsfm`: base Chronos-2, t = 0, k = 5 pool runs nearest in |log Q̄| to the `gp` median (as thesis_v8), mean decoding for the rollout; Q̄ quantile q = mean over the last 80 points of the model's q-quantile track (21 native levels, 0.1 … 0.9 used). Caveat: averaging pointwise quantiles is not the quantile of the average, so this interval is wider than the true Q̄ uncertainty of the model.
- Scores: mean pinball loss over q ∈ {0.1, …, 0.9}, coverage and mean width of the [q0.1, q0.9] interval, RMSE of the median. Bootstrap CI (10k) on the pinball loss, paired bootstrap vs `gp`.

## Result (2026-12-19): hypothesis rejected, the TSFM is badly overconfident

Mean pinball loss over q = 0.1 … 0.9 [95% CI], 80% interval coverage and mean width, RMSE of the median. Δ = paired difference to `gp`.

| set | gp | qboost | knn | tsfm |
|---|---|---|---|---|
| adiabatic test_id | 4.10, cov 0.86, w 47.6 | 3.75, cov 0.69, w 28.1 | 4.03, cov 0.63, w 31.8 | 7.44 (Δ +3.3, p < 0.001), cov **0.17**, w 17.2 |
| adiabatic test_ood | **4.88**, cov 0.68, w 26.5 | 5.94, cov 0.82, w 47.2 | 6.58, cov 0.89, w 50.4 | 7.22 (Δ +2.3, p < 0.001), cov **0.11**, w 11.1 |
| kinetic test_id | 3.18, cov 0.77, w 27.7 | **1.92** (Δ −1.3, p 0.003), cov 0.69, w 21.0 | 2.80, cov 0.83, w 32.0 | 3.70 (Δ +0.5, p 0.04), cov **0.13**, w 1.5 |
| kinetic test_ood | 3.94, cov 0.91, w 41.6 | **1.81** (Δ −2.1, p 0.04), cov 0.79, w 20.5 | 2.90, cov 0.56, w 30.0 | 2.85 (Δ −1.1, p 0.01), cov **0.15**, w 6.9 |

- The TSFM's 80% intervals cover only 11 to 17% of the true Q̄ values. This happens even though averaging pointwise quantile tracks should, if anything, overstate the spread of a tail mean (the pre-registered caveat expected the opposite bias). The model is confident about a level it gets wrong.
- Its pinball loss is the worst on adiabatic. On kinetic OOD it beats the GP only because the GP's median is poor there (RMSE 25.9), and quantile boosting is better still.
- Quantile boosting on params + lin is the best probabilistic predictor on kinetic (pinball 1.9 / 1.8, coverage 0.69 / 0.79). The GP is best on adiabatic OOD.

Hardware and run time: Apple M1 Max, MPS + CPU; 45 s wall, 2.2 cores average, peak RSS 2.8 GB.
