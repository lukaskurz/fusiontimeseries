# thesis_v7_regressors: learned regressors on linear features

**Hypothesis (written before running, 2026-12-19):** a standard regressor trained on cheap inputs (operating parameters, γ(k_y), log W(k_y), log Q_QL) predicts Q̄ (`Qi_fluxavg`) at least as well as the best model-free kNN predictor (kNN on γ, or γ + parameters) on test_id and test_ood, for both adiabatic and kinetic data. This sets the bar any TSFM approach has to clear.

Setup
- Data: adiabatic (train 290 / test_id 35 / test_ood 28) and kinetic (train 333 / 52 / 34), dataset splits; all rows of a split scored.
- Target: log1p(Q̄) for fitting (stable runs have Q̄ ≈ 0), back-transformed for scoring.
- Feature sets: `params` (adiabatic: q, ŝ, R/L_T, R/L_n; kinetic adds R/L_Te, T_e/T_i, ε, β, collisionality where present), `lin` (γ(k_y), log W(k_y), log Q_QL), `params+lin`.
- Models: ridge, Gaussian process (RBF + white noise, ARD off), histogram gradient boosting. Hyperparameters by 5-fold CV on train only.
- References: kNN on γ (k = 5), kNN on γ + parameters (thesis_v6 weights for adiabatic), C·Q_QL.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs kNN on γ.

## Result (2026-12-19): hypothesis holds, and learned regressors set a much higher bar on OOD

RMSE on `Qi_fluxavg` [95% bootstrap CI]; Δ vs kNN on γ (k = 5), boot p / Wilcoxon p. Best rows per set:

| set | best | 2nd | kNN on γ + params | C·Q_QL | kNN on γ |
|---|---|---|--:|--:|--:|
| adiabatic test_id | boost[params] 12.9 [10.5, 15.2] | kNN-γ 13.0 | 13.3 | 15.5 | 13.0 |
| adiabatic test_ood | **gp[params] 14.1 [10.2, 17.6]**, Δ −17.0 (0.002 / 0.05) | gp[lin] 19.9, Δ −11.1 (0.001 / 0.05) | 24.1 | 30.8 | 31.1 |
| kinetic test_id | **boost[params+lin] 8.3 [5.2, 11.1]**, Δ −11.1 (<0.001 / 0.001) | boost[params] 9.0 | 10.0 | 12.7 | 19.5 |
| kinetic test_ood | **boost[params+lin] 5.6 [3.6, 7.4]**, Δ −8.1 (0.02 / 0.48) | gp[params+lin] 6.5, Δ −7.2 (<0.001 / 0.03) | 10.0 | 10.0 | 13.7 |

Full table (all 3 models × 3 feature sets) in `metrics.json`.

- A GP on the four operating parameters alone (the GyroSwin-paper style GPR baseline) gives 14.1 on adiabatic OOD, less than half the kNN error and far below every TSFM setting so far (best 23.6).
- On kinetic data, boosting on parameters + linear features is best on both splits (8.3 / 5.6).
- Ridge is poor; linear features alone help the GP on OOD (19.9) but the parameters carry most of the signal there.
- Caveat: the best model per row is picked on the test set from 9 candidates, so the best numbers are optimistic; the conclusion (learned regressors ≪ kNN ≪ TSFM on OOD) holds across most rows.

Hardware and run time: Apple M1 Max, CPU; 145 s wall, 1204 s CPU (8.3 cores average, scikit-learn parallel), peak RSS 2.5 GB.
