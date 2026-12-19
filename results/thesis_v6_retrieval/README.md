# thesis_v6_retrieval: better retrieval from linear data, aimed at OOD

**Hypothesis (written before running, 2026-12-19):** a locally calibrated quasilinear estimate (C·Q_QL rescaled by the Q̄/Q_QL ratio of the nearest γ-neighbours) predicts Q̄ better than the plain kNN mean on γ on test_ood, and using it to pick in-context examples by level ("level-proxy" retrieval, an approximation of the oracle) brings the t = 0 TSFM below the kNN baseline on test_ood.

Setup
- Same data, splits, pool and sibling exclusion as thesis_v2 to v5. All choices (k, block weights) are made by leave-one-out on the train split only; the test splits are evaluated once.
- Model-free predictors: `knn_gamma` (reference); `knn_combo` (Euclid over standardized blocks γ(k_y), log W(k_y), log Q_QL and the four parameters, block weights from a train-LOO grid); `ql_local` = Q_QL × geometric-mean(Q̄/Q_QL) over the k γ-neighbours with Q̄ > 1 (stable neighbours ignored).
- TSFM: base Chronos-2 (best t = 0 model in thesis_v5), mean decoding, t = 0, k = 5. New retriever `level_proxy`: pool runs nearest to the query's `ql_local` estimate in |log Q̄| (the oracle ranks by the true Q̄ in the same way).
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs `knn_gamma`.

## Result (2026-12-19): pre-registered hypothesis rejected; a post-hoc combined retriever helps OOD

Train-LOO picks: knn_gamma k = 7, ql_local k = 7, knn_combo k = 10 with block weights γ 0.5, log W 0, log Q_QL 0, parameters 1.0. Reference = knn_gamma at k = 5 (as in thesis_v2 to v5; here γ is standardized per k_y, so it reads 13.0 / 31.1 instead of 12.8 / 29.2).

| RMSE [95% CI], Δ vs knn_gamma_k5 (boot p / Wilcoxon p) | test_id | test_ood |
|---|--:|--:|
| knn_gamma_k5 | 13.0 [10.8, 15.1] | 31.1 [19.2, 41.0] |
| knn_gamma (k = 7, LOO) | 11.8, −1.2 (0.02 / 0.05) | 30.8, −0.3 (n.s.) |
| ql_local (pre-registered) | 12.7, −0.3 (n.s.) | 29.2, −1.9 (0.48 / 0.70) |
| knn_combo (γ + parameters) | 13.3, +0.3 (n.s.) | **24.1 [11.1, 34.5]**, −7.0 [−15.7, −0.1] (0.049 / 0.21) |
| C·Q_QL (global) | 15.5 | 30.8 |
| Chronos-2 t = 0, level proxy = ql_local (pre-registered) | 19.3, +6.3 (0.02) | 32.2, +1.1 (n.s.) |
| Chronos-2 t = 0, level proxy = knn_combo (post hoc) | 20.0, +7.0 (0.004) | 23.6, −7.5 [−16.8, 0.6] (0.07 / 0.30) |
| Chronos-2 t = 0, oracle level (diagnostic) | 21.6 | 13.0 |

- The pre-registered `ql_local` does not beat kNN on γ on OOD, and the TSFM with its level proxy does not go below the kNN baseline on OOD (32.2 vs 31.1). Hypothesis rejected.
- Post hoc: adding the four operating parameters to γ (weights chosen on train LOO only) lowers OOD to 24.1 (boot p 0.049, Wilcoxon p 0.21, so weak). Chronos-2 with examples picked near that estimate reaches 23.6 OOD, which ties its own proxy (24.1). It does not add to it.
- On ID every TSFM variant is worse than the model-free predictors (19 to 22 vs 12 to 13).
- The oracle gap stays large on OOD (13.0): if the level of the examples is right, the TSFM is good. But a cheap level estimate is then already as good as the TSFM forecast.

Hardware and run time: Apple M1 Max, MPS; 199 s wall (160 s of it the train-LOO grid, CPU), about 1 core, peak RSS 1.3 GB, 945 model calls.
