# thesis_v2_h1_retrieval: retrieval on linear features (H1)

**Hypothesis (written before running, 2026-12-19):** with the 80-step nonlinear context unchanged, choosing in-context examples by their linear spectra (γ(k_y), W(k_y) or Q_QL) gives a lower RMSE on Q̄ (`Qi_fluxavg`) than the context retrievers (shape `ctx_euclid`, `ctx_growth`, `ctx_level`) and than random examples, on both test_id and test_ood.

Setup
- Data: adiabatic runs from `fusiontimeseries.thesis.data`; dataset splits. Queries: test_id (35) and test_ood (28), trace on the dt 1.2 grid, first 266 points. Pool: train runs with at least 144 points (80 context + 64 target).
- Sibling exclusion on: a pool run is dropped for a query if it has the same name or the same four operating parameters (q, ŝ, R/L_T, R/L_n).
- Model: Chronos-Bolt-Tiny, mean decoding, shared (query-fit) normalization, flat concat, k ∈ {5, 10}; autoregressive 64-step chunks to 266 points (Practical Work protocol).
- Prediction: mean of the last 80 forecast points. Target: `Qi_fluxavg`.
- Retrievers: random (5 seeds), ctx_euclid, ctx_growth, ctx_level, lin_gamma (Euclid on γ(k_y)), lin_weight (Euclid on log W(k_y)), lin_qql (|log Q_QL| gap), oracle (|Q̄| gap, diagnostic only). Model-free kNN mean of the k neighbours' Q̄ is reported alongside each retriever.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs the best context retriever and vs random.

## Result (2026-12-19): H1 not supported for the TSFM, partly supported for the retrieval itself

Chronos-Bolt-Tiny, mean decoding, shared norm. RMSE on `Qi_fluxavg` [95% bootstrap CI]. "TSFM" = forecast tail mean with the retrieved examples in context; "kNN" = mean Q̄ of the same k retrieved runs (no model, no nonlinear data for the `lin_*` rows). Random = mean over 5 seeds per run.

| k=10 | test_id TSFM | test_id kNN | test_ood TSFM | test_ood kNN |
|---|--:|--:|--:|--:|
| random | 34.8 [28.6, 40.9] | 50.3 [43.0, 57.1] | 34.0 [16.4, 47.9] | 45.3 [34.4, 55.3] |
| ctx_euclid (shape) | 34.4 [27.9, 40.5] | 16.7 [12.8, 20.3] | 35.1 [17.0, 51.7] | 33.1 [24.7, 41.0] |
| ctx_growth | 40.9 [31.0, 50.1] | 28.9 [20.9, 36.7] | 44.8 [29.5, 61.2] | 45.9 [37.5, 54.0] |
| ctx_level | 33.0 [27.2, 38.8] | 17.4 [12.6, 22.2] | 34.4 [15.4, 49.7] | 27.0 [12.5, 39.2] |
| lin_gamma | 33.2 [27.8, 38.4] | **12.0 [10.1, 13.8]** | 33.8 [16.5, 47.9] | 30.0 [19.1, 39.0] |
| lin_weight | 31.3 [24.6, 37.8] | 14.6 [10.8, 18.4] | 33.2 [15.7, 48.1] | 29.9 [21.9, 37.7] |
| lin_qql | 32.1 [26.8, 37.2] | 13.8 [11.2, 16.2] | 34.9 [18.0, 49.6] | 32.1 [20.1, 42.6] |
| oracle (diagnostic) | 32.4 [27.7, 36.8] | 0.7 | 29.0 [18.7, 38.6] | 1.8 |

k=5 gives the same picture (full numbers in `metrics_chronos_bolt.json`).

- TSFM: no linear retriever differs significantly from the best context retriever (all paired CIs include 0). Even oracle examples only reach 32 / 29, so the bottleneck is the forecast itself, not the choice of examples: the rollout to t = 320 does not reach the long-run level Q̄.
- Retrieval quality (kNN): on test_id, lin_gamma beats ctx_euclid (Δ −4.7 [−8.6, −0.4], boot p 0.03) and ctx_level (Δ −5.4 [−10.6, −0.6], p 0.03); Wilcoxon p 0.14 to 0.20. On test_ood no retriever separates (lin vs ctx_level Δ +3 n.s.).
- The lin_* kNN predictions use no nonlinear data at all, so they are already a t = 0 predictor (H2 option a): 12.0 ID / 30.0 OOD, against 31 to 35 for the TSFM with 80 nonlinear steps and 15.5 / 30.8 for C·Q_QL.

Hardware and run time: Apple M1 Max, MPS; 74 s wall, 70 s CPU (about 1 core), peak RSS 1.1 GB, 4536 model calls.

## Correction (2026-12-29, see thesis_v31_large_eval)

In this experiment the in-context examples were cut to 144 of 266 points (t = 173), not whole traces as in the Practical Work, so the 80-step TSFM numbers here are too pessimistic. With whole traces (k = 5, median decoding, same target) Chronos-Bolt gets 26.7 / 28.4 with level retrieval, 28.2 / 34.9 with γ retrieval and 15.2 / 19.4 with oracle examples. So the statement that even oracle examples do not help is wrong. H1 for the TSFM stays unsupported: γ retrieval is not better than level retrieval. The kNN results are unaffected. Old numbers above are kept for the record.
