# thesis_v4_anchor: does the TSFM add anything beyond a level hint?

**Hypothesis (written before running, 2026-12-19):** when the retrieved example traces are rescaled to a cheap level estimate (the kNN mean Q̄ of the retrieved runs, or C·Q_QL), the t = 0 TSFM forecast has a lower RMSE on Q̄ than that level estimate alone, on test_id and test_ood. If not, the TSFM adds nothing beyond the level.

Setup
- As thesis_v3_h2_t0 (Chronos-Bolt-Tiny, mean decoding, k = 5, t = 0, retrieved traces only, nearest last).
- Anchor A per query: `knn` = mean Q̄ of the k retrieved runs; `ql` = C·Q_QL (C from thesis_v1).
- `scaled`: each retrieved trace x_i is multiplied by A / Q̄_i (Q̄_i of that pool run; runs with Q̄_i < 1 are left unscaled), so every example saturates at A but keeps its own shape and fluctuations. Prediction: mean of the last 80 forecast points.
- `blend` (no extra model calls): (thesis_v3 t = 0 TSFM + A) / 2.
- Retrievers: lin_gamma, lin_weight, lin_qql. Same splits, pool and sibling exclusion as thesis_v2/v3.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs the anchor alone.

## Result (2026-12-19): hypothesis rejected, the TSFM adds nothing beyond the level

k = 5, Chronos-Bolt-Tiny, t = 0. RMSE on `Qi_fluxavg`; Δ = scaled TSFM − anchor alone (paired bootstrap CI, boot p / Wilcoxon p).

Two rescalings were run: map each example's Q̄ onto the anchor (as pre-registered), and, added after seeing the first result, map the mean of each example's visible last 80 points onto the anchor (`--scale-by tail`, `metrics_chronos_bolt_scaletail.json`). The second removes the mismatch that a pool trace's visible level up to t = 320 differs from its long-run Q̄.

| retriever / anchor | test_id anchor | scaled by Q̄: Δ | scaled by tail: Δ | test_ood anchor | scaled by Q̄: Δ | scaled by tail: Δ |
|---|--:|--:|--:|--:|--:|--:|
| lin_gamma / knn | 12.8 | +11.4 [5.3, 17.0] | +10.2 [2.3, 19.3] | 29.2 | +8.5 [−1.7, 21.2] | +1.4 [−3.3, 6.7] |
| lin_gamma / ql | 15.5 | +11.0 [5.4, 16.1] | +10.8 [1.9, 21.1] | 30.8 | +8.0 [−0.5, 19.3] | +2.9 [−2.0, 9.8] |
| lin_weight / knn | 15.7 | +6.7 [2.5, 11.2] | +2.8 [−0.6, 5.8] | 29.2 | +9.0 [−0.6, 21.3] | −0.5 [−8.1, 7.3] |
| lin_weight / ql | 15.5 | +9.8 [5.1, 14.4] | +4.3 [−0.2, 8.7] | 30.8 | +4.8 [−1.7, 14.8] | −1.6 [−10.3, 9.7] |
| lin_qql / knn | 15.0 | +9.4 [1.8, 17.9] | +7.5 [1.6, 13.5] | 31.1 | +10.7 [3.1, 19.4] | +8.4 [1.1, 17.2] |
| lin_qql / ql | 15.5 | +11.6 [3.3, 19.7] | +9.0 [1.5, 16.3] | 30.8 | +9.4 [2.4, 18.0] | +6.3 [0.5, 14.1] |

- No setting beats the anchor alone; most are significantly worse on test_id (by 3 to 12 RMSE). The best case (lin_weight, tail scaling) only ties the anchor.
- The 50/50 blend of the plain t = 0 TSFM with the anchor is also never better than the anchor (Δ +0.8 to +5.7, `blend_vs_anchor` in `metrics_chronos_bolt.json`; one OOD case −2.0, p 0.75).
- So base Chronos-Bolt forecasts add error, not information, once a level estimate from linear data exists.

Hardware and run time: Apple M1 Max, MPS; 63 s and 62 s wall (about 1 core), peak RSS 1.1 GB, 1785 model calls each.
