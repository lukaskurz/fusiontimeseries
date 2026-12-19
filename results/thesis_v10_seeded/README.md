# thesis_v10_seeded: fix the t = 0 "no restart" failure with a seed from the retrieved runs

**Hypothesis (written before running, 2026-12-19):** the t = 0 TSFM fails mainly because it never restarts a growth phase after the last example (thesis_v9). Giving it the first s points of the retrieved runs' pointwise median trace as a seed query context (s ∈ {10, 20, 40}, still no query data) makes its trace forecast and its Q̄ estimate better than the plain median5 trajectory baseline.

Setup
- As thesis_v9 (same retrieval: γ + parameters, k = 5; base Chronos-2, mean decoding), adiabatic and kinetic.
- Seeded rollout: context = 5 examples (nearest last) + median5[:s]; one scaler on the examples; forecast to 266 points; the first s points of the output are the seed itself.
- Scores: as thesis_v9 (trace RMSE, onset / peak-time / peak-height errors) plus Q̄ RMSE of the last-80 mean, vs `median5` and `mean5` (same runs) and the unseeded TSFM.

## Result (2026-12-19): seeding fixes the onset, but the TSFM still only ties the median trajectory

| set | Q̄ RMSE: median5 / unseeded / s10 / s20 / s40 | trace RMSE: median5 / unseeded / best seeded | onset error: median5 / unseeded / s20 |
|---|---|---|---|
| adiabatic test_id | 17.3 / 20.3 / 18.0 / 18.5 / 18.1 | 27.1 / 32.4 / 26.8 (s40) | 8.7 / 13.5 / 8.1 |
| adiabatic test_ood | 29.2 / 29.4 / 19.7 / 21.7 / 23.6 | 18.1 / 25.6 / 18.2 (s40) | 6.1 / 22.1 / 6.6 |
| kinetic test_id | 17.5 / 23.2 / 19.4 / 19.5 / 18.4 | 14.6 / 16.9 / 14.4 (s40) | 38.8 / 45.6 / 36.2 |
| kinetic test_ood | 15.9 / 18.4 / 18.8 / 18.2 / 16.4 | 13.0 / 16.1 / 13.7 (s20) | 28.2 / 26.9 / 25.8 |

- The seed removes the "no restart" failure: onset errors drop to the baseline level (adiabatic OOD 22.1 → 6.6) and trace RMSE to within ±1 of median5 (all n.s.).
- No seeded variant beats median5 significantly on trace RMSE or on Q̄. The largest Q̄ gain, adiabatic OOD s10 19.7 vs 29.2 (Δ −9.4, boot p 0.26, Wilcoxon p 0.09), is not significant. Peak timing stays worse than median5 everywhere.
- Hypothesis rejected.

Hardware and run time: Apple M1 Max, MPS; 107 s wall, about 1 core, peak RSS 2.9 GB.
