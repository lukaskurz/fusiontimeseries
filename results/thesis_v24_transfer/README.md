# thesis_v24_transfer: one per-k_y saturation rule for adiabatic and kinetic runs

**Hypothesis (written before running, 2026-12-20):** training the thesis_v16 per-k_y rule on the modes of both datasets (adiabatic runs mapped into the kinetic parameter space plus an "adiabatic electrons" flag) lowers the kinetic test RMSE on Q̄ compared with training on kinetic modes only, on test_id and test_ood, because the extra 290 runs add ~9000 mode examples of the same ion physics.

Setup
- Mode rows as thesis_v16 (k_y, γ, ω, W, log quasilinear term) plus the 9 kinetic parameters (q, ŝ, R/L_Ti, R/L_n, R/L_Te, T_e/T_i, ε, β, collisionality) and a flag. Adiabatic runs: T_e/T_i 1, ε 0.19, β 0, collisionality 0 (their fixed values), R/L_Te missing (NaN, handled natively by the boosting), flag 1.
- `kin_only`, `adi_only`, `joint`: same boosting settings as thesis_v16, trained on the train runs of the named dataset(s). Evaluated on kinetic and adiabatic test sets.
- Metric: RMSE on Q̄, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon joint vs the in-domain model.

## Result (2026-12-20): hypothesis rejected; pooling the two datasets neither helps nor transfers

Mode rows: adiabatic 8990, kinetic 5890.

| RMSE on Q̄ | adi_only | kin_only | joint | joint vs in-domain |
|---|--:|--:|--:|---|
| adiabatic test_id (35) | 20.3 | 58.7 | 19.5 | −0.8 [−4.4, 2.7], n.s. |
| adiabatic test_ood (28) | 30.5 | 50.1 | 30.5 | +0.1, n.s. |
| kinetic test_id (52) | 18.8 | **6.3** | **6.0** | −0.2 [−1.2, 0.9], n.s. |
| kinetic test_ood (34) | 20.4 | **5.7** | 7.1 | +1.3 [0.0, 2.8], boot p 0.057 |

- The joint rule matches each in-domain rule on its own data (within ±1.3, n.s.): one model can serve both datasets, but the extra modes add nothing.
- Zero-shot transfer fails: a rule trained only on adiabatic modes is three times worse on kinetic runs (18.8 vs 6.3), and vice versa (58.7 vs 20.3). The mode-to-flux map depends on the electron physics, not just on the linear mode properties.

Hardware and run time: Apple M1 Max, CPU; 25 s wall.
