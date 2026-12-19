# thesis_v16_ky_rule: a learned per-k_y saturation rule

**Hypothesis (written before running, 2026-12-19):** a model that predicts the nonlinear flux of each k_y mode from that mode's linear data (γ, ω, W, k_y) plus the operating parameters, summed over k_y, predicts Q̄ better than a direct regressor on the same inputs (boost[params+lin], gp[params+lin], gp[params]), especially on test_ood, because it shares one rule across all modes and so sees about 30× more training rows.

Setup
- Training rows: (run, k_y) pairs of train runs with a stored nonlinear spectrum `Qi_ky` (adiabatic 290 runs, kinetic 190), k_y > 0. Target log1p(max(Qi_ky, 0)).
- Mode features: k_y, γ, ω, W, log(W·max(γ,0)/k_y²) (the mode's quasilinear term), plus the run's operating parameters.
- `rule_boost`: histogram gradient boosting (lr 0.05, 500 iterations, min_samples_leaf 40). `rule_loglin`: ridge on the same features. Q̄ prediction = Σ_k_y expm1(prediction).
- Direct baselines (thesis_v7/v15 settings): boost[params+lin], gp[params+lin], gp[params]; C·Q_QL.
- Evaluation on all test runs (prediction needs only linear data). Q̄ target `Qi_fluxavg` (sum of `Qi_ky` matches it to median 1.5%). Also spectrum error: mean |share_pred − share_true| over k_y for test runs with a stored spectrum.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon rule_boost vs the best direct baseline of each set.

## Result (2026-12-19): supported on kinetic ID only; worse on adiabatic

Training rows: adiabatic 290 runs × 31 modes, kinetic 190 runs × 31 modes.

| RMSE | rule_boost | rule_loglin | boost[params+lin] | gp[params+lin] | gp[params] | C·Q_QL |
|---|--:|--:|--:|--:|--:|--:|
| adiabatic test_id (35) | 20.3 | 52.0 | **13.2** | 13.7 | 18.5 | 15.5 |
| adiabatic test_ood (28) | 30.5 | 45.6 | 24.5 | 20.8 | **14.1** | 30.8 |
| kinetic test_id (52) | **6.3** | 19.4 | 8.3 | 10.9 | 16.0 | 12.7 |
| kinetic test_ood (34) | 5.7 | 20.3 | **5.6** | 6.5 | 11.1 | 10.0 |

- rule_boost vs the best direct model: kinetic test_id −2.1 [−4.8, 0.5] (boot p 0.15, Wilcoxon p 0.048), the lowest kinetic ID error so far; kinetic test_ood +0.2 (tie); adiabatic test_id +7.1 (p 0.002, worse); adiabatic test_ood +16.4 vs gp[params] (p 0.06, worse).
- The log-linear rule is far worse everywhere: the mode-to-flux map is not a simple power law in γ, W and k_y.
- Spectrum shape comes for free: the share of Q̄ per k_y is off by 0.13 to 0.21 (total-variation distance) for rule_boost vs 0.29 to 0.41 for the log-linear rule.
- Reading: summing per-mode errors over 31 modes amplifies bias on adiabatic, where single runs reach Q̄ > 100. On kinetic, with smaller fluxes and electron physics, the shared per-mode rule helps.

Hardware and run time: Apple M1 Max, CPU; 39 s wall, 7.2 cores average, peak RSS 2.5 GB.
