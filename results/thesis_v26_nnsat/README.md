# thesis_v26_nnsat: per-k_y saturation rule in NN-SAT3 form

**Hypothesis (written before running, 2026-12-20):** predicting the saturated potential per mode, φ²(k_y) = Qi(k_y)/W(k_y), in units of γ_max/k_y,max² from inputs normalized by γ_max and k_y,max (as in NN-SAT3, Sar et al. 2026), fixes the thesis_v16 per-k_y rule on adiabatic data (v16: 20.3 / 30.5) and keeps its kinetic accuracy (6.3 / 5.7).

Setup
- Mode rows: train runs with a stored spectrum, unstable runs (γ_max > 0), modes with W > 0 and Qi(k_y) > 0. γ_max, k_y,max = peak of γ/k_y (as thesis_v25).
- Inputs: k_y/k_y,max, γ/γ_max, ω/γ_max, log W, plus the run's parameters. Target: log(φ² / (γ_max/k_y,max²)).
- Prediction: Q̄ = Σ over modes with W > 0 of W·(γ_max/k_y,max²)·exp(prediction); 0 for stable runs.
- Models: `nnsat_mlp` (MLP 2×24, ~1k weights, standardized inputs, early stopping), `nnsat_boost` (boosting as thesis_v16), and the ablation `normflux_boost` (normalized inputs, but the v16 target log1p Qi(k_y)) to separate the effect of the inputs from the effect of the target. Reference: v16 `rule_boost`.
- Metric: test RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs v16 rule_boost.

## Result (2026-12-20): hypothesis rejected; the NN-SAT3 form is worse than the plain v16 rule on both datasets

| RMSE on Q̄ | nnsat_mlp | nnsat_boost | normflux_boost | v16 rule_boost |
|---|--:|--:|--:|--:|
| adiabatic test_id (35) | 22.3 | 22.5 | 24.2 | **20.3** |
| adiabatic test_ood (28) | 35.5 | 31.7 | 37.3 (+6.8, p < 0.001) | **30.5** |
| kinetic test_id (52) | 39.9 (+33.7, p 0.002) | 8.9 | 15.2 (+9.0, p < 0.001) | **6.3** |
| kinetic test_ood (34) | 24.9 (+19.1, p 0.03) | 10.6 | 16.0 (+10.2, p 0.02) | **5.7** |

- No variant beats v16 anywhere. The normalized inputs alone (normflux_boost) make things significantly worse on three sets: dividing by γ_max and k_y,max throws away the absolute drive that the flux level depends on, and the parameters cannot fully restore it.
- The potential target (nnsat_boost) is better than normflux but still behind v16. The MLP is unstable on kinetic: its log-potential errors are exponentiated and multiplied by W, so a few modes blow up.
- NN-SAT3 was trained on 43 runs around one base case with eigenfunction-based weights and a flux-consistency loss; on our wide scans with only W(k_y), its normalization does not transfer. v16's raw-input flux rule stays the best per-k_y model.

Hardware and run time: Apple M1 Max, CPU; 34 s wall.
