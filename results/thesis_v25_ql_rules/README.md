# thesis_v25_ql_rules: stronger quasilinear baselines with 1 to 3 constants

**Hypothesis (written before running, 2026-12-20):** at least one quasilinear rule from the transport literature with ≤ 3 fitted constants (max over k_y as in Hatch et al. 2022, a SAT3-style peak amplitude with a fixed k_y shape, a SAT2-style zonal-flow cap, or a threshold law) has a lower test RMSE than the one-constant mixing-length sum C·Q_QL (thesis_v1) on all four test sets; the v17 learned picks still beat the best rule.

Rules (γ_max, k_y,max: peak of γ/k_y over k_y > 0; sums over unstable modes)
- `ml_sum` C·Σ W γ/k_y² (thesis_v1). `ml_pow` C·(Σ W γ/k_y²)^a. `ml_alpha` C·Σ W γ^α/k_y².
- `ml_max` C·max_k_y (W γ/k_y²) (Hatch et al. 2022 use a max instead of a sum).
- `sat3` C·(γ_max/k_y,max²)^a · Σ W(k_y)·f(k_y/k_y,max), f(x) = x^b·exp(b(1−x)) (peak amplitude × fixed shape, after Dudding et al. 2022).
- `zf_cap` C·Σ W γ_eff/k_y², γ_eff = max(γ − α·k_y·max(γ/k_y), 0) above the peak (SAT2-style zonal-flow mixing).
- `threshold` C·max(γ_max − γ_c, 0)^a (Dimits-shift motivated).
- `scaling` C·q·ε²·R/L_Ti, parameters only (Adkins et al. 2026 ITG scaling).
Fit: least squares in log space on train runs with Q̄ > 1 (as thesis_v1). Model choice among rules by 5-fold sibling-grouped CV on train. Metric: test RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs `ml_sum` and vs the v17 pick.

## Result (2026-12-20): hypothesis rejected; the plain mixing-length sum was not a weak baseline

Test RMSE. Bold = best rule per set. (`ml_sum` here is 15.2 / 30.6 / 13.3 / 10.5 vs 15.5 / 30.8 / 12.7 / 10.0 in thesis_v1: this fit uses the median log residual and clips negative W.)

| set | ml_sum | ml_pow | ml_alpha | ml_max | sat3 | zf_cap | threshold | scaling | v17 pick |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| adiabatic test_id | 15.2 | **13.9** | 14.1 | 16.3 | 19.6 | 14.2 | 14.0 | 19.9 | 12.5 |
| adiabatic test_ood | 30.6 | **29.7** | **29.7** | 30.8 | 33.3 | **29.7** | 30.7 | 41.0 | 16.4 |
| kinetic test_id | **13.3** | 17.1 | 15.7 | 14.3 | 16.2 | 13.7 | 20.0 | 32.4 | 6.3 |
| kinetic test_ood | 10.5 | 16.7 | 14.9 | **9.7** | 17.0 | 10.0 | 15.9 | 42.2 | 5.7 |

- Train CV picks: adiabatic `ml_pow` (Q ∝ (Σ W γ/k_y²)^0.87; CV 15.1 vs 16.6), kinetic `ml_sum` itself (CV 24.9, every other rule worse).
- vs `ml_sum`: the best gains are −1.3 (adiabatic ID, ml_pow, boot p 0.07) and −1.2 (adiabatic ID, threshold, Wilcoxon p 0.018); nothing improves OOD by more than 0.9 and nothing improves kinetic significantly. The SAT3-style peak rule and the parameters-only scaling law are worse everywhere (significantly on several sets).
- vs the v17 learned picks: the CV-picked rule ties on adiabatic ID (13.9 vs 12.5, p 0.33) but loses clearly on adiabatic OOD (+13.3, p < 0.001) and on both kinetic sets (+7.1, +4.7; p ≤ 0.03).
- Fitted exponents are below 1 (ml_pow 0.87 / 0.70, ml_alpha 0.76 / 0.58): the flux grows more slowly with the linear drive than mixing length says. The zonal-flow cap fits α ≈ 0.2 to 0.3 but changes little.
- Conclusion for H3: the one-constant C·Q_QL was a fair baseline; no published rule form with ≤ 3 constants is a much stronger one on these data. The gain of the v17 models comes from learning a parameter-dependent correction, not from a better rule shape.

Hardware and run time: Apple M1 Max, CPU; 26 s wall.
