# thesis_v29_multifidelity: multi-fidelity and noise-aware GPs with Q_QL as the cheap fidelity

**Hypothesis (written before running, 2026-12-21):** treating C·Q_QL as a low-fidelity model, (a) an AR1 GP, log1p Q̄ = a + ρ·log1p(C·Q_QL) + δ(x), or (b) a NARGP-style GP with log1p(C·Q_QL) as an extra input, beats the thesis_v17 pick (adiabatic gp_resid[params], i.e. AR1 with ρ = 1, a = 0) on test RMSE; and (c) giving each run its own noise level from the statistical error of its time average makes the GP's 80% intervals better calibrated (coverage closer to 0.80) than the same GP with one shared noise term.

Setup
- Features: params, params+lin (as thesis_v7). GP: constant × RBF (ARD off) + white noise, standardized inputs, normalize_y, 3 restarts (as thesis_v7).
- `ar1[f]`: a, ρ by least squares on train, then GP on the residual. `nargp[f]`: GP on [f, log1p(C·Q_QL)]. `*_noise`: per-run noise α_i = (SE_i / (Q̄_i + 1))², SE_i from batch means (10 batches) of the flux trace after `saturation_time`; runs without a usable trace get the median α.
- References: thesis_v17 pick, thesis_v28 tabicl_resid[params+lin], C·Q_QL.
- Metric: test RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs the v17 pick; 80% coverage and width from the GP predictive distribution (back-transformed quantiles).

## Result (2026-12-21): hypothesis rejected on all three parts; the v17 GP already is the multi-fidelity model

Fitted AR1 link: adiabatic log1p Q̄ ≈ 0.16 + 0.96·log1p(C·Q_QL), kinetic 0.02 + 0.92·log1p(C·Q_QL). ρ is close to 1, so `ar1[params]` is nearly the v17 adiabatic pick (gp_resid[params], ρ = 1).

| RMSE (Δ vs v17) | ar1[params] | ar1[params+lin] | nargp[params] | nargp[params+lin] | v17 pick | tabicl_resid (v28) |
|---|--:|--:|--:|--:|--:|--:|
| adiabatic test_id | 12.6 (+0.1) | 11.4 (−1.1, n.s.) | 15.1 | 13.7 | 12.5 | 12.3 |
| adiabatic test_ood | 16.1 (−0.4)¹ | 20.6 | 13.7 (−2.7, n.s.) | 21.0 | 16.4 | 20.9 |
| kinetic test_id | 8.6 (+2.3) | 9.1 (+2.9, p 0.004) | 9.4 | 10.9 | 6.3 | 7.4 |
| kinetic test_ood | 8.0 (+2.3) | 7.1 (+1.4) | 8.6 | 7.2 | 5.7 | 4.1 |

¹ significant by bootstrap (p 0.002) but only because ar1[params] and the v17 pick are almost the same model; a 0.4 gap has no practical meaning.

- (a) AR1 with a learned ρ: no gain over ρ = 1, as the fit ρ ≈ 0.96 already says. (b) NARGP (Q_QL as an input): best adiabatic OOD number of the GP family (13.7 / 12.8 with noise), but not significantly better than v17 (p 0.29 to 0.36), and worse elsewhere. On kinetic every GP variant is behind the per-k_y rule (v17) and TabICL.
- (c) Per-run noise changes almost nothing: the time-average error is small (median 4% adiabatic, 2% kinetic in log units) next to the model error the white-noise term already absorbs. Coverage of the 80% intervals: 0.68 to 0.96 with or without it; on adiabatic test_id the noise-aware NARGP even falls from 0.80 to 0.63.
- Reading: the simple form "GP on the correction to C·Q_QL" (thesis_v15/v17) is already the right multi-fidelity model for these data; the statistical noise of Q̄ is not what limits accuracy.

Hardware and run time: Apple M1 Max, CPU; 9 s wall.
