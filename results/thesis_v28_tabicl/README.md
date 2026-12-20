# thesis_v28_tabicl: a tabular foundation model (TabICLv2) on the cheap features

**Hypothesis (written before running, 2026-12-21):** TabICLv2, used without training on the thesis_v17 inputs (parameters + γ(k_y), W(k_y)), matches or beats the v17 pick on Q̄ on all four test sets, at least when its target is the correction log((Q̄+1)/(C·Q_QL+1)); its 80% intervals cover within ±0.10 of nominal.

Setup
- TabICLv2 (Inria, BSD-3, checkpoint tabicl-regressor-v2-20260212 from Hugging Face), 8 estimators, CPU, seed 42; one fit per dataset on all train runs (no tuning).
- Variants: `tabicl[params+lin]` on log1p(Q̄); `tabicl[params]` on log1p(Q̄); `tabicl_resid[params+lin]` on log((Q̄+1)/(C·Q_QL+1)) (as thesis_v15); `tabicl_resid[params]`.
- Point prediction = predicted mean, back-transformed. 80% interval from the predicted 0.1 / 0.9 quantiles.
- Metric: test RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs the v17 pick and vs C·Q_QL; 80% coverage and width vs thesis_v22 conformal intervals.

## Result (2026-12-21): supported in the weak sense; with no training or tuning, TabICLv2 is statistically level with the v17 picks

Test RMSE (Δ vs v17 pick, paired bootstrap p / Wilcoxon p).

| set | tabicl[params+lin] | tabicl_resid[params+lin] | tabicl[params] | tabicl_resid[params] | C·Q_QL | v17 pick |
|---|--:|--:|--:|--:|--:|--:|
| adiabatic test_id | **12.1** (−0.4, 0.66 / 0.28) | 12.3 (−0.2) | 13.4 | 13.5 | 15.5 | 12.5 |
| adiabatic test_ood | 22.0 (+5.5, 0.13 / **0.023**) | 20.9 (+4.5, 0.17 / 0.40) | 20.8 | 19.7 (+3.2, n.s.) | 30.8 | **16.4** |
| kinetic test_id | 7.0 (+0.8, 0.41 / **0.043**) | 7.4 (+1.2, n.s.) | 8.6 | 8.9 | 12.7 | **6.3** |
| kinetic test_ood | **3.7** (−2.0, 0.11 / 0.23) | 4.1 (−1.7, n.s.) | 21.3 | 10.8 | 10.0 | 5.7 |

- vs C·Q_QL, the pre-registered variant tabicl_resid[params+lin] is better on all four sets (−3.2, −9.8, −5.3, −5.9; significant on OOD and kinetic ID by both tests, adiabatic ID Wilcoxon p 0.07).
- vs the v17 picks, no difference is significant by the bootstrap; two are by Wilcoxon, both in favour of v17 (adiabatic OOD for tabicl[params+lin], kinetic ID). "Level" here means "not distinguishable at n = 28 to 52", not "equal". It is best on kinetic OOD (3.7) and adiabatic ID (12.1), behind on adiabatic OOD (19.7 to 22.0 vs 16.4).
- The residual target does not help TabICL much (unlike the GP in thesis_v15), except on adiabatic OOD. Linear features matter on kinetic OOD: without them the error jumps to 10.8 to 21.3 (ε extrapolation).
- Intervals: 80% coverage 0.77 to 0.88 on all sets for the params+lin variants, with widths 12 to 35, about the same as or narrower than the thesis_v22 conformal intervals (e.g. adiabatic ID 29.9 vs 42.8 for log-conformal). Calibrated out of the box.
- Caveat: the best variant per set is chosen after seeing the test; the pre-registered residual variant is the fair comparison.
- Reading for the thesis: a pretrained tabular foundation model, fed the linear-run features, does what no time-series foundation model did here: it matches the best hand-built regressors from t = 0, with calibrated intervals, in 14 s on a laptop CPU.

Hardware and run time: Apple M1 Max, CPU; 14 s wall for all 8 fits (after a one-time checkpoint download from Hugging Face).
