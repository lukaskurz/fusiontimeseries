# thesis_v1_ql_baseline: quasilinear estimate as the baseline to beat (H3)

**Hypothesis (written before running, 2026-12-19):** the mixing-length quasilinear estimate C·Q_QL = C·Σ_{k_y: γ>0} W(k_y)·γ(k_y)/k_y², with one constant C fitted on the train split, predicts the dataset Q̄ (`Qi_fluxavg`) with a clearly lower RMSE than a constant (train-mean) prediction on both test_id and test_ood.

Setup
- Data: `fusiontimeseries.thesis.data.load_simulations` (UKAEA summary tables), dataset splits (`split` column): adiabatic train 290 / test_id 35 / test_ood 28; kinetic train 333 / test_id 52 / test_ood 34. All rows of a split are scored, stable runs (Q̄ ≈ 0) included.
- Target: `Qi_fluxavg` (decided 2026-12-19). The old Practical Work target is reported once for the old 6 ID / 5 OOD runs.
- Metric: RMSE, 95% bootstrap CI (10k resamples, seed 0), paired Wilcoxon signed-rank on squared errors and paired bootstrap of the RMSE difference.
- No retrieval, so sibling exclusion does not apply.
- Script: `src/fusiontimeseries/thesis/run_ql_baseline.py`. Per-run predictions stay in `data/ukaea/results/` (restricted data, not committed).

## Result (2026-12-19): hypothesis confirmed

RMSE on `Qi_fluxavg`, 95% bootstrap CI (10k). Δ = RMSE(QL) − RMSE(const) with paired bootstrap CI.

| set | n | C·Q_QL | constant | Δ [95% CI] | boot p | Wilcoxon p | Spearman ρ |
|---|--:|--:|--:|--:|--:|--:|--:|
| adiabatic test_id | 35 | 15.5 [12.8, 18.0] | 45.7 [37.6, 53.0] | −30.2 [−39.0, −20.8] | <1e-4 | 5e-6 | 0.85 |
| adiabatic test_ood | 28 | 30.8 [17.2, 42.5] | 46.1 [37.0, 54.3] | −15.3 [−28.0, −5.2] | 0.002 | 0.010 | 0.81 |
| kinetic test_id | 52 | 12.7 [9.5, 15.6] | 26.7 [18.7, 34.7] | −13.9 [−21.4, −6.4] | <1e-4 | 7e-5 | 0.91 |
| kinetic test_ood | 34 | 10.0 [6.5, 13.1] | 28.7 [15.3, 39.7] | −18.7 [−28.8, −6.4] | <1e-4 | 2e-4 | 0.93 |

Fitted C: adiabatic 2.25, kinetic 3.53. Kinetic uses the ion heat flux Qi only.

Old Practical Work test runs (adiabatic, point RMSE): old ID 6: QL 20.8 / const 33.1 on `Qi_fluxavg`, QL 34.8 / const 51.0 on the old t ≤ 320 target. Old OOD 5: QL 12.8 / const 40.0 on `Qi_fluxavg`, QL 33.3 / const 61.5 on the old target.

Hardware and run time: Apple M1 Max (10 cores, 64 GB), CPU only; 2.9 s wall, 3.0 s CPU (about 1 core), peak RSS 2.5 GB (loading the summary tables).
