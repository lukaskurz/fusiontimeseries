# thesis_v13_fullres: full-resolution (800-step, dt 0.4) vs subsampled (dt 1.2) traces for the t = 0 TSFM (pilot)

**Hypothesis (written before running, 2026-12-19):** using the full-resolution 800-step traces (dt 0.4) instead of the every-3rd-step traces (dt 1.2) lowers the t = 0 Chronos-2 error on Q̄ and on the trace, because the growth phase and overshoot are resolved with 3× more points.

Setup
- Only the 300 original GKW runs have dt 0.4 traces (`data/flux/raw/fluxes_N.dat`, column 1). Of the dataset test sets, 10 test_id runs are among them (no test_ood), so this is a pilot with n = 10.
- Pool: the train runs among the 300. Retrieval: k = 5 nearest on γ + parameters (thesis_v6 weights), sibling exclusion on. Same 5 runs for both resolutions.
- Variants per resolution: plain t = 0 rollout, and seeded with the first 10 (dt 1.2) / 30 (dt 0.4) points of the retrieved median trace (thesis_v10). Baseline: pointwise median of the 5 traces.
- Q̄ estimate: mean over t ∈ (224, 320] (last 80 points at dt 1.2, last 240 at dt 0.4). Target `Qi_fluxavg`. Trace error compared on the common dt 1.2 grid.
- Metric: RMSE (Q̄) and mean trace RMSE, paired bootstrap (10k) and Wilcoxon dt 0.4 vs dt 1.2. With n = 10 only large effects can show.

## Result (2026-12-19): hypothesis rejected, full resolution hurts the TSFM

n = 10 test_id runs, 290 pool runs (train ∩ the 300 originals). RMSE on Q̄ and mean trace RMSE (common dt 1.2 grid); Δ = dt 0.4 − dt 1.2 (paired bootstrap p).

| method | Q̄ dt 0.4 | Q̄ dt 1.2 | Δ, p | trace dt 0.4 | trace dt 1.2 | Δ, p |
|---|--:|--:|--:|--:|--:|--:|
| median5 | 24.1 | 24.1 | 0.0 | 21.3 | 21.3 | 0.0 |
| tsfm (plain) | 169.1 | 14.2 | +154.9, < 0.001 | 56.0 | 19.7 | +36.3, < 0.001 |
| tsfm_seeded | 27.4 | 12.2 | +15.2, 0.026 | 19.5 | 17.0 | +2.5, 0.35 |

- With dt 0.4 the plain t = 0 rollout diverges (Q̄ RMSE 169); seeding contains it but it stays worse than dt 1.2.
- The every-3rd-step subsampling of the Practical Work is the better input for Chronos-2, not a loss. More points per growth phase do not help.
- Side note (n = 10, not a test of v10): on these runs the seeded dt 1.2 TSFM (12.2) is below the median5 baseline (24.1).

Hardware and run time: Apple M1 Max, MPS; 34 s wall, peak RSS 1.5 GB.
