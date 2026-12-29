# thesis_v30_gyroswin_compare: same runs, same target as the GyroSwin paper and the Practical Work

**Hypothesis (written before running, 2026-12-29):** when the t = 0 models are trained on the benchmark's own target (mean of the last 80 of the first 266 snapshots, t <= 320), their RMSE on the 6 ID / 5 OOD GyroSwin benchmark runs is well below the paper's QuaLiKiz and GPR baselines, but not below GyroSwin-1B (18.35 / 26.43).

Setup
- Test runs: the 6 ID / 5 OOD runs of the GyroSwin paper (also the Practical Work benchmark). Also the 35 / 28 test sets on the same target.
- Target: `qbar_pw` for training and scoring. C of C·Q_QL refitted on it. Train = dataset train split, runs with a trace to t = 320, siblings of the 11 runs removed.
- Candidates as in v17 without rule_boost (its k_y spectra average over the long window). Pick by sibling-grouped 5-fold train CV. TabICLv2 (residual, params+lin; the v28 variant) reported next to it.
- GyroSwin: published values, plus per-run predictions of the released checkpoints from the reproduction folder on the share (ground-truth conditioning), which allow a paired comparison.

## Result (2026-12-29): supported. Close to GyroSwin large on the benchmark, with no nonlinear input

Train n = 280 (no siblings of the 11 runs in it). Our ground truth equals the one in the GyroSwin reproduction folder on all 11 runs (checked in the script). RMSE [95% CI].

Benchmark target (`qbar_pw`, last 80 snapshots, t <= 320); CV pick gp_resid[params+lin]:

| method | old ID (6) | old OOD (5) |
|---|--:|--:|
| QuaLiKiz, paper | 89.5 | 95.2 |
| GPR on parameters, paper | 43.8 | 59.3 |
| GyroSwin, 48 sims, paper | 67.7 | 70.5 |
| GyroSwin-1B, 241 sims, paper | 18.4 | 26.4 |
| GyroSwin large, reproduction | 23.4 [12, 34] | 25.5 [4, 40] |
| constant | 46.5 | 57.8 |
| C·Q_QL | 34.7 [21, 45] | 33.2 [7, 56] |
| TabICLv2 residual, t = 0 | 33.5 [16, 48] | 29.8 [6, 47] |
| **CV pick, t = 0** | **25.4 [14, 34]** | **29.4 [7, 44]** |

Pick minus GyroSwin large (paired): ID +2.0 [-2.8, 8.7]; OOD +3.9 [1.9, 6.1], bootstrap p 0.015, Wilcoxon p 0.19 (smallest possible at n = 5 is 0.0625).

Long-window target (`Qi_fluxavg`), CV pick gp_resid[params]: old ID 14.5 vs GyroSwin large 13.8 (n.s.); old OOD 5.5 vs 20.9 (diff -15.4 [-20.4, -7.8], Wilcoxon p 0.06). GyroSwin was not trained for this window and its rollout stops at t = 320, so this is not a fair test of GyroSwin.

Benchmark target on the larger test sets: pick 15.1 / 20.5 vs C·Q_QL 19.7 / 27.1.

Limits: 6 and 5 runs. The reproduction scores 23.4 on ID, not the paper's 18.35 (cause unknown). GyroSwin OOD uses the reproduction's "ground-truth conditioning" variant (25.5, near the paper's 26.4); its other variant gives 95. Our training split (280) is larger than the paper's (241). GyroSwin predicts full 5D fields, we predict one number.

Hardware and run time: Apple M1 Max, CPU, 21 s.

## Correction (2026-12-29): the paper baselines above are the 48-run ones

The paper's appendix (arXiv 2510.07314 v5, Table 8) also trains its cheap baselines on 241 runs. That is the fair comparison for our models (280 training runs). RMSE ID / OOD, checked in the papers:

| method | input | ID | OOD |
|---|---|--:|--:|
| QL, 241 runs | linear runs | 56.7 | 56.1 |
| GPR, 241 runs | 4 parameters | 37.0 | 25.9 |
| MLP, 241 runs | 4 parameters | 49.5 | 35.0 |
| GyroSwinLinear, 241 runs | linear 5D snapshot | 42.9 | 23.4 |
| GyroFlow decode (arXiv 2607.13022, Table 1) | 4 parameters | 14.4 | 16.4 |
| GyroFlow probe | 4 parameters | 14.4 | 17.4 |
| GyroSwin large (warm start) | 5D nonlinear snapshot | 18.4 | 26.4 |
| our t = 0 pick | linear runs + 4 parameters | 25.4 | 29.4 |

- On ID the pick is ahead of the paper's cheap baselines. On OOD (5 runs) it is behind their GPR and GyroSwinLinear by point estimate, so "far better than the paper's cheap baselines" is wrong.
- GyroFlow is the strongest published model that needs no nonlinear data for a new run, and it is ahead of the pick on both splits (11 runs, large error bars).
- GyroSwin small and medium differ between paper versions: medium 37.2 / 44.2 (v1) vs 20.4 / 25.0 (v5), small 23.7 / 53.5 vs 16.4 / 16.7. The public medium checkpoint gives 36.4 / 44.9 in the group's rerun, so it matches v1, not the current version.
