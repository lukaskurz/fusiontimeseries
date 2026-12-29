# thesis_v32_gyroswin_full: GyroSwin on all turbulent adiabatic test runs

**Hypothesis (written before the predictions on the 48 new runs were read, 2026-12-29):** on 31 test_id + 28 test_ood runs, GyroSwin-large (1B parameters, starts from a full 5D nonlinear snapshot at t = 97) is not significantly better than the t = 0 model that only sees linear runs and four parameters.

Setup
- Released GyroSwin large and medium checkpoints, rolled out from frame 80 (t = 97.2) for 184 steps; prediction = mean of the last 80 values of the flux head (`src/fusiontimeseries/thesis/gyroswin_rollout.py`). Correct per-run parameters (the "gtcond" variant).
- Target `qbar_pw` = GyroSwin's own metric. All other methods: the per-run predictions of thesis_v31 (split scheme).
- Only turbulent runs (target >= 1): 4 stable test_id runs are left out for all methods, because GyroSwin was trained on turbulent runs only.
- None of the 59 runs is in GyroSwin's 241 training runs.
- Check: start states of 3 runs are bit-identical to the released files; large reproduces the group's saved predictions on the 11 benchmark runs within 1.5.
- The public medium checkpoint matches paper version 1 (37.2 / 44.2), not the current version 5 (20.4 / 25.0), so its result here says nothing about the current medium model.

## Result (2026-12-29): supported

RMSE [95% CI] on the benchmark target, turbulent test runs only.

| method | what it needs for a new run | ID (31) | OOD (28) | all (59) | minus GyroSwin large, all |
|---|---|--:|--:|--:|--:|
| **t = 0 pick, gp_resid[params+lin]** | linear runs + 4 parameters | 16.0 | 20.5 | **18.3 [14, 23]** | −0.2 [−2.6, 2.3], Wilcoxon 0.35 |
| **GyroSwin large (1B)** | 5D nonlinear snapshot at t = 97 | 17.7 | 19.3 | **18.5 [14, 23]** | |
| TabICLv2 residual | linear runs + 4 parameters | 19.2 | 20.6 | 19.9 [14, 25] | +1.4 [−2.1, 4.9], n.s. |
| kNN on γ | linear runs | 15.1 | 29.6 | 23.1 | +4.6 [−0.7, 10.2], n.s. |
| ft Chronos-2, no examples | 80 nonlinear steps | 22.8 | 25.0 | 23.9 | +5.4 [0.7, 10.0], 0.05 |
| ft + level (PW pool) | 80 nonlinear steps | 23.5 | 24.6 | 24.0 | +5.5 [1.0, 10.3], 0.16 |
| C·Q_QL | linear runs | 21.0 | 27.1 | 24.1 | +5.6 [1.8, 9.3], 0.02 |
| ft + shape (PW pool) | 80 nonlinear steps | 24.5 | 26.8 | 25.6 | +7.1 [3.3, 11.1], 0.002 |
| Bolt + level (PW pool) | 80 nonlinear steps | 34.4 | 23.7 | 29.8 | +11.3 [4.7, 18.3], 0.02 |
| GyroSwin medium (public checkpoint) | 5D nonlinear snapshot at t = 97 | 29.7 | 32.5 | 31.1 | +12.6 [6.7, 18.4], 2e-4 |
| constant | none | 38.8 | 48.8 | 43.8 | +25.3 |

- The pick and GyroSwin large cannot be told apart on 59 runs. The interval allows a true difference of about 2.5 either way.
- The 11 benchmark runs are harder than the other 48 for almost every method (GyroSwin large 24.6 vs 16.8, pick 27.3 vs 15.5). On those 11, GyroSwin large is ahead of the pick by 2.7 [−0.8, 6.4], n.s.
- Their errors are strongly correlated (0.83), so both fail on the same runs, and averaging them helps little (17.6). That fits the target noise of about 14.5 found in v31.

Limits: the pick was trained on 280 runs, GyroSwin on 241 of them. GyroSwin predicts the whole 5D field, the pick only one number. GyroFlow (4 parameters only, 14.4 / 16.4 on the 11 runs) is not in this table: it has not been run on the other 48 runs.

Hardware and run time: 2 Titan V on a JKU student server. Large 0.33 s per step (about 1 min per run), medium 0.10 s; about 40 min in total. The pick needs under a second per run once the linear runs exist.
