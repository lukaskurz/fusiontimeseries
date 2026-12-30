# thesis_v33_gyroflow: GyroFlow on the 59 turbulent adiabatic test runs

**Hypothesis (written before running, 2026-12-30):** on the 59 test runs of thesis_v32, GyroFlow (four parameters only) is not significantly better than the t = 0 pick (linear runs + four parameters), and its lead on the 11 benchmark runs shrinks on the other 48.

Setup
- Public code (ml-jku/neural-gyrokinetics, commit 9c32ddb) and paper weights (HF gerkone/gyroflow-tmp, autoencoder epoch 400, flow epoch 120), sampled as published: 128 samples per run, 15 Euler steps, prediction = mean heat flux of the decoded samples (the "decode" variant).
- Scored on the same target as thesis_v32 (`qbar_pw`, last 80 of 266 snapshots). The authors' script scores against the mean from snapshot 80 on; that number is only used to check the setup (their README expects 19.0 on the 31 ID runs and about 14 on ood_iteration_0-4).
- Same runs, statistics and other methods as thesis_v32.

Leakage check (paper, code, released configs; done before the run)
- Training list: iteration_0-299 without 8, 13, 65, 66, 100, 115, 131, 148, 200, 235, 262, filtered to turbulent runs. None of the 59 test runs is in it. The four stable test_id runs (5, 31, 35, 83) are on the list, but the filter (flux >= 1) removes them, and they are not scored here.
- No near-duplicates: the closest parameter pair between a test run and a training run differs by 0.08 standard deviations (235 and 133), and no test trace equals a training trace.
- **Model selection used test runs.** The flow model's validation list is 8, 115, 135, 148, 232, 262, and the code keeps the checkpoint with the lowest heat-flux RMSE on it. Four of these are benchmark ID runs. 135 and 232 are also on the training list; the released file names for 131 and 235 were once 135 and 232, so the list may mean all six ID runs. The autoencoder used 13, 100, 200, as the paper says.
- So results are also given without the six old ID runs (53 runs).

## Result (2026-12-30): supported

RMSE [95% CI], turbulent test runs, benchmark target (last 80 of 266 snapshots).

| method | what it needs for a new run | ID (31) | OOD (28) | all (59) | without old ID (53) |
|---|---|--:|--:|--:|--:|
| t = 0 pick, gp_resid[params+lin] | linear runs + 4 parameters | 16.0 | 20.5 | **18.3 [14, 23]** | 17.3 |
| GyroSwin large | 5D nonlinear snapshot | 17.7 | 19.3 | 18.5 [14, 23] | 17.8 |
| **GyroFlow** | 4 parameters | 20.3 | **17.7** | 19.1 [15, 23] | 19.9 |
| TabICLv2 residual | linear runs + 4 parameters | 19.2 | 20.6 | 19.9 [14, 25] | 17.7 |
| C·Q_QL | linear runs | 21.0 | 27.1 | 24.1 [19, 29] | 22.5 |

- GyroFlow minus pick, all 59: +0.9 [−3.5, 5.0], Wilcoxon 0.41. No measurable difference. The same against GyroSwin large (+0.6 [−3.8, 4.6]).
- Second view, the authors' own reference (mean from snapshot 80 on, which fits what GyroFlow was trained to sample): GyroFlow 18.4 ID / 10.4 OOD / 15.1 all, pick 12.2 / 13.3 / 12.7, GyroSwin large 14.8 / 13.0 / 14.0, C·Q_QL 16.7 / 21.1 / 18.9. The pick is better on ID (difference 6.2 [1.3, 10.3], Wilcoxon 0.02); all 59 and OOD are not significant.
- **The benchmark lead does not carry over.** On the six old ID runs GyroFlow gets 10.2 (pick 25.4), on the 25 newer ID runs 22.1 (pick 12.8; difference 9.3 [4.2, 13.6], Wilcoxon 0.006). It overpredicts the newer runs by 17 on average, mostly those with lower flux (+25 in the lowest third, +5 in the highest).
- Is that the model-selection leak? It fits, but it is not proof. GyroFlow's advantage over the pick on exactly those six runs is unlikely by chance on the benchmark target (permutation p = 0.001) but borderline on the authors' reference (p = 0.05; 0.22 against GyroSwin large). This check was made after seeing the results.
- GyroFlow is the strongest method on OOD by point estimate, and it is clearly better there than C·Q_QL (9.3 [3.7, 15.5]).
- Averaging GyroFlow and the pick gives 17.0 (error correlation 0.76), GyroFlow and GyroSwin large 16.7 (0.63).

Checks
- Authors' reference on the 31 ID runs: 18.4 here, 19.0 in their README. On ood_iteration_0-4: 17.9 here, "about 14" in the README, 16.4 in the paper. The ID match is good; the OOD gap (5 runs) is not explained.
- 20 runs were also computed on an M1 Max: RMS difference 4.8, in line with the sampling error of 128 samples (median 2.7 per mean; z-scores mean 0.45, SD 1.17).

Limits: pick trained on 280 runs, GyroFlow on 241 of them. GyroFlow generates full 5D states, the pick one number. The weights are marked as temporary by the authors.

Hardware and run time: 4 Titan X (Pascal) on a JKU student server, 128 samples per run, about 35 min in total (the flux integral runs on the CPU and was the bottleneck).
