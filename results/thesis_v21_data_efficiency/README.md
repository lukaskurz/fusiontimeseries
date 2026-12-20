# thesis_v21_data_efficiency: how many nonlinear training simulations are needed?

**Hypothesis (written before running, 2026-12-20):** the thesis_v17 picks (adiabatic gp_resid[params], kinetic rule_boost) need only about 30% of the train simulations to beat C·Q_QL on test_id and test_ood, because the quasilinear physics carries most of the signal; the model-free C·Q_QL needs only its one constant.

Setup
- Train fractions 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0; 10 random subsets per fraction (whole sibling groups sampled together), seeds 0 to 9. Test sets fixed.
- Models: v17 pick, boost[params+lin], gp[params+lin], C·Q_QL (C refitted on each subset). Same code paths as thesis_v17.
- Report: mean and 10th to 90th percentile of test RMSE over the 10 subsets per fraction; the smallest fraction at which the pick beats C·Q_QL in at least 9 of 10 subsets.

## Result (2026-12-20): partly supported; ~30% suffices for adiabatic and kinetic ID, kinetic OOD needs ~70%

Mean test RMSE over 10 subsets (train runs in brackets: adiabatic / kinetic).

| fraction (runs) | adiabatic ID pick / QL | adiabatic OOD pick / QL | kinetic ID pick / QL | kinetic OOD pick / QL |
|---|---|---|---|---|
| 0.05 (14 / 17) | 16.6 / 19.3 | 32.2 / 32.0 | 16.6 / 23.9 | 18.4 / 24.1 |
| 0.1 (29 / 33) | 14.1 / 17.4 | 29.8 / 31.4 | 12.8 / 14.1 | 13.9 / 11.9 |
| 0.2 (58 / 67) | 13.4 / 15.7 | 28.4 / 30.7 | 10.6 / 13.6 | 12.5 / 11.2 |
| 0.3 (87 / 100) | 13.9 / 15.8 | 24.7 / 30.8 | 9.9 / 14.0 | 10.0 / 11.9 |
| 0.5 (144 / 166) | 13.3 / 15.4 | 25.0 / 30.6 | 8.5 / 12.9 | 9.2 / 10.2 |
| 0.7 (203 / 233) | 13.0 / 15.7 | 20.0 / 30.8 | 7.1 / 12.9 | 7.8 / 10.3 |
| 1.0 (290 / 333) | 12.5 / 15.5 | 16.4 / 30.8 | 6.3 / 12.7 | 5.7 / 10.0 |

Share of subsets where the pick beats C·Q_QL: adiabatic ID ≥ 0.9 from 0.5 (0.8 at 0.2 to 0.3); adiabatic OOD 1.0 from 0.3; kinetic ID 0.9 from 0.2; kinetic OOD 1.0 only from 0.7 (0.7 at 0.3 to 0.5).

- C·Q_QL needs almost no data (one constant): its error is flat from 10% on.
- The adiabatic ID error of the pick saturates early (13 to 14 from 20% on); the OOD error keeps falling to the end (24.7 at 30% → 16.4 at 100%), so more simulations in the sparse high-R/L_T region would still help.
- Kinetic keeps improving to 100% on both sets; the ε-extrapolation (OOD) is the most data-hungry case.
- Boosting is unusable below ~30% (ID RMSE 50 to 70); the GP and the physics-based picks degrade gracefully.

Hardware and run time: Apple M1 Max, CPU; 420 s wall.
