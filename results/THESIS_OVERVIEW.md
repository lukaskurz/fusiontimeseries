# Thesis experiments overview (as of 2026-12-29, v1 to v31)

Target: dataset Q̄ (`Qi_fluxavg`, mean ion heat flux from saturation to the end of the run, t up to ~1000). Test sets: dataset splits, adiabatic test_id 35 / test_ood 28, kinetic test_id 52 / test_ood 34. All numbers RMSE; details, CIs and tests in each folder's README.

| exp | question | main result |
|---|---|---|
| v1 ql_baseline | is C·Q_QL a strong baseline? (H3) | yes: adiabatic 15.5 / 30.8, kinetic 12.7 / 10.0; constant ~46 / 27 |
| v2 h1_retrieval | does retrieval on γ, W, Q_QL help the 80-step TSFM? (H1) | not for the TSFM (31 to 35 for every retriever, oracle 32 / 29); kNN mean on γ 12.0 ID beats context retrievers (p 0.03) |
| v3 h2_t0 | t = 0 TSFM vs 80-step TSFM (H2) | holds on ID (Bolt 24 to 28 vs 31 to 34), not on OOD (40 to 45 vs 33 to 35); oracle t = 0 13.1 OOD |
| v4 anchor | does the TSFM add anything beyond a level hint? | no: anchored TSFM never beats the level alone (+3 to +12 ID) |
| v5 finetuned | do the Practical Work finetuned models help? | at 80 steps yes (ft 14.8 / 28.0 vs base 24.3 / 32.9); at t = 0 no; base Chronos-2 t = 0 18.1 ID |
| v6 retrieval | better OOD retrieval | kNN on γ + parameters 24.1 OOD (post hoc, p 0.049); TSFM with that level ties it (23.6) |
| v7 regressors | learned regressors on cheap features | GP on 4 parameters 14.1 adiabatic OOD; boosting on params + lin 8.3 / 5.6 kinetic (best-of-9 on test, optimistic) |
| v8 regressor_retrieval | t = 0 TSFM with examples at a regressor's level | kinetic: corrects the weak CV-picked GP (14.5 / 14.7 vs 16.7 / 25.9, sig.); ties strong boosting (7.7 / 7.0 vs 8.3 / 5.6); adiabatic worse |
| v9 trajectory | whole-trace forecast from t = 0 | TSFM worse than the pointwise mean / median of the 5 retrieved traces on every score; no growth-phase restart |
| v10 seeded | seed the t = 0 TSFM with the median trace start | onset fixed, trace and Q̄ now tie median5 (all n.s.) |
| v11 uncertainty | calibrated Q̄ intervals | TSFM badly overconfident (80% coverage 0.11 to 0.17); quantile boosting best on kinetic, GP on adiabatic OOD |
| v12 stacking | does the TSFM add information in an ensemble? | NNLS stack on train out-of-fold gives the TSFM weight 0 (both kinds) |
| v13 fullres | 800-step dt 0.4 vs dt 1.2 (pilot, n = 10) | full resolution hurts: plain rollout diverges (169 vs 14), seeded 27 vs 12 |
| v14 error_analysis | what makes the test sets hard? | adiabatic OOD = sparse interior with high R/L_T, not extrapolation; kinetic OOD = ε extrapolation (0.19 to 0.30); errors do not grow with distance to train |
| v31 large_eval | benchmark target on 35 / 28 runs, on all 343 runs (CV) and on held-out regions, incl. the exact Practical Work methods | t = 0 pick 15.1 / 20.5 vs best Practical Work method overall (ft, no examples) 21.5 / 25.0, C·Q_QL 19.7 / 27.1; CV 17.0 vs C·Q_QL 21.3; held-out regions 22.5 vs 22.7, TabICLv2 best there (19.7). **Corrects v2, v3, v5** (examples were cut short) |
| v30 gyroswin_compare | t = 0 models on the GyroSwin benchmark's own 6 / 5 runs and target | pick 25.4 / 29.4 vs GyroSwin large reproduction 23.4 / 25.5 (paper 18.4 / 26.4), C·Q_QL 34.7 / 33.2, paper GPR 43.8 / 59.3 with 48 runs but 37.0 / 25.9 with 241 runs; GyroFlow (4 parameters only) 14.4 / 16.4 |
| v29 multifidelity | AR1 / NARGP GPs with Q_QL as low fidelity, per-run noise | no gain: fitted ρ ≈ 0.92 to 0.96, so the v17 GP-on-correction already is the AR1 model; per-run noise (2 to 4%) changes nothing |
| v28 tabicl | TabICLv2 (open tabular foundation model), no training | level with the v17 picks (resid variant 12.3 / 20.9 / 7.4 / 4.1; all n.s. by bootstrap), beats C·Q_QL on all four sets; 80% intervals cover 0.77 to 0.88 |
| v27 pysr | symbolic formula for log(Q̄ / C·Q_QL) | score-chosen formulas beat C·Q_QL by 2 to 3 on ID (13.1 / 9.8) but not the v17 picks; ≤ 10-term formulas barely help; recurring terms −log Q_QL, ŝ·R/L_n, T_e/T_i |
| v26 nnsat | per-k_y rule in NN-SAT3 form (potential target, γ_max / k_y,max normalization) | worse than v16 everywhere (adiabatic 22.5 / 31.7, kinetic 8.9 / 10.6 at best); normalization drops the absolute drive |
| v25 ql_rules | literature QL rules with ≤ 3 constants (max, SAT3 peak, zonal cap, threshold, scaling law) | none clearly beats C·Q_QL (best −1.3 adiabatic ID, n.s.); H3 baseline was fair; v17 picks still far ahead on OOD and kinetic |
| v24 transfer | one per-k_y rule for adiabatic + kinetic | joint rule ties in-domain rules (6.0 / 7.1 kinetic, 19.5 / 30.5 adiabatic); zero-shot transfer fails (×3 error) |
| v23 saturation_time | predict t_sat from linear data | log t_sat ≈ 4.5 − 0.35 log γ_max beats the median on 3 of 4 sets; learned models do not beat it; errors stay a factor 1.4 to 2 |
| v22 conformal | calibrated intervals for the v17 pick | split-conformal 80% / 90% intervals cover 0.69 to 0.97 on all four sets, OOD included |
| v21 data_efficiency | test error vs number of training simulations | v17 pick beats C·Q_QL reliably from ~30% (≈ 90 runs) except kinetic OOD (~70%); adiabatic OOD still improving at 100% |
| v20 tabpfn | tabular foundation model on linear features | not run: weights need a one-time license acceptance by Lukas (priorlabs.ai) |
| v19 ft_level | v18 finetuned model with examples at the v17 regressor level | ties the regressor (14.6 / 16.6 vs 12.5 / 16.4, n.s.); base Chronos-2 here 23.8 / 20.7 |
| v18 t0_finetune | Chronos-2 BilinearLoRA finetuned on the t = 0 task (28 min) | best TSFM trace so far (25.8 / 17.2 vs median5 27.1 / 18.1); Q̄ ties median5 (18.2 / 28.2), far from v17 (12.5 / 16.4) |
| v17 honest_pick | one model per dataset picked by sibling-grouped train CV | **headline: adiabatic 12.5 / 16.4 (GP on the C·Q_QL correction), kinetic 6.3 / 5.7 (per-k_y rule)**, vs C·Q_QL 15.5 / 30.8 and 12.7 / 10.0; within 1 to 2 of best-on-test |
| v16 ky_rule | learned per-k_y saturation rule, summed | kinetic ID 6.3 (best so far, Wilcoxon p 0.048), kinetic OOD ties 5.6; adiabatic worse (20.3 / 30.5); gives the k_y spectrum (share error 0.13 to 0.21) |
| v15 physics_residual | learn the correction to C·Q_QL instead of Q̄ | helps the GP on kinetic ID (−2.1 / −6.3, p < 0.03); no gain on adiabatic OOD; rescues weak models, not the best one |
| v32 gyroswin_full | GyroSwin large and medium on 59 turbulent test runs (31 / 28), benchmark target | pick 18.3 = GyroSwin large 18.5 (diff −0.2 [−2.6, 2.3]); C·Q_QL 24.1, best 80-step setup 23.5 to 24.0, GyroSwin medium (public) 31.1 |
| v33 gyroflow | public GyroFlow (4 parameters only) on the same 59 runs, plus a leakage check | GyroFlow 19.1, pick 18.3, GyroSwin large 18.5: no measurable difference. GyroFlow 10.2 on the 6 old ID runs (4 of them in its validation list) but 22.1 on the 25 newer ones; best on OOD (17.7) |
| v34 guided_curve | fix the predicted Q̄ as end level, then fill in the flux curve; growth-rate inputs for Q̄ | scaled curves of 3 similar runs: median-curve RMSE 26.4 to 23.4 (p 0.004), truth inside their range 48% (expected 50%); finetuned Chronos-2 with fixed end is smoother (22.0) but misses the overshoot; largest / summed γ as inputs: no gain (18.4 vs 18.3) |

Honest headline (v17, picked on train only, t = 0, no nonlinear data): adiabatic test_id 12.5, test_ood 16.4; kinetic test_id 6.3, test_ood 5.7.

Correction (2026-12-29): the 80-step TSFM numbers in v2 and v5 (and the 80-step reference in v3) used in-context examples cut to t = 173. See v31 and the correction notes in those READMEs.

Reading so far
1. Cheap linear-run information (γ(k_y), W(k_y), Q_QL) plus the four operating parameters is enough to predict Q̄ well from t = 0. The 80 nonlinear steps are not needed.
2. Simple predictors on those features (kNN, GP, boosting) match or beat every TSFM setting tried. The TSFM is only strong with oracle-level examples.
3. The one positive TSFM signal: on kinetic data it corrects a weak regressor's large errors (v8), and it does not destroy a strong regressor's estimate.

Not yet done: GyroSwin on the 35 / 28 test sets (the repro folder on the share only covers the 6 / 5 benchmark runs; those are compared in v30).
