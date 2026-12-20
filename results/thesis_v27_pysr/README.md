# thesis_v27_pysr: a readable formula for the correction to C·Q_QL

**Hypothesis (written before running, 2026-12-20):** symbolic regression (PySR) finds a formula f of ≤ 10 complexity for log(Q̄ / C·Q_QL) from the parameters and spectral summaries such that Q̄ ≈ C·Q_QL·exp(f) has a test RMSE inside the 95% bootstrap CI of the thesis_v17 pick (adiabatic 12.5 [10.3, 14.5] / 16.4 [8.4, 23.5]; kinetic 6.3 [4.4, 8.1] / 5.7 [3.3, 7.8]).

Setup
- Rows: train runs with Q̄ > 1 and Q_QL > 0. Target log(Q̄ / C·Q_QL), C as thesis_v1.
- Inputs (≤ 9): q, ŝ, R/L_Ti, R/L_n, log γ_max, k_y at the γ/k_y peak, the γ-weighted k_y width of the spectrum, log Q_QL; kinetic adds R/L_Te, T_e/T_i, ε (β and collisionality left out to keep the search small).
- PySR 2.x: operators + − × ÷, unary exp, log, square; maxsize 25; 25-minute limit per dataset; seed 0, deterministic, single thread.
- Choice of formula: PySR's default "best" (accuracy–complexity score) on train; also the most accurate formula with complexity ≤ 10. Test prediction C·Q_QL·exp(f); stable runs (Q_QL = 0) → 0.
- Metric: test RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon vs C·Q_QL and vs the v17 pick.

## Result (2026-12-20): hypothesis rejected; formulas improve on C·Q_QL a little but do not reach the learned models

Fit rows: adiabatic 252, kinetic 168; 25 min of search each.

| RMSE on Q̄ | C·Q_QL | PySR "best" (score) | best with complexity ≤ 10 | v17 pick [95% CI] |
|---|--:|--:|--:|--:|
| adiabatic test_id | 15.5 | **13.1** (c 17; −2.4, Wilcoxon p 0.02) | 16.6 | 12.5 [10.3, 14.5] |
| adiabatic test_ood | 30.8 | 28.9 (−1.9, n.s.) | 29.6 | 16.4 [8.4, 23.5] |
| kinetic test_id | 12.7 | **9.8** (c 14; −2.9, p 0.02 / 0.03) | 12.9 | 6.3 [4.4, 8.1] |
| kinetic test_ood | 10.0 | 8.6 (−1.4, n.s.) | 9.4 | 5.7 [3.3, 7.8] |

Chosen formulas (f = log(Q̄ / C·Q_QL); L = log Q_QL, G = log γ_max):
- adiabatic best (c 17): f = 0.343·(log q + 1.976 − ŝ·R/L_n / (L² − G) − L)
- adiabatic ≤ 10 (c 10): f = 0.070·(G² − ŝ·R/L_n / L)
- kinetic best (c 14): f = T_e/T_i·e^(−R/L_n) − width_k_y − L·(k_y,peak − 0.102·L)
- kinetic ≤ 10 (c 9): f = 0.130·G·(R/L_n + G·T_e/T_i)

- Only the score-chosen adiabatic formula lands inside the v17 CI, and only on test_id. No formula of complexity ≤ 10 does on any set. On OOD the formulas gain at most 2 over C·Q_QL, the v17 picks 14 (adiabatic).
- Recurring ingredients: a −L term (the correction shrinks where Q_QL is large, matching the sub-linear exponents of thesis_v25), ŝ·R/L_n (density gradient and shear reduce the flux relative to Q_QL), and on kinetic T_e/T_i and the k_y peak position.
- Some longer kinetic formulas on the Pareto front score 5 to 7 on test (complexity 12, 18, 21), but picking them would mean choosing on test, so they are not reported as results.

Hardware and run time: Apple M1 Max, CPU, single thread (deterministic); 50 min wall (25 min search per dataset); PySR 2.7.3 with Julia installed by juliacall.
