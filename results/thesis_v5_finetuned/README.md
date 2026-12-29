# thesis_v5_finetuned: do the finetuned Practical Work models add value over the cheap baselines?

**Hypothesis (written before running, 2026-12-19):** the parameter-conditioned finetuned Chronos-2 models (BilinearLoRA `ft`, and in-context-finetuned `icf_shape`) predict Q̄ (`Qi_fluxavg`) with a lower RMSE than base Chronos-2, and at least one of their settings beats the best cheap baseline (kNN mean on γ, or C·Q_QL) on test_id or test_ood.

Setup
- Models: `base` = amazon/chronos-2; `ft` = outputs/chronos2-bilinear-selftrained-0 (lora_weights.pt, sha 627832948), context window 512 (the Practical Work best legit setting); `icf_shape` = outputs/chronos2-bilinear-icl-shape-0 (sha 4d824c84f298, sibling-free retrain used in few_shot_v12), window 2048. Mean decoding, shared normalization. Finetuned models get the query's four raw parameters (q, ŝ, R/L_T, R/L_n) as conditioning, which are free at t = 0.
- Leakage check: none of the 241 finetuning training runs is in the new test_id / test_ood splits.
- Settings: `80step_k0` (80 nonlinear steps, no examples), `80step_lin_gamma_k5`, `t0_lin_gamma_k5`, `t0_lin_weight_k5`, `t0_lin_qql_k5`, `t0_oracle_k5` (diagnostic). Rollouts, pool, sibling exclusion and target as thesis_v2/v3.
- References: kNN mean on γ (k = 5) from thesis_v2, C·Q_QL from thesis_v1.
- Metric: RMSE, 95% bootstrap CI (10k), paired bootstrap and Wilcoxon.

## Result (2026-12-19): finetuning helps at 80 steps, not at t = 0; nothing beats the cheap baselines

Added after the first run: `ft_w8192`, the same ft checkpoint with the base 8192 window, because at t = 0 a k = 5 stream (1330+ points) is cut to about two examples by the 512 window.

RMSE on `Qi_fluxavg` [95% bootstrap CI]. References: kNN mean on γ (k = 5) 12.8 ID / 29.2 OOD; C·Q_QL 15.5 / 30.8.

| setting | base | ft (w512) | ft_w8192 | icf_shape |
|---|--:|--:|--:|--:|
| ID 80step_k0 | 57.2 | 23.8 | 23.8 | 50.0 |
| ID 80step_lin_gamma_k5 | 24.3 | 15.8 | **14.8 [10.7, 19.2]** | 26.9 |
| ID t0_lin_gamma_k5 | **18.1 [10.9, 26.0]** | 37.2 | 26.9 | 70.6 |
| ID t0_lin_qql_k5 | 19.4 | 34.1 | 23.8 | 60.6 |
| ID t0_lin_weight_k5 | 23.2 | 35.9 | 25.3 | 62.3 |
| ID t0_oracle_k5 | 21.6 | 31.5 | 21.4 | 67.9 |
| OOD 80step_k0 | 52.7 | 31.7 | 31.7 | 50.6 |
| OOD 80step_lin_gamma_k5 | 32.9 | 28.9 | **28.0 [11.3, 41.7]** | 31.9 |
| OOD t0_lin_gamma_k5 | 37.3 | 39.0 | 33.7 | 55.9 |
| OOD t0_lin_qql_k5 | 34.0 | 41.5 | 35.5 | 60.8 |
| OOD t0_lin_weight_k5 | **32.3** | 38.4 | 33.0 | 68.1 |
| OOD t0_oracle_k5 | 13.0 | 21.1 | 15.1 | 45.6 |

- Finetuning helps with 80 nonlinear steps: ft vs base −33 (k = 0) and −9.5 (γ retrieval, boot p < 0.001) on ID; −21 and −4.8 (p 0.049) on OOD.
- At t = 0 the finetuned models are no better than base Chronos-2 (ft_w8192 vs base +2 to +9 ID, n.s. to p 0.06; icf_shape far worse). They were trained on the 80-step format.
- Base Chronos-2 at t = 0 is much better than Bolt (18.1 vs 27.9 ID with γ retrieval).
- No TSFM setting beats the kNN mean on γ: the best ones tie it (ft_w8192 80-step γ: Δ +2.1 ID, −1.2 OOD, n.s.; base t = 0 γ: Δ +5.4 ID, p 0.24). Hypothesis part 1 (finetuned beats base) holds at 80 steps only; part 2 (beats the cheap baselines) is rejected.

Hardware and run time: Apple M1 Max, MPS; base 72 s, ft 156 s, icf_shape 202 s, ft_w8192 179 s wall; 1638 model calls each; peak RSS 1.1 to 1.4 GB.

## Correction (2026-12-29, see thesis_v31_large_eval)

The `80step_lin_gamma_k5` rows used examples cut to 144 of 266 points (see thesis_v2). With whole traces (w512, median decoding, same target) the finetuned model gets 18.7 / 29.9 with γ retrieval and 17.8 / 28.1 with level retrieval. The `80step_k0` and all `t0_*` rows are unaffected. Old numbers above are kept for the record.
