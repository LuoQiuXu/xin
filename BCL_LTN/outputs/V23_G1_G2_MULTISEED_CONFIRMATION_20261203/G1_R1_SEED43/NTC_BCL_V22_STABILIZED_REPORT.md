# NTC-BCL v2.2 Stabilized Report — cifar100n_real

- Seed: `43`
- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Logged continuation window: Epoch 101–200 (resumed from frozen Epoch 100 checkpoint).
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- Module B: PiW(raw soft support) + constrained KL + Hellinger prior calibration (lambda_h=1.0, pi_min=5.0/N, cal_T_source=raw) + alpha_pi=0.35, alpha_T=A3_soft_noJS_continuous(t)
- Module A (`a3_soft_nojs_continuous`, D_JS=OFF): Ep `20` direct p_bar init -> rho_t(`0.2`->`0.02`->`0.0`) | independent `alpha_pi=0.35` | `alpha_T` (`0.35`->`0.05`->`0.0` across Ep `100..160`, blended T frozen after Ep `160`; T_raw still updated from pi_ref and calibrated). G5 / FC-CC / CNW: OFF.
- Module v2.2 (`reconciled_cons`, gate_reliability=`r1`): starting Ep `161` (post_freeze_ema_decay=`0.996`, beta_max=`0.6`, agreement_power=`2.0`, consistency_weight=`0.15`, consistency_temperature=`1.0`).

## Zero-Intervention Observed-Label Fit Diagnostics

| Epoch | F_top20 | F_top50 | F_all_macro |
| ---: | ---: | ---: | ---: |
| 105 | 0.552578 | 0.552146 | 0.443180 |
| 110 | 0.540463 | 0.542196 | 0.439686 |
| 115 | 0.574049 | 0.571211 | 0.458603 |
| 120 | 0.588471 | 0.586144 | 0.461560 |
| 125 | 0.569897 | 0.572934 | 0.460429 |
| 130 | 0.580705 | 0.580349 | 0.457861 |
| 135 | 0.561934 | 0.573942 | 0.462692 |
| 140 | 0.589502 | 0.568989 | 0.453738 |
| 145 | 0.565252 | 0.569228 | 0.465625 |
| 150 | 0.588318 | 0.591105 | 0.469867 |
| 155 | 0.579747 | 0.592528 | 0.474770 |
| 160 | 0.594805 | 0.599128 | 0.484435 |
| 165 | 0.602874 | 0.606115 | 0.503681 |
| 170 | 0.612733 | 0.617141 | 0.506827 |
| 175 | 0.618835 | 0.618296 | 0.521666 |
| 180 | 0.611713 | 0.615777 | 0.517183 |
| 185 | 0.637332 | 0.646935 | 0.553160 |
| 190 | 0.644175 | 0.658352 | 0.557929 |
| 195 | 0.651973 | 0.662002 | 0.562892 |

## Module A A3_soft_noJS_continuous + Module B Trajectory

| Epoch | Phase | rho_t | p_bar Fro Delta | alpha_pi | alpha_T | Blended T Fro Delta | Raw T Fro Delta | pi L1 Delta | B2 L1 Delta | KKT Res | FW Gap | Floor Active | obs_Few/Many | obs_Few->Med |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 105 | cosine_decay | 0.1969 | 5.715688 | 0.35 | 0.3449 | 0.064468 | 0.100102 | 0.009438 | 0.040503 | 3.94e-12 | 5.98e-13 | 0 | 0.0614 | 0.1326 |
| 110 | cosine_decay | 0.1879 | 5.348021 | 0.35 | 0.3299 | 0.059660 | 0.108243 | 0.009167 | 0.042230 | 2.11e-15 | 1.96e-15 | 0 | 0.0612 | 0.1317 |
| 115 | cosine_decay | 0.1736 | 4.826368 | 0.35 | 0.3061 | 0.054191 | 0.091610 | 0.008608 | 0.039907 | 4.11e-15 | 4.00e-15 | 0 | 0.0612 | 0.1312 |
| 120 | cosine_decay | 0.1550 | 3.865223 | 0.35 | 0.2750 | 0.048518 | 0.080380 | 0.009615 | 0.039513 | 7.88e-15 | 3.39e-15 | 0 | 0.0613 | 0.1310 |
| 125 | cosine_decay | 0.1333 | 3.710801 | 0.35 | 0.2388 | 0.035538 | 0.064290 | 0.007175 | 0.038683 | 3.92e-12 | 9.93e-13 | 0 | 0.0615 | 0.1307 |
| 130 | cosine_decay | 0.1100 | 3.139907 | 0.35 | 0.2000 | 0.030928 | 0.069627 | 0.008018 | 0.037085 | 1.44e-15 | 1.29e-15 | 0 | 0.0622 | 0.1310 |
| 135 | cosine_decay | 0.0867 | 2.311516 | 0.35 | 0.1612 | 0.024071 | 0.050862 | 0.005855 | 0.036578 | 1.22e-15 | 1.29e-15 | 0 | 0.0628 | 0.1312 |
| 140 | cosine_decay | 0.0650 | 1.808702 | 0.35 | 0.1250 | 0.017825 | 0.036594 | 0.004638 | 0.036523 | 1.70e-14 | 4.44e-15 | 0 | 0.0630 | 0.1313 |
| 145 | cosine_decay | 0.0464 | 1.276664 | 0.35 | 0.0939 | 0.012817 | 0.025845 | 0.003794 | 0.036619 | 2.07e-14 | 6.85e-15 | 0 | 0.0634 | 0.1313 |
| 150 | cosine_decay | 0.0321 | 0.928163 | 0.35 | 0.0701 | 0.009422 | 0.021479 | 0.003106 | 0.036384 | 8.88e-16 | 7.67e-16 | 0 | 0.0636 | 0.1314 |
| 155 | cosine_decay | 0.0231 | 0.603810 | 0.35 | 0.0551 | 0.007193 | 0.012096 | 0.002226 | 0.036051 | 6.88e-15 | 6.09e-15 | 0 | 0.0637 | 0.1314 |
| 160 | cosine_decay | 0.0200 | 0.545336 | 0.35 | 0.0500 | 0.006516 | 0.011978 | 0.001952 | 0.036018 | 1.78e-15 | 2.05e-15 | 0 | 0.0638 | 0.1314 |
| 165 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.003995 | 0.001367 | 0.036014 | 9.85e-12 | 9.77e-13 | 0 | 0.0639 | 0.1314 |
| 170 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.002804 | 0.000960 | 0.036012 | 1.11e-15 | 1.15e-15 | 0 | 0.0639 | 0.1314 |
| 175 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.001974 | 0.000674 | 0.036011 | 1.85e-14 | 7.71e-15 | 0 | 0.0640 | 0.1314 |
| 180 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.001394 | 0.000474 | 0.036010 | 1.17e-14 | 6.33e-15 | 0 | 0.0640 | 0.1314 |
| 185 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000987 | 0.000334 | 0.036010 | 9.38e-12 | 8.00e-13 | 0 | 0.0640 | 0.1314 |
| 190 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000701 | 0.000235 | 0.036010 | 6.77e-15 | 3.60e-15 | 0 | 0.0640 | 0.1314 |
| 195 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000499 | 0.000166 | 0.036011 | 1.89e-15 | 2.11e-15 | 0 | 0.0640 | 0.1314 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 42.08% | 54.83% | 43.54% | 25.50% |
| ema_teacher | 42.12% | 55.00% | 43.49% | 25.50% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 160 | 63.04 / 64.66 / 56.50 / 46.95 | 20.73% | 77.09 / 78.92 / 69.60 / 59.76 | 23.76% |
| 180 | 81.53 / 82.65 / 77.71 / 65.85 | 30.60% | 79.63 / 81.16 / 73.61 / 63.41 | 27.19% |
| 200 | 82.82 / 83.88 / 79.37 / 67.07 | 32.32% | 82.75 / 83.74 / 79.47 / 68.29 | 31.88% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / calibrated / blended (Epoch 195): `0.3099` / `0.3118` / `0.3186`
- Final blended `T` MAE: `0.006541` | `T` diag MAE: `0.1499`
- Prior MAE (raw / calibrated / blended): `0.00274` / `0.00284` / `0.00284`
- Prior KL (raw / calibrated / blended): `0.09339` / `0.09693` / `0.09697` | Min blended prior: `6.48e-04`
- Final blended `T` Row-TV mean: `0.3271` | Few->Med mass (est/true): `0.1270` / `0.1454` | pi Few/Many (mass/mean ratio): `0.1072` / `0.1251`
- Post-Epoch-160 max blended `||T_t - T_{t-5}||_F`: `0.000000e+00` | max `||T_raw^(t) - T_raw^(t-5)||_F`: `3.994744e-03`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `1.5892` / `2.3755` / `3.1144` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0539` / `0.7879`
- Prototype off-diag cosine (raw input) mean / max: `0.0452` / `0.7892`
- Soft-BCL q entropy mean: `1.6578` | min denominator weight: `0.8119` | anchor pos mass: `4.2550` | instance pos min: `1.0000` | semantic pos mean: `3.2550` | final gate mean: `1.0000`
