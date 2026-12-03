# NTC-BCL v2.2 Stabilized Report — cifar100n_real

- Seed: `42`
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
| 105 | 0.565221 | 0.555120 | 0.439624 |
| 110 | 0.586171 | 0.573415 | 0.450617 |
| 115 | 0.572718 | 0.574963 | 0.464149 |
| 120 | 0.561668 | 0.573662 | 0.450835 |
| 125 | 0.564053 | 0.573827 | 0.453825 |
| 130 | 0.560810 | 0.578223 | 0.461386 |
| 135 | 0.585753 | 0.585676 | 0.457892 |
| 140 | 0.578538 | 0.591610 | 0.469693 |
| 145 | 0.589086 | 0.591165 | 0.469410 |
| 150 | 0.609336 | 0.601757 | 0.468619 |
| 155 | 0.581842 | 0.589587 | 0.477915 |
| 160 | 0.581533 | 0.605851 | 0.490037 |
| 165 | 0.593908 | 0.607032 | 0.499638 |
| 170 | 0.605344 | 0.611787 | 0.503868 |
| 175 | 0.605643 | 0.615561 | 0.502174 |
| 180 | 0.613870 | 0.628123 | 0.522848 |
| 185 | 0.633532 | 0.647425 | 0.539254 |
| 190 | 0.633182 | 0.655548 | 0.545123 |
| 195 | 0.638518 | 0.663289 | 0.548661 |

## Module A A3_soft_noJS_continuous + Module B Trajectory

| Epoch | Phase | rho_t | p_bar Fro Delta | alpha_pi | alpha_T | Blended T Fro Delta | Raw T Fro Delta | pi L1 Delta | B2 L1 Delta | KKT Res | FW Gap | Floor Active | obs_Few/Many | obs_Few->Med |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 105 | cosine_decay | 0.1969 | 6.125350 | 0.35 | 0.3449 | 0.080679 | 0.134896 | 0.011185 | 0.040411 | 5.96e-13 | 4.45e-13 | 0 | 0.0625 | 0.1361 |
| 110 | cosine_decay | 0.1879 | 5.186507 | 0.35 | 0.3299 | 0.071966 | 0.116104 | 0.010352 | 0.038143 | 6.47e-13 | 7.30e-13 | 0 | 0.0629 | 0.1356 |
| 115 | cosine_decay | 0.1736 | 4.813688 | 0.35 | 0.3061 | 0.059213 | 0.094334 | 0.008576 | 0.036686 | 1.33e-15 | 8.44e-16 | 0 | 0.0628 | 0.1358 |
| 120 | cosine_decay | 0.1550 | 4.304433 | 0.35 | 0.2750 | 0.051347 | 0.083519 | 0.008316 | 0.036287 | 8.41e-13 | 9.44e-13 | 0 | 0.0636 | 0.1353 |
| 125 | cosine_decay | 0.1333 | 3.848398 | 0.35 | 0.2388 | 0.038637 | 0.074256 | 0.006880 | 0.034661 | 7.81e-13 | 8.50e-13 | 0 | 0.0637 | 0.1350 |
| 130 | cosine_decay | 0.1100 | 2.900397 | 0.35 | 0.2000 | 0.030074 | 0.058831 | 0.006097 | 0.034958 | 9.69e-13 | 4.60e-13 | 0 | 0.0640 | 0.1349 |
| 135 | cosine_decay | 0.0867 | 2.229183 | 0.35 | 0.1612 | 0.021666 | 0.049613 | 0.005060 | 0.034229 | 2.04e-12 | 3.94e-13 | 0 | 0.0641 | 0.1352 |
| 140 | cosine_decay | 0.0650 | 1.597484 | 0.35 | 0.1250 | 0.016767 | 0.032421 | 0.003954 | 0.033558 | 2.22e-15 | 2.71e-15 | 0 | 0.0643 | 0.1354 |
| 145 | cosine_decay | 0.0464 | 1.162682 | 0.35 | 0.0939 | 0.012474 | 0.024305 | 0.003608 | 0.033567 | 3.48e-12 | 5.08e-13 | 0 | 0.0644 | 0.1356 |
| 150 | cosine_decay | 0.0321 | 0.855102 | 0.35 | 0.0701 | 0.008956 | 0.019107 | 0.002817 | 0.033393 | 4.03e-12 | 5.97e-13 | 0 | 0.0644 | 0.1356 |
| 155 | cosine_decay | 0.0231 | 0.674101 | 0.35 | 0.0551 | 0.006925 | 0.016615 | 0.001990 | 0.033156 | 5.17e-12 | 6.84e-13 | 0 | 0.0643 | 0.1357 |
| 160 | cosine_decay | 0.0200 | 0.530578 | 0.35 | 0.0500 | 0.006205 | 0.011326 | 0.001546 | 0.033087 | 4.88e-15 | 4.48e-15 | 0 | 0.0643 | 0.1357 |
| 165 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.003213 | 0.001072 | 0.033075 | 6.21e-12 | 7.85e-13 | 0 | 0.0642 | 0.1357 |
| 170 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.002235 | 0.000744 | 0.033067 | 5.88e-15 | 3.00e-15 | 0 | 0.0641 | 0.1357 |
| 175 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.001558 | 0.000517 | 0.033062 | 9.99e-16 | 1.01e-15 | 0 | 0.0641 | 0.1357 |
| 180 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.001088 | 0.000360 | 0.033058 | 6.77e-12 | 8.48e-13 | 0 | 0.0641 | 0.1357 |
| 185 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000762 | 0.000250 | 0.033055 | 5.58e-12 | 6.95e-13 | 0 | 0.0641 | 0.1357 |
| 190 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000534 | 0.000175 | 0.033053 | 4.28e-12 | 5.50e-13 | 0 | 0.0641 | 0.1357 |
| 195 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000376 | 0.000122 | 0.033051 | 7.39e-12 | 9.38e-13 | 0 | 0.0641 | 0.1357 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 42.50% | 54.63% | 43.31% | 27.40% |
| ema_teacher | 42.71% | 55.00% | 43.06% | 27.97% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 160 | 64.20 / 67.11 / 51.32 / 42.68 | 17.81% | 79.08 / 80.90 / 72.73 / 54.88 | 24.04% |
| 180 | 81.89 / 83.41 / 76.25 / 63.41 | 29.47% | 80.36 / 82.11 / 73.22 / 63.41 | 27.58% |
| 200 | 83.12 / 84.60 / 77.61 / 65.85 | 31.60% | 82.72 / 84.23 / 77.03 / 65.24 | 30.91% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / calibrated / blended (Epoch 195): `0.3105` / `0.3121` / `0.3196`
- Final blended `T` MAE: `0.006557` | `T` diag MAE: `0.1507`
- Prior MAE (raw / calibrated / blended): `0.00276` / `0.00284` / `0.00284`
- Prior KL (raw / calibrated / blended): `0.08384` / `0.08774` / `0.08776` | Min blended prior: `8.02e-04`
- Final blended `T` Row-TV mean: `0.3279` | Few->Med mass (est/true): `0.1260` / `0.1454` | pi Few/Many (mass/mean ratio): `0.1082` / `0.1263`
- Post-Epoch-160 max blended `||T_t - T_{t-5}||_F`: `0.000000e+00` | max `||T_raw^(t) - T_raw^(t-5)||_F`: `3.212731e-03`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `1.4421` / `2.3497` / `3.1051` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0453` / `0.8354`
- Prototype off-diag cosine (raw input) mean / max: `0.0412` / `0.8336`
- Soft-BCL q entropy mean: `1.6347` | min denominator weight: `1.2317` | anchor pos mass: `4.2283` | instance pos min: `1.0000` | semantic pos mean: `3.2283` | final gate mean: `1.0000`
