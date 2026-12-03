# NTC-BCL v2.2 Stabilized Report — cifar100n_real

- Seed: `44`
- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Logged continuation window: Epoch 101–200 (resumed from frozen Epoch 100 checkpoint).
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- Module B: PiW(raw soft support) + constrained KL + Hellinger prior calibration (lambda_h=1.0, pi_min=5.0/N, cal_T_source=raw) + alpha_pi=0.35, alpha_T=A3_soft_noJS_continuous(t)
- Module A (`a3_soft_nojs_continuous`, D_JS=OFF): Ep `20` direct p_bar init -> rho_t(`0.2`->`0.02`->`0.0`) | independent `alpha_pi=0.35` | `alpha_T` (`0.35`->`0.05`->`0.0` across Ep `100..160`, blended T frozen after Ep `160`; T_raw still updated from pi_ref and calibrated). G5 / FC-CC / CNW: OFF.
- Module v2.2 (`reconciled_cons`, gate_reliability=`r2`): starting Ep `161` (post_freeze_ema_decay=`0.996`, beta_max=`0.6`, agreement_power=`2.0`, consistency_weight=`0.15`, consistency_temperature=`1.0`), support_scope=`kl_only`.

## Zero-Intervention Observed-Label Fit Diagnostics

| Epoch | F_top20 | F_top50 | F_all_macro |
| ---: | ---: | ---: | ---: |
| 105 | 0.540848 | 0.553722 | 0.439921 |
| 110 | 0.542381 | 0.555325 | 0.447430 |
| 115 | 0.547959 | 0.571410 | 0.460124 |
| 120 | 0.551921 | 0.567850 | 0.445831 |
| 125 | 0.554349 | 0.560446 | 0.451184 |
| 130 | 0.573628 | 0.580618 | 0.456613 |
| 135 | 0.540758 | 0.555676 | 0.446529 |
| 140 | 0.565867 | 0.578882 | 0.472726 |
| 145 | 0.570531 | 0.584620 | 0.463990 |
| 150 | 0.567225 | 0.574177 | 0.466461 |
| 155 | 0.552078 | 0.578135 | 0.462476 |
| 160 | 0.577675 | 0.589427 | 0.480182 |
| 165 | 0.583524 | 0.601350 | 0.484000 |
| 170 | 0.590994 | 0.608986 | 0.494253 |
| 175 | 0.601817 | 0.622896 | 0.505815 |
| 180 | 0.593120 | 0.623134 | 0.518208 |
| 185 | 0.608498 | 0.639718 | 0.533443 |
| 190 | 0.614039 | 0.643324 | 0.538309 |
| 195 | 0.612681 | 0.646373 | 0.541513 |

## Module A A3_soft_noJS_continuous + Module B Trajectory

| Epoch | Phase | rho_t | p_bar Fro Delta | alpha_pi | alpha_T | Blended T Fro Delta | Raw T Fro Delta | pi L1 Delta | B2 L1 Delta | KKT Res | FW Gap | Floor Active | obs_Few/Many | obs_Few->Med |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 105 | cosine_decay | 0.1969 | 5.200564 | 0.35 | 0.3449 | 0.078607 | 0.101513 | 0.011723 | 0.040965 | 9.99e-15 | 5.16e-15 | 0 | 0.0577 | 0.1439 |
| 110 | cosine_decay | 0.1879 | 5.183208 | 0.35 | 0.3299 | 0.072142 | 0.099534 | 0.011330 | 0.042538 | 1.56e-12 | 6.06e-13 | 0 | 0.0581 | 0.1429 |
| 115 | cosine_decay | 0.1736 | 4.147031 | 0.35 | 0.3061 | 0.063245 | 0.085489 | 0.010461 | 0.040322 | 5.92e-13 | 7.25e-13 | 0 | 0.0585 | 0.1417 |
| 120 | cosine_decay | 0.1550 | 4.065093 | 0.35 | 0.2750 | 0.053906 | 0.089207 | 0.008152 | 0.038589 | 1.44e-15 | 1.09e-15 | 0 | 0.0594 | 0.1407 |
| 125 | cosine_decay | 0.1333 | 3.600845 | 0.35 | 0.2388 | 0.042506 | 0.070234 | 0.007967 | 0.038165 | 2.39e-12 | 3.78e-13 | 0 | 0.0597 | 0.1397 |
| 130 | cosine_decay | 0.1100 | 3.092008 | 0.35 | 0.2000 | 0.034954 | 0.064800 | 0.007977 | 0.037890 | 1.44e-15 | 6.73e-16 | 0 | 0.0597 | 0.1388 |
| 135 | cosine_decay | 0.0867 | 2.442600 | 0.35 | 0.1612 | 0.026138 | 0.047693 | 0.005502 | 0.036763 | 1.67e-15 | 2.01e-15 | 0 | 0.0601 | 0.1385 |
| 140 | cosine_decay | 0.0650 | 1.603593 | 0.35 | 0.1250 | 0.019610 | 0.030648 | 0.004256 | 0.037040 | 1.11e-15 | 1.26e-15 | 0 | 0.0604 | 0.1383 |
| 145 | cosine_decay | 0.0464 | 1.276210 | 0.35 | 0.0939 | 0.014425 | 0.025501 | 0.003811 | 0.036797 | 1.11e-15 | 8.85e-16 | 0 | 0.0606 | 0.1381 |
| 150 | cosine_decay | 0.0321 | 0.809266 | 0.35 | 0.0701 | 0.010446 | 0.017534 | 0.003130 | 0.036573 | 7.73e-13 | 6.36e-13 | 0 | 0.0607 | 0.1381 |
| 155 | cosine_decay | 0.0231 | 0.637393 | 0.35 | 0.0551 | 0.008115 | 0.014836 | 0.002578 | 0.036420 | 8.76e-13 | 6.48e-13 | 0 | 0.0607 | 0.1380 |
| 160 | cosine_decay | 0.0200 | 0.471566 | 0.35 | 0.0500 | 0.007370 | 0.011691 | 0.002195 | 0.036405 | 9.02e-13 | 5.39e-13 | 0 | 0.0608 | 0.1379 |
| 165 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.004321 | 0.001527 | 0.036344 | 8.53e-13 | 6.29e-13 | 0 | 0.0609 | 0.1379 |
| 170 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.002946 | 0.001064 | 0.036302 | 8.11e-13 | 8.94e-13 | 0 | 0.0609 | 0.1379 |
| 175 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.002015 | 0.000741 | 0.036272 | 9.55e-15 | 3.69e-15 | 0 | 0.0609 | 0.1379 |
| 180 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.001383 | 0.000517 | 0.036252 | 1.05e-12 | 8.04e-13 | 0 | 0.0609 | 0.1379 |
| 185 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000952 | 0.000361 | 0.036238 | 1.44e-14 | 1.27e-14 | 0 | 0.0609 | 0.1379 |
| 190 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000657 | 0.000252 | 0.036228 | 1.20e-14 | 5.73e-15 | 0 | 0.0609 | 0.1379 |
| 195 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000455 | 0.000176 | 0.036222 | 8.79e-13 | 5.40e-13 | 0 | 0.0609 | 0.1379 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 41.86% | 55.17% | 43.86% | 24.00% |
| ema_teacher | 41.78% | 54.80% | 43.97% | 24.03% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 160 | 64.56 / 67.02 / 54.94 / 38.41 | 18.66% | 77.12 / 79.19 / 69.21 / 53.66 | 24.60% |
| 180 | 80.45 / 81.90 / 75.46 / 60.37 | 29.34% | 80.03 / 81.75 / 73.90 / 57.93 | 28.09% |
| 200 | 82.20 / 83.69 / 77.61 / 58.54 | 30.37% | 81.97 / 83.54 / 76.83 / 59.15 | 30.39% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / calibrated / blended (Epoch 195): `0.3166` / `0.3186` / `0.3278`
- Final blended `T` MAE: `0.006532` | `T` diag MAE: `0.1457`
- Prior MAE (raw / calibrated / blended): `0.00263` / `0.00275` / `0.00275`
- Prior KL (raw / calibrated / blended): `0.08627` / `0.09047` / `0.09045` | Min blended prior: `6.50e-04`
- Final blended `T` Row-TV mean: `0.3266` | Few->Med mass (est/true): `0.1274` / `0.1454` | pi Few/Many (mass/mean ratio): `0.1057` / `0.1234`
- Post-Epoch-160 max blended `||T_t - T_{t-5}||_F`: `0.000000e+00` | max `||T_raw^(t) - T_raw^(t-5)||_F`: `4.320663e-03`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `1.4428` / `2.3783` / `3.1585` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0596` / `0.8434`
- Prototype off-diag cosine (raw input) mean / max: `0.0465` / `0.8426`
- Soft-BCL q entropy mean: `1.6973` | min denominator weight: `1.1719` | anchor pos mass: `4.2101` | instance pos min: `1.0000` | semantic pos mean: `3.2101` | final gate mean: `1.0000`
