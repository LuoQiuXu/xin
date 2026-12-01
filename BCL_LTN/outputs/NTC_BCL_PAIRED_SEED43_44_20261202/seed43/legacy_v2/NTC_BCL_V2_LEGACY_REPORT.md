# NTC-BCL v2 Legacy Report — cifar100n_real

- Seed: `43`
- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- EM mode=legacy_v2 (`bc222c34`): PiW OFF | prior calibration OFF (`not_applied_legacy_v2`) | alpha=0.35
- Module A OFF | G5 OFF

## Zero-Intervention Observed-Label Fit Diagnostics

| Epoch | F_top20 | F_top50 | F_all_macro |
| ---: | ---: | ---: | ---: |
| 20 | 0.356241 | 0.328992 | 0.243530 |
| 25 | 0.389468 | 0.352857 | 0.262934 |
| 30 | 0.453502 | 0.429090 | 0.318839 |
| 35 | 0.488653 | 0.474826 | 0.352605 |
| 40 | 0.502553 | 0.469602 | 0.359746 |
| 45 | 0.501105 | 0.492329 | 0.369435 |
| 50 | 0.531939 | 0.500882 | 0.395088 |
| 55 | 0.563639 | 0.533406 | 0.396489 |
| 60 | 0.546609 | 0.539681 | 0.415741 |
| 65 | 0.538920 | 0.529455 | 0.414902 |
| 70 | 0.553481 | 0.542377 | 0.424148 |
| 75 | 0.550903 | 0.554138 | 0.427996 |
| 80 | 0.567227 | 0.536243 | 0.413065 |
| 85 | 0.550979 | 0.551399 | 0.425751 |
| 90 | 0.526181 | 0.527372 | 0.412060 |
| 95 | 0.591859 | 0.557119 | 0.424584 |
| 100 | 0.573511 | 0.566579 | 0.443673 |
| 105 | 0.578370 | 0.558606 | 0.433421 |
| 110 | 0.581287 | 0.579534 | 0.456396 |
| 115 | 0.567662 | 0.545837 | 0.408002 |
| 120 | 0.570182 | 0.565019 | 0.450650 |
| 125 | 0.585013 | 0.580389 | 0.458949 |
| 130 | 0.560027 | 0.562163 | 0.440176 |
| 135 | 0.586303 | 0.593814 | 0.479938 |
| 140 | 0.607615 | 0.598226 | 0.471360 |
| 145 | 0.602794 | 0.597077 | 0.464146 |
| 150 | 0.605359 | 0.594422 | 0.476516 |
| 155 | 0.583304 | 0.588190 | 0.463035 |
| 160 | 0.586724 | 0.585738 | 0.467669 |
| 165 | 0.611834 | 0.618786 | 0.507762 |
| 170 | 0.646163 | 0.649535 | 0.527239 |
| 175 | 0.654046 | 0.662780 | 0.549310 |
| 180 | 0.661485 | 0.673188 | 0.561873 |
| 185 | 0.674781 | 0.684559 | 0.571200 |
| 190 | 0.680738 | 0.685440 | 0.575905 |
| 195 | 0.680237 | 0.686907 | 0.578987 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 41.84% | 53.11% | 44.43% | 25.67% |
| ema_teacher | 41.97% | 53.17% | 44.60% | 25.83% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 40 | 48.97 / 51.60 / 36.95 / 31.71 | 13.58% | 60.37 / 62.52 / 50.93 / 43.90 | 17.20% |
| 100 | 54.66 / 56.44 / 47.12 / 39.02 | 14.33% | 71.91 / 73.65 / 65.98 / 47.56 | 22.32% |
| 160 | 55.81 / 56.55 / 54.84 / 35.98 | 17.89% | 74.11 / 75.60 / 68.82 / 54.88 | 23.09% |
| 180 | 82.56 / 83.78 / 77.71 / 70.12 | 32.16% | 81.84 / 82.89 / 77.52 / 71.95 | 32.06% |
| 200 | 83.11 / 83.97 / 80.06 / 71.95 | 33.93% | 82.88 / 83.69 / 79.96 / 72.56 | 33.73% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / blended (Epoch 195, prior calibration OFF): `0.2709` / `0.2767`
- Final blended `T` MAE: `0.006687` | `T` diag MAE: `0.1687`
- Prior MAE (raw / blended): `0.00351` / `0.00351`
- Prior KL (raw / blended): `0.13462` / `0.13350` | Min blended prior: `1.53e-04`
- Final blended `T` Row-TV mean: `0.3343` | Few->Med mass (est/true): `0.1463` / `0.1454` | pi Few/Many (mass/mean ratio): `0.1595` / `0.1861`
- Post-Epoch-160 max blended `||T_t - T_{t-5}||_F`: `2.253946e-01` | max `||T_raw^(t) - T_raw^(t-5)||_F`: `8.858418e-01`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `1.1741` / `2.4279` / `3.1600` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0529` / `0.8629`
- Prototype off-diag cosine (raw input) mean / max: `0.0469` / `0.8566`
- Soft-BCL q entropy mean: `1.7159` | min denominator weight: `0.9213` | anchor pos mass: `3.8159` | instance pos min: `1.0000` | semantic pos mean: `2.8159` | final gate mean: `1.0000`
