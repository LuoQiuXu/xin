# NTC-BCL v2 Legacy Report — cifar100n_real

- Seed: `44`
- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- EM mode=legacy_v2 (`bc222c34`): PiW OFF | prior calibration OFF (`not_applied_legacy_v2`) | alpha=0.35
- Module A OFF | G5 OFF

## Zero-Intervention Observed-Label Fit Diagnostics

| Epoch | F_top20 | F_top50 | F_all_macro |
| ---: | ---: | ---: | ---: |
| 20 | 0.240615 | 0.228268 | 0.176459 |
| 25 | 0.320550 | 0.298530 | 0.223026 |
| 30 | 0.417247 | 0.387216 | 0.281344 |
| 35 | 0.437195 | 0.419317 | 0.314578 |
| 40 | 0.472024 | 0.452512 | 0.328241 |
| 45 | 0.442028 | 0.431682 | 0.322931 |
| 50 | 0.470844 | 0.467718 | 0.357981 |
| 55 | 0.502699 | 0.491490 | 0.378340 |
| 60 | 0.519085 | 0.505170 | 0.384387 |
| 65 | 0.521003 | 0.518870 | 0.398592 |
| 70 | 0.534976 | 0.525878 | 0.402474 |
| 75 | 0.542490 | 0.548089 | 0.414947 |
| 80 | 0.533406 | 0.532254 | 0.408526 |
| 85 | 0.547056 | 0.545998 | 0.422938 |
| 90 | 0.583468 | 0.558124 | 0.437833 |
| 95 | 0.552687 | 0.550204 | 0.433503 |
| 100 | 0.549703 | 0.552790 | 0.431476 |
| 105 | 0.571902 | 0.560414 | 0.446682 |
| 110 | 0.576219 | 0.577617 | 0.460374 |
| 115 | 0.578616 | 0.570788 | 0.455583 |
| 120 | 0.560448 | 0.566959 | 0.450910 |
| 125 | 0.582618 | 0.581720 | 0.460822 |
| 130 | 0.581453 | 0.571773 | 0.452901 |
| 135 | 0.575869 | 0.590263 | 0.469952 |
| 140 | 0.579568 | 0.579382 | 0.463870 |
| 145 | 0.589175 | 0.590227 | 0.463823 |
| 150 | 0.591615 | 0.603867 | 0.470883 |
| 155 | 0.585018 | 0.582045 | 0.464294 |
| 160 | 0.585003 | 0.601506 | 0.477235 |
| 165 | 0.612110 | 0.623850 | 0.508061 |
| 170 | 0.630531 | 0.640319 | 0.526122 |
| 175 | 0.643981 | 0.656634 | 0.540802 |
| 180 | 0.659282 | 0.664694 | 0.555104 |
| 185 | 0.657885 | 0.675362 | 0.563517 |
| 190 | 0.658864 | 0.676662 | 0.568304 |
| 195 | 0.654166 | 0.680838 | 0.565172 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 41.68% | 53.86% | 43.97% | 24.80% |
| ema_teacher | 41.53% | 53.97% | 43.86% | 24.30% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 40 | 44.94 / 46.56 / 38.61 / 27.44 | 12.66% | 54.85 / 56.72 / 47.41 / 35.37 | 15.12% |
| 100 | 49.20 / 48.96 / 52.69 / 35.98 | 16.02% | 71.19 / 73.41 / 61.88 / 51.22 | 20.35% |
| 160 | 58.30 / 59.78 / 52.88 / 40.24 | 16.89% | 74.21 / 75.56 / 69.89 / 53.66 | 23.94% |
| 180 | 80.99 / 82.16 / 76.83 / 65.85 | 30.65% | 82.10 / 83.12 / 79.18 / 64.63 | 31.11% |
| 200 | 82.69 / 83.61 / 80.55 / 64.02 | 33.11% | 82.87 / 83.85 / 80.45 / 63.41 | 33.06% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / blended (Epoch 195, prior calibration OFF): `0.2705` / `0.2767`
- Final blended `T` MAE: `0.006616` | `T` diag MAE: `0.1645`
- Prior MAE (raw / blended): `0.00338` / `0.00338`
- Prior KL (raw / blended): `0.12443` / `0.12283` | Min blended prior: `1.21e-04`
- Final blended `T` Row-TV mean: `0.3308` | Few->Med mass (est/true): `0.1406` / `0.1454` | pi Few/Many (mass/mean ratio): `0.1525` / `0.1779`
- Post-Epoch-160 max blended `||T_t - T_{t-5}||_F`: `2.017282e-01` | max `||T_raw^(t) - T_raw^(t-5)||_F`: `7.595485e-01`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `1.1184` / `2.4419` / `3.2178` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0537` / `0.8225`
- Prototype off-diag cosine (raw input) mean / max: `0.0451` / `0.8321`
- Soft-BCL q entropy mean: `1.7312` | min denominator weight: `1.1793` | anchor pos mass: `3.7854` | instance pos min: `1.0000` | semantic pos mean: `2.7854` | final gate mean: `1.0000`
