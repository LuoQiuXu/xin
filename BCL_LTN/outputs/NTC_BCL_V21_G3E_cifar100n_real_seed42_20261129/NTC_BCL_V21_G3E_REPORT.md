# NTC-BCL v2.1 G3-E Report — cifar100n_real

- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- Module B: PiW(raw soft support) + constrained KL + Hellinger prior calibration (lambda_h=1.0, pi_min=3.0/N, cal_T_source=effective) + transition blend=0.35
- No DEATG, no temporal probability smoothing, and no epoch-based transition freeze; fit statistics are diagnostics only.

## Zero-Intervention Observed-Label Fit Diagnostics

| Epoch | F_top20 | F_top50 | F_all_macro |
| ---: | ---: | ---: | ---: |
| 20 | 0.313196 | 0.283884 | 0.215957 |
| 25 | 0.391375 | 0.365690 | 0.271119 |
| 30 | 0.418983 | 0.397655 | 0.299635 |
| 35 | 0.462141 | 0.448527 | 0.340175 |
| 40 | 0.467375 | 0.445008 | 0.348660 |
| 45 | 0.495490 | 0.488223 | 0.370754 |
| 50 | 0.525074 | 0.496174 | 0.372003 |
| 55 | 0.489549 | 0.484220 | 0.381596 |
| 60 | 0.522731 | 0.525148 | 0.410862 |
| 65 | 0.486109 | 0.502073 | 0.397669 |
| 70 | 0.523597 | 0.519186 | 0.410688 |
| 75 | 0.525658 | 0.533188 | 0.416933 |
| 80 | 0.510736 | 0.518548 | 0.413745 |
| 85 | 0.559118 | 0.554552 | 0.426325 |
| 90 | 0.550834 | 0.547915 | 0.426232 |
| 95 | 0.557043 | 0.567533 | 0.450095 |
| 100 | 0.574890 | 0.562295 | 0.438501 |
| 105 | 0.559134 | 0.563784 | 0.453215 |
| 110 | 0.571476 | 0.570371 | 0.442820 |
| 115 | 0.560332 | 0.558681 | 0.452573 |
| 120 | 0.560141 | 0.560970 | 0.442001 |
| 125 | 0.569857 | 0.575271 | 0.460328 |
| 130 | 0.568657 | 0.575173 | 0.461558 |
| 135 | 0.540483 | 0.571693 | 0.466959 |
| 140 | 0.573947 | 0.585156 | 0.466982 |
| 145 | 0.573189 | 0.569450 | 0.452878 |
| 150 | 0.575373 | 0.584283 | 0.477217 |
| 155 | 0.572198 | 0.587318 | 0.467680 |
| 160 | 0.572990 | 0.585552 | 0.473566 |
| 165 | 0.609079 | 0.616364 | 0.503931 |
| 170 | 0.628065 | 0.641923 | 0.523932 |
| 175 | 0.635297 | 0.661320 | 0.539241 |
| 180 | 0.648307 | 0.666154 | 0.550401 |
| 185 | 0.648875 | 0.669569 | 0.561237 |
| 190 | 0.660128 | 0.674291 | 0.564346 |
| 195 | 0.663907 | 0.675248 | 0.562914 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 42.12% | 55.11% | 44.29% | 24.43% |
| ema_teacher | 42.11% | 55.26% | 43.89% | 24.70% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 40 | 45.76 / 48.59 / 33.14 / 25.00 | 11.64% | 61.77 / 64.74 / 48.78 / 38.41 | 16.04% |
| 100 | 59.42 / 61.93 / 48.19 / 41.46 | 16.45% | 72.83 / 74.66 / 65.98 / 51.22 | 21.17% |
| 160 | 65.72 / 67.54 / 58.85 / 44.51 | 19.48% | 78.13 / 80.34 / 69.31 / 55.49 | 22.81% |
| 180 | 83.33 / 84.80 / 78.01 / 64.63 | 30.70% | 82.99 / 84.30 / 78.30 / 66.46 | 30.78% |
| 200 | 84.84 / 86.11 / 80.06 / 70.12 | 32.98% | 84.81 / 86.14 / 79.96 / 68.29 | 33.26% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / calibrated / blended (Epoch 195): `0.2579` / `0.2641` / `0.2641`
- Final blended `T` MAE: `0.006201` | `T` diag MAE: `0.1637`
- Prior MAE (raw / calibrated / blended): `0.00298` / `0.00295` / `0.00292`
- Prior KL (raw / calibrated / blended): `0.10642` / `0.10591` / `0.10245` | Min blended prior: `2.78e-04`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `0.8840` / `2.4118` / `3.0473` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0483` / `0.7982`
- Prototype off-diag cosine (raw input) mean / max: `0.0423` / `0.8006`
- Soft-BCL q entropy mean: `1.7313` | min denominator weight: `1.2299` | anchor positive mass mean: `3.9525`
