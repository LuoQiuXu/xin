# NTC-BCL v2.1 G4 Report — cifar100n_real

- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- Module B: PiW(raw soft support) + constrained KL + Hellinger prior calibration (lambda_h=1.0, pi_min=3.0/N) + transition blend=0.35
- Module A (`mg_dtdd`): Maturity-Gated Dual-Transition Drift Detector + independent `alpha_T` controller (base `alpha_pi=0.35`, base `alpha_T=0.35`, `PENDING=0.1`, `CONFIRMED=0.0`, `RECOVERY=0.1`, quarantine `2-3` steps, recovery stable `2` steps).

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
| 180 | 0.648186 | 0.664162 | 0.550938 |
| 185 | 0.646599 | 0.667975 | 0.559949 |
| 190 | 0.656833 | 0.674911 | 0.563733 |
| 195 | 0.661045 | 0.673966 | 0.564159 |

## Module A MG-DTDD Transition Controller Trajectory

| Epoch | StateBefore->After | Event | alpha_pi | alpha_T | d3_raw_T | hist_q_raw_T | d3_blend_T | hist_q_blend_T |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | - | - | - | - |
| 25 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | - | - | - | - |
| 30 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | - | - | - | - |
| 35 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.099946 | - | 0.170700 | - |
| 40 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.044464 | - | 0.094367 | - |
| 45 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.037166 | - | 0.047943 | - |
| 50 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.020289 | - | 0.022555 | - |
| 55 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.029506 | - | 0.004236 | - |
| 60 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.021712 | - | -0.004974 | - |
| 65 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.002325 | - | -0.005203 | - |
| 70 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.017971 | - | -0.009591 | - |
| 75 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.006380 | - | -0.009563 | - |
| 80 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.023108 | 0.026388 | -0.014577 | 0.009580 |
| 85 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.011397 | 0.026307 | -0.013567 | 0.012084 |
| 90 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.001400 | 0.025667 | -0.009475 | 0.013971 |
| 95 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.012839 | 0.025028 | -0.009884 | 0.013870 |
| 100 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.002619 | 0.024388 | -0.008074 | 0.013769 |
| 105 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.014598 | 0.023748 | -0.010205 | 0.013668 |
| 110 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.003209 | 0.023108 | -0.006450 | 0.013567 |
| 115 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.000471 | 0.022969 | -0.005110 | 0.013231 |
| 120 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.004313 | 0.022829 | -0.003066 | 0.012895 |
| 125 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.007568 | 0.022689 | -0.005485 | 0.012559 |
| 130 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.005400 | 0.022550 | -0.005826 | 0.012222 |
| 135 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.014556 | 0.022410 | -0.009101 | 0.011886 |
| 140 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.004037 | 0.022270 | -0.007470 | 0.011550 |
| 145 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.005938 | 0.022131 | -0.004079 | 0.011213 |
| 150 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.004303 | 0.021991 | -0.001124 | 0.010877 |
| 155 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.002777 | 0.021851 | -0.002449 | 0.010541 |
| 160 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.015400 | 0.021712 | -0.006702 | 0.010205 |
| 165 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.020234 | 0.021338 | -0.011743 | 0.010173 |
| 170 | NORMAL->PENDING | NORMAL_TO_PENDING | 0.35 | 0.35 | -0.026603 | 0.021416 | -0.016629 | 0.011435 |
| 175 | PENDING->CONFIRMED | PENDING_TO_CONFIRMED | 0.35 | 0.10 | -0.031627 | 0.022689 | -0.016063 | 0.013020 |
| 180 | CONFIRMED->CONFIRMED | STAY_CONFIRMED | 0.35 | 0.00 | -0.022895 | 0.022689 | -0.009597 | 0.013020 |
| 185 | CONFIRMED->CONFIRMED | STAY_CONFIRMED | 0.35 | 0.00 | -0.018936 | 0.022689 | -0.002093 | 0.013020 |
| 190 | CONFIRMED->RECOVERY | CONFIRMED_TO_RECOVERY_STABLE | 0.35 | 0.00 | -0.012296 | 0.022689 | 0.000000 | 0.013020 |
| 195 | RECOVERY->RECOVERY | STAY_RECOVERY | 0.35 | 0.10 | -0.007138 | 0.022689 | -0.003171 | 0.013020 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 42.36% | 55.77% | 44.26% | 24.50% |
| ema_teacher | 42.22% | 55.74% | 43.91% | 24.47% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 40 | 45.76 / 48.59 / 33.14 / 25.00 | 11.64% | 61.77 / 64.74 / 48.78 / 38.41 | 16.04% |
| 100 | 59.42 / 61.93 / 48.19 / 41.46 | 16.45% | 72.83 / 74.66 / 65.98 / 51.22 | 21.17% |
| 160 | 65.72 / 67.54 / 58.85 / 44.51 | 19.48% | 78.13 / 80.34 / 69.31 / 55.49 | 22.81% |
| 180 | 83.48 / 84.99 / 78.01 / 64.63 | 30.86% | 83.14 / 84.46 / 78.30 / 67.07 | 30.73% |
| 200 | 84.98 / 86.33 / 80.16 / 67.68 | 32.93% | 85.00 / 86.31 / 80.25 / 68.29 | 32.91% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.3597`
- Estimated noise raw / calibrated / blended (Epoch 195): `0.2581` / `0.2867` / `0.2868`
- Final blended `T` MAE: `0.006246` | `T` diag MAE: `0.1547`
- Prior MAE (raw / calibrated / blended): `0.00295` / `0.00289` / `0.00288`
- Prior KL (raw / calibrated / blended): `0.10369` / `0.10108` / `0.09901` | Min blended prior: `2.78e-04`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `0.8837` / `2.4123` / `3.0484` (small weights <0.15: `0`)
- Prototype off-diag cosine (dir input) mean / max: `0.0490` / `0.7986`
- Prototype off-diag cosine (raw input) mean / max: `0.0427` / `0.8021`
- Soft-BCL q entropy mean: `1.7208` | min denominator weight: `1.2196` | anchor positive mass mean: `3.9979`
