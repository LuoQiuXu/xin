# NTC-BCL v2.1 G4 Report — sym04

- Epochs completed: `200` (warmup `20`, semantic ramp `20`, EM interval `5`)
- Unknown transition & clean prior: no true noise rate or symmetry used during training
- Prototype input mode: `direction` | support floor ratio: `0.5` | EMA decay: `0.99`
- Module B: PiW(raw soft support) + constrained KL + Hellinger prior calibration (lambda_h=1.0, pi_min=3.0/N) + transition blend=0.35
- Module A (`mg_dtdd`): Maturity-Gated Dual-Transition Drift Detector + independent `alpha_T` controller (base `alpha_pi=0.35`, base `alpha_T=0.35`, `PENDING=0.1`, `CONFIRMED=0.0`, `RECOVERY=0.1`, quarantine `2-3` steps, recovery stable `2` steps).

## Zero-Intervention Observed-Label Fit Diagnostics

| Epoch | F_top20 | F_top50 | F_all_macro |
| ---: | ---: | ---: | ---: |
| 20 | 0.160660 | 0.149033 | 0.114203 |
| 25 | 0.205918 | 0.193567 | 0.137868 |
| 30 | 0.246704 | 0.222781 | 0.161859 |
| 35 | 0.252330 | 0.240570 | 0.174655 |
| 40 | 0.287934 | 0.276049 | 0.207631 |
| 45 | 0.307261 | 0.286254 | 0.210153 |
| 50 | 0.318236 | 0.301377 | 0.221398 |
| 55 | 0.324709 | 0.313213 | 0.230244 |
| 60 | 0.314952 | 0.308919 | 0.229985 |
| 65 | 0.327296 | 0.339264 | 0.250160 |
| 70 | 0.309805 | 0.312286 | 0.242491 |
| 75 | 0.337753 | 0.331236 | 0.243709 |
| 80 | 0.343062 | 0.356595 | 0.267009 |
| 85 | 0.332523 | 0.338574 | 0.252439 |
| 90 | 0.342064 | 0.354379 | 0.272865 |
| 95 | 0.353157 | 0.367663 | 0.280727 |
| 100 | 0.360158 | 0.372600 | 0.283837 |
| 105 | 0.357159 | 0.374506 | 0.284965 |
| 110 | 0.355376 | 0.379115 | 0.293835 |
| 115 | 0.346104 | 0.376392 | 0.301036 |
| 120 | 0.363741 | 0.388480 | 0.300544 |
| 125 | 0.361628 | 0.386238 | 0.301995 |
| 130 | 0.363472 | 0.385069 | 0.296784 |
| 135 | 0.351314 | 0.334044 | 0.255707 |
| 140 | 0.348337 | 0.376459 | 0.292999 |
| 145 | 0.366864 | 0.399039 | 0.312433 |
| 150 | 0.350249 | 0.390178 | 0.310809 |
| 155 | 0.350470 | 0.383868 | 0.308685 |
| 160 | 0.375597 | 0.402822 | 0.315640 |
| 165 | 0.378520 | 0.421904 | 0.333946 |
| 170 | 0.390473 | 0.438722 | 0.347437 |
| 175 | 0.399123 | 0.446314 | 0.354680 |
| 180 | 0.400722 | 0.451050 | 0.360541 |
| 185 | 0.400635 | 0.457322 | 0.366028 |
| 190 | 0.402797 | 0.460130 | 0.368285 |
| 195 | 0.404363 | 0.460440 | 0.369098 |

## Module A MG-DTDD Transition Controller Trajectory

| Epoch | StateBefore->After | Event | alpha_pi | alpha_T | d3_raw_T | hist_q_raw_T | d3_blend_T | hist_q_blend_T |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | - | - | - | - |
| 25 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | - | - | - | - |
| 30 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | - | - | - | - |
| 35 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.103141 | - | 0.258345 | - |
| 40 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.084465 | - | 0.137945 | - |
| 45 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.046950 | - | 0.071946 | - |
| 50 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.030436 | - | 0.035104 | - |
| 55 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.018946 | - | 0.013268 | - |
| 60 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.013235 | - | 0.000407 | - |
| 65 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.023600 | - | -0.010149 | - |
| 70 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.001661 | - | -0.009624 | - |
| 75 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.008405 | - | -0.009400 | - |
| 80 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.011372 | 0.021738 | -0.010708 | 0.012020 |
| 85 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.000823 | 0.021273 | -0.008419 | 0.011988 |
| 90 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.009278 | 0.020808 | -0.010353 | 0.011732 |
| 95 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.001131 | 0.020342 | -0.008040 | 0.011476 |
| 100 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.026522 | 0.019877 | -0.014251 | 0.011220 |
| 105 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.013368 | 0.023892 | -0.014532 | 0.013366 |
| 110 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.013564 | 0.023600 | -0.014379 | 0.014251 |
| 115 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.008981 | 0.023135 | -0.012468 | 0.014366 |
| 120 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.013526 | 0.022669 | -0.012395 | 0.014353 |
| 125 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.001935 | 0.022204 | -0.009397 | 0.014340 |
| 130 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.003480 | 0.021738 | -0.005244 | 0.014327 |
| 135 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.050534 | 0.021273 | 0.009402 | 0.014315 |
| 140 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.011571 | 0.024769 | 0.008265 | 0.014302 |
| 145 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.013490 | 0.024477 | -0.000373 | 0.014289 |
| 150 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.048376 | 0.024184 | -0.014208 | 0.014276 |
| 155 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.010253 | 0.028707 | -0.012508 | 0.014264 |
| 160 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | 0.005857 | 0.026522 | -0.006677 | 0.014251 |
| 165 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.025880 | 0.026229 | -0.012916 | 0.014247 |
| 170 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.038031 | 0.026393 | -0.020940 | 0.014242 |
| 175 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.041374 | 0.034578 | -0.027436 | 0.014340 |
| 180 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.023199 | 0.040037 | -0.025811 | 0.014470 |
| 185 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.019324 | 0.039702 | -0.023507 | 0.017736 |
| 190 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.012665 | 0.039368 | -0.019612 | 0.021967 |
| 195 | NORMAL->NORMAL | STAY_NORMAL | 0.35 | 0.35 | -0.009770 | 0.039034 | -0.016001 | 0.021710 |

## Official TEST Metrics

| Evaluator | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| student | 39.12% | 57.57% | 43.34% | 12.67% |
| ema_teacher | 38.91% | 57.17% | 43.40% | 12.37% |

## TRAIN Clean Accuracy & Memorization

| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |
| ---: | --- | ---: | --- | ---: |
| 40 | 45.05 / 48.83 / 31.92 / 13.40 | 1.60% | 52.03 / 55.85 / 40.21 / 11.86 | 1.42% |
| 100 | 50.63 / 52.68 / 45.13 / 24.74 | 2.67% | 64.97 / 67.19 / 59.50 / 34.02 | 2.99% |
| 160 | 57.76 / 60.09 / 51.01 / 30.93 | 3.29% | 69.74 / 71.68 / 65.96 / 37.63 | 3.86% |
| 180 | 77.09 / 78.88 / 74.16 / 44.33 | 5.64% | 78.40 / 80.39 / 74.73 / 44.33 | 5.50% |
| 200 | 79.82 / 81.97 / 75.02 / 47.42 | 6.23% | 79.78 / 81.80 / 75.60 / 47.42 | 6.30% |

## Online Anchored EM Evolution (Offline Truth Audit)

- Realized dataset noise: `0.4037`
- Estimated noise raw / calibrated / blended (Epoch 195): `0.4143` / `0.4204` / `0.4204`
- Final blended `T` MAE: `0.006560` | `T` diag MAE: `0.1005`
- Prior MAE (raw / calibrated / blended): `0.00175` / `0.00166` / `0.00164`
- Prior KL (raw / calibrated / blended): `0.04281` / `0.03492` / `0.03404` | Min blended prior: `2.77e-04`

## Prototype & Contrastive Health (Final Epoch)

- Classifier `||W_c||` min / median / max: `0.1126` / `2.2430` / `2.9419` (small weights <0.15: `6`)
- Prototype off-diag cosine (dir input) mean / max: `0.0476` / `0.9996`
- Prototype off-diag cosine (raw input) mean / max: `0.0485` / `0.9999`
- Soft-BCL q entropy mean: `2.0198` | min denominator weight: `1.4199` | anchor positive mass mean: `3.6233`
