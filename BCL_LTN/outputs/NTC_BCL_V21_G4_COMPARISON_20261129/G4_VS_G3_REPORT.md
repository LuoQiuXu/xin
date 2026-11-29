# NTC-BCL v2.1 G4 vs G3 Experimental Audit

## cifar100n_real

### Official TEST (G4 vs G3)
| Evaluator | Model | Overall | Many | Medium | Few |
| --- | --- | ---: | ---: | ---: | ---: |
| student | G3 | 42.50% | 55.63% | 44.69% | 24.63% |
| student | G4 | 42.36% | 55.77% | 44.26% | 24.50% |
| student | Delta (G4-G3) | -0.14 | +0.14 | -0.43 | -0.13 |
| ema_teacher | G3 | 42.46% | 55.37% | 44.83% | 24.63% |
| ema_teacher | G4 | 42.22% | 55.74% | 43.91% | 24.47% |
| ema_teacher | Delta (G4-G3) | -0.24 | +0.37 | -0.91 | -0.17 |

### TRAIN Clean Subset & Wrong-Label Memorization (Student)
| Epoch | G3 Clean (O/Ma/Me/Fe) | G4 Clean (O/Ma/Me/Fe) | G3 Mem% (O/Ma/Me/Fe) | G4 Mem% (O/Ma/Me/Fe) |
| ---: | --- | --- | --- | --- |
| 40 | 43.25 / 46.16 / 30.21 / 22.56 | 45.76 / 48.59 / 33.14 / 25.00 | 10.02 / 10.37 / 8.49 / 9.93 | 11.64 / 11.74 / 11.51 / 9.93 |
| 100 | 60.66 / 62.63 / 52.30 / 43.90 | 59.42 / 61.93 / 48.19 / 41.46 | 18.25 / 18.66 / 16.98 / 15.60 | 16.45 / 16.37 / 15.97 / 20.57 |
| 160 | 65.66 / 67.02 / 61.68 / 42.68 | 65.72 / 67.54 / 58.85 / 44.51 | 19.48 / 19.93 / 17.84 / 17.73 | 19.48 / 19.41 / 19.71 / 19.86 |
| 180 | 83.28 / 84.99 / 77.03 / 62.20 | 83.48 / 84.99 / 78.01 / 64.63 | 30.29 / 29.58 / 33.09 / 31.91 | 30.86 / 30.98 / 30.65 / 29.08 |
| 200 | 85.07 / 86.61 / 78.89 / 69.51 | 84.98 / 86.33 / 80.16 / 67.68 | 32.06 / 31.54 / 33.96 / 34.04 | 32.93 / 32.58 / 33.81 / 36.17 |

### Late-Epoch Online EM Trajectory (Ep160-195)
| Epoch | G3 blend_eta | G4 blend_eta | G3 T_diag_MAE | G4 T_diag_MAE | G3 prior_KL | G4 prior_KL | G3 few_pi | G4 few_pi |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 160 | 0.3090 | 0.3081 | 0.1503 | 0.1490 | 0.09833 | 0.08791 | 2.688x | 2.696x |
| 170 | 0.2929 | 0.2926 | 0.1550 | 0.1528 | 0.10242 | 0.09287 | 2.898x | 2.854x |
| 175 | 0.2856 | 0.2905 | 0.1585 | 0.1538 | 0.10612 | 0.09623 | 2.955x | 2.910x |
| 180 | 0.2790 | 0.2903 | 0.1610 | 0.1538 | 0.10719 | 0.09763 | 3.019x | 2.966x |
| 185 | 0.2728 | 0.2901 | 0.1633 | 0.1538 | 0.10671 | 0.09789 | 3.021x | 2.978x |
| 190 | 0.2685 | 0.2901 | 0.1652 | 0.1538 | 0.10709 | 0.09800 | 3.030x | 2.992x |
| 195 | 0.2654 | 0.2868 | 0.1665 | 0.1547 | 0.10909 | 0.09901 | 3.051x | 3.006x |

### Early Normal-State Divergence (Ep20-40, `T_effective` vs `raw_T` in `calibrate_clean_prior`)
| Epoch | raw_T max_diff | cal_pi L1_diff | blended_T max_diff | G3 few_pi | G4 few_pi |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.00e+00 | 0.133767 | 0.00e+00 | 3.560x | 3.734x |
| 25 | 6.24e-02 | 0.190214 | 2.18e-02 | 3.262x | 3.452x |
| 30 | 1.39e-01 | 0.249115 | 6.01e-02 | 3.290x | 3.384x |
| 35 | 1.32e-01 | 0.150397 | 5.11e-02 | 3.033x | 3.187x |
| 40 | 1.13e-01 | 0.136641 | 5.81e-02 | 2.839x | 2.933x |

- Controller events: `[{'epoch': 170, 'state': 'NORMAL->PENDING', 'event': 'NORMAL_TO_PENDING', 'alpha_t_applied': 0.35, 'next_alpha_t': 0.1}, {'epoch': 175, 'state': 'PENDING->CONFIRMED', 'event': 'PENDING_TO_CONFIRMED', 'alpha_t_applied': 0.1, 'next_alpha_t': 0.0}, {'epoch': 180, 'state': 'CONFIRMED->CONFIRMED', 'event': 'STAY_CONFIRMED', 'alpha_t_applied': 0.0, 'next_alpha_t': 0.0}, {'epoch': 185, 'state': 'CONFIRMED->CONFIRMED', 'event': 'STAY_CONFIRMED', 'alpha_t_applied': 0.0, 'next_alpha_t': 0.0}, {'epoch': 190, 'state': 'CONFIRMED->RECOVERY', 'event': 'CONFIRMED_TO_RECOVERY_STABLE', 'alpha_t_applied': 0.0, 'next_alpha_t': 0.1}, {'epoch': 195, 'state': 'RECOVERY->RECOVERY', 'event': 'STAY_RECOVERY', 'alpha_t_applied': 0.1, 'next_alpha_t': 0.1}]`
- Ep195 blended noise: G3 `0.2654` vs G4 `0.2868` (realized `0.3597`)
- Ep195 blended `T` diag MAE (true/emp): G3 `0.1665` / `0.1665` vs G4 `0.1547` / `0.1547`
- Ep195 blended prior KL / Few ratio: G3 `0.10909` / `3.051x` vs G4 `0.09901` / `3.006x`

## sym04

### Official TEST (G4 vs G3)
| Evaluator | Model | Overall | Many | Medium | Few |
| --- | --- | ---: | ---: | ---: | ---: |
| student | G3 | 39.72% | 57.40% | 45.11% | 12.80% |
| student | G4 | 39.12% | 57.57% | 43.34% | 12.67% |
| student | Delta (G4-G3) | -0.60 | +0.17 | -1.77 | -0.13 |
| ema_teacher | G3 | 39.54% | 57.34% | 44.83% | 12.60% |
| ema_teacher | G4 | 38.91% | 57.17% | 43.40% | 12.37% |
| ema_teacher | Delta (G4-G3) | -0.63 | -0.17 | -1.43 | -0.23 |

### TRAIN Clean Subset & Wrong-Label Memorization (Student)
| Epoch | G3 Clean (O/Ma/Me/Fe) | G4 Clean (O/Ma/Me/Fe) | G3 Mem% (O/Ma/Me/Fe) | G4 Mem% (O/Ma/Me/Fe) |
| ---: | --- | --- | --- | --- |
| 40 | 41.09 / 44.66 / 29.41 / 7.22 | 45.05 / 48.83 / 31.92 / 13.40 | 1.74 / 1.59 / 2.50 / 1.80 | 1.60 / 1.59 / 1.91 / 0.00 |
| 100 | 47.12 / 49.57 / 39.92 / 19.59 | 50.63 / 52.68 / 45.13 / 24.74 | 2.15 / 2.12 / 1.91 / 4.50 | 2.67 / 2.51 / 3.38 / 3.60 |
| 160 | 60.14 / 63.74 / 47.06 / 32.99 | 57.76 / 60.09 / 51.01 / 30.93 | 3.08 / 2.96 / 3.52 / 4.50 | 3.29 / 3.26 / 3.52 / 2.70 |
| 180 | 77.60 / 79.11 / 76.57 / 42.27 | 77.09 / 78.88 / 74.16 / 44.33 | 5.57 / 5.52 / 5.58 / 7.21 | 5.64 / 5.58 / 5.58 / 8.11 |
| 200 | 80.43 / 82.38 / 76.95 / 46.39 | 79.82 / 81.97 / 75.02 / 47.42 | 6.17 / 6.02 / 6.75 / 7.21 | 6.23 / 6.16 / 6.17 / 9.01 |

### Late-Epoch Online EM Trajectory (Ep160-195)
| Epoch | G3 blend_eta | G4 blend_eta | G3 T_diag_MAE | G4 T_diag_MAE | G3 prior_KL | G4 prior_KL | G3 few_pi | G4 few_pi |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 160 | 0.4688 | 0.4726 | 0.1204 | 0.1231 | 0.03755 | 0.03704 | 1.803x | 1.770x |
| 170 | 0.4477 | 0.4532 | 0.1076 | 0.1117 | 0.03188 | 0.03420 | 2.078x | 1.982x |
| 175 | 0.4388 | 0.4437 | 0.1035 | 0.1074 | 0.03110 | 0.03223 | 2.117x | 2.020x |
| 180 | 0.4310 | 0.4364 | 0.1005 | 0.1039 | 0.03188 | 0.03244 | 2.167x | 2.015x |
| 185 | 0.4242 | 0.4292 | 0.0985 | 0.1020 | 0.03161 | 0.03295 | 2.200x | 2.077x |
| 190 | 0.4193 | 0.4241 | 0.0975 | 0.1010 | 0.03198 | 0.03367 | 2.237x | 2.131x |
| 195 | 0.4159 | 0.4204 | 0.0972 | 0.1005 | 0.03244 | 0.03404 | 2.259x | 2.155x |

### Early Normal-State Divergence (Ep20-40, `T_effective` vs `raw_T` in `calibrate_clean_prior`)
| Epoch | raw_T max_diff | cal_pi L1_diff | blended_T max_diff | G3 few_pi | G4 few_pi |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.00e+00 | 0.241450 | 0.00e+00 | 3.728x | 4.110x |
| 25 | 4.29e-02 | 0.174453 | 1.50e-02 | 3.022x | 3.285x |
| 30 | 3.78e-02 | 0.176930 | 1.63e-02 | 2.627x | 2.711x |
| 35 | 7.15e-02 | 0.225926 | 3.16e-02 | 2.139x | 2.355x |
| 40 | 2.00e-01 | 0.222062 | 6.61e-02 | 1.925x | 2.051x |

- Controller events: `[]`
- Ep195 blended noise: G3 `0.4159` vs G4 `0.4204` (realized `0.4037`)
- Ep195 blended `T` diag MAE (true/emp): G3 `0.0972` / `0.0972` vs G4 `0.1005` / `0.1005`
- Ep195 blended prior KL / Few ratio: G3 `0.03244` / `2.259x` vs G4 `0.03404` / `2.155x`

