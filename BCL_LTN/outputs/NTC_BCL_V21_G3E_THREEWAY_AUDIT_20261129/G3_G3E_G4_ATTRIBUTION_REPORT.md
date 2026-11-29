# NTC-BCL v2.1 Three-Way Causal Attribution: G3 vs G3-E vs G4

- **G3 (`978b077`)**: Raw-`T` prior calibration, `alpha_pi = alpha_T = 0.35`, no MG-DTDD
- **G3-E (`50d57e9`)**: Effective-`T` prior calibration, `alpha_pi = alpha_T = 0.35`, no MG-DTDD
- **G4 (`2d55433`)**: Effective-`T` prior calibration + MG-DTDD independent `alpha_T` controller
- `Delta_calibration = G3-E - G3` | `Delta_controller = G4 - G3-E`

## cifar100n_real

### Bit-Identity & Causality Verification (G3-E vs G4)
- `contract_passed`: **`True`**
- Ep1–175 max SGD `(LC, BCL)` diff: `0.00e+00` | sample_order all equal: `True` | first SGD diff epoch: `176`
- Ep20–170 max blended `(pi, T)` diff: `(0.00e+00, 0.00e+00)`
- Ep175 EM `raw_(pi, T)` diff: `(0.00e+00, 0.00e+00)` | Ep175 `blended_T` diff: `0.022893` | first blended_T diff epoch: `175`
- Checkpoints exact SHA256 matches: Ep40(M=True,E=True), Ep100(M=True,E=True), Ep160(M=True,E=True), Ep180(M=False,E=False), Ep200(M=False,E=False)
- Official TEST `per_class_correct` identical: `False`

### Official TEST Three-Way Comparison & Decomposition
| Evaluator | Variant | Overall | Many | Medium | Few |
| --- | --- | ---: | ---: | ---: | ---: |
| student | G3 (Raw T) | 42.50% | 55.63% | 44.69% | 24.63% |
| student | G3-E (Eff T) | 42.12% | 55.11% | 44.29% | 24.43% |
| student | G4 (Eff T + MG-DTDD) | 42.36% | 55.77% | 44.26% | 24.50% |
| student | Delta_cal (G3-E - G3) | -0.38 | -0.51 | -0.40 | -0.20 |
| student | Delta_ctrl (G4 - G3-E) | +0.24 | +0.66 | -0.03 | +0.07 |
| student | Delta_total (G4 - G3) | -0.14 | +0.14 | -0.43 | -0.13 |
| ema_teacher | G3 (Raw T) | 42.46% | 55.37% | 44.83% | 24.63% |
| ema_teacher | G3-E (Eff T) | 42.11% | 55.26% | 43.89% | 24.70% |
| ema_teacher | G4 (Eff T + MG-DTDD) | 42.22% | 55.74% | 43.91% | 24.47% |
| ema_teacher | Delta_cal (G3-E - G3) | -0.35 | -0.11 | -0.94 | +0.07 |
| ema_teacher | Delta_ctrl (G4 - G3-E) | +0.11 | +0.49 | +0.03 | -0.23 |
| ema_teacher | Delta_total (G4 - G3) | -0.24 | +0.37 | -0.91 | -0.17 |

### Online Estimator (Ep195) & Memorization (Ep160 -> 200)
| Variant | Ep195 blended_eta | Ep195 T_diag_MAE | Ep195 prior_KL | Ep195 few_pi | Ep160 Mem% | Ep180 Mem% | Ep200 Mem% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G3 | 0.2654 | 0.1665 | 0.10909 | 3.051x | 19.48% | 30.29% | 32.06% |
| G3-E | 0.2641 | 0.1637 | 0.10245 | 3.079x | 19.48% | 30.70% | 32.98% |
| G4 | 0.2868 | 0.1547 | 0.09901 | 3.006x | 19.48% | 30.86% | 32.93% |

## sym04

### Bit-Identity & Causality Verification (G3-E vs G4)
- `contract_passed`: **`True`**
- Ep1–175 max SGD `(LC, BCL)` diff: `0.00e+00` | sample_order all equal: `True` | first SGD diff epoch: `None`
- Ep20–170 max blended `(pi, T)` diff: `(0.00e+00, 0.00e+00)`
- Ep175 EM `raw_(pi, T)` diff: `(0.00e+00, 0.00e+00)` | Ep175 `blended_T` diff: `0.000000` | first blended_T diff epoch: `None`
- Checkpoints exact SHA256 matches: Ep40(M=True,E=True), Ep100(M=True,E=True), Ep160(M=True,E=True), Ep180(M=True,E=True), Ep200(M=True,E=True)
- Official TEST `per_class_correct` identical: `True`

### Official TEST Three-Way Comparison & Decomposition
| Evaluator | Variant | Overall | Many | Medium | Few |
| --- | --- | ---: | ---: | ---: | ---: |
| student | G3 (Raw T) | 39.72% | 57.40% | 45.11% | 12.80% |
| student | G3-E (Eff T) | 39.12% | 57.57% | 43.34% | 12.67% |
| student | G4 (Eff T + MG-DTDD) | 39.12% | 57.57% | 43.34% | 12.67% |
| student | Delta_cal (G3-E - G3) | -0.60 | +0.17 | -1.77 | -0.13 |
| student | Delta_ctrl (G4 - G3-E) | +0.00 | +0.00 | +0.00 | +0.00 |
| student | Delta_total (G4 - G3) | -0.60 | +0.17 | -1.77 | -0.13 |
| ema_teacher | G3 (Raw T) | 39.54% | 57.34% | 44.83% | 12.60% |
| ema_teacher | G3-E (Eff T) | 38.91% | 57.17% | 43.40% | 12.37% |
| ema_teacher | G4 (Eff T + MG-DTDD) | 38.91% | 57.17% | 43.40% | 12.37% |
| ema_teacher | Delta_cal (G3-E - G3) | -0.63 | -0.17 | -1.43 | -0.23 |
| ema_teacher | Delta_ctrl (G4 - G3-E) | +0.00 | +0.00 | +0.00 | +0.00 |
| ema_teacher | Delta_total (G4 - G3) | -0.63 | -0.17 | -1.43 | -0.23 |

### Online Estimator (Ep195) & Memorization (Ep160 -> 200)
| Variant | Ep195 blended_eta | Ep195 T_diag_MAE | Ep195 prior_KL | Ep195 few_pi | Ep160 Mem% | Ep180 Mem% | Ep200 Mem% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G3 | 0.4159 | 0.0972 | 0.03244 | 2.259x | 3.08% | 5.57% | 6.17% |
| G3-E | 0.4204 | 0.1005 | 0.03404 | 2.155x | 3.29% | 5.64% | 6.23% |
| G4 | 0.4204 | 0.1005 | 0.03404 | 2.155x | 3.29% | 5.64% | 6.23% |

