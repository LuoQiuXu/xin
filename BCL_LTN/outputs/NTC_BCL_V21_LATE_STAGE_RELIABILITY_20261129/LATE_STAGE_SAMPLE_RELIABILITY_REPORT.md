# Late-Stage Sample Reliability Diagnostics (Offline Checkpoint Audit)

- Strictly decoupled two-stage protocol: Stage A (truth/TEST locked) -> Stage B (TRAIN clean/noisy truth unlocked offline after receipt seal; official TEST never opened).

## cifar100n_real

### G3 — Diagnostic A (Noisy-Sample Observed-Label Confidence & Margin)
| Epoch | Student p_obs (mean/med/q90) | Student m_obs>0% | EMA p_obs (mean/med/q90) | EMA m_obs>0% | Clean p_true Student/EMA |
| ---: | --- | ---: | --- | ---: | --- |
| 100 | 0.147 / 0.015 / 0.624 | 18.25% | 0.168 / 0.019 / 0.695 | 20.27% | 0.529 / 0.630 |
| 160 | 0.156 / 0.018 / 0.642 | 19.48% | 0.199 / 0.024 / 0.788 | 24.19% | 0.578 / 0.711 |
| 180 | 0.254 / 0.046 / 0.910 | 30.29% | 0.248 / 0.041 / 0.899 | 29.81% | 0.764 / 0.760 |
| 200 | 0.267 / 0.057 / 0.917 | 32.06% | 0.267 / 0.054 / 0.920 | 32.06% | 0.781 / 0.780 |

### G3 — Diagnostic B (Teacher-Student Resonance on Noisy Samples)
| Epoch | Group | Noisy N | Neither | Student_only | Teacher_only | Both | Both S/E p_obs | corr(p_S, p_E) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 100 | Overall | 3902 | 73.89% | 5.84% | 7.87% | 12.40% | 0.696/0.746 | 0.763 |
| 100 | Many | 3066 | 73.58% | 5.90% | 7.76% | 12.75% | 0.700/0.748 | 0.762 |
| 100 | Medium | 695 | 74.82% | 5.47% | 8.20% | 11.51% | 0.688/0.731 | 0.780 |
| 100 | Few | 141 | 75.89% | 6.38% | 8.51% | 9.22% | 0.617/0.753 | 0.705 |
| 160 | Overall | 3902 | 71.01% | 4.79% | 9.51% | 14.68% | 0.689/0.754 | 0.772 |
| 160 | Many | 3066 | 71.46% | 5.09% | 8.61% | 14.84% | 0.699/0.764 | 0.780 |
| 160 | Medium | 695 | 68.92% | 3.45% | 13.24% | 14.39% | 0.638/0.721 | 0.759 |
| 160 | Few | 141 | 71.63% | 4.96% | 10.64% | 12.77% | 0.715/0.680 | 0.655 |
| 180 | Overall | 3902 | 66.79% | 3.41% | 2.92% | 26.88% | 0.760/0.750 | 0.954 |
| 180 | Many | 3066 | 67.32% | 3.26% | 3.10% | 26.32% | 0.775/0.765 | 0.953 |
| 180 | Medium | 695 | 65.04% | 3.74% | 1.87% | 29.35% | 0.722/0.708 | 0.958 |
| 180 | Few | 141 | 63.83% | 4.96% | 4.26% | 26.95% | 0.650/0.658 | 0.945 |
| 200 | Overall | 3902 | 67.43% | 0.51% | 0.51% | 31.55% | 0.734/0.735 | 0.999 |
| 200 | Many | 3066 | 67.97% | 0.55% | 0.49% | 30.98% | 0.746/0.747 | 0.999 |
| 200 | Medium | 695 | 65.32% | 0.29% | 0.72% | 33.67% | 0.707/0.708 | 0.998 |
| 200 | Few | 141 | 65.96% | 0.71% | 0.00% | 33.33% | 0.624/0.621 | 0.998 |

### G3 — Ep160 -> Ep180 Overall Transition Flow
| From Ep160 | N | -> Neither | -> Student_only | -> Teacher_only | -> Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 2771 | 2470 (89.1%) | 70 (2.5%) | 66 (2.4%) | 165 (6.0%) |
| Student_only | 187 | 74 (39.6%) | 16 (8.6%) | 12 (6.4%) | 85 (45.5%) |
| Teacher_only | 371 | 38 (10.2%) | 29 (7.8%) | 23 (6.2%) | 281 (75.7%) |
| Both | 573 | 24 (4.2%) | 18 (3.1%) | 13 (2.3%) | 518 (90.4%) |

### G3 — Diagnostic C (Ep200 Class Concentration & 3x3 True->Observed Flow)
- Class `R_c` (Student): min `0.0%`, median `33.2%`, mean `33.4%`, max `100.0%`, std `18.6%`; top-10 classes carry `44.4%` of Student wrong-label memorizations; Spearman(`R_c`, clean_count)=`-0.121`, Spearman(`R_c`, obs_count)=`-0.148`.

| True -> Observed | Noisy N | Student Mem% | EMA Mem% |
| --- | ---: | ---: | ---: |
| Many -> Many | 963 | 30.22% | 30.11% |
| Many -> Medium | 1270 | 33.54% | 33.39% |
| Many -> Few | 833 | 30.01% | 30.13% |
| Medium -> Many | 234 | 32.48% | 32.48% |
| Medium -> Medium | 262 | 34.35% | 34.73% |
| Medium -> Few | 199 | 35.18% | 36.18% |
| Few -> Many | 52 | 32.69% | 32.69% |
| Few -> Medium | 51 | 39.22% | 37.25% |
| Few -> Few | 38 | 28.95% | 28.95% |

### G3-E — Diagnostic A (Noisy-Sample Observed-Label Confidence & Margin)
| Epoch | Student p_obs (mean/med/q90) | Student m_obs>0% | EMA p_obs (mean/med/q90) | EMA m_obs>0% | Clean p_true Student/EMA |
| ---: | --- | ---: | --- | ---: | --- |
| 100 | 0.140 / 0.011 / 0.598 | 16.45% | 0.174 / 0.022 / 0.718 | 21.17% | 0.525 / 0.636 |
| 160 | 0.162 / 0.016 / 0.678 | 19.48% | 0.187 / 0.027 / 0.745 | 22.81% | 0.576 / 0.699 |
| 180 | 0.257 / 0.049 / 0.905 | 30.70% | 0.254 / 0.049 / 0.902 | 30.78% | 0.761 / 0.760 |
| 200 | 0.272 / 0.059 / 0.922 | 32.98% | 0.271 / 0.058 / 0.921 | 33.26% | 0.778 / 0.778 |

### G3-E — Diagnostic B (Teacher-Student Resonance on Noisy Samples)
| Epoch | Group | Noisy N | Neither | Student_only | Teacher_only | Both | Both S/E p_obs | corr(p_S, p_E) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 100 | Overall | 3902 | 73.68% | 5.15% | 9.87% | 11.30% | 0.721/0.763 | 0.717 |
| 100 | Many | 3066 | 73.55% | 5.28% | 10.08% | 11.09% | 0.724/0.777 | 0.705 |
| 100 | Medium | 695 | 74.24% | 4.32% | 9.78% | 11.65% | 0.717/0.730 | 0.763 |
| 100 | Few | 141 | 73.76% | 6.38% | 5.67% | 14.18% | 0.704/0.657 | 0.785 |
| 160 | Overall | 3902 | 72.12% | 5.07% | 8.41% | 14.40% | 0.714/0.751 | 0.785 |
| 160 | Many | 3066 | 72.34% | 4.96% | 8.25% | 14.45% | 0.718/0.756 | 0.786 |
| 160 | Medium | 695 | 71.08% | 5.76% | 9.21% | 13.96% | 0.692/0.728 | 0.767 |
| 160 | Few | 141 | 72.34% | 4.26% | 7.80% | 15.60% | 0.728/0.748 | 0.861 |
| 180 | Overall | 3902 | 65.43% | 3.79% | 3.87% | 26.91% | 0.762/0.757 | 0.952 |
| 180 | Many | 3066 | 65.43% | 3.78% | 3.85% | 26.94% | 0.768/0.763 | 0.954 |
| 180 | Medium | 695 | 65.47% | 3.45% | 3.74% | 27.34% | 0.742/0.740 | 0.943 |
| 180 | Few | 141 | 65.25% | 5.67% | 4.96% | 24.11% | 0.733/0.717 | 0.952 |
| 200 | Overall | 3902 | 66.20% | 0.54% | 0.82% | 32.44% | 0.727/0.725 | 0.998 |
| 200 | Many | 3066 | 66.37% | 0.62% | 0.82% | 32.19% | 0.737/0.735 | 0.998 |
| 200 | Medium | 695 | 65.90% | 0.29% | 0.58% | 33.24% | 0.704/0.703 | 0.999 |
| 200 | Few | 141 | 63.83% | 0.00% | 2.13% | 34.04% | 0.632/0.627 | 0.999 |

### G3-E — Ep160 -> Ep180 Overall Transition Flow
| From Ep160 | N | -> Neither | -> Student_only | -> Teacher_only | -> Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 2814 | 2421 (86.0%) | 99 (3.5%) | 92 (3.3%) | 202 (7.2%) |
| Student_only | 198 | 73 (36.9%) | 19 (9.6%) | 18 (9.1%) | 88 (44.4%) |
| Teacher_only | 328 | 36 (11.0%) | 21 (6.4%) | 24 (7.3%) | 247 (75.3%) |
| Both | 562 | 23 (4.1%) | 9 (1.6%) | 17 (3.0%) | 513 (91.3%) |

### G3-E — Diagnostic C (Ep200 Class Concentration & 3x3 True->Observed Flow)
- Class `R_c` (Student): min `0.0%`, median `30.8%`, mean `33.1%`, max `100.0%`, std `18.6%`; top-10 classes carry `43.7%` of Student wrong-label memorizations; Spearman(`R_c`, clean_count)=`-0.045`, Spearman(`R_c`, obs_count)=`-0.038`.

| True -> Observed | Noisy N | Student Mem% | EMA Mem% |
| --- | ---: | ---: | ---: |
| Many -> Many | 963 | 32.81% | 33.33% |
| Many -> Medium | 1270 | 32.99% | 32.83% |
| Many -> Few | 833 | 32.53% | 32.89% |
| Medium -> Many | 234 | 32.91% | 32.91% |
| Medium -> Medium | 262 | 32.82% | 33.21% |
| Medium -> Few | 199 | 35.18% | 35.68% |
| Few -> Many | 52 | 30.77% | 32.69% |
| Few -> Medium | 51 | 41.18% | 43.14% |
| Few -> Few | 38 | 28.95% | 31.58% |

### G4 — Diagnostic A (Noisy-Sample Observed-Label Confidence & Margin)
| Epoch | Student p_obs (mean/med/q90) | Student m_obs>0% | EMA p_obs (mean/med/q90) | EMA m_obs>0% | Clean p_true Student/EMA |
| ---: | --- | ---: | --- | ---: | --- |
| 100 | 0.140 / 0.011 / 0.598 | 16.45% | 0.174 / 0.022 / 0.718 | 21.17% | 0.525 / 0.636 |
| 160 | 0.162 / 0.016 / 0.678 | 19.48% | 0.187 / 0.027 / 0.745 | 22.81% | 0.576 / 0.699 |
| 180 | 0.257 / 0.049 / 0.903 | 30.86% | 0.254 / 0.048 / 0.901 | 30.73% | 0.764 / 0.761 |
| 200 | 0.272 / 0.058 / 0.921 | 32.93% | 0.271 / 0.056 / 0.922 | 32.91% | 0.781 / 0.780 |

### G4 — Diagnostic B (Teacher-Student Resonance on Noisy Samples)
| Epoch | Group | Noisy N | Neither | Student_only | Teacher_only | Both | Both S/E p_obs | corr(p_S, p_E) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 100 | Overall | 3902 | 73.68% | 5.15% | 9.87% | 11.30% | 0.721/0.763 | 0.717 |
| 100 | Many | 3066 | 73.55% | 5.28% | 10.08% | 11.09% | 0.724/0.777 | 0.705 |
| 100 | Medium | 695 | 74.24% | 4.32% | 9.78% | 11.65% | 0.717/0.730 | 0.763 |
| 100 | Few | 141 | 73.76% | 6.38% | 5.67% | 14.18% | 0.704/0.657 | 0.785 |
| 160 | Overall | 3902 | 72.12% | 5.07% | 8.41% | 14.40% | 0.714/0.751 | 0.785 |
| 160 | Many | 3066 | 72.34% | 4.96% | 8.25% | 14.45% | 0.718/0.756 | 0.786 |
| 160 | Medium | 695 | 71.08% | 5.76% | 9.21% | 13.96% | 0.692/0.728 | 0.767 |
| 160 | Few | 141 | 72.34% | 4.26% | 7.80% | 15.60% | 0.728/0.748 | 0.861 |
| 180 | Overall | 3902 | 65.43% | 3.84% | 3.72% | 27.01% | 0.763/0.756 | 0.954 |
| 180 | Many | 3066 | 65.39% | 3.88% | 3.62% | 27.10% | 0.767/0.761 | 0.956 |
| 180 | Medium | 695 | 65.61% | 3.17% | 3.74% | 27.48% | 0.744/0.739 | 0.945 |
| 180 | Few | 141 | 65.25% | 6.38% | 5.67% | 22.70% | 0.761/0.743 | 0.953 |
| 200 | Overall | 3902 | 66.38% | 0.72% | 0.69% | 32.21% | 0.730/0.729 | 0.998 |
| 200 | Many | 3066 | 66.67% | 0.82% | 0.75% | 31.77% | 0.742/0.740 | 0.998 |
| 200 | Medium | 695 | 65.90% | 0.29% | 0.29% | 33.53% | 0.704/0.704 | 0.999 |
| 200 | Few | 141 | 62.41% | 0.71% | 1.42% | 35.46% | 0.622/0.618 | 0.999 |

### G4 — Ep160 -> Ep180 Overall Transition Flow
| From Ep160 | N | -> Neither | -> Student_only | -> Teacher_only | -> Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 2814 | 2424 (86.1%) | 99 (3.5%) | 90 (3.2%) | 201 (7.1%) |
| Student_only | 198 | 70 (35.4%) | 21 (10.6%) | 20 (10.1%) | 87 (43.9%) |
| Teacher_only | 328 | 36 (11.0%) | 20 (6.1%) | 20 (6.1%) | 252 (76.8%) |
| Both | 562 | 23 (4.1%) | 10 (1.8%) | 15 (2.7%) | 514 (91.5%) |

### G4 — Diagnostic C (Ep200 Class Concentration & 3x3 True->Observed Flow)
- Class `R_c` (Student): min `0.0%`, median `32.3%`, mean `33.5%`, max `100.0%`, std `18.7%`; top-10 classes carry `43.5%` of Student wrong-label memorizations; Spearman(`R_c`, clean_count)=`-0.082`, Spearman(`R_c`, obs_count)=`-0.074`.

| True -> Observed | Noisy N | Student Mem% | EMA Mem% |
| --- | ---: | ---: | ---: |
| Many -> Many | 963 | 32.81% | 33.02% |
| Many -> Medium | 1270 | 32.60% | 32.36% |
| Many -> Few | 833 | 32.29% | 32.17% |
| Medium -> Many | 234 | 33.33% | 32.91% |
| Medium -> Medium | 262 | 33.21% | 33.21% |
| Medium -> Few | 199 | 35.18% | 35.68% |
| Few -> Many | 52 | 30.77% | 32.69% |
| Few -> Medium | 51 | 45.10% | 45.10% |
| Few -> Few | 38 | 31.58% | 31.58% |

## sym04

### G3-E — Diagnostic A (Noisy-Sample Observed-Label Confidence & Margin)
| Epoch | Student p_obs (mean/med/q90) | Student m_obs>0% | EMA p_obs (mean/med/q90) | EMA m_obs>0% | Clean p_true Student/EMA |
| ---: | --- | ---: | --- | ---: | --- |
| 160 | 0.026 / 0.000 / 0.026 | 3.29% | 0.029 / 0.000 / 0.037 | 3.86% | 0.494 / 0.602 |
| 180 | 0.044 / 0.000 / 0.070 | 5.64% | 0.044 / 0.000 / 0.070 | 5.50% | 0.679 / 0.702 |
| 200 | 0.049 / 0.000 / 0.085 | 6.23% | 0.049 / 0.000 / 0.085 | 6.30% | 0.715 / 0.714 |

### G3-E — Diagnostic B (Teacher-Student Resonance on Noisy Samples)
| Epoch | Group | Noisy N | Neither | Student_only | Teacher_only | Both | Both S/E p_obs | corr(p_S, p_E) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 160 | Overall | 4379 | 94.82% | 1.32% | 1.90% | 1.96% | 0.607/0.622 | 0.723 |
| 160 | Many | 3587 | 94.68% | 1.37% | 2.06% | 1.90% | 0.595/0.598 | 0.711 |
| 160 | Medium | 681 | 95.30% | 1.32% | 1.17% | 2.20% | 0.647/0.700 | 0.743 |
| 160 | Few | 111 | 96.40% | 0.00% | 0.90% | 2.70% | 0.659/0.772 | 0.903 |
| 180 | Overall | 4379 | 93.56% | 0.94% | 0.80% | 4.70% | 0.658/0.666 | 0.948 |
| 180 | Many | 3587 | 93.67% | 0.81% | 0.75% | 4.77% | 0.645/0.654 | 0.948 |
| 180 | Medium | 681 | 93.25% | 1.62% | 1.17% | 3.96% | 0.720/0.747 | 0.949 |
| 180 | Few | 111 | 91.89% | 0.90% | 0.00% | 7.21% | 0.729/0.658 | 0.965 |
| 200 | Overall | 4379 | 93.47% | 0.23% | 0.30% | 6.01% | 0.645/0.646 | 0.998 |
| 200 | Many | 3587 | 93.53% | 0.25% | 0.31% | 5.91% | 0.643/0.643 | 0.998 |
| 200 | Medium | 681 | 93.54% | 0.15% | 0.29% | 6.02% | 0.656/0.661 | 0.998 |
| 200 | Few | 111 | 90.99% | 0.00% | 0.00% | 9.01% | 0.645/0.648 | 0.999 |

### G3-E — Ep160 -> Ep180 Overall Transition Flow
| From Ep160 | N | -> Neither | -> Student_only | -> Teacher_only | -> Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 4152 | 4041 (97.3%) | 29 (0.7%) | 25 (0.6%) | 57 (1.4%) |
| Student_only | 58 | 29 (50.0%) | 6 (10.3%) | 2 (3.4%) | 21 (36.2%) |
| Teacher_only | 83 | 19 (22.9%) | 2 (2.4%) | 6 (7.2%) | 56 (67.5%) |
| Both | 86 | 8 (9.3%) | 4 (4.7%) | 2 (2.3%) | 72 (83.7%) |

### G3-E — Diagnostic C (Ep200 Class Concentration & 3x3 True->Observed Flow)
- Class `R_c` (Student): min `0.0%`, median `5.1%`, mean `6.6%`, max `50.0%`, std `9.0%`; top-10 classes carry `43.2%` of Student wrong-label memorizations; Spearman(`R_c`, clean_count)=`0.328`, Spearman(`R_c`, obs_count)=`0.269`.

| True -> Observed | Noisy N | Student Mem% | EMA Mem% |
| --- | ---: | ---: | ---: |
| Many -> Many | 1249 | 4.80% | 4.80% |
| Many -> Medium | 1241 | 5.56% | 5.64% |
| Many -> Few | 1097 | 8.39% | 8.48% |
| Medium -> Many | 229 | 6.55% | 6.55% |
| Medium -> Medium | 239 | 5.44% | 5.86% |
| Medium -> Few | 213 | 6.57% | 6.57% |
| Few -> Many | 37 | 5.41% | 5.41% |
| Few -> Medium | 42 | 11.90% | 11.90% |
| Few -> Few | 32 | 9.38% | 9.38% |

## Matched Causal Check: G4 vs G3-E on `cifar100n_real`

| Epoch | max |p_obs diff| | Student Mem (+gain / -drop) | EMA Mem (+gain / -drop) | Few Student (+gain / -drop) |
| ---: | ---: | --- | --- | --- |
| 160 | 0.00e+00 | +0 / -0 | +0 / -0 | +0 / -0 |
| 180 | 1.35e-01 | +23 / -17 | +5 / -7 | +1 / -2 |
| 200 | 9.65e-02 | +9 / -11 | +6 / -20 | +3 / -0 |

## Clean vs Noisy Pre-Audit (Ep160 Teacher_only, Enrichment & Signal AUROC)

### cifar100n_real:G3@160 (base Noisy=35.97%)
- `Few -> Medium` Noisy (`n=51`): Ep160 N=34, S=5, T=4, B=8 | Ep180: N=32, S=2, T=0, B=17

| Subset | Total | Neither | Student_only | Teacher_only | Both | TO pt/mt | TO ps/ms | TO ent_s/ent_t | TO->Both@180 | TO alt_cls_stable% |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| Clean | 6945 | 1197 (17.2%) | 253 (3.6%) | 1188 (17.1%) | 4307 (62.0%) | 0.704/+2.20 | 0.141/-1.57 | 1.78/1.04 | 81.6% (969) | 27.9% |
| Noisy | 3902 | 2771 (71.0%) | 187 (4.8%) | 371 (9.5%) | 573 (14.7%) | 0.566/+1.39 | 0.121/-1.78 | 1.84/1.49 | 75.7% (281) | 24.5% |

| Online Signal Gate | Selected | Noisy | Clean | Noisy% | Enrichment | Noisy Recall | Few->Med | Ep180 New Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_Teacher_only` | 1559 | 371 | 1188 | 23.80% | 0.66x | 9.51% | 4 | 310 |
| `Teacher_only & pt >= 0.7` | 777 | 118 | 659 | 15.19% | 0.42x | 3.02% | 1 | 111 |
| `Teacher_only & pt < 0.5` | 419 | 154 | 265 | 36.75% | 1.02x | 3.95% | 3 | 116 |
| `Teacher_only & max_ps>=0.6 & ms<-2` | 236 | 61 | 175 | 25.85% | 0.72x | 1.56% | 0 | 52 |
| `Teacher_only & stable_alt(100->160)` | 423 | 91 | 332 | 21.51% | 0.60x | 2.33% | 1 | 76 |
| `Teacher_only & pt>=0.5 & stable_alt` | 352 | 67 | 285 | 19.03% | 0.53x | 1.72% | 1 | 59 |
| `Student_only` | 440 | 187 | 253 | 42.50% | 1.18x | 4.79% | 5 | 0 |
| `Both` | 4880 | 573 | 4307 | 11.74% | 0.33x | 14.68% | 8 | 0 |
| `Neither (all)` | 3968 | 2771 | 1197 | 69.83% | 1.94x | 71.01% | 34 | 235 |
| `Neither & ps < 0.1` | 3492 | 2533 | 959 | 72.54% | 2.02x | 64.92% | 30 | 155 |
| `Neither & max_pt >= 0.7` | 1422 | 1089 | 333 | 76.58% | 2.13x | 27.91% | 9 | 39 |
| `EM_Bayes_clean_posterior < 0.5` | 2539 | 2056 | 483 | 80.98% | 2.25x | 52.69% | 22 | 49 |
| `EM_Bayes_clean_posterior < 0.2` | 1889 | 1593 | 296 | 84.33% | 2.34x | 40.83% | 12 | 18 |

| Continuous Score (AUROC: Noisy=1 vs Clean=0) | Scope | AUROC |
| --- | --- | ---: |
| `1_minus_p_obs_T` | All TRAIN | 0.8600 |
| `1_minus_p_obs_S` | All TRAIN | 0.8264 |
| `non_obs_max_p_T_minus_p_obs_T` | All TRAIN | 0.8413 |
| `entropy_T` | All TRAIN | 0.7077 |
| `p_obs_T_minus_p_obs_S` | All TRAIN | 0.3748 |
| `1_minus_em_bayes_clean_posterior_T` | All TRAIN | 0.8735 |
| `em_fc_loss_T` | All TRAIN | 0.8912 |
| `1_minus_p_obs_T_inside_Teacher_only` | Inside Teacher_only | 0.6658 |
| `entropy_T_inside_Teacher_only` | Inside Teacher_only | 0.6614 |
| `1_minus_r_bayes_clean_inside_Teacher_only` | Inside Teacher_only | 0.7237 |

### cifar100n_real:G3-E@160 (base Noisy=35.97%)
- `Few -> Medium` Noisy (`n=51`): Ep160 N=34, S=5, T=3, B=9 | Ep180: N=29, S=4, T=4, B=14

| Subset | Total | Neither | Student_only | Teacher_only | Both | TO pt/mt | TO ps/ms | TO ent_s/ent_t | TO->Both@180 | TO alt_cls_stable% |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| Clean | 6945 | 1285 (18.5%) | 234 (3.4%) | 1096 (15.8%) | 4330 (62.3%) | 0.668/+2.05 | 0.133/-1.70 | 1.77/1.18 | 83.3% (913) | 26.5% |
| Noisy | 3902 | 2814 (72.1%) | 198 (5.1%) | 328 (8.4%) | 562 (14.4%) | 0.516/+1.18 | 0.131/-1.71 | 1.82/1.65 | 75.3% (247) | 19.8% |

| Online Signal Gate | Selected | Noisy | Clean | Noisy% | Enrichment | Noisy Recall | Few->Med | Ep180 New Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_Teacher_only` | 1424 | 328 | 1096 | 23.03% | 0.64x | 8.41% | 3 | 268 |
| `Teacher_only & pt >= 0.7` | 629 | 85 | 544 | 13.51% | 0.38x | 2.18% | 0 | 78 |
| `Teacher_only & pt < 0.5` | 480 | 171 | 309 | 35.62% | 0.99x | 4.38% | 3 | 125 |
| `Teacher_only & max_ps>=0.6 & ms<-2` | 208 | 50 | 158 | 24.04% | 0.67x | 1.28% | 0 | 44 |
| `Teacher_only & stable_alt(100->160)` | 355 | 65 | 290 | 18.31% | 0.51x | 1.67% | 0 | 53 |
| `Teacher_only & pt>=0.5 & stable_alt` | 274 | 43 | 231 | 15.69% | 0.44x | 1.10% | 0 | 39 |
| `Student_only` | 432 | 198 | 234 | 45.83% | 1.27x | 5.07% | 5 | 0 |
| `Both` | 4892 | 562 | 4330 | 11.49% | 0.32x | 14.40% | 9 | 0 |
| `Neither (all)` | 4099 | 2814 | 1285 | 68.65% | 1.91x | 72.12% | 34 | 301 |
| `Neither & ps < 0.1` | 3561 | 2534 | 1027 | 71.16% | 1.98x | 64.94% | 32 | 206 |
| `Neither & max_pt >= 0.7` | 1337 | 1013 | 324 | 75.77% | 2.11x | 25.96% | 8 | 49 |
| `EM_Bayes_clean_posterior < 0.5` | 2500 | 2036 | 464 | 81.44% | 2.26x | 52.18% | 22 | 67 |
| `EM_Bayes_clean_posterior < 0.2` | 1814 | 1549 | 265 | 85.39% | 2.37x | 39.70% | 15 | 19 |

| Continuous Score (AUROC: Noisy=1 vs Clean=0) | Scope | AUROC |
| --- | --- | ---: |
| `1_minus_p_obs_T` | All TRAIN | 0.8628 |
| `1_minus_p_obs_S` | All TRAIN | 0.8159 |
| `non_obs_max_p_T_minus_p_obs_T` | All TRAIN | 0.8412 |
| `entropy_T` | All TRAIN | 0.7146 |
| `p_obs_T_minus_p_obs_S` | All TRAIN | 0.3674 |
| `1_minus_em_bayes_clean_posterior_T` | All TRAIN | 0.8801 |
| `em_fc_loss_T` | All TRAIN | 0.8933 |
| `1_minus_p_obs_T_inside_Teacher_only` | Inside Teacher_only | 0.6770 |
| `entropy_T_inside_Teacher_only` | Inside Teacher_only | 0.6602 |
| `1_minus_r_bayes_clean_inside_Teacher_only` | Inside Teacher_only | 0.7497 |

### cifar100n_real:G4@160 (base Noisy=35.97%)
- `Few -> Medium` Noisy (`n=51`): Ep160 N=34, S=5, T=3, B=9 | Ep180: N=28, S=6, T=4, B=13

| Subset | Total | Neither | Student_only | Teacher_only | Both | TO pt/mt | TO ps/ms | TO ent_s/ent_t | TO->Both@180 | TO alt_cls_stable% |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| Clean | 6945 | 1285 (18.5%) | 234 (3.4%) | 1096 (15.8%) | 4330 (62.3%) | 0.668/+2.05 | 0.133/-1.70 | 1.77/1.18 | 83.9% (919) | 26.5% |
| Noisy | 3902 | 2814 (72.1%) | 198 (5.1%) | 328 (8.4%) | 562 (14.4%) | 0.516/+1.18 | 0.131/-1.71 | 1.82/1.65 | 76.8% (252) | 19.8% |

| Online Signal Gate | Selected | Noisy | Clean | Noisy% | Enrichment | Noisy Recall | Few->Med | Ep180 New Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_Teacher_only` | 1424 | 328 | 1096 | 23.03% | 0.64x | 8.41% | 3 | 272 |
| `Teacher_only & pt >= 0.7` | 629 | 85 | 544 | 13.51% | 0.38x | 2.18% | 0 | 78 |
| `Teacher_only & pt < 0.5` | 480 | 171 | 309 | 35.62% | 0.99x | 4.38% | 3 | 128 |
| `Teacher_only & max_ps>=0.6 & ms<-2` | 208 | 50 | 158 | 24.04% | 0.67x | 1.28% | 0 | 44 |
| `Teacher_only & stable_alt(100->160)` | 355 | 65 | 290 | 18.31% | 0.51x | 1.67% | 0 | 54 |
| `Teacher_only & pt>=0.5 & stable_alt` | 274 | 43 | 231 | 15.69% | 0.44x | 1.10% | 0 | 39 |
| `Student_only` | 432 | 198 | 234 | 45.83% | 1.27x | 5.07% | 5 | 0 |
| `Both` | 4892 | 562 | 4330 | 11.49% | 0.32x | 14.40% | 9 | 0 |
| `Neither (all)` | 4099 | 2814 | 1285 | 68.65% | 1.91x | 72.12% | 34 | 300 |
| `Neither & ps < 0.1` | 3561 | 2534 | 1027 | 71.16% | 1.98x | 64.94% | 32 | 206 |
| `Neither & max_pt >= 0.7` | 1337 | 1013 | 324 | 75.77% | 2.11x | 25.96% | 8 | 49 |
| `EM_Bayes_clean_posterior < 0.5` | 2500 | 2036 | 464 | 81.44% | 2.26x | 52.18% | 22 | 64 |
| `EM_Bayes_clean_posterior < 0.2` | 1814 | 1549 | 265 | 85.39% | 2.37x | 39.70% | 15 | 19 |

| Continuous Score (AUROC: Noisy=1 vs Clean=0) | Scope | AUROC |
| --- | --- | ---: |
| `1_minus_p_obs_T` | All TRAIN | 0.8628 |
| `1_minus_p_obs_S` | All TRAIN | 0.8159 |
| `non_obs_max_p_T_minus_p_obs_T` | All TRAIN | 0.8412 |
| `entropy_T` | All TRAIN | 0.7146 |
| `p_obs_T_minus_p_obs_S` | All TRAIN | 0.3674 |
| `1_minus_em_bayes_clean_posterior_T` | All TRAIN | 0.8801 |
| `em_fc_loss_T` | All TRAIN | 0.8933 |
| `1_minus_p_obs_T_inside_Teacher_only` | Inside Teacher_only | 0.6770 |
| `entropy_T_inside_Teacher_only` | Inside Teacher_only | 0.6602 |
| `1_minus_r_bayes_clean_inside_Teacher_only` | Inside Teacher_only | 0.7497 |

### sym04:G3-E@160 (base Noisy=40.37%)
- `Few -> Medium` Noisy (`n=42`): Ep160 N=39, S=0, T=1, B=2 | Ep180: N=37, S=1, T=0, B=4

| Subset | Total | Neither | Student_only | Teacher_only | Both | TO pt/mt | TO ps/ms | TO ent_s/ent_t | TO->Both@180 | TO alt_cls_stable% |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| Clean | 6468 | 1636 (25.3%) | 321 (5.0%) | 1096 (16.9%) | 3415 (52.8%) | 0.664/+2.08 | 0.127/-1.77 | 1.83/1.24 | 87.0% (954) | - |
| Noisy | 4379 | 4152 (94.8%) | 58 (1.3%) | 83 (1.9%) | 86 (2.0%) | 0.439/+1.07 | 0.107/-1.84 | 2.05/2.05 | 67.5% (56) | - |

| Online Signal Gate | Selected | Noisy | Clean | Noisy% | Enrichment | Noisy Recall | Few->Med | Ep180 New Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_Teacher_only` | 1179 | 83 | 1096 | 7.04% | 0.17x | 1.90% | 1 | 58 |
| `Teacher_only & pt >= 0.7` | 548 | 12 | 536 | 2.19% | 0.05x | 0.27% | 0 | 12 |
| `Teacher_only & pt < 0.5` | 380 | 57 | 323 | 15.00% | 0.37x | 1.30% | 0 | 35 |
| `Teacher_only & max_ps>=0.6 & ms<-2` | 170 | 12 | 158 | 7.06% | 0.17x | 0.27% | 1 | 9 |
| `Student_only` | 379 | 58 | 321 | 15.30% | 0.38x | 1.32% | 0 | 0 |
| `Both` | 3501 | 86 | 3415 | 2.46% | 0.06x | 1.96% | 2 | 0 |
| `Neither (all)` | 5788 | 4152 | 1636 | 71.73% | 1.78x | 94.82% | 39 | 86 |
| `Neither & ps < 0.1` | 5482 | 4085 | 1397 | 74.52% | 1.85x | 93.29% | 38 | 69 |
| `Neither & max_pt >= 0.7` | 2447 | 2070 | 377 | 84.59% | 2.10x | 47.27% | 8 | 8 |
| `EM_Bayes_clean_posterior < 0.5` | 4606 | 3846 | 760 | 83.50% | 2.07x | 87.83% | 34 | 14 |
| `EM_Bayes_clean_posterior < 0.2` | 4059 | 3573 | 486 | 88.03% | 2.18x | 81.59% | 29 | 3 |

| Continuous Score (AUROC: Noisy=1 vs Clean=0) | Scope | AUROC |
| --- | --- | ---: |
| `1_minus_p_obs_T` | All TRAIN | 0.9516 |
| `1_minus_p_obs_S` | All TRAIN | 0.9347 |
| `non_obs_max_p_T_minus_p_obs_T` | All TRAIN | 0.9053 |
| `entropy_T` | All TRAIN | 0.5646 |
| `p_obs_T_minus_p_obs_S` | All TRAIN | 0.3476 |
| `1_minus_em_bayes_clean_posterior_T` | All TRAIN | 0.9515 |
| `em_fc_loss_T` | All TRAIN | 0.9560 |
| `1_minus_p_obs_T_inside_Teacher_only` | Inside Teacher_only | 0.7538 |
| `entropy_T_inside_Teacher_only` | Inside Teacher_only | 0.7596 |
| `1_minus_r_bayes_clean_inside_Teacher_only` | Inside Teacher_only | 0.7714 |

