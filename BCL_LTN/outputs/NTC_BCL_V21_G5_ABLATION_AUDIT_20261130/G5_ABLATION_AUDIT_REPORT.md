# NTC-BCL v2.1 G5 (LSRG) 2x2 Causal Ablation Audit — cifar100n_real (Seed 42)

- Strictly controlled baseline: `A0 = G3-E` (`50d57e9`); G5 runs branched cleanly at `77b2812` (`v2_source_dirty=False`).
- Audit leakage guarantees: `official_test_opens=0`, offline TRAIN `truth_opens=7`.

## 1. Strict Pre-Gate Causal Parity Check (Epochs 1–160 vs A0)

| Arm | Ep40/100/160 SHA Equal (Student & EMA) | Ep1–160 Max Loss Diff | Ep20–160 Max EM T/pi Diff | Sample Order Equal | First SGD Diff Epoch |
| --- | --- | ---: | ---: | --- | ---: |
| A2_G5_BCL | True | 0.00e+00 | 0.00e+00 | True | 161 |
| A1_G5_FC | True | 0.00e+00 | 0.00e+00 | True | 161 |
| A3_G5_JOINT | True | 0.00e+00 | 0.00e+00 | True | 161 |

## 2. Official TEST, Wrong-Label Memorization & Clean Preservation (2x2 Matrix)

| Arm | Student TEST (O / Ma / Me / Fe) | EMA TEST (O / Ma / Me / Fe) | Ep200 Mem% (S / E) | Ep160->200 (+new / -drop) | Few->Med (/51) | Clean Few (Ep200) |
| --- | --- | --- | --- | --- | ---: | ---: |
| A0_G3E | 42.12 / 55.11 / 44.29 / 24.43 | 42.11 / 55.26 / 43.89 / 24.70 | 32.98% / 33.26% | +636 / -109 | 21 | 70.12% |
| A2_G5_BCL | 42.26 / 55.43 / 44.26 / 24.57 | 42.17 / 55.46 / 43.86 / 24.70 | 33.03% / 33.06% | +633 / -104 | 23 | 69.51% |
| A1_G5_FC | 42.77 / 57.43 / 44.74 / 23.37 | 42.65 / 57.60 / 44.14 / 23.47 | 32.47% / 32.16% | +619 / -112 | 21 | 67.07% |
| A3_G5_JOINT | 42.68 / 57.43 / 44.49 / 23.37 | 42.66 / 57.49 / 44.09 / 23.70 | 32.52% / 32.29% | +617 / -108 | 20 | 67.07% |

## 3. 2x2 Factorial Main Effects & Interaction

| Metric | Delta A2 (G5-BCL) | Delta A1 (G5-FC) | Delta A3 (G5-Joint) | FC Main Effect | BCL Main Effect | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `student_overall` | +0.14 | +0.65 | +0.56 | +0.54 | +0.02 | -0.23 |
| `student_many` | +0.31 | +2.31 | +2.31 | +2.16 | +0.16 | -0.31 |
| `student_medium` | -0.03 | +0.46 | +0.20 | +0.34 | -0.14 | -0.23 |
| `student_few` | +0.13 | -1.07 | -1.07 | -1.13 | +0.07 | -0.13 |
| `ema_overall` | +0.06 | +0.54 | +0.55 | +0.51 | +0.04 | -0.05 |
| `ep200_student_mem_pct` | +0.05 | -0.51 | -0.46 | -0.51 | +0.05 | +0.00 |
| `ep200_ema_mem_pct` | -0.21 | -1.10 | -0.97 | -0.94 | -0.04 | +0.33 |
| `ep200_few_to_med_mem_of_51` | +2.00 | +0.00 | -1.00 | -1.50 | +0.50 | -3.00 |
| `ep200_clean_train_many` | -0.17 | +2.26 | +2.26 | +2.34 | -0.09 | +0.17 |
| `ep200_clean_train_few` | -0.61 | -3.05 | -3.05 | -2.74 | -0.30 | +0.61 |

## 4. Resonance Buckets on Noisy TRAIN (Ep160 -> Ep180 -> Ep200, N=3,902)

| Arm | Epoch | Neither | Student_only | Teacher_only | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0_G3E | 160 | 2814 (72.12%) | 198 (5.07%) | 328 (8.41%) | 562 (14.40%) |
| A0_G3E | 180 | 2553 (65.43%) | 148 (3.79%) | 151 (3.87%) | 1050 (26.91%) |
| A0_G3E | 200 | 2583 (66.20%) | 21 (0.54%) | 32 (0.82%) | 1266 (32.44%) |
| A2_G5_BCL | 160 | 2814 (72.12%) | 198 (5.07%) | 328 (8.41%) | 562 (14.40%) |
| A2_G5_BCL | 180 | 2559 (65.58%) | 151 (3.87%) | 143 (3.66%) | 1049 (26.88%) |
| A2_G5_BCL | 200 | 2584 (66.22%) | 28 (0.72%) | 29 (0.74%) | 1261 (32.32%) |
| A1_G5_FC | 160 | 2814 (72.12%) | 198 (5.07%) | 328 (8.41%) | 562 (14.40%) |
| A1_G5_FC | 180 | 2591 (66.40%) | 139 (3.56%) | 140 (3.59%) | 1032 (26.45%) |
| A1_G5_FC | 200 | 2614 (66.99%) | 33 (0.85%) | 21 (0.54%) | 1234 (31.62%) |
| A3_G5_JOINT | 160 | 2814 (72.12%) | 198 (5.07%) | 328 (8.41%) | 562 (14.40%) |
| A3_G5_JOINT | 180 | 2594 (66.48%) | 137 (3.51%) | 134 (3.43%) | 1037 (26.58%) |
| A3_G5_JOINT | 200 | 2604 (66.74%) | 38 (0.97%) | 29 (0.74%) | 1231 (31.55%) |

## 5. Offline Clean vs Noisy G5 Gate Protection (Ep160 & Ep195)

| Arm | Epoch | Clean mean g (O / Ma / Me / Fe) | Noisy mean g | Noisy Few->Med mean g | Few->Med r<0.5% |
| --- | ---: | --- | ---: | ---: | ---: |
| A2_G5_BCL | 160 | 0.939 / 0.953 / 0.884 / 0.783 | 0.604 | 0.677 | 43.1% |
| A2_G5_BCL | 195 | 0.959 / 0.970 / 0.914 / 0.845 | 0.659 | 0.742 | 33.3% |
| A1_G5_FC | 160 | 0.939 / 0.953 / 0.884 / 0.783 | 0.604 | 0.677 | 43.1% |
| A1_G5_FC | 195 | 0.954 / 0.968 / 0.902 / 0.814 | 0.618 | 0.706 | 37.3% |
| A3_G5_JOINT | 160 | 0.939 / 0.953 / 0.884 / 0.783 | 0.604 | 0.677 | 43.1% |
| A3_G5_JOINT | 195 | 0.954 / 0.968 / 0.902 / 0.814 | 0.619 | 0.705 | 39.2% |

## 6. Contrastive Positive Mass & Prototype Health (Ep200)

| Arm | dir_mean_cos | semantic_pos_mass | instance_pos_min | Ep200 Clean Train (O / Ma / Me / Fe) |
| --- | ---: | ---: | ---: | --- |
| A0_G3E | 0.0483 | 2.9525 | 1.0000 | 84.84 / 86.11 / 80.06 / 70.12 |
| A2_G5_BCL | 0.0269 | 2.3769 | 1.0000 | 84.74 / 85.93 / 80.45 / 69.51 |
| A1_G5_FC | 0.0535 | 3.6339 | 1.0000 | 86.65 / 88.36 / 80.16 / 67.07 |
| A3_G5_JOINT | 0.0357 | 2.8491 | 1.0000 | 86.65 / 88.36 / 80.16 / 67.07 |
