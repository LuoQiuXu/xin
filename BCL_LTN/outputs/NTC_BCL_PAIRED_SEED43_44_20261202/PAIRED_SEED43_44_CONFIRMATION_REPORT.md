# NTC-BCL v2 vs v2.1 Estimator-only Paired Multi-Seed Confirmation Report

- Audit Status: **PASSED**
- Seeds: `[42, 43, 44]` (n=3; sample std with ddof=1; no statistical significance claim for n=3; no seed cherry-picking)
- Isolation checks: official TEST binary untouched (`official_test_opens==1` per completed run, read strictly from existing artifacts); `truth/` never read.

## Per-Seed Pairing Integrity Checks

| Seed | Init Model SHA256 (prefix) | Indices Array SHA (prefix) | Test File SHA256 (prefix) | Same Epoch Order (200 ep) | Method Identity Verified | Updates | Test Opens | Status |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |
| 42 | `11c52fe9e2b082b0` | `e0d58a4d2700c460` | `4b67687d9933c4db` | `True` | `True` | `True` | `True` | `PASS` |
| 43 | `e0331cf2eb7aefbe` | `e0d58a4d2700c460` | `4b67687d9933c4db` | `True` | `True` | `True` | `True` | `PASS` |
| 44 | `5571242b5af0162a` | `e0d58a4d2700c460` | `4b67687d9933c4db` | `True` | `True` | `True` | `True` | `PASS` |

## Primary Table: EMA Teacher Official TEST (%)

| Metric | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff (Est - Leg) | Seed 42 (Est-Leg) | Seed 43 (Est-Leg) | Seed 44 (Est-Leg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 41.77% ± 0.22% | 42.21% ± 0.16% | +0.44% ± +0.26% | 42.39-41.82 (+0.57) | 42.11-41.97 (+0.14) | 42.13-41.53 (+0.60) |
| Many | 53.36% ± 0.54% | 54.54% ± 0.58% | +1.18% ± +0.25% | 54.34-52.94 (+1.40) | 54.09-53.17 (+0.91) | 55.20-53.97 (+1.23) |
| Medium | 44.09% ± 0.45% | 43.71% ± 0.60% | -0.37% ± +0.43% | 43.03-43.80 (-0.77) | 44.17-44.60 (-0.43) | 43.94-43.86 (+0.09) |
| Few | 25.56% ± 1.14% | 26.07% ± 1.49% | +0.51% ± +0.63% | 27.70-26.53 (+1.17) | 25.73-25.83 (-0.10) | 24.77-24.30 (+0.47) |

## Secondary Table: Student Official TEST (%)

| Metric | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff (Est - Leg) | Seed 42 (Est-Leg) | Seed 43 (Est-Leg) | Seed 44 (Est-Leg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 41.85% ± 0.17% | 42.06% ± 0.18% | +0.21% ± +0.14% | 42.26-42.02 (+0.24) | 41.90-41.84 (+0.06) | 42.02-41.68 (+0.34) |
| Many | 53.46% ± 0.37% | 54.34% ± 0.77% | +0.89% ± +0.45% | 53.89-53.40 (+0.49) | 53.91-53.11 (+0.80) | 55.23-53.86 (+1.37) |
| Medium | 44.08% ± 0.31% | 43.72% ± 0.26% | -0.35% ± +0.12% | 43.46-43.83 (-0.37) | 43.97-44.43 (-0.46) | 43.74-43.97 (-0.23) |
| Few | 25.70% ± 0.92% | 25.79% ± 1.38% | +0.09% ± +0.50% | 27.30-26.63 (+0.67) | 25.47-25.67 (-0.20) | 24.60-24.80 (-0.20) |

## Few Per-Class TEST Distribution (30 Few Classes, EMA Teacher & Student)

| Method | Evaluator | Min Acc (mean ± std) | <10% Classes (mean ± std) | 0% Classes (mean ± std) |
| --- | --- | ---: | ---: | ---: |
| legacy_v2 | ema_teacher | 0.00% ± 0.00% | 7.67 ± 1.53 | 1.33 ± 0.58 |
| legacy_v2 | student | 0.00% ± 0.00% | 7.67 ± 1.53 | 1.33 ± 0.58 |
| estimator_only | ema_teacher | 3.67% ± 0.58% | 7.00 ± 2.00 | 0.00 ± 0.00 |
| estimator_only | student | 3.33% ± 0.58% | 6.67 ± 1.53 | 0.00 ± 0.00 |

## Estimator Error Summary (Final EM Epoch)

| Metric | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff (Est - Leg) |
| --- | ---: | ---: | ---: |
| realized_noise_rate | 0.35973 ± 0.00000 | 0.35973 ± 0.00000 | +0.00000 ± +0.00000 |
| raw_estimated_noise_rate | 0.26894 ± 0.00309 | 0.31230 ± 0.00369 | +0.04336 ± +0.00385 |
| blended_estimated_noise_rate | 0.27472 ± 0.00341 | 0.32199 ± 0.00505 | +0.04727 ± +0.00482 |
| blended_T_mae | 0.00664 ± 0.00004 | 0.00654 ± 0.00001 | -0.00010 ± +0.00004 |
| blended_T_diag_mae | 0.16775 ± 0.00293 | 0.14878 ± 0.00266 | -0.01897 ± +0.00040 |
| blended_row_tv_mean | 0.33216 ± 0.00190 | 0.32717 ± 0.00065 | -0.00500 ± +0.00201 |
| blended_prior_mae | 0.00344 ± 0.00006 | 0.00281 ± 0.00006 | -0.00063 ± +0.00004 |
| blended_prior_kl | 0.12817 ± 0.00534 | 0.09172 ± 0.00474 | -0.03645 ± +0.00402 |
| blended_many_T_diag_mae | 0.14973 ± 0.00317 | N/A | N/A |
| blended_med_T_diag_mae | 0.14226 ± 0.00420 | N/A | N/A |
| blended_few_T_diag_mae | 0.21851 ± 0.00223 | N/A | N/A |
| blended_many_row_tv_mean | N/A | N/A | N/A |
| blended_med_row_tv_mean | N/A | N/A | N/A |
| blended_few_row_tv_mean | N/A | N/A | N/A |
| blended_many_prior_mae | N/A | N/A | N/A |
| blended_med_prior_mae | N/A | N/A | N/A |
| blended_few_prior_mae | N/A | N/A | N/A |

## TRAIN Clean Accuracy & Wrong-Label Memorization (Epoch 160 / 180 / 200)

| Epoch | Model | Metric | Group | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 160 | EMA Teacher | Clean Acc% | Overall | 75.21% ± 1.82% | 77.76% ± 1.14% | +2.55% ± +0.68% |
| 160 | EMA Teacher | Clean Acc% | Many | 76.65% ± 1.85% | 79.67% ± 1.07% | +3.02% ± +0.80% |
| 160 | EMA Teacher | Clean Acc% | Medium | 70.58% ± 2.18% | 70.51% ± 1.93% | -0.07% ± +0.76% |
| 160 | EMA Teacher | Clean Acc% | Few | 53.66% ± 1.22% | 56.10% ± 3.23% | +2.44% ± +2.44% |
| 160 | EMA Teacher | Wrong-Label Mem% | Overall | 24.18% ± 1.22% | 24.13% ± 0.43% | -0.04% ± +1.23% |
| 160 | EMA Teacher | Wrong-Label Mem% | Many | 24.24% ± 1.43% | 23.42% ± 0.59% | -0.83% ± +1.46% |
| 160 | EMA Teacher | Wrong-Label Mem% | Medium | 23.93% ± 0.58% | 26.81% ± 0.60% | +2.88% ± +0.25% |
| 160 | EMA Teacher | Wrong-Label Mem% | Few | 23.88% ± 1.64% | 26.48% ± 2.05% | +2.60% ± +3.20% |
| 160 | Student | Clean Acc% | Overall | 58.68% ± 3.07% | 63.94% ± 0.80% | +5.26% ± +2.62% |
| 160 | Student | Clean Acc% | Many | 59.69% ± 3.10% | 66.26% ± 1.39% | +6.57% ± +1.96% |
| 160 | Student | Clean Acc% | Medium | 55.82% ± 3.52% | 54.25% ± 2.66% | -1.56% ± +5.93% |
| 160 | Student | Clean Acc% | Few | 40.85% ± 5.21% | 42.68% ± 4.27% | +1.83% ± +7.97% |
| 160 | Student | Wrong-Label Mem% | Overall | 17.89% ± 1.00% | 19.07% ± 1.50% | +1.18% ± +2.03% |
| 160 | Student | Wrong-Label Mem% | Many | 18.65% ± 0.82% | 18.93% ± 1.63% | +0.28% ± +1.92% |
| 160 | Student | Wrong-Label Mem% | Medium | 15.16% ± 1.83% | 19.95% ± 2.40% | +4.80% ± +2.58% |
| 160 | Student | Wrong-Label Mem% | Few | 14.89% ± 4.31% | 17.73% ± 2.46% | +2.84% ± +6.77% |
| 180 | EMA Teacher | Clean Acc% | Overall | 82.11% ± 0.27% | 82.77% ± 0.18% | +0.66% ± +0.45% |
| 180 | EMA Teacher | Clean Acc% | Many | 83.17% ± 0.30% | 84.18% ± 0.20% | +1.02% ± +0.50% |
| 180 | EMA Teacher | Clean Acc% | Medium | 78.66% ± 0.99% | 77.91% ± 0.35% | -0.75% ± +0.98% |
| 180 | EMA Teacher | Clean Acc% | Few | 66.67% ± 4.62% | 63.41% ± 4.22% | -3.25% ± +4.93% |
| 180 | EMA Teacher | Wrong-Label Mem% | Overall | 31.60% ± 0.47% | 31.61% ± 0.69% | +0.01% ± +0.55% |
| 180 | EMA Teacher | Wrong-Label Mem% | Many | 31.78% ± 0.46% | 31.28% ± 0.75% | -0.50% ± +0.69% |
| 180 | EMA Teacher | Wrong-Label Mem% | Medium | 30.89% ± 1.54% | 32.57% ± 1.01% | +1.68% ± +1.62% |
| 180 | EMA Teacher | Wrong-Label Mem% | Few | 31.21% ± 2.84% | 34.04% ± 3.25% | +2.84% ± +4.96% |
| 180 | Student | Clean Acc% | Overall | 82.14% ± 1.00% | 82.19% ± 0.56% | +0.06% ± +0.45% |
| 180 | Student | Clean Acc% | Many | 83.36% ± 1.05% | 83.65% ± 0.50% | +0.30% ± +0.57% |
| 180 | Student | Clean Acc% | Medium | 77.88% ± 1.13% | 76.80% ± 0.57% | -1.08% ± +0.68% |
| 180 | Student | Clean Acc% | Few | 65.85% ± 4.27% | 64.63% ± 3.66% | -1.22% ± +4.00% |
| 180 | Student | Wrong-Label Mem% | Overall | 31.49% ± 0.77% | 31.98% ± 1.14% | +0.50% ± +0.43% |
| 180 | Student | Wrong-Label Mem% | Many | 31.72% ± 0.43% | 31.50% ± 1.03% | -0.23% ± +0.61% |
| 180 | Student | Wrong-Label Mem% | Medium | 30.02% ± 2.40% | 33.62% ± 1.73% | +3.60% ± +1.50% |
| 180 | Student | Wrong-Label Mem% | Few | 33.57% ± 2.17% | 34.52% ± 2.28% | +0.95% ± +3.64% |
| 200 | EMA Teacher | Clean Acc% | Overall | 83.10% ± 0.39% | 83.86% ± 0.23% | +0.76% ± +0.32% |
| 200 | EMA Teacher | Clean Acc% | Many | 84.05% ± 0.49% | 85.15% ± 0.12% | +1.09% ± +0.44% |
| 200 | EMA Teacher | Clean Acc% | Medium | 80.29% ± 0.28% | 79.47% ± 0.34% | -0.81% ± +0.54% |
| 200 | EMA Teacher | Clean Acc% | Few | 67.28% ± 4.74% | 66.26% ± 3.52% | -1.02% ± +3.36% |
| 200 | EMA Teacher | Wrong-Label Mem% | Overall | 33.43% ± 0.34% | 33.83% ± 0.85% | +0.40% ± +0.53% |
| 200 | EMA Teacher | Wrong-Label Mem% | Many | 33.52% ± 0.04% | 33.21% ± 0.78% | -0.30% ± +0.76% |
| 200 | EMA Teacher | Wrong-Label Mem% | Medium | 32.61% ± 1.83% | 35.92% ± 1.12% | +3.31% ± +0.80% |
| 200 | EMA Teacher | Wrong-Label Mem% | Few | 35.46% ± 2.56% | 36.88% ± 3.09% | +1.42% ± +1.88% |
| 200 | Student | Clean Acc% | Overall | 83.17% ± 0.51% | 83.96% ± 0.26% | +0.79% ± +0.28% |
| 200 | Student | Clean Acc% | Many | 84.12% ± 0.60% | 85.24% ± 0.23% | +1.12% ± +0.38% |
| 200 | Student | Clean Acc% | Medium | 80.35% ± 0.26% | 79.77% ± 0.20% | -0.59% ± +0.43% |
| 200 | Student | Clean Acc% | Few | 67.48% ± 4.06% | 65.24% ± 3.71% | -2.24% ± +3.13% |
| 200 | Student | Wrong-Label Mem% | Overall | 33.51% ± 0.41% | 33.90% ± 0.87% | +0.38% ± +0.52% |
| 200 | Student | Wrong-Label Mem% | Many | 33.62% ± 0.27% | 33.22% ± 0.80% | -0.39% ± +0.57% |
| 200 | Student | Wrong-Label Mem% | Medium | 32.95% ± 1.50% | 36.12% ± 1.37% | +3.17% ± +0.75% |
| 200 | Student | Wrong-Label Mem% | Few | 34.04% ± 3.09% | 37.59% ± 2.56% | +3.55% ± +3.75% |
