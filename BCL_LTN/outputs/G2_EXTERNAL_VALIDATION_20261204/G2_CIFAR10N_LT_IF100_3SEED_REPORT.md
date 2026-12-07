# CIFAR-10N-LT (IF=100, worse_label) 4-Arm 3-Seed Generalization Report

- Benchmark: `CIFAR-10N-LT IF=100 (worse_label, N=12,406, K=10)`
- All provenance, shared-seed init SHA256, and single-use TEST audits valid: `True`
- Metric groups note: `rank_quantile_k10_reporting_only (top-3 Many / mid-4 Medium / bottom-3 Few)` — this is a rank-quantile grouping for K=10 (classes 0..2 / 3..6 / 7..9) for reporting only, not identical in absolute threshold to CIFAR-100N.
- Scope note: CIFAR-10N-LT provides **cross-dataset / cross-class-count human-noise validation within the CIFAR-N family** (K=10 vs K=100), not full natural-image domain generalization.
- Statistics: `N=3` paired seeds (`ddof=1` sample std, per-seed deltas, win counts out of 3; no p-values claimed).

## 1. Three-Seed Summary (`mean ± std`, `ddof=1`)

| Arm | Eval Model | Overall | Many (top-3) | Medium (mid-4) | Few (bottom-3) | Dead Classes |
|---|---|---:|---:|---:|---:|---:|
| Original BCL | Student | 68.17 ± 0.78 | 62.19 ± 1.48 | 64.87 ± 0.91 | 78.56 ± 0.22 | 0.00 ± 0.00 |
| v2.1 (Estimator-only) | Student | 69.35 ± 1.44 | 73.14 ± 0.79 | 66.87 ± 1.31 | 68.86 ± 5.97 | 0.00 ± 0.00 |
| v2.1 (Estimator-only) | EMA | 69.28 ± 1.48 | 73.24 ± 0.99 | 66.71 ± 0.67 | 68.73 ± 5.95 | 0.00 ± 0.00 |
| v2.2 (Stabilized) | Student | 67.30 ± 0.70 | 76.37 ± 1.68 | 66.33 ± 2.83 | 59.52 ± 0.35 | 0.00 ± 0.00 |
| v2.2 (Stabilized) | EMA | 66.94 ± 0.69 | 77.13 ± 1.30 | 65.31 ± 2.39 | 58.91 ± 0.49 | 0.00 ± 0.00 |
| G2 (Frozen) | Student | 67.39 ± 0.53 | 76.39 ± 1.80 | 66.36 ± 2.55 | 59.78 ± 0.40 | 0.00 ± 0.00 |
| G2 (Frozen) | EMA | 67.06 ± 0.64 | 77.28 ± 1.37 | 65.31 ± 2.26 | 59.18 ± 0.31 | 0.00 ± 0.00 |

## 2. Paired Comparisons (`Δ_42 / Δ_43 / Δ_44`, Mean ± Std, Win Count)

| Comparison | Metric | Δ Seed 42 | Δ Seed 43 | Δ Seed 44 | Mean Δ ± Std | Win Count |
|---|---|---:|---:|---:|---:|---:|
| G2 Student - Orig BCL Student (Primary) | Overall | -1.09 | -1.34 | +0.10 | -0.78 ± 0.77 | 1/3 |
| G2 Student - Orig BCL Student (Primary) | Many | +13.17 | +15.77 | +13.67 | +14.20 ± 1.38 | 3/3 |
| G2 Student - Orig BCL Student (Primary) | Medium | +1.73 | -1.60 | +4.35 | +1.49 ± 2.98 | 2/3 |
| G2 Student - Orig BCL Student (Primary) | Few | -19.10 | -18.10 | -19.13 | -18.78 ± 0.59 | 0/3 |
| G2 Student - Orig BCL Student (Primary) | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |
| G2 EMA - Orig BCL Student (Secondary) | Overall | -1.28 | -1.77 | -0.28 | -1.11 ± 0.76 | 0/3 |
| G2 EMA - Orig BCL Student (Secondary) | Many | +14.27 | +16.03 | +14.97 | +15.09 ± 0.89 | 3/3 |
| G2 EMA - Orig BCL Student (Secondary) | Medium | +0.80 | -2.35 | +2.88 | +0.44 ± 2.63 | 2/3 |
| G2 EMA - Orig BCL Student (Secondary) | Few | -19.60 | -18.80 | -19.73 | -19.38 ± 0.50 | 0/3 |
| G2 EMA - Orig BCL Student (Secondary) | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |
| G2 Student - v2.1 Student | Overall | -2.68 | -2.93 | -0.25 | -1.95 ± 1.48 | 0/3 |
| G2 Student - v2.1 Student | Many | +3.33 | +5.67 | +0.73 | +3.24 ± 2.47 | 3/3 |
| G2 Student - v2.1 Student | Medium | -0.25 | -1.90 | +0.62 | -0.51 ± 1.28 | 1/3 |
| G2 Student - v2.1 Student | Few | -11.93 | -12.90 | -2.40 | -9.08 ± 5.80 | 0/3 |
| G2 Student - v2.1 Student | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |
| G2 EMA - v2.1 EMA | Overall | -2.71 | -3.46 | -0.48 | -2.22 ± 1.55 | 0/3 |
| G2 EMA - v2.1 EMA | Many | +4.17 | +6.07 | +1.87 | +4.03 ± 2.10 | 3/3 |
| G2 EMA - v2.1 EMA | Medium | -0.50 | -3.25 | -0.45 | -1.40 ± 1.60 | 0/3 |
| G2 EMA - v2.1 EMA | Few | -12.53 | -13.27 | -2.87 | -9.56 ± 5.80 | 0/3 |
| G2 EMA - v2.1 EMA | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |
| G2 Student - v2.2 Student | Overall | -0.01 | +0.30 | +0.00 | +0.10 ± 0.18 | 1/3 |
| G2 Student - v2.2 Student | Many | -0.10 | +0.23 | -0.07 | +0.02 ± 0.18 | 1/3 |
| G2 Student - v2.2 Student | Medium | +0.05 | +0.33 | -0.28 | +0.03 ± 0.30 | 2/3 |
| G2 Student - v2.2 Student | Few | -0.00 | +0.33 | +0.43 | +0.26 ± 0.23 | 2/3 |
| G2 Student - v2.2 Student | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |
| G2 EMA - v2.2 EMA | Overall | +0.07 | +0.16 | +0.14 | +0.12 ± 0.05 | 3/3 |
| G2 EMA - v2.2 EMA | Many | +0.10 | +0.27 | +0.07 | +0.14 ± 0.11 | 3/3 |
| G2 EMA - v2.2 EMA | Medium | -0.08 | +0.15 | -0.08 | +0.00 ± 0.13 | 1/3 |
| G2 EMA - v2.2 EMA | Few | +0.23 | +0.07 | +0.50 | +0.27 ± 0.22 | 3/3 |
| G2 EMA - v2.2 EMA | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |
| v2.2 EMA - v2.1 EMA | Overall | -2.78 | -3.62 | -0.62 | -2.34 ± 1.55 | 0/3 |
| v2.2 EMA - v2.1 EMA | Many | +4.07 | +5.80 | +1.80 | +3.89 ± 2.01 | 3/3 |
| v2.2 EMA - v2.1 EMA | Medium | -0.42 | -3.40 | -0.38 | -1.40 ± 1.73 | 0/3 |
| v2.2 EMA - v2.1 EMA | Few | -12.77 | -13.33 | -3.37 | -9.82 ± 5.60 | 0/3 |
| v2.2 EMA - v2.1 EMA | dead_class_count | +0.00 | +0.00 | +0.00 | +0.00 ± 0.00 | 0/3 |

## 3. Per-Class Test Accuracy (%, 3-Seed Mean ± Std)

| Class | Group | Orig BCL (Stu) | v2.1 (EMA) | v2.2 (EMA) | G2 (Stu) | G2 (EMA) |
|---|---|---:|---:|---:|---:|---:|
| 0: airplane | Many | 63.30 ± 0.90 | 58.80 ± 0.98 | 60.90 ± 1.56 | 59.87 ± 1.70 | 60.87 ± 1.74 |
| 1: automobile | Many | 57.03 ± 3.29 | 91.10 ± 5.98 | 98.17 ± 0.60 | 98.10 ± 0.53 | 98.20 ± 0.66 |
| 2: bird | Many | 66.23 ± 0.96 | 69.83 ± 2.47 | 72.33 ± 2.40 | 71.20 ± 3.85 | 72.77 ± 2.39 |
| 3: cat | Medium | 51.10 ± 3.12 | 50.77 ± 2.18 | 54.23 ± 7.74 | 53.10 ± 4.77 | 53.83 ± 7.04 |
| 4: deer | Medium | 61.10 ± 1.51 | 62.50 ± 1.14 | 56.77 ± 7.26 | 59.83 ± 6.57 | 57.07 ± 6.84 |
| 5: dog | Medium | 66.20 ± 2.40 | 70.43 ± 1.33 | 69.23 ± 4.16 | 68.87 ± 2.03 | 69.47 ± 3.90 |
| 6: frog | Medium | 81.07 ± 0.84 | 83.13 ± 1.10 | 81.00 ± 2.35 | 83.63 ± 1.31 | 80.87 ± 2.14 |
| 7: horse | Few | 78.33 ± 2.96 | 80.37 ± 2.50 | 82.00 ± 1.51 | 82.17 ± 1.34 | 82.03 ± 1.18 |
| 8: ship | Few | 80.63 ± 0.23 | 77.33 ± 0.65 | 79.73 ± 1.39 | 80.93 ± 1.52 | 79.83 ± 0.67 |
| 9: truck | Few | 76.70 ± 2.49 | 48.50 ± 18.74 | 15.00 ± 1.31 | 16.23 ± 0.91 | 15.67 ± 1.42 |
