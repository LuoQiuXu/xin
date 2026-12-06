# CIFAR-100N Real Paired 3-Seed Comparison: Original BCL vs Frozen G2

- Benchmark: `cifar100n_real` (`IF=100`, `N=10,847`, `K=100`, Seeds `42 / 43 / 44`)
- All provenance & single-use TEST audits valid: `True`
- Primary evaluation convention: **Original BCL Student vs G2 Student** (fair single-model control, since Original BCL has no EMA teacher); **G2 EMA** is reported separately as a secondary reference.
- Statistical note: `N=3` paired seeds (`ddof=1` sample std, per-seed deltas, win counts out of 3; no p-values claimed).

## 1. Per-Seed Final TEST Metrics (%)

| Seed | Arm | Eval Model | Overall | Many | Medium | Few | Dead (`0%`) | Few `<=5%` | Init SHA Match |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 42 | Original BCL | Student | 39.73 | 50.23 | 41.14 | 25.83 | 1 | 2 | `True` |
| 42 | G2 (frozen) | Student | 42.50 | 54.34 | 43.14 | 27.93 | 1 | 1 | `True` |
| 42 | G2 (frozen) | EMA (ref) | 42.53 | 54.43 | 42.74 | 28.40 | 1 | 2 | `True` |
| 43 | Original BCL | Student | 40.00 | 48.97 | 42.51 | 26.60 | 1 | 3 | `True` |
| 43 | G2 (frozen) | Student | 42.15 | 54.71 | 43.51 | 25.90 | 0 | 4 | `True` |
| 43 | G2 (frozen) | EMA (ref) | 42.09 | 54.63 | 43.37 | 25.97 | 0 | 4 | `True` |
| 44 | Original BCL | Student | 39.27 | 49.26 | 41.89 | 24.57 | 1 | 6 | `True` |
| 44 | G2 (frozen) | Student | 41.79 | 54.86 | 43.40 | 24.67 | 0 | 4 | `True` |
| 44 | G2 (frozen) | EMA (ref) | 41.87 | 54.69 | 43.46 | 25.07 | 0 | 3 | `True` |

## 2. Three-Seed Summary (`mean ± std`, `ddof=1`)

| Arm & Model | Overall | Many | Medium | Few | Dead (`0%`) | Few `<=5%` |
|---|---:|---:|---:|---:|---:|---:|
| Original BCL (Student) | 39.67 ± 0.37 | 49.49 ± 0.66 | 41.85 ± 0.69 | 25.67 ± 1.03 | 1.00 ± 0.00 | 3.67 ± 2.08 |
| G2 (Student) | 42.15 ± 0.36 | 54.64 ± 0.27 | 43.35 ± 0.19 | 26.17 ± 1.65 | 0.33 ± 0.58 | 3.00 ± 1.73 |
| G2 (EMA) | 42.16 ± 0.34 | 54.58 ± 0.14 | 43.19 ± 0.39 | 26.48 ± 1.72 | 0.33 ± 0.58 | 3.00 ± 1.00 |

## 3. Paired Deltas (`G2 - Original BCL`)

| Comparison | Metric | Δ Seed 42 | Δ Seed 43 | Δ Seed 44 | Mean Δ ± Std | Win Count |
|---|---|---:|---:|---:|---:|---:|
| Primary: G2 Student - Orig BCL Student | Overall | +2.77 | +2.15 | +2.52 | +2.48 ± 0.31 | 3/3 |
| Primary: G2 Student - Orig BCL Student | Many | +4.11 | +5.74 | +5.60 | +5.15 ± 0.90 | 3/3 |
| Primary: G2 Student - Orig BCL Student | Medium | +2.00 | +1.00 | +1.51 | +1.50 ± 0.50 | 3/3 |
| Primary: G2 Student - Orig BCL Student | Few | +2.10 | -0.70 | +0.10 | +0.50 ± 1.44 | 2/3 |
| Primary: G2 Student - Orig BCL Student | zero_class_count | +0.00 | -1.00 | -1.00 | -0.67 ± 0.58 | 2/3 |
| Primary: G2 Student - Orig BCL Student | few_le_5_count | -1.00 | +1.00 | -2.00 | -0.67 ± 1.53 | 2/3 |
| Secondary: G2 EMA - Orig BCL Student | Overall | +2.80 | +2.09 | +2.60 | +2.50 ± 0.37 | 3/3 |
| Secondary: G2 EMA - Orig BCL Student | Many | +4.20 | +5.66 | +5.43 | +5.10 ± 0.78 | 3/3 |
| Secondary: G2 EMA - Orig BCL Student | Medium | +1.60 | +0.86 | +1.57 | +1.34 ± 0.42 | 3/3 |
| Secondary: G2 EMA - Orig BCL Student | Few | +2.57 | -0.63 | +0.50 | +0.81 ± 1.62 | 2/3 |
| Secondary: G2 EMA - Orig BCL Student | zero_class_count | +0.00 | -1.00 | -1.00 | -0.67 ± 0.58 | 2/3 |
| Secondary: G2 EMA - Orig BCL Student | few_le_5_count | +0.00 | +1.00 | -3.00 | -0.67 ± 2.08 | 1/3 |
