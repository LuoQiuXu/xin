# Stage 1 Summary: Frozen G2 Gradient Audit, CIFAR-100N Original BCL Baseline, and CIFAR-10N-LT Cross-Scale Validation

- Branch: `research/ntc-bcl-g2-stage1-baselines-and-10n-20261206`
- Policy: All frozen `G2` (`support_tau=4.0`, `support_floor=0.25`, `consistency_weight=0.15`, `beta_max=0.60`, `post_freeze_ema_decay=0.996`) and `BCL_AUDIT/` modules remained **100% unmodified** throughout Stage 1.
- Statistical convention: `N=3` paired seeds (`42, 43, 44`), reporting `mean ± std (ddof=1)`, per-seed paired deltas, and win counts out of 3 (no significance p-values claimed).

---

## 1. P0: Offline Gradient-Budget Audit of Frozen `0.15` (CIFAR-100N Real)

- **Audit scope**: CPU-only replay on frozen `G2` checkpoints (`Epochs 160, 180, 200` × `Seeds 42, 43, 44`, full `10,847`-image TRAIN set across `43` batches/epoch, `official_test_opens=0`, `truth_opens=0`).
- **Per-batch gradient ratio (`||0.15 ∇L_cons^G2||_2 / ||∇L_base||_2`)**:
  - `all_params`: Ep 160 **`3.48% ± 0.02%`** (`cos=+0.3330`), Ep 180 **`3.22% ± 0.07%`** (`cos=+0.2094`), Ep 200 **`3.65% ± 0.04%`** (`cos=+0.2216`) — attenuated by ~2.3×–2.8× relative to ungated `raw 0.15` (`8.44% – 8.89%`).
  - `classifier_W_Few`: Ep 160 **`5.67% ± 0.43%`** (`cos=+0.2540`), Ep 180 **`4.25% ± 0.07%`** (`cos=+0.1001`), Ep 200 **`4.55% ± 0.36%`** (`cos=+0.1178`) vs raw `11.39% – 17.45%`.
- **Full-epoch accumulated net gradient**:
  - `all_params`: `2.99%` (Ep 160, `cos=+0.6633`) → `3.48%` (Ep 180, `cos=+0.2895`) → `5.09%` (Ep 200, `cos=+0.1720`).
  - `classifier_W_Few`: `11.01%` (Ep 160, `cos=+0.7490`) → `16.19%` (Ep 180, `cos=+0.0599`) → `18.29%` (Ep 200, `cos=-0.1708`), reflecting coherent late-epoch teacher anti-memorization pressure against student drift.
- **Stage 1 takeaway**: Fixed `0.15` operates inside a controlled `3.2% – 5.7%` per-batch gradient-budget band on CIFAR-100N; keeping it strictly frozen in Stage 1 was appropriate while directly motivating Stage 2 gradient-budget adaptation.

Full report: [P0_G2_GRADIENT_BUDGET_AUDIT_REPORT.md](p0_g2_gradient_audit/P0_G2_GRADIENT_BUDGET_AUDIT_REPORT.md).

---

## 2. P1: CIFAR-100N Real Paired 3-Seed Baseline (`Original BCL vs Frozen G2`)

All runs completed `200 epochs` (`8,600` updates), matched paired `BCLCIFARModel(num_classes=100)` initial SHA256 per seed (`42/43/44`), and enforced single-use TEST access (`official_test_eval_passes=1`, `official_test_opens_before_gate=0` for Original BCL; `official_test_opens=1` for G2).

### Summary (`mean ± std, ddof=1`, %)

| Method & Model | Overall | Many | Medium | Few | Dead (`0%`) | Few `<=5%` |
|---|---:|---:|---:|---:|---:|---:|
| Original BCL (Student) | 39.67 ± 0.37 | 49.49 ± 0.66 | 41.85 ± 0.69 | 25.67 ± 1.03 | 1.00 ± 0.00 | 3.67 ± 2.08 |
| G2 Frozen (Student, primary) | **42.15 ± 0.36** | **54.64 ± 0.27** | **43.35 ± 0.19** | **26.17 ± 1.65** | **0.33 ± 0.58** | **3.00 ± 1.73** |
| G2 Frozen (EMA, reference) | 42.16 ± 0.34 | 54.58 ± 0.14 | 43.19 ± 0.39 | 26.48 ± 1.72 | 0.33 ± 0.58 | 3.00 ± 1.00 |

- **Primary Paired Deltas (`G2 Student - Original BCL Student`)**:
  - Overall: **`+2.48 ± 0.31 pp`** (**3/3**: `+2.77`, `+2.15`, `+2.52`)
  - Many: **`+5.15 ± 0.90 pp`** (**3/3**: `+4.11`, `+5.74`, `+5.60`)
  - Medium: **`+1.50 ± 0.50 pp`** (**3/3**: `+2.00`, `+1.00`, `+1.51`)
  - Few: **`+0.50 ± 1.44 pp`** (**2/3**: `+2.10`, `-0.70`, `+0.10`); EMA reference gives **`+0.81 ± 1.62 pp`** (**2/3**: `+2.57`, `-0.63`, `+0.50`)
  - Dead (`0%`) classes reduced from `1.00 ± 0.00` (all 3 Original BCL seeds had dead class 55) to `0.33 ± 0.58` (0 dead classes on Seeds 43 & 44).
- Contextual comparison against internal NTC baselines from locked V23 multiseed confirmation (`EMA Overall / Few`): `v2.1` `42.21 ± 0.16 / 26.07 ± 1.49`, `v2.2` `42.22 ± 0.41 / 26.03 ± 2.12` (3 dead classes total), `G1` `42.22 ± 0.45 / 25.82 ± 2.00`, `G2` `42.16 ± 0.34 / 26.48 ± 1.72`.

Full report: [G2_VS_ORIGINAL_BCL_CIFAR100N_3SEED_REPORT.md](G2_VS_ORIGINAL_BCL_CIFAR100N_3SEED_REPORT.md).

---

## 3. P2: CIFAR-10N-LT (`IF=100`, `worse_label`) 4-Arm 3-Seed Validation

- **Deterministic benchmark manifest**: `12,406` TRAIN images (`[5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]`), `worse_label` observed counts `[3595, 2251, 1728, 902, 643, 763, 474, 426, 622, 1002]`, subset realized noise rate `39.46%` (`full=40.21%`), rank-quantile reporting-only groups (`Many=[0,1,2]`, `Medium=[3,4,5,6]`, `Few=[7,8,9]`).
- **Provenance**: All 12 formal runs (`4 arms × 3 seeds`) verified `epochs=200`, `updates=9800`, shared per-seed `BCLCIFARModel(num_classes=10)` init SHA256, `official_test_opens=1`, `official_test_denied=0`, `truth_denied=0`, and `all_lookups_strictly_causal=True` for `v2_2`/`g2`.

### Summary (`mean ± std, ddof=1`, %)

| Arm | Eval Model | Overall | Many (top-3) | Medium (mid-4) | Few (bottom-3) | Dead |
|---|---|---:|---:|---:|---:|---:|
| Original BCL | Student | 68.17 ± 0.78 | 62.19 ± 1.48 | 64.87 ± 0.91 | **78.56 ± 0.22** | 0.00 |
| **v2.1 (Estimator-only)** | Student | **69.35 ± 1.44** | 73.14 ± 0.79 | **66.87 ± 1.31** | 68.86 ± 5.97 | 0.00 |
| v2.1 (Estimator-only) | EMA | 69.28 ± 1.48 | 73.24 ± 0.99 | 66.71 ± 0.67 | 68.73 ± 5.95 | 0.00 |
| v2.2 (Stabilized) | Student | 67.30 ± 0.70 | 76.37 ± 1.68 | 66.33 ± 2.83 | 59.52 ± 0.35 | 0.00 |
| v2.2 (Stabilized) | EMA | 66.94 ± 0.69 | 77.13 ± 1.30 | 65.31 ± 2.39 | 58.91 ± 0.49 | 0.00 |
| G2 (Frozen) | Student | 67.39 ± 0.53 | 76.39 ± 1.80 | 66.36 ± 2.55 | 59.78 ± 0.40 | 0.00 |
| G2 (Frozen) | EMA | 67.06 ± 0.64 | **77.28 ± 1.37** | 65.31 ± 2.26 | 59.18 ± 0.31 | 0.00 |

- **What generalized well**:
  1. **`v2.1` (`PiW-EstT + Hellinger B2 + Safe Floor + A3_soft`)** improved Overall accuracy over Original BCL (**`+1.18 pp`**, `3/3` wins: `70.54` vs `68.95`, `69.75` vs `68.16`, `67.75` vs `67.40`), boosted `Many` by `+10.95 pp`, accurately recovered asymmetric noise transitions (e.g. Seed 42 `Est T[auto→truck]=0.238` vs true `0.250`), and cut Ep 200 noisy memorization (`20.45%–22.47%` vs Original BCL `28.93%–29.79%`).
  2. **`G2` further lowered Ep 200 noisy memorization** in `3/3` seeds (`18.92%–19.63%`) and improved `automobile` (`98.10%` vs `57.03%` BCL / `91.10%` v2.1), `horse` (`82.17%` vs `78.33%` / `80.37%`), and `ship` (`80.93%` vs `80.63%` / `77.33%`).
- **Exact failure mode discovered for frozen `v2.2` / `G2` (`Class 9: truck`)**:
  - Original BCL's `Few` score (`78.56%`) reflects uncalibrated `observed_counts` logit bias (`1,002` observed `truck` labels vs `50` clean, of which `750` are noisy `automobile` flips in Seed 42), which inflates `truck` recall (`76.70%`) at the expense of `automobile` (`57.03%`) and `Many` (`62.19%`).
  - However, enabling frozen post-milestone `v2.2`/`G2` (`Ep >= 161`) caused a consistent single-class drop on `truck` (`16.23 ± 0.91%` Student vs `48.50 ± 18.74%` `v2.1 EMA`), pulling `Few` down by `-9.08 ± 5.80 pp` (`G2 Stu - v2.1 Stu`) and `Overall` down by `-1.95 ± 1.48 pp`:
    1. **Scale-dependent `support_tau=4.0`**: Because `K=10, N=12,406` yields Ep 160 `anchor_support[9] = 65.9 / 91.2 / 76.1` across Seeds 42/43/44 (`16×–23×` larger than `tau=4.0`), `r_support[9]` saturated to `1.0` in all 3 seeds, leaving frozen `G2` virtually identical to `v2.2` (`G2 Stu - v2.2 Stu = +0.10 ± 0.18 pp`).
    2. **Prior-weighted `teacher_clean` boundary drift under severe head→tail asymmetric noise**: Across Seeds 42/43/44, Ep 160 `pi[auto]/pi[truck]` was `0.2415/0.0166` (`14.5×`), `0.2388/0.0213` (`11.2×`), and `0.2489/0.0167` (`14.9×`). Multiplying `teacher_bal * pi` inside `compute_reconciled_forward_and_consistency()` shifted ambiguous `truck` samples toward `automobile`, reinforced by Ep 165–195 teacher cache updates.

Full report: [G2_CIFAR10N_LT_IF100_3SEED_REPORT.md](G2_CIFAR10N_LT_IF100_3SEED_REPORT.md).

---

## 4. Scope Limitations and Stage 2 Implications

- **Scope note**: `CIFAR-10N-LT` establishes cross-dataset and cross-class-count (`K=10` vs `K=100`) validation within the CIFAR-N human-noise benchmark family, not full cross-domain natural-image generalization. External DaSC comparison runs were outside Stage 1 scope.
- **Concrete Stage 2 directions directly grounded by Stage 1**:
  1. Replace the absolute `tau=4.0` support threshold with a class-scale / normalized support criterion (`K`-invariant).
  2. Fix post-milestone `teacher_clean` target drift under asymmetric head→tail label flooding (protect true minority observed supervision when `pi_head >> pi_tail`).
  3. Upgrade fixed `0.15` consistency weighting to a gradient-budget adaptive controller informed by the P0 gradient-ratio measurements.
