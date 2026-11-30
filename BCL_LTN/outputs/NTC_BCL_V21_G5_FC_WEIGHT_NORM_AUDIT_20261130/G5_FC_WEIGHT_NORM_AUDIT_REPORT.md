# G5-FC Class-Normalized Reliability Weighting (CNW) Offline Audit — CIFAR-100N Real / Seed 42

- Baseline posterior source: completed `A1-G5-FC` Ep160 EMA checkpoint + Ep160 blended EM prior/transition.
- All CNW & control weights were constructed strictly before opening sealed TRAIN truth (`candidate_construction_before_truth=true`).
- Deterministic Ep161 mini-batch partition match (`sample_order_sha256`): `True` (num_batches=`43`).
- Notice: whole-TRAIN mass sum (`sum(u)==sum(g)`) and exact Ep161 mini-batch-normalized effective mass are both reported below.
- Leakage audit: `official_test_opens=0`, `truth_opens=5`.

## 1. Overall Allocation, Tail Ratio & Reliability Comparison

| Candidate | Clean Ma / Me / Fe mass | Clean Fe/Ma ratio | Noisy Ma / Me / Fe mass | Noisy Few->Med mass (vs FC_raw) | Overall Noisy Frac | Brier / ECE / AUROC / AP |
| --- | --- | ---: | --- | --- | ---: | --- |
| FC_raw | 5485.4 / 904.7 / 128.4 | 0.0234 | 1826.4 / 436.3 / 94.3 | 34.55 (+0.00%) | 26.56% (+0.00 pp) | 0.17174 / 0.15372 / 0.88013 / 0.79951 |
| FC_CC_default | 5467.5 / 904.6 / 128.9 | 0.0236 | 1837.5 / 441.6 / 95.3 | 34.90 (+1.01%) | 26.75% (+0.20 pp) | 0.17453 / 0.15703 / 0.87882 / 0.79823 |
| FC_CNW_sqrt_cap2 | 5361.5 / 937.2 / 148.9 | 0.0278 | 1868.3 / 458.7 / 100.9 | 37.59 (+8.82%) | 27.36% (+0.80 pp) | 0.17174 / 0.15372 / 0.88013 / 0.79951 |
| FC_CNW_linear_cap2 | 5249.5 / 973.3 / 167.4 | 0.0319 | 1901.1 / 477.9 / 106.4 | 40.17 (+16.29%) | 28.00% (+1.45 pp) | 0.17174 / 0.15372 / 0.88013 / 0.79951 |

## 2. Subset Mean Weights & Ep161 Mini-Batch-Normalized Mass

| Candidate | Clean Mean (Ma / Me / Fe) | Noisy Mean (Ma / Me / Fe / Fe->Me) | Batch-Norm Clean Fe/Ma | Batch-Norm Clean Few Mass | Batch-Norm Noisy Fe->Me Mass |
| --- | --- | --- | ---: | ---: | ---: |
| FC_raw | 0.9527 / 0.8844 / 0.7826 | 0.5957 / 0.6278 / 0.6689 / 0.6774 | 0.0233 | 156.49 | 42.16 |
| FC_CC_default | 0.9496 / 0.8843 / 0.7862 | 0.5993 / 0.6355 / 0.6758 / 0.6842 | 0.0235 | 157.21 | 42.59 |
| FC_CNW_sqrt_cap2 | 0.9311 / 0.9162 / 0.9081 | 0.6094 / 0.6599 / 0.7158 / 0.7371 | 0.0277 | 181.52 | 45.83 |
| FC_CNW_linear_cap2 | 0.9117 / 0.9514 / 1.0207 | 0.6201 / 0.6877 / 0.7543 / 0.7877 | 0.0318 | 203.89 | 48.93 |

## 3. Effective Class Support & CNW Multipliers

| Candidate | Support min / median / max | Multiplier min / median / max | Max-Cap (2.0) Class Count | Global Scale Factor |
| --- | --- | --- | ---: | ---: |
| FC_CNW_sqrt_cap2 | 0.38 / 47.59 / 464.40 | 1.0000 / 1.0043 / 2.0000 | 3 | 0.965573 |
| FC_CNW_linear_cap2 | 0.38 / 47.59 / 464.40 | 1.0000 / 1.0085 / 2.0000 | 26 | 0.935065 |

## 4. Pre-Registered Safety Screen Results

| Candidate | Clean Few >= +10% | Noisy Fe->Me <= +5% | Noisy Frac <= +1.0 pp | Mult in [1,2] | r Unchanged | Eligible |
| --- | --- | --- | --- | --- | --- | --- |
| FC_raw | +0.00% (False) | +0.00% (True) | +0.00 pp (True) | True | True | **False** |
| FC_CC_default | +0.46% (False) | +1.01% (True) | +0.20 pp (True) | True | False | **False** |
| FC_CNW_sqrt_cap2 | +16.03% (True) | +8.82% (False) | +0.80 pp (True) | True | True | **False** |
| FC_CNW_linear_cap2 | +30.42% (True) | +16.29% (False) | +1.45 pp (False) | True | True | **False** |

## 5. Interpretation Guardrails

- Pre-registered safety thresholds only test whether a candidate avoids gross noisy-tail amplification; passing does not prove TEST accuracy gains.
- If batch_exact is False, whole-TRAIN weight mass is only an offline proxy; when batch_exact is True, batch-norm mass reflects exact Ep161 batch denominator normalization.
