# G5-FC-CC Offline Counterfactual Audit — CIFAR-100N Real / Seed 42

- Posterior source: completed G5-FC Ep160 EMA checkpoint + Ep160 blended EM prior/transition.
- Candidate gates were computed before sealed TRAIN truth was opened.
- Hidden TRAIN truth is used only for offline diagnostic metrics; it is not used to fit gates.
- Official TEST access: 0.

## Gate Distribution by Clean/Noisy and Frequency Group

| Candidate | Clean Many raw→cal | Clean Medium raw→cal | Clean Few raw→cal | Noisy Few→Medium raw→cal | Clean Few/Many |
| --- | ---: | ---: | ---: | ---: | ---: |
| FC_raw | 0.9527→0.9527 | 0.8844→0.8844 | 0.7826→0.7826 | 0.6774→0.6774 | 0.8215 |
| CC_conservative | 0.9527→0.9538 | 0.8844→0.8875 | 0.7826→0.7881 | 0.6774→0.6847 | 0.8262 |
| CC_default | 0.9527→0.9543 | 0.8844→0.8887 | 0.7826→0.7901 | 0.6774→0.6876 | 0.8280 |
| CC_low_threshold | 0.9527→0.9549 | 0.8844→0.8904 | 0.7826→0.7932 | 0.6774→0.6920 | 0.8306 |
| CC_high_threshold | 0.9527→0.9549 | 0.8844→0.8904 | 0.7826→0.7932 | 0.6774→0.6920 | 0.8306 |

## Noisy Gate Means, Few->Medium Risk & Effective Weight Mass

| Candidate | Noisy Many raw→cal | Noisy Medium raw→cal | Noisy Few raw→cal | Few->Med raw r<0.5% | Clean Mass (Ma / Me / Fe) | Noisy Mass (Ma / Me / Fe) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FC_raw | 0.5957→0.5957 | 0.6278→0.6278 | 0.6689→0.6689 | 43.14% | 5485.4 / 904.7 / 128.4 | 1826.4 / 436.3 / 94.3 |
| CC_conservative | 0.5957→0.6004 | 0.6278→0.6355 | 0.6689→0.6762 | 43.14% | 5492.0 / 907.9 / 129.2 | 1840.9 / 441.7 / 95.3 |
| CC_default | 0.5957→0.6023 | 0.6278→0.6386 | 0.6689→0.6791 | 43.14% | 5494.6 / 909.1 / 129.6 | 1846.7 / 443.8 / 95.8 |
| CC_low_threshold | 0.5957→0.6051 | 0.6278→0.6432 | 0.6689→0.6834 | 43.14% | 5498.4 / 910.9 / 130.1 | 1855.2 / 447.0 / 96.4 |
| CC_high_threshold | 0.5957→0.6051 | 0.6278→0.6432 | 0.6689→0.6834 | 43.14% | 5498.4 / 910.9 / 130.1 | 1855.2 / 447.0 / 96.4 |

## Estimated Prior Group Support, Offsets & Class-Count Range

| Candidate | Anchor Support (Ma / Me / Fe) | Group Logit Offsets (Ma / Me / Fe) | Expected Count Range |
| --- | --- | --- | --- |
| CC_conservative | 5508.6 / 1135.0 / 85.3 | 0.0000 / 0.2500 / 0.2500 | [3.33, 488.33] |
| CC_default | 5508.6 / 1135.0 / 85.3 | 0.0000 / 0.3500 / 0.3500 | [3.33, 488.33] |
| CC_low_threshold | 5651.5 / 1197.3 / 90.9 | 0.0000 / 0.5000 / 0.5000 | [3.33, 488.33] |
| CC_high_threshold | 5319.7 / 1054.6 / 78.0 | 0.0000 / 0.5000 / 0.5000 | [3.33, 488.33] |

## Overall Reliability Calibration Diagnostics

| Candidate | Brier raw→cal | ECE raw→cal | Noisy AUROC | Noisy AP |
| --- | ---: | ---: | ---: | ---: |
| FC_raw | 0.17174→0.17174 | 0.15372→0.15372 | 0.88013 | 0.79951 |
| CC_conservative | 0.17174→0.17373 | 0.15372→0.15611 | 0.87922 | 0.79863 |
| CC_default | 0.17174→0.17453 | 0.15372→0.15703 | 0.87882 | 0.79823 |
| CC_low_threshold | 0.17174→0.17575 | 0.15372→0.15907 | 0.87822 | 0.79760 |
| CC_high_threshold | 0.17174→0.17575 | 0.15372→0.15907 | 0.87822 | 0.79760 |

## Per-Group Noise Detection

| Candidate | True group | Noisy AUROC | Noisy AP |
| --- | --- | ---: | ---: |
| FC_raw | Many (N=8824) | 0.90242 | 0.83322 |
| FC_raw | Medium (N=1718) | 0.78998 | 0.70745 |
| FC_raw | Few (N=305) | 0.62455 | 0.56742 |
| CC_conservative | Many (N=8824) | 0.90138 | 0.83230 |
| CC_conservative | Medium (N=1718) | 0.78975 | 0.70576 |
| CC_conservative | Few (N=305) | 0.62619 | 0.56792 |
| CC_default | Many (N=8824) | 0.90094 | 0.83190 |
| CC_default | Medium (N=1718) | 0.78961 | 0.70512 |
| CC_default | Few (N=305) | 0.62675 | 0.56784 |
| CC_low_threshold | Many (N=8824) | 0.90026 | 0.83126 |
| CC_low_threshold | Medium (N=1718) | 0.78937 | 0.70387 |
| CC_low_threshold | Few (N=305) | 0.62710 | 0.56716 |
| CC_high_threshold | Many (N=8824) | 0.90026 | 0.83126 |
| CC_high_threshold | Medium (N=1718) | 0.78937 | 0.70387 |
| CC_high_threshold | Few (N=305) | 0.62710 | 0.56716 |

## Interpretation Guardrails

- Do not select a hyperparameter by maximizing metrics on sealed TRAIN truth.
- Treat this as a counterfactual safety screen, not evidence of end-to-end TEST improvement.
- A1-CC still requires a matched 200-epoch causal run and later multi-seed validation.

- truth_opens: 5
- official_test_opens: 0
