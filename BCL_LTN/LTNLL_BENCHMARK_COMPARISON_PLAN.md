# LTNLL Benchmark Comparison Plan

**Date:** 2026-12-06  
**Repository:** \`LuoQiuXu/xin\`  
**Planning branch:** \`research/ntc-bcl-ltnll-benchmark-plan-20261206\`  
**Base branch:** \`research/ntc-bcl-g2-stage1-baselines-and-10n-20261206\`

## 1. Purpose and decision to be made

This plan evaluates whether the frozen G2 method is competitive with representative long-tailed noisy-label learning (LTNLL) methods. The objective is not to maximize the number of baselines. It is to determine, under clearly separated evaluation tracks:

1. What G2 improves over the matched Original BCL control.
2. Whether G2 has a defensible advantage over strong external methods on the same real-noise CIFAR-100N-LT data.
3. Whether the observed advantage persists on the already-prepared CIFAR-10N-LT setting.
4. Whether the research contribution should be framed around overall accuracy, tail-class protection, or a more specific reliability-control property.

**Freeze rule:** Do not change G2, its R2 gate, loss weights, estimator, training schedule, or selection thresholds during this benchmark phase. No new mechanism stacking or hyperparameter search is authorized by this plan.

## 2. Existing evidence: CIFAR-100N-LT, IF=100

### 2.1 Matched Original BCL control

The report below is already present on the base branch:

- \`BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204/G2_VS_ORIGINAL_BCL_CIFAR100N_3SEED_REPORT.md\`

Protocol: CIFAR-100N real human labels, IF=100, 10,847 fixed training samples, seeds 42/43/44. The primary comparison is Student vs Student; G2 EMA is secondary because Original BCL has no EMA teacher.

| Method / evaluator | Overall | Many | Medium | Few |
|---|---:|---:|---:|---:|
| Original BCL / Student | 39.67 ± 0.37 | 49.49 ± 0.66 | 41.85 ± 0.69 | 25.67 ± 1.03 |
| G2 / Student | 42.15 ± 0.36 | 54.64 ± 0.27 | 43.35 ± 0.19 | 26.17 ± 1.65 |
| G2 / EMA (secondary) | 42.16 ± 0.34 | 54.58 ± 0.14 | 43.19 ± 0.39 | 26.48 ± 1.72 |

Paired G2 Student minus Original BCL Student:

| Metric | Mean delta ± sample std | Seed wins |
|---|---:|---:|
| Overall | +2.48 ± 0.31 pp | 3/3 |
| Many | +5.15 ± 0.90 pp | 3/3 |
| Medium | +1.50 ± 0.50 pp | 3/3 |
| Few | +0.50 ± 1.44 pp | 2/3 |

Interpretation: G2 clearly improves Overall, Many and Medium over the matched BCL control. The Few improvement is small and seed-variable. Therefore, do not claim that the gain over Original BCL is primarily a Few-class gain.

### 2.2 External DaSC reproduction already completed

The three-seed report is archived on:

- Branch: \`research/dasc-bcl-classwise-attribution-20261205\`
- File: \`BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204/DaSC_CIFAR100N_IF100_3SEED_REPORT.md\`
- [GitHub report](https://github.com/LuoQiuXu/xin/blob/research/dasc-bcl-classwise-attribution-20261205/BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204/DaSC_CIFAR100N_IF100_3SEED_REPORT.md)

The local DaSC reproduction uses the same fixed CIFAR-100N-LT training subset and observed labels, but it is **not compute- or architecture-matched** to G2. DaSC uses two PreAct ResNet-18 networks and four inference-logit paths; G2's primary result is a single Student model. DaSC is trained for 100 epochs; G2 uses the 200-epoch BCL-derived schedule. Treat this as a same-data external method comparison, not a controlled equal-compute experiment.

| Seed | DaSC Overall | Many | Medium | Few |
|---:|---:|---:|---:|---:|
| 42 | 43.95 | 58.49 | 47.40 | 22.97 |
| 43 | 43.87 | 57.06 | 47.03 | 24.80 |
| 44 | 43.29 | 58.14 | 46.46 | 22.27 |
| Mean ± sample std | 43.70 ± 0.36 | 57.90 ± 0.75 | 46.96 ± 0.47 | 23.34 ± 1.31 |

Descriptive seed-indexed difference, DaSC minus G2 Student (the two methods use independent initializations, so this is not a paired-initialization significance test):

| Metric | DaSC minus G2 |
|---|---:|
| Overall | +1.56 ± 0.14 pp |
| Many | +3.26 ± 0.90 pp |
| Medium | +3.61 ± 0.61 pp |
| Few | -2.82 ± 1.96 pp |

This is the current competitive picture: DaSC is stronger in Overall, Many and Medium; G2 is stronger in Few in all three seed-indexed comparisons. The Few advantage is promising but does not compensate for the Overall gap by itself. It must be tested against another strong external method and on CIFAR-10N-LT.

The DaSC paper supplement reports 44.59% on CIFAR-100N with imbalance ratio 0.01 and an approximately 0.4 noise ratio. The local three-seed reproduction reports final-epoch, test-once results. The authors' public training entry evaluates the test set during training and records the best result. Keep the paper's 44.59% as a **published reference**, not as an identical-protocol row.

### 2.3 Existing classwise report: scope limitation

The archived report

- [DaSC vs BCL v2.2 classwise attribution](https://github.com/LuoQiuXu/xin/blob/research/dasc-bcl-classwise-attribution-20261205/BCL_LTN/outputs/DASC_BCL_CLASSWISE_ATTRIBUTION_20261205/DASC_BCL_CLASSWISE_ATTRIBUTION_REPORT.md)

compares DaSC with **BCL v2.2 EMA**, not the final G2 Student/R2 result. It is useful as a historical classwise diagnostic, but must not be relabelled as a DaSC-vs-G2 classwise audit. If final G2 per-class metrics are already archived, compare them offline. Do not reopen the official TEST set to regenerate metrics.

## 3. External method shortlist and evidence quality

Keep same-protocol runs and published literature values in separate tables. Never rank methods across different noise types, test sets, backbones, or evaluation conventions as though they were a single controlled experiment.

| Method | Publication | Public evidence and setting | Decision |
|---|---|---|---|
| DaSC | ECCV 2024 | Direct CIFAR-100N-LT IF=100 reference; local three-seed reproduction already completed. Paper supplement reports 44.59% for CIFAR-100N. | Already completed; do not rerun. |
| IBC | ICCV 2025 | Official code. Simulated CIFAR-100, IF=100, noise ratio 0.5: 41.96% Overall. Its partition ablation reports Many 64.27, Medium 42.05, Few 19.53. Uses MoCo pretraining, two co-teaching networks and shot-specific heads. | Highest-priority next external candidate, but only after a read-only data-leakage and 8-GB feasibility audit. |
| SoREL | CVPR 2026 Findings | Simulated CIFAR-100, IF=100: symmetric noise 0.4 gives 45.03%; symmetric 0.6 gives 36.34%; asymmetric 0.4 gives 35.69%. Uses ResNet-18, two 200-epoch stages and three experts. Its real-world datasets are Food-101N and Animal-10N, not CIFAR-100N. | Literature reference; no official code release was identified in this audit. Do not compare its synthetic numbers directly with real CIFAR-100N. |
| CARE | ICML 2026 | Class-adaptive consensus using noisy labels, CLIP text features and CLIP/image features. Official code exists; repository recommends a 24-GB GPU for most experiments. | Important related work, but not a reproduction target under the current 8-GB and no-VLM constraints. |
| Fairness Regularizer (FR) | AAAI 2026 | Synthetic CIFAR-10/100 with imbalance-noise and symmetric-noise settings, plus Clothing1M. The paper does not report CIFAR-100N human-noise results. | Literature reference only unless a verified implementation and matching protocol become available. |
| RoLT | Frontiers of Computer Science article, 2026 volume | The publisher page now includes a formal retraction notice. | Exclude from the primary valid-baseline set; do not present its results as an accepted, unretracted result. |

### 3.1 Published CIFAR-100N references from the DaSC supplement

For CIFAR-100N, imbalance ratio 0.01 and approximately 0.4 noise, the DaSC supplement reports:

| Method | Published accuracy |
|---|---:|
| SFA | 40.83% |
| TABASCO | 39.30% |
| DaSC | 44.59% |

These are author-reported literature values with the paper's own evaluation convention. They are useful context, not replacements for same-protocol reproductions.

### 3.2 Important corrections and naming safeguards

- The previously circulated Fairness Regularizer values must not be labelled CIFAR-100N results. The AAAI-26 paper's CIFAR table is synthetic-noise CIFAR; its real-world experiment is Clothing1M.
- In the Fairness Regularizer paper, “FR (G2)” means a two-group separation variant. It is unrelated to this project's G2 method.
- RoLT appears in older comparison tables, but the current publisher page records a retraction. It is excluded from the primary benchmark.
- IBC's 41.96% and SoREL's 45.03% are synthetic CIFAR-100-LT results, not real CIFAR-100N results.
- CARE uses vision-language features. Cite it as related work, but do not imply it is a like-for-like single-backbone baseline.

## 4. Next external baseline: IBC feasibility gate

IBC is the strongest next candidate because it is a recent ICCV LTNLL method with official public code and a CIFAR-100 IF=100, noise-ratio-0.5 benchmark. Pin the upstream source to commit:

- Repository: https://github.com/yhli-ml/IBC
- Commit: \`9d0ba0ecaf9fe3f55e32ceb4748292513bc507dc\`

Do not start training until all of the following are verified:

1. The CIFAR loader can consume the exact fixed CIFAR-100N-LT indices and observed human labels, rather than regenerating a synthetic long-tail subset and synthetic noise.
2. No clean labels, noise masks, or transition truth are accessed by the training loop, sample selection, loss, or model selection. The upstream CIFAR loader contains clean-label-based AUC diagnostics; these must be removed from the training path and, if needed, computed only in a separate offline audit after training.
3. The upstream per-epoch TEST evaluation and best-TEST-checkpoint selection are disabled. For a no-test-leakage comparison, use the predeclared final-epoch inference and open official TEST only once after training. Record this as a protocol adaptation.
4. The MoCo pretraining checkpoint's provenance and data overlap are documented. Do not silently substitute an unrelated checkpoint.
5. The two-network / three-head method is kept intact. Do not reduce the number of networks, remove experts, shrink the architecture, or change the method to make it fit.
6. A one-seed GPU smoke is authorized separately and passes on the RTX 5070 Laptop 8-GB GPU. If it OOMs, stop; do not silently reduce batch size or alter the architecture.

If any of these requirements cannot be satisfied, retain IBC as a literature-only comparator and report the blocker. A failed feasibility check is preferable to an invalid reproduction.

## 5. Second dataset: CIFAR-10N-LT status

The base branch already contains the CIFAR-10N-LT preparation, trainer, sequential runner and JSON-only audit:

- \`BCL_LTN/prepare_cifar10n_lt.py\`
- \`BCL_LTN/train_cifar10n_lt.py\`
- \`BCL_LTN/run_cifar10n_lt_p2.py\`
- \`BCL_LTN/audit_cifar10n_lt_4arm_3seed.py\`

The frozen design is CIFAR-10N \`worse_label\`, IF=100, N=12,406, K=10, with four arms (Original BCL, v2.1, v2.2, G2), seeds 42/43/44, 200 epochs and 9,800 optimizer updates per run. The runner is sequential, checks shared initialization hashes, enforces one TEST open after training and blocks training-time access to the offline truth directory.

**Important:** The current tracked branch contains the runner and audit code but does not show a completed formal CIFAR-10N-LT result directory. Codex must inspect the local workspace for existing manifests, smoke receipts and run summaries before deciding whether anything is missing. Do not assume the runs have not happened merely because outputs are gitignored or untracked.

CIFAR-10N-LT is a second real-noise dataset within the CIFAR-N family. It is useful evidence of dataset generalization, but should not be described as a wholly independent real-world domain. Its Many/Medium/Few reporting uses K=10 rank quantiles (top 3 / middle 4 / bottom 3), which are not identical to the CIFAR-100N-LT 35/35/30 class groups.

## 6. Required comparison metrics and reporting rules

For every same-protocol run, report:

- Overall top-1 accuracy.
- Many, Medium and Few macro accuracy under a predeclared class-group definition.
- Per-class accuracy, if already saved.
- Worst-class accuracy, number of zero-accuracy classes and number of classes at or below 5%.
- Mean ± sample standard deviation (ddof=1) across three seeds.
- Per-seed deltas and win counts where seeds and initializations are genuinely matched.
- Training time, peak allocated/reserved GPU memory, parameter count and inference ensemble size when available.

Statistical and protocol rules:

1. Use N=3 sample standard deviation. Do not claim statistical significance or report p-values from three seeds.
2. Original BCL vs G2 is a genuinely paired comparison because initial states and data order are hash-aligned.
3. DaSC and G2 use independent initializations and different model/inference budgets. Their seed-indexed differences are descriptive only, not a paired-initialization test.
4. Report Student as the primary G2 evaluator for the matched Original BCL comparison. Report EMA as secondary; do not select whichever evaluator produces the most favorable comparison.
5. Do not combine real CIFAR-100N, synthetic symmetric/asymmetric noise, Food-101N, Animal-10N or WebVision into one ranking.
6. Do not reopen any existing official TEST set to improve or regenerate a result. Reuse archived final metrics. If per-class metrics are not archived, mark them unavailable.
7. Do not use offline truth to alter training, tune thresholds, select checkpoints or choose methods.

## 7. Execution order and go/no-go decisions

### Phase 0 — zero-GPU consolidation

- Validate the existing Original BCL vs G2 paired report.
- Read the archived DaSC three-seed report from its branch.
- Check whether the DaSC-vs-v2.2 classwise report is being cited with the correct scope.
- Inspect the local CIFAR-10N-LT manifest, smoke receipts and run summaries.
- Produce a master comparison CSV and a concise benchmark status report.

### Phase 1 — CIFAR-10N-LT result completion

- If all 12 formal run summaries exist and pass the audit, aggregate them; do not rerun.
- If only some runs exist, report exactly which arm/seed is missing.
- If no formal runs exist, prepare a separate GPU-run request. Do not launch the 12 runs as part of this read-only benchmark audit.

### Phase 2 — IBC source and resource feasibility

- Perform the read-only audit in Section 4.
- Produce a leakage checklist, protocol-adaptation checklist, memory/compute risk assessment and go/no-go recommendation.
- No IBC training in this phase.

### Phase 3 — final competitive assessment

Proceed to a formal IBC reproduction only if Phase 2 passes and a separate GPU run is authorized. Then evaluate G2's overall-vs-Few trade-off against IBC and across CIFAR-100N-LT/CIFAR-10N-LT.

**Go:** G2's Few advantage is reproducible across seeds and remains visible on the second dataset or against IBC, without unacceptable Overall degradation.

**Narrow the claim:** G2 is not the best Overall method but consistently protects weak-tail classes under specific low-support conditions. The paper must present this as a targeted advantage, not an overall SOTA claim.

**No-go / rethink:** The Few advantage disappears on the second dataset or against a stronger direct competitor, while the Overall deficit remains. Do not respond by adding more gates or hyperparameters without a new causal hypothesis.

## 8. Research-positioning statement to test

The current evidence supports the following as a hypothesis, not yet a final claim:

> Under real long-tailed label noise, G2 coordinates label correction and consistency intervention with sample reliability and observed-label support. Its potential distinguishing benefit is not universal accuracy dominance, but improved protection of weakly supported tail classes when global noise correction would otherwise over-regularize them.

The benchmark phase must decide whether this targeted advantage is strong and general enough to support a paper.
