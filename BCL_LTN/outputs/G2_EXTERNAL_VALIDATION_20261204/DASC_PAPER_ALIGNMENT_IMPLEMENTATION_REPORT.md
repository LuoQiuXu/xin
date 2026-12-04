# DaSC paper-alignment implementation staging report

Date: 2026-12-04
Branch: `research/ntc-bcl-dasc-paper-aligned-20261204`
Base: `c1a5fd8870382e43ede6ad1c9a39e48b9b231ca6`
Pinned DaSC upstream: `1937cede167940b45d4468ebfb7ecc95a33f3843`

## Scope

This branch stages a disclosed paper-aligned DaSC reproduction. It does not
modify BCL_AUDIT, frozen G2/V23 modules, or existing experiment outputs.

## Vendored and patched source

- Upstream MIT license and source snapshot are retained under
  `BCL_LTN/third_party/DaSC/`.
- `UPSTREAM_SOURCE_MANIFEST.json` records the pinned upstream Git blob IDs.
- MIDL targets are corrected to the positive-key column 0 for every query.
- Labeled GMM probabilities are gathered by the same selected source positions
  used for labeled images.
- CIFAR training Dataset tuples no longer return per-example clean labels.
- The fixed CIFAR-100N adapter consumes the locked 10,847-example subset and
  observed labels, verifies the predeclared LT counts, and retains only
  class-level evaluation group metadata from clean labels.
- The epoch loop is exactly 100 zero-based iterations.
- TEST construction is deferred until training is sealed; the adapter reads
  the TEST pickle bytes once and rejects a second TEST request.
- Final evaluation uses the official two-network/four-logit aggregation and
  records per-class plus clean-defined Many/Medium/Few macro accuracy.

## Added verification

- `BCL_LTN/tests/test_dasc_paper_alignment.py` covers MIDL target/gradient
  direction, GMM probability alignment, invalid-index rejection, the exact
  epoch budget, and class-group macro aggregation.
- The dedicated Codex task requires fixed-data adapter integration tests,
  clean-label isolation checks, a two-network FP32 GPU smoke, and three
  sequential formal seeds.

## Current execution status

| Item | Status |
|---|---|
| Dedicated branch created | Complete |
| Pinned upstream source vendored | Staged |
| Paper-alignment corrections staged | Staged |
| Fixed CIFAR-100N adapter staged | Staged |
| Unit tests authored | Staged; not executed in this environment |
| Fixed-data integration tests | Codex execution required |
| Two-network GPU smoke | Not run |
| DaSC formal seeds 42/43/44 | Not run |
| Official TEST access | 0 in this staging work |
| Phase A/C cross-phase dependency | Removed from the Codex execution protocol |

No model training, optimizer updates, or official TEST evaluation were run
while staging these source changes. Do not treat this report as experimental
evidence or a completed DaSC reproduction.
