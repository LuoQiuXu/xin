# DaSC vendoring and paper-alignment record

- Upstream repository: https://github.com/JaesoonBaik1213/DaSC
- Pinned upstream commit: `1937cede167940b45d4468ebfb7ecc95a33f3843`
- License: MIT; the upstream `LICENSE` is retained in this directory.
- The source snapshot is vendored for reproducibility. Do not update it from the
  upstream default branch without a new source audit.

## Explicit local changes

1. **MIDL positive target**: the positive key is concatenated into column 0,
   therefore every query's cross-entropy target is 0. The upstream row-index
   target (`arange(B)`) incorrectly selects queue negatives for rows > 0.
2. **GMM confidence alignment**: the GMM emits one probability per original
   training-subset position. Labeled examples are indexed by `select_index`;
   their confidence must be gathered by the same positions.
3. **Clean-label isolation**: the fixed CIFAR-100N adapter reads clean labels
   only to verify the predeclared LT count vector and derive class-group IDs.
   It never stores per-example clean labels and never returns them from a
   training Dataset. Warmup, GMM sample selection, losses, and optimizer steps
   receive only images, observed labels, local indices, and GMM probabilities.
4. **Epoch budget**: the project protocol's 100 epochs are exactly
   `range(100)` (0..99), not 101 loop iterations.
5. **TEST protocol**: the fixed adapter refuses TEST access until training is
   sealed and refuses a second TEST open. The final evaluation is performed
   once after epoch 100, using the official four-logit aggregation.

These changes are disclosed reproduction corrections, not an upstream release.
No DaSC loss, model architecture, threshold, optimizer, augmentation, or
co-training equation is intentionally redesigned.
