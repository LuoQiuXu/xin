"""Small, auditable corrections for the pinned DaSC reproduction.

These helpers do not introduce a new learning objective. They make the
implementation follow the paper's positive-key layout and preserve the
sample-to-confidence association used by the upstream data pipeline.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch


def make_midl_positive_targets(num_queries: int, device: torch.device | str) -> torch.Tensor:
    """Every MIDL row has its positive key in column zero."""
    n = int(num_queries)
    if n <= 0:
        raise ValueError(f"num_queries must be positive, got {num_queries}")
    return torch.zeros(n, dtype=torch.long, device=device)


def align_labeled_probabilities(
    probabilities: Sequence[float] | np.ndarray,
    selected_indices: Sequence[int] | np.ndarray,
    *,
    total_samples: int,
) -> np.ndarray:
    """Return confidence values in exactly the same order as selected samples.

    DaSC's GMM returns a full-dataset probability vector. The labeled Dataset
    indexes its images by selected_indices, so the probability vector must be
    indexed by the same original positions. A selected-length vector is also
    accepted for the upstream non-prototypical path, which already returns
    probabilities in selected-sample order.
    """
    probs = np.asarray(probabilities, dtype=np.float32)
    raw_indices = np.asarray(selected_indices)
    if probs.ndim != 1:
        raise ValueError(f"probabilities must be one-dimensional, got {probs.shape}")
    if raw_indices.ndim != 1 or not np.issubdtype(raw_indices.dtype, np.integer):
        raise ValueError("selected_indices must be a one-dimensional integer array")
    indices = raw_indices.astype(np.int64, copy=False)
    if np.any(indices < 0) or np.any(indices >= int(total_samples)):
        raise IndexError("selected_indices contain an out-of-range sample position")
    if np.unique(indices).size != indices.size:
        raise ValueError("selected_indices must be unique")
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("probabilities must be finite values in [0, 1]")

    if probs.shape[0] == int(total_samples):
        return probs[indices].copy()
    if probs.shape[0] == indices.size:
        return probs.copy()
    raise ValueError(
        "probability length must equal either the full dataset size "
        "or the selected sample count; "
        f"got {probs.shape[0]}, expected {total_samples} or {indices.size}"
    )


def epoch_indices(num_epochs: int) -> range:
    """Return exactly num_epochs zero-based training epochs."""
    n = int(num_epochs)
    if n <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}")
    return range(n)


def grouped_macro_accuracy(
    per_class_accuracy: Sequence[float],
    class_groups: Mapping[str, Sequence[int]],
) -> dict[str, float]:
    """Compute macro accuracy over predeclared class-ID groups."""
    values = np.asarray(per_class_accuracy, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("per_class_accuracy must be a non-empty finite vector")
    result = {"overall": float(values.mean())}
    for name in ("many", "medium", "few"):
        ids = np.asarray(class_groups.get(name, ()), dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError(f"class group {name!r} must contain at least one class")
        if np.any(ids < 0) or np.any(ids >= values.size) or np.unique(ids).size != ids.size:
            raise ValueError(f"class group {name!r} contains invalid or duplicate class IDs")
        result[name] = float(values[ids].mean())
    return result
