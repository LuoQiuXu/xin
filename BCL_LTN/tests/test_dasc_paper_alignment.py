from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

VENDOR_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "DaSC"
sys.path.insert(0, str(VENDOR_ROOT))

from dasc_paper_alignment import (  # noqa: E402
    align_labeled_probabilities,
    epoch_indices,
    grouped_macro_accuracy,
    make_midl_positive_targets,
)


def test_midl_positive_target_is_column_zero_for_every_query():
    logits = torch.tensor(
        [[2.0, -1.0, -2.0], [2.0, -1.0, -2.0], [2.0, -1.0, -2.0]],
        requires_grad=True,
    )
    targets = make_midl_positive_targets(logits.shape[0], logits.device)
    assert targets.tolist() == [0, 0, 0]

    loss = F.cross_entropy(logits / 0.5, targets, reduction="none")
    grad = torch.autograd.grad(loss.sum(), logits)[0]
    # Gradient descent must increase the positive-key logit for every row.
    assert torch.all(grad[:, 0] < 0)
    assert torch.all(grad[:, 1:] > 0)


def test_gmm_full_probability_vector_is_gathered_by_original_indices():
    probabilities = np.asarray([0.15, 0.82, 0.30, 0.93], dtype=np.float32)
    selected = np.asarray([1, 3], dtype=np.int64)
    aligned = align_labeled_probabilities(probabilities, selected, total_samples=4)
    np.testing.assert_allclose(aligned, [0.82, 0.93])


def test_already_selected_probability_vector_keeps_selected_order():
    probabilities = np.asarray([0.82, 0.93], dtype=np.float32)
    selected = np.asarray([1, 3], dtype=np.int64)
    aligned = align_labeled_probabilities(probabilities, selected, total_samples=4)
    np.testing.assert_allclose(aligned, probabilities)


@pytest.mark.parametrize(
    "probabilities,indices,total_samples",
    [
        ([0.1, 0.2], [0, 4], 4),
        ([0.1, np.nan, 0.3, 0.4], [0, 1], 4),
        ([0.1, 0.2, 0.3], [0, 1], 4),
        ([0.1, 0.2, 0.3, 0.4], [1, 1], 4),
    ],
)
def test_probability_alignment_rejects_invalid_inputs(probabilities, indices, total_samples):
    with pytest.raises((ValueError, IndexError)):
        align_labeled_probabilities(probabilities, indices, total_samples=total_samples)


def test_epoch_budget_is_exactly_100_not_101():
    epochs = list(epoch_indices(100))
    assert len(epochs) == 100
    assert epochs[0] == 0
    assert epochs[-1] == 99


def test_grouped_macro_accuracy_uses_predeclared_class_ids():
    per_class = np.arange(1, 101, dtype=np.float64)
    groups = {
        "many": list(range(35)),
        "medium": list(range(35, 70)),
        "few": list(range(70, 100)),
    }
    result = grouped_macro_accuracy(per_class, groups)
    assert result["overall"] == pytest.approx(50.5)
    assert result["many"] == pytest.approx(18.0)
    assert result["medium"] == pytest.approx(53.0)
    assert result["few"] == pytest.approx(85.5)
