from __future__ import annotations

import sys
import pickle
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
from dasc_validation import check_gmm_selection, normalize_gmm_input, require_fp32  # noqa: E402
from datas.fixed_cifar100n import DataAccessAudit, FixedCIFAR100NDataLoader  # noqa: E402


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


def test_actual_entry_imports_without_creating_a_training_or_test_loader():
    from experiment import train_cifar_ssl

    assert callable(train_cifar_ssl.train)
    assert callable(train_cifar_ssl.prototypical_eval_train)
    assert train_cifar_ssl.test_loader is None
    assert not hasattr(train_cifar_ssl, "net1")


def test_gmm_normalization_rejects_bad_input_with_class_and_count():
    values = np.array([[0.1], [0.3], [0.4], [0.9]], dtype=np.float32)
    labels = np.array([0, 0, 1, 1])
    result, summary = normalize_gmm_input(values, labels, 2)
    assert result.min() == 0 and result.max() == 1
    assert summary["observed_class_counts"] == [2, 2]
    with pytest.raises(RuntimeError, match=r"class, observed count.*\(1, 1\)"):
        normalize_gmm_input(values[:-1], labels[:-1], 2)
    with pytest.raises(RuntimeError, match=r"max == min"):
        normalize_gmm_input(np.ones_like(values), labels, 2)
    values[3] = np.inf
    with pytest.raises(RuntimeError, match=r"nonfinite.*\(1, 2\)"):
        normalize_gmm_input(values, labels, 2)


def test_gmm_selection_checks_full_probabilities_and_positions():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.15, 0.82, 0.30, 0.93])
    selected = np.array([1, 3])
    result = check_gmm_selection(labels, selected, probabilities, 0.5, 2)
    assert result["selected_class_counts"] == [1, 1]
    with pytest.raises(RuntimeError, match="position"):
        check_gmm_selection(labels, np.array([1, 1]), probabilities, 0.5, 2)
    with pytest.raises(RuntimeError, match="probability vector"):
        check_gmm_selection(labels, selected, probabilities[:-1], 0.5, 2)


def test_fp32_guard_rejects_a_non_float32_input():
    require_fp32(loss=torch.zeros(1, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="torch.float64"):
        require_fp32(loss=torch.zeros(1, dtype=torch.float64))


def test_test_loader_gate_uses_one_observed_open_on_a_temporary_pickle(tmp_path):
    path = tmp_path / "test"
    with path.open("wb") as stream:
        pickle.dump({
            "data": np.zeros((10_000, 3 * 32 * 32), dtype=np.uint8),
            "fine_labels": np.repeat(np.arange(100), 100).tolist(),
        }, stream)
    loader = FixedCIFAR100NDataLoader.__new__(FixedCIFAR100NDataLoader)
    loader.access_audit = DataAccessAudit(path, tmp_path / "truth")
    loader.test_batch_size, loader.num_workers = 64, 0
    loader.transform_test = np.asarray
    with pytest.raises(RuntimeError, match="before training is sealed"):
        loader.run("test")
    assert loader.test_open_count == 0
    loader.seal_training()
    assert len(loader.run("test").dataset) == 10_000
    assert loader.test_open_count == 1
    assert len(loader.test_source_sha256) == 64
    with pytest.raises(RuntimeError, match="exactly once"):
        loader.run("test")
    assert loader.test_open_count == 1
