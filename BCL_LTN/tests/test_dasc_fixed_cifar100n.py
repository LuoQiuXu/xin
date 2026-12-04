"""Integration checks over the fixed CIFAR-100N TRAIN inputs."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

VENDOR_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "DaSC"
sys.path.insert(0, str(VENDOR_ROOT))

from datas.fixed_cifar100n import DataAccessAudit, FixedCIFAR100NDataLoader  # noqa: E402


@pytest.fixture(scope="module")
def real_loader():
    paths = ("DASC_DATA_ROOT", "DASC_INDICES_FILE", "DASC_STAGE1_ROOT")
    if not all(os.environ.get(path) for path in paths):
        pytest.skip("Set DASC_DATA_ROOT, DASC_INDICES_FILE and DASC_STAGE1_ROOT for locked TRAIN integration")
    return FixedCIFAR100NDataLoader(
        data_root=os.environ[paths[0]], indices_file=os.environ[paths[1]],
        stage1_data_root=os.environ[paths[2]], regime="cifar100n_real",
        batch_size=64, test_batch_size=64, num_workers=0,
    )


def assert_views(batch, num_views):
    for view in batch[:num_views]:
        assert view.dtype == torch.float32
        assert view.shape[1:] == (3, 32, 32)
        assert view.isfinite().all()


def test_real_indices_counts_and_original_pixel_mapping(real_loader):
    logged = real_loader.identity
    assert logged["num_samples"] == 10_847
    assert logged["indices_sha256"] == "be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7"
    assert logged["observed_labels_sha256"] == "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"
    assert logged["train_source_sha256"] == "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b"
    assert logged["meta_source_sha256"] == "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9"
    expected_indices = np.load(os.environ["DASC_INDICES_FILE"], allow_pickle=False)
    np.testing.assert_array_equal(real_loader.source_indices, expected_indices)
    assert np.unique(expected_indices).size == 10_847
    np.testing.assert_array_equal(np.bincount(real_loader.observed_labels, minlength=100), logged["observed_class_counts"])
    locations = [0, 191, 4_513, 10_846]
    with (real_loader.root_dir / "train").open("rb") as stream:
        pixels = pickle.load(stream, encoding="latin1")["data"]
    for i in locations:
        image = pixels[expected_indices[i]].reshape(3, 32, 32).transpose(1, 2, 0)
        np.testing.assert_array_equal(real_loader.train_data[i], image)
        view1, _, _, label, position = real_loader.run("eval_train").dataset[i]
        torch.testing.assert_close(view1, real_loader.transform_test(Image.fromarray(image)), rtol=0, atol=0)
        assert label == real_loader.observed_labels[i] and position == i
    groups = logged["class_groups"]
    assert [len(groups[key]) for key in ("many", "medium", "few")] == [35, 35, 30]
    assert sorted(class_id for group in groups.values() for class_id in group) == list(range(100))


@pytest.mark.parametrize("mode,batch_size", [("warmup", 128), ("eval_train", 64)])
def test_real_warmup_and_eval_train_batch(real_loader, mode, batch_size):
    loader = real_loader.run(mode)
    batch = next(iter(loader))
    assert len(batch) == 5 and batch[0].shape[0] == batch_size
    assert_views(batch, 3)
    labels, positions = batch[-2:]
    np.testing.assert_array_equal(labels.numpy(), real_loader.observed_labels[positions.numpy()])
    assert positions.unique().numel() == batch_size
    assert len(loader.dataset) == 10_847


def test_real_labeled_and_unlabeled_view_probability_contract(real_loader):
    source = np.load(
        Path(os.environ["DASC_STAGE1_ROOT"]) / "cifar100n_real" / "observed_labels.npy", allow_pickle=False
    )
    # Deliberately preserve a non-monotone selection order to catch positional drift.
    selected = np.concatenate(([6_012, 17], np.arange(100, 240))).astype(np.int64)
    probabilities = np.linspace(0.1, 0.99, len(source))
    labeled, unlabeled = real_loader.run("train", select_index=selected, prob=probabilities)
    np.testing.assert_array_equal(labeled.dataset.indices, selected)
    np.testing.assert_array_equal(unlabeled.dataset.indices, np.setdiff1d(real_loader.data_index, selected))
    batch = next(iter(labeled))
    assert len(batch) == 5 and batch[0].shape[0] == 64
    assert_views(batch, 3)
    expected = {float(np.float32(probabilities[pos])): int(source[pos]) for pos in selected}
    assert all(expected[float(weight)] == label for label, weight in zip(batch[3].tolist(), batch[4].tolist()))
    assert len(set(batch[4].tolist())) == 64
    batch = next(iter(unlabeled))
    assert len(batch) == 3 and batch[0].shape[0] == 64
    assert_views(batch, 3)
    assert len(labeled.dataset) + len(unlabeled.dataset) == 10_847


def test_real_single_loader_observed_class_and_positions(real_loader):
    loader = real_loader.run("single", class_num=0)
    batch = next(iter(loader))
    assert len(batch) == 3
    assert_views(batch, 1)
    expected = np.flatnonzero(real_loader.observed_labels == 0)
    np.testing.assert_array_equal(loader.dataset.indices, expected)
    np.testing.assert_array_equal(batch[2].numpy(), expected[:64])
    np.testing.assert_array_equal(batch[1].numpy(), real_loader.observed_labels[batch[2].numpy()])


def test_clean_label_isolation_during_train_loader_reads(real_loader):
    full_probability = np.linspace(0.1, 0.9, len(real_loader.observed_labels))
    selected = np.flatnonzero(full_probability > 0.5)
    datasets = [real_loader.run(mode).dataset for mode in ("warmup", "eval_train", "single")]
    datasets.extend(item.dataset for item in real_loader.run("train", select_index=selected, prob=full_probability))
    for dataset, fields in zip(datasets, (5, 5, 3, 5, 3)):
        assert all("clean" not in name and "truth" not in name for name in vars(dataset))
        assert len(dataset[0]) == fields
        assert dataset.noise_label is real_loader.observed_labels
    evidence = real_loader.access_audit.evidence()
    assert evidence["truth_directory_opened"] is False
    assert evidence["truth_access_attempts"] == evidence["test_open_count"] == evidence["test_access_denied"] == 0
    print(json.dumps(evidence, sort_keys=True))


def test_clean_label_path_audit_blocks_direct_reads_and_directory_scans(tmp_path):
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    (truth_dir / "clean_labels.npy").write_bytes(b"temporary fixture")
    test_path = tmp_path / "test"
    test_path.write_bytes(b"temporary fixture")
    audit = DataAccessAudit(test_path, truth_dir)
    with pytest.raises(RuntimeError, match="truth/ access"):
        (truth_dir / "clean_labels.npy").read_bytes()
    with pytest.raises(RuntimeError, match="truth/ access"):
        list(truth_dir.iterdir())
    with pytest.raises(RuntimeError, match="TEST open is forbidden"):
        test_path.read_bytes()
    evidence = audit.evidence()
    assert evidence["truth_access_attempts"] == evidence["truth_access_denied"] == 2
    assert evidence["truth_directory_opened"] is False
    assert evidence["test_access_denied"] == 1
    assert evidence["test_open_count"] == 0
