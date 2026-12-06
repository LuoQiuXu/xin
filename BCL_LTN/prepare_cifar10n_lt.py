"""Prepare isolated CIFAR-10N-LT (IF=100, worse_label) inputs and offline truth.

Constructs a deterministic long-tailed subset (IF=100, split_seed=0, N=12,406)
from official CIFAR-10 TRAIN batches only (never opening ``test_batch``) and
verifies alignment against UCSC-REAL ``CIFAR-10_human.pt``.

Training code must read ONLY:
- ``cifar10n_lt_if100_train_indices_seed0.npy``
- ``cifar10n_worse/observed_labels.npy``
- ``cifar10n_worse/manifest.json``

Clean labels, noise masks, and empirical transition matrices are written strictly
under ``cifar10n_worse/truth/`` for subset verification and offline post-training
diagnostics only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CIFAR10_ROOT = ROOT / "H2T" / "data" / "cifar10"
DEFAULT_HUMAN_PT = ROOT / "BCL_LTN" / "data" / "CIFAR-10_human.pt"
DEFAULT_OUTPUT_ROOT = ROOT / "BCL_LTN" / "outputs" / "cifar10n_lt_if100_worse_data_20261206"

NUM_CLASSES_CIFAR10 = 10
NUM_SAMPLES_CIFAR10N_LT = 12_406
CIFAR10_TRAIN_BATCH_FILES = (
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
)
CIFAR10_META_FILE = "batches.meta"
CIFAR10_TEST_FILE = "test_batch"
HUMAN_PT_KEYS = (
    "clean_label",
    "worse_label",
    "aggre_label",
    "random_label1",
    "random_label2",
    "random_label3",
)
EXPECTED_HUMAN_PT_SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"
EXPECTED_CIFAR10_LT_COUNTS = np.asarray(
    [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50], dtype=np.int64
)
# Rank-quantile reporting groups for K=10 (top 3 / middle 4 / bottom 3).
# Used ONLY for post-hoc evaluation reporting; never alters losses or gates.
RANK_METRIC_GROUPS_K10: Dict[str, List[int]] = {
    "Many": [0, 1, 2],
    "Medium": [3, 4, 5, 6],
    "Few": [7, 8, 9],
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_exclusive(path: Path, value: Dict[str, object]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


class CIFAR10TestBatchAudit:
    """Count and block opens of CIFAR-10 official test_batch outside final eval."""

    def __init__(self, data_root: Path):
        self.path = os.path.normcase(
            os.path.abspath(str(data_root / "cifar-10-batches-py" / CIFAR10_TEST_FILE))
        )
        self.opens = 0
        self.denied = 0
        self.final_started = False
        self.allowed = False
        self._retired = False
        sys.addaudithook(self.audit_open)

    def retire(self) -> None:
        self.allowed = False
        self._retired = True

    def audit_open(self, event, args):
        if self._retired:
            return
        if event != "open" or not args or not isinstance(args[0], (str, bytes)):
            return
        path = os.fsdecode(args[0])
        if os.path.basename(path).lower() != CIFAR10_TEST_FILE:
            return
        if os.path.normcase(os.path.abspath(path)) != self.path:
            return
        if not self.allowed:
            self.denied += 1
            raise RuntimeError(
                f"Official CIFAR-10 TEST opened outside final evaluation: {path}"
            )
        self.opens += 1

    @contextmanager
    def final_evaluation(self):
        if self.final_started or self.denied or self.opens:
            raise RuntimeError(
                "Official TEST evaluation is single-use and requires a clean TRAIN-only audit"
            )
        self.final_started = True
        self.allowed = True
        try:
            yield
        finally:
            self.allowed = False


def cifar10lt_class_counts(imb_factor: float = 0.01) -> np.ndarray:
    """Standard exponential CIFAR-10-LT clean counts in class order 0..9."""
    if not np.isfinite(imb_factor) or imb_factor <= 0.0 or imb_factor > 1.0:
        raise ValueError(f"imb_factor must lie in (0, 1], got {imb_factor}")
    counts = np.asarray(
        [int(5000 * (float(imb_factor) ** (k / 9.0))) for k in range(NUM_CLASSES_CIFAR10)],
        dtype=np.int64,
    )
    if abs(float(imb_factor) - 0.01) <= 1e-12:
        if not np.array_equal(counts, EXPECTED_CIFAR10_LT_COUNTS) or int(counts.sum()) != NUM_SAMPLES_CIFAR10N_LT:
            raise RuntimeError(f"Unexpected CIFAR-10-LT IF=100 counts: {counts.tolist()}")
    return counts


def make_cifar10lt_indices(
    clean_targets: np.ndarray,
    *,
    split_seed: int = 0,
    imb_factor: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically sample CIFAR-10-LT indices without replacement and sort ascending."""
    targets = np.asarray(clean_targets, dtype=np.int64)
    if targets.ndim != 1 or targets.shape[0] != 50_000:
        raise ValueError(f"Expected 50,000 CIFAR-10 TRAIN labels, got shape {targets.shape}")
    if np.any((targets < 0) | (targets >= NUM_CLASSES_CIFAR10)):
        raise ValueError("CIFAR-10 TRAIN labels outside [0, 10)")

    counts = cifar10lt_class_counts(imb_factor=imb_factor)
    rng = np.random.RandomState(int(split_seed))
    selected: List[int] = []
    for class_id, count in enumerate(counts.tolist()):
        class_idx = np.where(targets == class_id)[0].copy()
        if class_idx.size != 5000:
            raise RuntimeError(
                f"Expected 5000 TRAIN examples for CIFAR-10 class {class_id}, got {class_idx.size}"
            )
        rng.shuffle(class_idx)
        selected.extend(class_idx[:count].tolist())

    indices = np.sort(np.asarray(selected, dtype=np.int64))
    if np.unique(indices).size != indices.size or indices.size != int(counts.sum()):
        raise RuntimeError("Duplicate or missing selected CIFAR-10-LT indices")
    if not np.all(indices[:-1] < indices[1:]):
        raise RuntimeError("CIFAR-10-LT indices must be strictly ascending source order")
    observed_clean_counts = np.bincount(targets[indices], minlength=NUM_CLASSES_CIFAR10)
    if not np.array_equal(observed_clean_counts, counts):
        raise RuntimeError("Selected CIFAR-10-LT clean class counts do not match schedule")
    return counts, indices


def empirical_transition_k10(clean: np.ndarray, observed: np.ndarray) -> np.ndarray:
    counts = np.zeros((NUM_CLASSES_CIFAR10, NUM_CLASSES_CIFAR10), dtype=np.float64)
    np.add.at(counts, (clean, observed), 1.0)
    row_sums = counts.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise RuntimeError("Clean class has zero support; invalid transition matrix")
    return counts / row_sums


def load_cifar10_train_batches(
    data_root: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, str]]:
    """Read official CIFAR-10 TRAIN batches and metadata only; never open test_batch."""
    base_dir = data_root / "cifar-10-batches-py"
    if not base_dir.is_dir():
        raise FileNotFoundError(f"CIFAR-10 directory missing: {base_dir}")

    source_sha: Dict[str, str] = {}
    images_chunks = []
    label_chunks = []
    for batch_name in CIFAR10_TRAIN_BATCH_FILES:
        batch_path = base_dir / batch_name
        if not batch_path.is_file():
            raise FileNotFoundError(f"Missing CIFAR-10 train batch: {batch_path}")
        source_sha[batch_name] = file_sha256(batch_path)
        with batch_path.open("rb") as stream:
            entry = pickle.load(stream, encoding="latin1")
        data = np.asarray(entry["data"], dtype=np.uint8)
        labels = np.asarray(entry.get("labels", entry.get("fine_labels")), dtype=np.int64)
        if data.shape != (10_000, 3 * 32 * 32) or labels.shape != (10_000,):
            raise RuntimeError(f"Unexpected CIFAR-10 batch shape in {batch_path}: {data.shape}")
        images_chunks.append(data.reshape(10_000, 3, 32, 32).transpose(0, 2, 3, 1))
        label_chunks.append(labels)

    meta_path = base_dir / CIFAR10_META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing CIFAR-10 meta file: {meta_path}")
    source_sha[CIFAR10_META_FILE] = file_sha256(meta_path)
    with meta_path.open("rb") as stream:
        meta = pickle.load(stream, encoding="latin1")
    class_names = [str(x) for x in meta["label_names"]]
    if len(class_names) != NUM_CLASSES_CIFAR10:
        raise RuntimeError(f"Expected 10 CIFAR-10 class names, got {len(class_names)}")

    images = np.concatenate(images_chunks, axis=0).copy()
    labels = np.concatenate(label_chunks, axis=0).copy()
    if images.shape != (50_000, 32, 32, 3) or labels.shape != (50_000,):
        raise RuntimeError("Combined CIFAR-10 TRAIN arrays have unexpected shape")
    return images, labels, class_names, source_sha


def load_verified_cifar10_human_labels(
    human_pt_path: Path,
    official_train_clean: np.ndarray,
    *,
    verify_expected_sha256: bool = True,
) -> Tuple[Dict[str, np.ndarray], str, Dict[str, float]]:
    if not human_pt_path.is_file():
        raise FileNotFoundError(f"Missing CIFAR-10N human label file: {human_pt_path}")
    human_sha = file_sha256(human_pt_path)
    if verify_expected_sha256 and human_sha != EXPECTED_HUMAN_PT_SHA256:
        raise RuntimeError(
            f"CIFAR-10_human.pt SHA256 mismatch: expected {EXPECTED_HUMAN_PT_SHA256}, got {human_sha}"
        )
    payload = torch.load(human_pt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError("CIFAR-10_human.pt did not deserialize to a dictionary")
    missing = [k for k in HUMAN_PT_KEYS if k not in payload]
    if missing:
        raise RuntimeError(f"CIFAR-10_human.pt missing expected keys: {missing}")

    arrays: Dict[str, np.ndarray] = {}
    rates: Dict[str, float] = {}
    for key in HUMAN_PT_KEYS:
        arr = np.asarray(payload[key], dtype=np.int64).reshape(-1)
        if arr.shape != (50_000,) or np.any((arr < 0) | (arr >= NUM_CLASSES_CIFAR10)):
            raise RuntimeError(f"Invalid CIFAR-10_human.pt label array for {key!r}: shape={arr.shape}")
        arrays[key] = arr

    if not np.array_equal(arrays["clean_label"], np.asarray(official_train_clean, dtype=np.int64)):
        raise RuntimeError("CIFAR-10_human.pt clean_label does not match official CIFAR-10 TRAIN labels")

    clean = arrays["clean_label"]
    for key in HUMAN_PT_KEYS:
        if key != "clean_label":
            rates[key] = float((arrays[key] != clean).mean())
    return arrays, human_sha, rates


def prepare_cifar10n_lt_data(
    *,
    data_root: Path,
    human_pt_path: Path,
    output_root: Path,
    split_seed: int = 0,
    verify_expected_human_sha256: bool = True,
) -> Dict[str, object]:
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output_root: {output_root}")

    _, train_clean, class_names, train_source_sha = load_cifar10_train_batches(data_root)
    human_arrays, human_sha, full_noise_rates = load_verified_cifar10_human_labels(
        human_pt_path,
        train_clean,
        verify_expected_sha256=verify_expected_human_sha256,
    )

    clean_counts, indices = make_cifar10lt_indices(
        train_clean, split_seed=split_seed, imb_factor=0.01
    )
    subset_clean = train_clean[indices].astype(np.int64, copy=True)
    subset_observed = human_arrays["worse_label"][indices].astype(np.int64, copy=True)
    observed_counts = np.bincount(subset_observed, minlength=NUM_CLASSES_CIFAR10).astype(np.int64)
    if np.any(observed_counts <= 0) or int(observed_counts.sum()) != len(indices):
        raise RuntimeError("Invalid CIFAR-10N-LT observed class counts")

    noise_mask = subset_clean != subset_observed
    true_transition = empirical_transition_k10(subset_clean, subset_observed)
    per_class_realized_noise = [
        float((noise_mask[subset_clean == c]).mean()) for c in range(NUM_CLASSES_CIFAR10)
    ]

    output_root.mkdir(parents=True, exist_ok=False)
    indices_path = output_root / f"cifar10n_lt_if100_train_indices_seed{split_seed}.npy"
    np.save(indices_path, indices, allow_pickle=False)
    indices_sha = file_sha256(indices_path)

    regime_dir = output_root / "cifar10n_worse"
    regime_dir.mkdir(parents=False, exist_ok=False)
    truth_dir = regime_dir / "truth"
    truth_dir.mkdir(parents=False, exist_ok=False)

    observed_path = regime_dir / "observed_labels.npy"
    np.save(observed_path, subset_observed, allow_pickle=False)
    observed_sha = file_sha256(observed_path)

    clean_path = truth_dir / "clean_labels.npy"
    mask_path = truth_dir / "is_noisy.npy"
    transition_path = truth_dir / "true_transition.npy"
    clean_counts_path = truth_dir / "clean_counts.npy"
    np.save(clean_path, subset_clean, allow_pickle=False)
    np.save(mask_path, noise_mask.astype(np.bool_, copy=False), allow_pickle=False)
    np.save(transition_path, true_transition, allow_pickle=False)
    np.save(clean_counts_path, clean_counts, allow_pickle=False)

    public_manifest: Dict[str, object] = {
        "protocol": "CIFAR-10N-LT IF=100 deterministic TRAIN subset; worse_label observed only",
        "dataset": "cifar10n_lt",
        "regime": "cifar10n_worse",
        "human_label_key": "worse_label",
        "num_classes": NUM_CLASSES_CIFAR10,
        "num_samples": int(len(indices)),
        "imbalance_factor": 100,
        "split_seed": int(split_seed),
        "class_names": class_names,
        "clean_class_counts_schedule": clean_counts.tolist(),
        "observed_class_counts": observed_counts.tolist(),
        "metric_groups": RANK_METRIC_GROUPS_K10,
        "metric_groups_policy": (
            "rank_quantile_k10_reporting_only: top-3 / middle-4 / bottom-3 predeclared "
            "by clean LT count order for evaluation reporting only; never modifies any loss, "
            "gate, prior, estimator, or sample weight."
        ),
        "indices_file": indices_path.name,
        "indices_sha256": indices_sha,
        "observed_labels_file": observed_path.name,
        "observed_labels_sha256": observed_sha,
        "human_pt_sha256": human_sha,
        "train_source_sha256": train_source_sha,
        "full_dataset_noise_rates": full_noise_rates,
        "training_access_policy": "Training may load observed_labels.npy only; truth/ is offline evaluation only.",
    }
    truth_manifest: Dict[str, object] = {
        "regime": "cifar10n_worse",
        "num_classes": NUM_CLASSES_CIFAR10,
        "num_samples": int(len(indices)),
        "realized_noise_rate": float(noise_mask.mean()),
        "num_noisy": int(noise_mask.sum()),
        "num_clean": int((~noise_mask).sum()),
        "clean_class_counts": clean_counts.tolist(),
        "per_class_realized_noise_rate": per_class_realized_noise,
        "true_transition_orientation": "T[clean_class, observed_class]",
        "clean_labels_sha256": file_sha256(clean_path),
        "is_noisy_sha256": file_sha256(mask_path),
        "true_transition_sha256": file_sha256(transition_path),
        "clean_counts_sha256": file_sha256(clean_counts_path),
        "offline_only": True,
    }
    manifest_path = regime_dir / "manifest.json"
    write_json_exclusive(manifest_path, public_manifest)
    write_json_exclusive(truth_dir / "truth_manifest.json", truth_manifest)
    public_manifest_sha = file_sha256(manifest_path)

    return {
        "output_root": str(output_root),
        "indices_path": str(indices_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": public_manifest_sha,
        "manifest": public_manifest,
        "truth_manifest": truth_manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare isolated CIFAR-10N-LT IF=100 data.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_CIFAR10_ROOT)
    parser.add_argument("--human-pt", type=Path, default=DEFAULT_HUMAN_PT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()

    test_audit = CIFAR10TestBatchAudit(args.data_root.expanduser().resolve())
    result = prepare_cifar10n_lt_data(
        data_root=args.data_root.expanduser().resolve(),
        human_pt_path=args.human_pt.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        split_seed=int(args.split_seed),
        verify_expected_human_sha256=True,
    )
    if test_audit.opens or test_audit.denied:
        raise RuntimeError("CIFAR-10 test_batch was accessed during TRAIN data preparation")
    summary = {
        "official_test_opens": test_audit.opens,
        "official_test_denied": test_audit.denied,
        **result,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
