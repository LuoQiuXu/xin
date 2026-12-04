"""Fixed-subset CIFAR-100N adapter for the pinned DaSC reproduction.

The adapter reads only the public CIFAR-100 TRAIN pickle, the locked LT index
array, and the regime's observed_labels.npy/manifest.json. It never opens the
regime truth/ directory and never returns clean labels from a Dataset.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from weakref import WeakMethod

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from datas.data_utils import get_augment
from dasc_paper_alignment import align_labeled_probabilities

FIXED_INDICES_SHA256 = "be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7"
FIXED_OBSERVED_SHA256 = "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"
FIXED_TRAIN_SHA256 = "735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b"
FIXED_META_SHA256 = "a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9"
NUM_SAMPLES = 10_847
NUM_CLASSES = 100


class DataAccessAudit:
    """Observe actual training-process file opens and guard the final TEST read."""

    def __init__(self, test_path: Path, truth_directory: Path):
        self.test_path = Path(os.path.abspath(test_path))
        self._test = self._canonical(self.test_path)
        self._truth = self._canonical(truth_directory)
        self._sealed = False
        self._reading_test = False
        self.test_open_count = 0
        self.test_access_denied = 0
        self.truth_access_attempts = 0
        self.truth_access_denied = 0
        callback = WeakMethod(self._audit)

        def observe(event, arguments):
            audit = callback()
            if audit is not None:
                audit(event, arguments)

        sys.addaudithook(observe)

    @staticmethod
    def _canonical(path):
        return os.path.normcase(os.path.abspath(os.fsdecode(path)))

    def _audit(self, event, arguments):
        if event not in {"open", "os.listdir", "os.scandir"} or not isinstance(
            arguments[0], (str, bytes, os.PathLike)
        ):
            return
        path = self._canonical(arguments[0])
        if path == self._truth or path.startswith(self._truth + os.sep):
            self.truth_access_attempts += 1
            self.truth_access_denied += 1
            raise RuntimeError("CIFAR-100N truth/ access is forbidden")
        if event == "open" and path == self._test:
            if not self._sealed or not self._reading_test or self.test_open_count:
                self.test_access_denied += 1
                raise RuntimeError("Official TEST open is forbidden outside the one sealed final read")
            self.test_open_count += 1

    def seal_training(self):
        if self._sealed or self.test_access_denied or self.test_open_count or self.truth_access_denied:
            raise RuntimeError("Cannot seal training after a data-access violation or a previous seal")
        self._sealed = True

    @contextmanager
    def final_read(self):
        if not self._sealed:
            raise RuntimeError("TEST access is forbidden before training is sealed")
        if self.test_open_count or self._reading_test:
            raise RuntimeError("the official CIFAR-100 TEST pickle may be opened exactly once")
        self._reading_test = True
        try:
            yield
        finally:
            self._reading_test = False

    def evidence(self):
        return {
            "monitor": "CPython audit hook (open, os.listdir, os.scandir)",
            "truth_directory_opened": self.truth_access_attempts > self.truth_access_denied,
            "truth_access_attempts": self.truth_access_attempts,
            "truth_access_denied": self.truth_access_denied,
            "test_open_count": self.test_open_count,
            "test_access_denied": self.test_access_denied,
            "training_sealed": self._sealed,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def _expected_clean_counts() -> np.ndarray:
    return np.asarray([int(500 * (0.01 ** (k / 99.0))) for k in range(NUM_CLASSES)], dtype=np.int64)


class _FixedTrainDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        observed_labels: np.ndarray,
        mode: str,
        transform,
        transform_w,
        indices: np.ndarray | None = None,
        probabilities: np.ndarray | None = None,
    ):
        self.images = images
        self.noise_label = observed_labels
        self.mode = mode
        self.transform = transform
        self.transform_w = transform_w
        self.indices = (
            np.arange(len(observed_labels), dtype=np.int64)
            if indices is None else np.asarray(indices, dtype=np.int64)
        )
        self.probabilities = probabilities
        if self.mode == "labeled":
            if self.probabilities is None or self.probabilities.shape != (len(self.indices),):
                raise ValueError("labeled probabilities must align one-to-one with selected indices")

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int):
        local_index = int(self.indices[position])
        image = Image.fromarray(self.images[local_index])
        label = int(self.noise_label[local_index])

        if self.mode in ("warmup", "eval_train"):
            view1 = self.transform(image)
            view2 = self.transform_w(image)
            view3 = self.transform_w(image)
            return view1, view2, view3, label, local_index

        if self.mode == "labeled":
            view1 = self.transform(image)
            view2 = self.transform(image)
            view3 = self.transform_w(image)
            return view1, view2, view3, label, float(self.probabilities[position])

        if self.mode == "unlabeled":
            view1 = self.transform(image)
            view2 = self.transform(image)
            view3 = self.transform_w(image)
            return view1, view2, view3

        if self.mode == "single":
            return self.transform(image), label, local_index

        raise RuntimeError(f"unsupported fixed training dataset mode: {self.mode}")


class _FixedTestDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return int(self.labels.size)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        return self.transform(image), int(self.labels[index])


class FixedCIFAR100NDataLoader:
    """DaSC-compatible loader interface over the exact G2 CIFAR-100N-LT subset."""

    def __init__(
        self,
        *,
        data_root: str | Path,
        indices_file: str | Path,
        stage1_data_root: str | Path,
        regime: str,
        batch_size: int,
        test_batch_size: int,
        num_workers: int,
        strong_augment: str = "randaugment",
    ):
        data_root = Path(data_root).expanduser().resolve()
        if (data_root / "cifar-100-python").is_dir():
            data_root = data_root / "cifar-100-python"
        indices_file = Path(indices_file).expanduser().resolve()
        regime_dir = Path(stage1_data_root).expanduser().resolve() / regime
        if num_workers != 0:
            raise ValueError("The fixed protocol requires num_workers=0 for process-wide access auditing")
        self.access_audit = DataAccessAudit(data_root / "test", regime_dir / "truth")

        train_path = data_root / "train"
        meta_path = data_root / "meta"
        for path, expected in (
            (train_path, FIXED_TRAIN_SHA256),
            (meta_path, FIXED_META_SHA256),
            (indices_file, FIXED_INDICES_SHA256),
        ):
            if not path.is_file() or sha256_file(path) != expected:
                raise RuntimeError(f"locked CIFAR-100 source/index SHA256 mismatch: {path}")

        indices = np.load(indices_file, allow_pickle=False)
        if (
            indices.shape != (NUM_SAMPLES,)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.unique(indices).size != NUM_SAMPLES
            or np.any(indices < 0)
            or np.any(indices >= 50_000)
        ):
            raise RuntimeError("fixed CIFAR-100N-LT indices must be 10,847 unique valid TRAIN positions")

        manifest_path = regime_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing observed-label manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("regime") != regime
            or manifest.get("num_samples") != NUM_SAMPLES
            or manifest.get("num_classes") != NUM_CLASSES
            or manifest.get("indices_sha256") != FIXED_INDICES_SHA256
        ):
            raise RuntimeError("CIFAR-100N regime manifest does not match the locked subset")

        if manifest.get("observed_labels_file") != "observed_labels.npy":
            raise RuntimeError("Unexpected observed-label path in the locked regime manifest")
        observed_path = regime_dir / "observed_labels.npy"
        if not observed_path.is_file() or sha256_file(observed_path) != FIXED_OBSERVED_SHA256:
            raise RuntimeError("CIFAR-100N observed-label SHA256 mismatch")
        if manifest.get("observed_labels_sha256") != FIXED_OBSERVED_SHA256:
            raise RuntimeError("CIFAR-100N manifest observed-label SHA256 mismatch")
        observed_labels = np.load(observed_path, allow_pickle=False)
        if (
            observed_labels.shape != (NUM_SAMPLES,)
            or observed_labels.dtype != np.int64
            or np.any((observed_labels < 0) | (observed_labels >= NUM_CLASSES))
        ):
            raise RuntimeError("invalid CIFAR-100N observed-label array")
        observed_counts = np.bincount(observed_labels, minlength=NUM_CLASSES)
        if observed_counts.tolist() != manifest.get("observed_class_counts"):
            raise RuntimeError("observed class counts differ from the locked regime manifest")

        train_dict = _read_pickle(train_path)
        raw_images = np.asarray(train_dict["data"], dtype=np.uint8)
        source_clean_labels = np.asarray(train_dict["fine_labels"], dtype=np.int64)
        if raw_images.shape != (50_000, 3 * 32 * 32) or source_clean_labels.shape != (50_000,):
            raise RuntimeError("unexpected CIFAR-100 TRAIN pickle shape")
        clean_subset_counts = np.bincount(source_clean_labels[indices], minlength=NUM_CLASSES)
        if not np.array_equal(clean_subset_counts, _expected_clean_counts()):
            raise RuntimeError("fixed indices do not reproduce the predeclared CIFAR-100-LT IF=100 counts")

        # Clean labels are used only for this preflight count/group check. They
        # are deliberately not stored on the loader or returned by any Dataset.
        class_groups = {
            "many": np.flatnonzero(clean_subset_counts > 100).astype(int).tolist(),
            "medium": np.flatnonzero((clean_subset_counts >= 20) & (clean_subset_counts <= 100)).astype(int).tolist(),
            "few": np.flatnonzero(clean_subset_counts < 20).astype(int).tolist(),
        }
        if [len(class_groups[name]) for name in ("many", "medium", "few")] != [35, 35, 30]:
            raise RuntimeError("fixed CIFAR-100N clean-defined Many/Medium/Few groups changed")

        images = raw_images.reshape(50_000, 3, 32, 32).transpose(0, 2, 3, 1)[indices].copy()
        self.observed_labels = observed_labels.copy()
        self.noise_label = self.observed_labels
        self.train_data = images
        self.source_indices = indices.astype(np.int64, copy=True)
        self.data_index = np.arange(NUM_SAMPLES, dtype=np.int64)
        self.noisy_img_num_list = observed_counts.tolist()
        self.class_groups = class_groups
        self.batch_size = int(batch_size)
        self.test_batch_size = int(test_batch_size)
        self.num_workers = int(num_workers)
        self.root_dir = data_root
        self.test_source_sha256 = None
        self._identity = {
            "regime": regime,
            "num_samples": NUM_SAMPLES,
            "num_classes": NUM_CLASSES,
            "indices_sha256": FIXED_INDICES_SHA256,
            "observed_labels_sha256": FIXED_OBSERVED_SHA256,
            "train_source_sha256": FIXED_TRAIN_SHA256,
            "meta_source_sha256": FIXED_META_SHA256,
            "observed_class_counts": observed_counts.tolist(),
            "clean_class_counts_offline_preflight": clean_subset_counts.tolist(),
            "class_groups": class_groups,
        }

        normalize = transforms.Normalize((0.507, 0.487, 0.441), (0.267, 0.256, 0.276))
        self.transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            get_augment("cifar", strong_augment)(),
            transforms.ToTensor(),
            normalize,
        ])
        self.transform_warmup = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        self.transform_test = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

    def seal_training(self) -> None:
        self.access_audit.seal_training()

    @property
    def identity(self):
        return {**self._identity, **self.access_audit.evidence()}

    @property
    def test_open_count(self):
        return self.access_audit.test_open_count

    def _loader(self, dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
        if len(dataset) == 0:
            raise RuntimeError("DaSC produced an empty training/evaluation split")
        return DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def run(self, mode: str, class_num: int = 0, select_index=None, prob=None):
        if mode == "warmup":
            dataset = _FixedTrainDataset(
                self.train_data, self.observed_labels, "warmup",
                self.transform_warmup, self.transform_warmup,
            )
            return self._loader(dataset, self.batch_size * 2, True)

        if mode == "eval_train":
            dataset = _FixedTrainDataset(
                self.train_data, self.observed_labels, "eval_train",
                self.transform_test, self.transform_warmup,
            )
            return self._loader(dataset, self.batch_size, True)

        if mode == "train":
            if select_index is None or prob is None:
                raise ValueError("DaSC train mode requires select_index and full GMM probabilities")
            selected = np.asarray(select_index)
            if selected.size == 0 or np.asarray(prob).shape != (NUM_SAMPLES,):
                raise ValueError("fixed DaSC requires nonempty selected positions and full-subset probabilities")
            selected_prob = align_labeled_probabilities(
                prob, selected, total_samples=NUM_SAMPLES
            )
            unlabeled = np.setdiff1d(self.data_index, selected, assume_unique=False)
            if unlabeled.size == 0:
                raise RuntimeError("DaSC selected every sample; unlabeled split is empty")
            labeled_dataset = _FixedTrainDataset(
                self.train_data, self.observed_labels, "labeled",
                self.transform_train, self.transform_warmup,
                indices=selected, probabilities=selected_prob,
            )
            unlabeled_dataset = _FixedTrainDataset(
                self.train_data, self.observed_labels, "unlabeled",
                self.transform_train, self.transform_warmup,
                indices=unlabeled,
            )
            return (
                self._loader(labeled_dataset, self.batch_size, True),
                self._loader(unlabeled_dataset, self.batch_size, True),
            )

        if mode == "single":
            if not 0 <= int(class_num) < NUM_CLASSES:
                raise ValueError(f"invalid class_num: {class_num}")
            selected = np.flatnonzero(self.observed_labels == int(class_num)).astype(np.int64)
            dataset = _FixedTrainDataset(
                self.train_data, self.observed_labels, "single",
                self.transform_test, self.transform_test,
                indices=selected,
            )
            return self._loader(dataset, self.batch_size, False)

        if mode == "test":
            with self.access_audit.final_read():
                test_bytes = self.access_audit.test_path.read_bytes()
            if self.test_open_count != 1:
                raise RuntimeError("Expected exactly one observed TEST file open")
            self.test_source_sha256 = hashlib.sha256(test_bytes).hexdigest()
            test_dict = pickle.loads(test_bytes, encoding="latin1")
            test_images = np.asarray(test_dict["data"], dtype=np.uint8)
            test_labels = np.asarray(test_dict["fine_labels"], dtype=np.int64)
            if test_images.shape != (10_000, 3 * 32 * 32) or test_labels.shape != (10_000,):
                raise RuntimeError("unexpected CIFAR-100 TEST pickle shape")
            if np.any((test_labels < 0) | (test_labels >= NUM_CLASSES)) or not np.all(
                np.bincount(test_labels, minlength=NUM_CLASSES) == 100
            ):
                raise RuntimeError("official TEST does not contain 100 examples per class")
            test_images = test_images.reshape(10_000, 3, 32, 32).transpose(0, 2, 3, 1).copy()
            dataset = _FixedTestDataset(test_images, test_labels, self.transform_test)
            return self._loader(dataset, self.test_batch_size, False)

        raise ValueError(f"unsupported DaSC loader mode: {mode}")
