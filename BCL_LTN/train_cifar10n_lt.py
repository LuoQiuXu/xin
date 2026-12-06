"""Isolated CIFAR-10N-LT (IF=100, K=10, worse_label) paired trainer.

Supports the four frozen comparison arms without touching CIFAR-100N files,
``BCL_AUDIT/``, or frozen G2/v22/v21 core modules:
- ``original_bcl``: Exact Original BCL (2.0 * LC(obs) + 0.6 * BCL(obs))
- ``v2_1``: Frozen Estimator-only (PiW-EstT + Hellinger B2 + Safe Floor m_min=5
            + A3_soft_noJS_continuous, G5 OFF, post-milestone OFF)
- ``v2_2``: Frozen v2.2 (v2.1 + post-milestone Ep>=161 Slow-EMA 0.996
            + Reconciled Forward + Balanced KL Consistency, G2 OFF)
- ``g2``:   Frozen G2 (v2.2 + R2 causal reliability & anchor-support gate,
            support_scope='both', tau=4.0, support_floor=0.25)

All four arms share exact per-seed ``BCLCIFARModel(num_classes=10)`` initialization
and exact per-epoch sample order + 3-view augmentations, strict FP32 determinism,
single-use ``test_batch`` auditing (TEST opened strictly once after training),
and strict ``RegimeTruthGate`` isolation on ``truth/``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from BCL_AUDIT.cifar100lt.data import build_cifar_transforms
from BCL_AUDIT.cifar100lt.losses import BalancedContrastiveLoss, LogitCompensatedCE
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_AUDIT.cifar100lt.train import (
    BASE_LR,
    BATCH_SIZE,
    EPOCHS,
    MOMENTUM,
    TEMPERATURE,
    WEIGHT_DECAY,
    classification_logits_v1,
    compose_group_loss,
    epoch_seed_for,
    file_sha256,
    learning_rate_for_epoch,
    seed_worker,
    set_seed,
    state_dict_sha256,
)
from BCL_LTN.ntc_bcl_v21_a3_soft import (
    A3SoftNoJSConfig,
    A3SoftNoJSController,
    compute_em_step_telemetry,
)
from BCL_LTN.ntc_bcl_v21_calibration import calibrate_clean_prior, observed_fit_statistics
from BCL_LTN.ntc_bcl_v22_anti_mem import (
    EvalTeacherProbabilityCache,
    PostMilestoneAntiMemConfig,
    compute_reconciled_forward_and_consistency,
)
from BCL_LTN.ntc_bcl_v2_losses import (
    EMATeacher,
    EstimatedTransitionForwardCorrection,
    NoiseAwareSoftBalancedContrastiveLossV2,
    blend_prior,
    blend_transition,
    estimate_anchored_transition_and_prior,
    measure_prototype_and_classifier_health,
)
from BCL_LTN.prepare_cifar10n_lt import (
    CIFAR10TestBatchAudit,
    CIFAR10_TEST_FILE,
    DEFAULT_CIFAR10_ROOT,
    DEFAULT_OUTPUT_ROOT as DEFAULT_STAGE1_DATA_ROOT,
    NUM_CLASSES_CIFAR10,
    RANK_METRIC_GROUPS_K10,
    load_cifar10_train_batches,
)
from BCL_LTN.train_noisy_bcl import (
    ALLOWED_SEEDS,
    TrainDiagnosticDataset,
    json_dump,
    safe_torch_load,
)


METHODS = ("original_bcl", "v2_1", "v2_2", "g2")
CHECKPOINT_EPOCHS_DEFAULT = (40, 100, 160, 180, 200)


class RegimeTruthGate:
    """Block filesystem reads under cifar10n_worse/truth/ during training."""

    def __init__(self, regime_dir: Path):
        self.truth_root = os.path.normcase(os.path.abspath(str(regime_dir / "truth")))
        self.opens = 0
        self.denied = 0
        self.allowed = False
        self.audit_started = False
        self._retired = False
        sys.addaudithook(self._hook)

    def retire(self) -> None:
        self.allowed = False
        self._retired = True

    def _is_truth_path(self, raw_path) -> bool:
        if not isinstance(raw_path, (str, bytes)):
            return False
        text = os.fsdecode(raw_path)
        norm = os.path.normcase(os.path.abspath(text))
        return norm == self.truth_root or norm.startswith(self.truth_root + os.sep)

    def _hook(self, event, args):
        if self._retired:
            return
        if event not in ("open", "os.listdir", "os.scandir") or not args:
            return
        if not self._is_truth_path(args[0]):
            return
        if not self.allowed:
            self.denied += 1
            raise RuntimeError(f"Oracle truth directory accessed during training: {args[0]}")
        self.opens += 1

    @contextmanager
    def offline_audit(self):
        if self.audit_started or self.denied or self.opens:
            raise RuntimeError("Offline truth audit requires a clean TRAIN-only execution history")
        self.audit_started = True
        self.allowed = True
        try:
            yield
        finally:
            self.allowed = False


def array_hash(arr: np.ndarray) -> str:
    arr = np.ascontiguousarray(arr)
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def configure_fp32_determinism(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def semantic_ramp_for_epoch(epoch_index: int, warmup_epochs: int, semantic_ramp_epochs: int) -> float:
    if epoch_index < warmup_epochs:
        return 0.0
    if semantic_ramp_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch_index - warmup_epochs + 1) / float(semantic_ramp_epochs))


def generate_initial_model_state_k10(seed: int, num_classes: int = NUM_CLASSES_CIFAR10) -> Tuple[Dict[str, torch.Tensor], str]:
    """Generate deterministic K=10 BCLCIFARModel initial weights shared across all 4 arms."""
    if int(seed) not in ALLOWED_SEEDS:
        raise ValueError(f"Unsupported paired seed {seed}; expected {ALLOWED_SEEDS}")
    set_seed(int(seed))
    model = BCLCIFARModel(num_classes=int(num_classes))
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state, state_dict_sha256(state)


class ObservedCIFAR10NLTDataset(Dataset):
    """CIFAR-10N-LT TRAIN dataset exposing ONLY augmented views, observed labels, and source IDs."""

    def __init__(
        self,
        *,
        data_root: Path,
        indices_file: Path,
        regime_dir: Path,
        split_seed: int = 0,
    ):
        if not indices_file.is_file():
            raise FileNotFoundError(f"Indices file missing: {indices_file}")
        manifest_path = regime_dir / "manifest.json"
        observed_path = regime_dir / "observed_labels.npy"
        if not manifest_path.is_file() or not observed_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json or observed_labels.npy in {regime_dir}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for forbidden in ("clean_labels", "is_noisy", "true_transition"):
            if forbidden in manifest:
                raise RuntimeError(f"Public manifest must not contain oracle field {forbidden!r}")
        if int(manifest.get("split_seed", -1)) != int(split_seed):
            raise RuntimeError("split_seed mismatch against regime manifest")

        actual_indices_sha = file_sha256(indices_file)
        if manifest.get("indices_sha256") != actual_indices_sha:
            raise RuntimeError("CIFAR-10N-LT indices SHA256 mismatch against manifest")
        actual_obs_sha = file_sha256(observed_path)
        if manifest.get("observed_labels_sha256") != actual_obs_sha:
            raise RuntimeError("observed_labels.npy SHA256 mismatch against manifest")

        indices = np.load(indices_file, allow_pickle=False).astype(np.int64, copy=False)
        observed = np.load(observed_path, allow_pickle=False).astype(np.int64, copy=False)
        num_classes = int(manifest["num_classes"])
        if indices.ndim != 1 or observed.shape != indices.shape:
            raise RuntimeError(f"Indices/observed shape mismatch: {indices.shape} vs {observed.shape}")
        if np.unique(indices).size != indices.size or np.any((indices < 0) | (indices >= 50_000)):
            raise RuntimeError("Invalid CIFAR-10N-LT training source indices")
        if np.any((observed < 0) | (observed >= num_classes)):
            raise RuntimeError("Observed labels out of [0, num_classes) range")

        observed_counts = np.bincount(observed, minlength=num_classes).astype(np.int64)
        if observed_counts.tolist() != list(manifest["observed_class_counts"]):
            raise RuntimeError("observed_labels.npy bincount mismatch against manifest")

        train_images, _, class_names, train_source_sha = load_cifar10_train_batches(data_root)
        if manifest.get("train_source_sha256") and manifest["train_source_sha256"] != train_source_sha:
            raise RuntimeError("CIFAR-10 TRAIN source SHA256 mismatch against manifest")

        self.pixels = train_images
        self.indices = indices.copy()
        self.observed = observed.copy()
        self.num_classes = num_classes
        self.num_samples = int(indices.size)
        self.observed_counts = observed_counts
        self.class_names = class_names
        self.manifest = manifest
        self.manifest_sha256 = file_sha256(manifest_path)
        self.indices_sha256 = actual_indices_sha
        self.observed_labels_sha256 = actual_obs_sha
        self.train_source_sha256 = train_source_sha
        self.metric_groups = {
            name: np.asarray(ids, dtype=np.int64)
            for name, ids in manifest.get("metric_groups", RANK_METRIC_GROUPS_K10).items()
        }
        self.transform_v1, self.transform_sim, self.eval_transform = build_cifar_transforms()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, item: int):
        src_idx = int(self.indices[item])
        image = Image.fromarray(self.pixels[src_idx])
        v1 = self.transform_v1(image)
        v2 = self.transform_sim(image)
        v3 = self.transform_sim(image)
        return (v1, v2, v3), int(self.observed[item]), src_idx


class EvalOnlyCIFAR10Dataset(Dataset):
    """Deterministic TRAIN eval dataset exposing images and positions only."""

    def __init__(self, pixels: np.ndarray, indices: np.ndarray, eval_transform):
        self.pixels = pixels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = eval_transform

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, position: int):
        img = Image.fromarray(self.pixels[int(self.indices[position])])
        return self.transform(img), int(position)


def open_cifar10_test_once(data_root: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """Open official CIFAR-10 test_batch once inside CIFAR10TestBatchAudit."""
    test_path = data_root / "cifar-10-batches-py" / CIFAR10_TEST_FILE
    raw_bytes = test_path.read_bytes()
    test_sha = hashlib.sha256(raw_bytes).hexdigest()
    entry = pickle.loads(raw_bytes, encoding="latin1")
    data = np.asarray(entry["data"], dtype=np.uint8)
    targets = np.asarray(entry.get("labels", entry.get("fine_labels")), dtype=np.int64)
    if data.shape != (10_000, 3 * 32 * 32) or targets.shape != (10_000,):
        raise RuntimeError(f"Unexpected CIFAR-10 test_batch shape: {data.shape}, {targets.shape}")
    pixels = data.reshape(10_000, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    return pixels, targets, test_sha


def _verify_smoke_provenance(path: Path, env: Dict[str, object]) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required passed Smoke receipt is missing: {path}")
    smoke = json.loads(path.read_text(encoding="utf-8"))
    keys = (
        "method",
        "seed",
        "num_classes",
        "init_state_sha256",
        "source_sha256",
        "indices_sha256",
        "manifest_sha256",
        "observed_labels_sha256",
        "gpu",
        "torch",
        "cuda",
        "cudnn",
        "batch_size",
        "precision",
        "amp",
        "tf32",
    )
    for key in keys:
        if smoke.get(key) != env.get(key):
            raise RuntimeError(f"Smoke provenance mismatch on {key!r}: {smoke.get(key)} != {env.get(key)}")
    if (
        smoke.get("passed") is not True
        or smoke.get("optimizer_updates") != 1
        or smoke.get("backbone_input_shape") != [3 * BATCH_SIZE, 3, 32, 32]
        or smoke.get("missing_gradients") != 0
        or smoke.get("nonfinite_gradients") != 0
        or not smoke.get("changed_parameter_tensors", 0) > 0
        or smoke.get("official_test_opens") != 0
        or smoke.get("official_test_denied") != 0
        or smoke.get("truth_opens") != 0
        or smoke.get("truth_denied") != 0
    ):
        raise RuntimeError("Invalid or incomplete Smoke receipt")
    return smoke


def _source_sha_map() -> Dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    rel_paths = (
        "BCL_LTN/prepare_cifar10n_lt.py",
        "BCL_LTN/train_cifar10n_lt.py",
        "BCL_LTN/ntc_bcl_v2_losses.py",
        "BCL_LTN/ntc_bcl_v21_a3_soft.py",
        "BCL_LTN/ntc_bcl_v21_calibration.py",
        "BCL_LTN/ntc_bcl_v22_anti_mem.py",
        "BCL_AUDIT/cifar100lt/data.py",
        "BCL_AUDIT/cifar100lt/losses.py",
        "BCL_AUDIT/cifar100lt/models.py",
        "BCL_AUDIT/cifar100lt/train.py",
    )
    return {rel: file_sha256(root / rel) for rel in rel_paths}


def _build_v22_config_for_method(method: str, args: argparse.Namespace) -> Optional[PostMilestoneAntiMemConfig]:
    if method == "original_bcl":
        return None
    if method == "v2_1":
        return PostMilestoneAntiMemConfig(mode="off")
    if method == "v2_2":
        return PostMilestoneAntiMemConfig(
            mode="reconciled_cons",
            start_epoch=int(args.post_milestone_start_epoch),
            post_freeze_ema_decay=0.996,
            beta_max=0.60,
            agreement_power=2.0,
            consistency_weight=0.15,
            consistency_temperature=1.0,
            gate_reliability_mode="off",
        )
    if method == "g2":
        return PostMilestoneAntiMemConfig(
            mode="reconciled_cons",
            start_epoch=int(args.post_milestone_start_epoch),
            post_freeze_ema_decay=0.996,
            beta_max=0.60,
            agreement_power=2.0,
            consistency_weight=0.15,
            consistency_temperature=1.0,
            gate_reliability_mode="r2",
            conf_threshold=0.50,
            unstable_multiplier=0.25,
            support_tau=4.0,
            support_floor=0.25,
            support_scope="both",
        )
    raise ValueError(f"Unknown method: {method!r}")


@torch.inference_mode()
def evaluate_deterministic_train_probs(
    eval_model: BCLCIFARModel, dataset: ObservedCIFAR10NLTDataset, device: torch.device
) -> Tuple[torch.Tensor, np.ndarray]:
    was_training = eval_model.training
    before_sha = state_dict_sha256(eval_model.state_dict())
    eval_model.eval()
    try:
        eval_ds = EvalOnlyCIFAR10Dataset(dataset.pixels, dataset.indices, dataset.eval_transform)
        loader = DataLoader(
            eval_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        n_samples = len(dataset)
        k_classes = dataset.num_classes
        logits_all = np.empty((n_samples, k_classes), dtype=np.float32)
        seen = np.zeros(n_samples, dtype=np.bool_)
        for images, positions in loader:
            pos = positions.numpy()
            if seen[pos].any():
                raise RuntimeError("Duplicate TRAIN position during eval pass")
            _, logits, _, _ = eval_model(images.to(device, non_blocking=True), compute_contrastive=False)
            if logits.shape != (len(pos), k_classes) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Invalid TRAIN eval logits shape={tuple(logits.shape)}")
            logits_all[pos] = logits.float().cpu().numpy()
            seen[pos] = True
        if not seen.all():
            raise RuntimeError("Incomplete deterministic TRAIN eval pass")
    finally:
        eval_model.train(was_training)

    if state_dict_sha256(eval_model.state_dict()) != before_sha:
        raise RuntimeError("Deterministic eval pass mutated model state")
    probs = F.softmax(torch.from_numpy(logits_all).to(torch.float64), dim=1)
    predicted = logits_all.argmax(axis=1).astype(np.int64)
    return probs, predicted


@torch.inference_mode()
def predict_classes_sorted(
    eval_model: BCLCIFARModel, eval_dataset: Dataset, device: torch.device
) -> np.ndarray:
    was_training = eval_model.training
    before_sha = state_dict_sha256(eval_model.state_dict())
    eval_model.eval()
    preds: List[np.ndarray] = []
    try:
        loader = DataLoader(
            eval_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        for images, _positions in loader:
            _, logits, _, _ = eval_model(images.to(device, non_blocking=True), compute_contrastive=False)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    finally:
        eval_model.train(was_training)
    if state_dict_sha256(eval_model.state_dict()) != before_sha:
        raise RuntimeError("Prediction mutated model state")
    return np.concatenate(preds, axis=0).astype(np.int64)


def summarize_cifar10_test_predictions(
    pred: np.ndarray,
    targets: np.ndarray,
    metric_groups: Dict[str, np.ndarray],
    num_classes: int = NUM_CLASSES_CIFAR10,
) -> Dict[str, object]:
    """Compute exact balanced TEST macro accuracy in percent using per-class totals."""
    pred_arr = np.asarray(pred, dtype=np.int64)
    tgt_arr = np.asarray(targets, dtype=np.int64)
    total_per_class = np.bincount(tgt_arr, minlength=num_classes)
    if np.any(total_per_class <= 0):
        raise RuntimeError("Test split has an empty class")
    correct_per_class = np.bincount(tgt_arr[pred_arr == tgt_arr], minlength=num_classes)
    per_class_acc_pct = 100.0 * correct_per_class.astype(np.float64) / total_per_class.astype(np.float64)
    metrics = {
        "Overall": 100.0 * float(correct_per_class.sum()) / float(len(tgt_arr)),
        **{name: float(per_class_acc_pct[ids].mean()) for name, ids in metric_groups.items()},
    }
    return {
        "metrics": metrics,
        "per_class_accuracy_percent": per_class_acc_pct.tolist(),
        "per_class_correct": correct_per_class.tolist(),
        "per_class_total": total_per_class.tolist(),
        "dead_class_count": int((correct_per_class == 0).sum()),
    }


def _original_bcl_step(
    model: BCLCIFARModel,
    criterion_lc: LogitCompensatedCE,
    criterion_bcl: BalancedContrastiveLoss,
    views: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    observed: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    smoke: bool = False,
) -> Dict[str, object]:
    observed = observed.to(device, non_blocking=True)
    gpu_views = [v.to(device, non_blocking=True) for v in views]
    batch_size = int(observed.shape[0])
    all_views = torch.cat(gpu_views, dim=0)

    optimizer.zero_grad(set_to_none=True)
    _, all_logits, embeddings, prototypes = model(all_views, compute_contrastive=True)
    logits = classification_logits_v1(all_logits, batch_size)
    two_views = torch.stack((embeddings[batch_size : 2 * batch_size], embeddings[2 * batch_size :]), dim=1)
    loss_lc = criterion_lc(logits, observed)
    loss_bcl = criterion_bcl(prototypes, two_views, observed)
    loss_total = compose_group_loss("BCL", loss_lc, loss_bcl)

    if any(t.dtype != torch.float32 for t in (all_views, all_logits, embeddings, prototypes, loss_total)):
        raise RuntimeError("Expected FP32 tensors in Original BCL step")
    if not all(bool(torch.isfinite(t).all()) for t in (loss_lc, loss_bcl, loss_total)):
        raise RuntimeError("Non-finite Original BCL loss")

    loss_total.backward()
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    missing = [n for n, p in parameters.items() if p.grad is None]
    nonfinite = [n for n, p in parameters.items() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
    if missing or nonfinite:
        raise RuntimeError(f"Original BCL gradient failure: missing={missing}, nonfinite={nonfinite}")
    before = {n: p.detach().clone() for n, p in parameters.items()} if smoke else None
    optimizer.step()

    result: Dict[str, object] = {
        "loss_lc": float(loss_lc.detach().item()),
        "loss_bcl": float(loss_bcl.detach().item()),
        "loss_cons": 0.0,
        "loss_total": float(loss_total.detach().item()),
        "observed_correct": int((logits.detach().argmax(1) == observed).sum().item()),
    }
    if smoke and before is not None:
        changed = [n for n, p in parameters.items() if not torch.equal(p.detach(), before[n])]
        if not changed:
            raise RuntimeError("Original BCL Smoke did not update any parameter")
        result.update(
            {
                "backbone_input_shape": list(all_views.shape),
                "gradient_tensors": len(parameters),
                "missing_gradients": 0,
                "nonfinite_gradients": 0,
                "changed_parameter_tensors": len(changed),
                "max_abs_parameter_change": max(
                    float((parameters[n].detach() - before[n]).abs().max()) for n in changed
                ),
            }
        )
    return result


def _v2_step(
    model: BCLCIFARModel,
    ema_teacher: EMATeacher,
    correction: EstimatedTransitionForwardCorrection,
    contrastive: NoiseAwareSoftBalancedContrastiveLossV2,
    views: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    observed: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    num_classes: int,
    semantic_ramp: float,
    v22_cfg: PostMilestoneAntiMemConfig,
    v22_active: bool,
    v22_teacher_bal_probs: Optional[torch.Tensor] = None,
    v22_sample_stable: Optional[torch.Tensor] = None,
    v22_class_anchor_support: Optional[torch.Tensor] = None,
    smoke: bool = False,
) -> Dict[str, object]:
    observed = observed.to(device, non_blocking=True)
    gpu_views = [v.to(device, non_blocking=True) for v in views]
    batch_size = int(observed.shape[0])
    all_views = torch.cat(gpu_views, dim=0)

    optimizer.zero_grad(set_to_none=True)
    features, raw_logits, _, _ = model(all_views, compute_contrastive=False)
    sample_embeddings = model.sample_mlp(features)
    v1_logits = classification_logits_v1(raw_logits, batch_size)
    _, view2_emb, view3_emb = sample_embeddings.split(batch_size, dim=0)
    two_views = torch.stack((view2_emb, view3_emb), dim=1)

    expected_unused = semantic_ramp == 0.0
    if expected_unused:
        bcl_loss, bcl_diag = contrastive(None, two_views, semantic_ramp=0.0, return_diagnostics=True)
    else:
        prototypes = model.prototype_mlp(F.normalize(model.classifier.weight, dim=1))
        with torch.no_grad():
            _, teacher_raw, _, _ = ema_teacher.model(all_views, compute_contrastive=False)
            teacher_three = teacher_raw.detach().reshape(3, batch_size, num_classes).mean(dim=0)
            q = F.softmax(teacher_three, dim=1)
        bcl_loss, bcl_diag = contrastive(
            prototypes, two_views, q, semantic_ramp=semantic_ramp, return_diagnostics=True
        )

    if v22_active:
        assert v22_teacher_bal_probs is not None
        lc_loss, cons_loss, v22_diag = compute_reconciled_forward_and_consistency(
            v1_logits,
            v22_teacher_bal_probs,
            observed,
            correction,
            v22_cfg,
            sample_stable_mask=v22_sample_stable,
            class_anchor_support=v22_class_anchor_support,
        )
        total_loss = compose_group_loss("BCL", lc_loss, bcl_loss) + float(v22_cfg.consistency_weight) * cons_loss
        ema_decay_step: Optional[float] = float(v22_cfg.post_freeze_ema_decay)
    else:
        lc_loss = correction(v1_logits, observed)
        total_loss = compose_group_loss("BCL", lc_loss, bcl_loss)
        v22_diag = {
            "loss_cons": 0.0,
            "v22_s_ratio_mean": 1.0,
            "v22_raw_beta_mean": 0.0,
            "v22_beta_mean": 0.0,
            "v22_agree_fraction": 1.0,
            "v22_rel_conf_mean": 1.0,
            "v22_rel_stable_mean": 1.0,
            "v22_rel_support_mean": 1.0,
            "v22_stable_fraction": 1.0,
        }
        ema_decay_step = None

    if raw_logits.dtype != torch.float32 or total_loss.dtype != torch.float32:
        raise RuntimeError("Expected FP32 tensors in v2/G2 step")
    if not all(bool(torch.isfinite(t).all()) for t in (lc_loss, bcl_loss, total_loss)):
        raise RuntimeError(f"Non-finite v2/G2 loss at ramp={semantic_ramp}")

    total_loss.backward()
    parameters = dict(model.named_parameters())
    expected_none = {n for n in parameters if expected_unused and n.startswith("prototype_mlp.")}
    actual_none = {n for n, p in parameters.items() if p.grad is None}
    if actual_none != expected_none:
        raise RuntimeError(f"Gradient connectivity mismatch: expected None={expected_none}, got={actual_none}")
    active = {n: p for n, p in parameters.items() if n not in expected_none}
    nonfinite = [n for n, p in active.items() if not bool(torch.isfinite(p.grad).all())]
    if nonfinite:
        raise RuntimeError(f"Non-finite active gradients: {nonfinite}")
    before = {n: p.detach().clone() for n, p in parameters.items()} if smoke else None

    optimizer.step()
    ema_alpha = ema_teacher.update(model, decay_override=ema_decay_step)

    result: Dict[str, object] = {
        "loss_lc": float(lc_loss.detach().item()),
        "loss_bcl": float(bcl_loss.detach().item()),
        "loss_total": float(total_loss.detach().item()),
        "observed_correct": int((v1_logits.detach().argmax(1) == observed).sum().item()),
        "ema_alpha": float(ema_alpha),
        **bcl_diag,
        **v22_diag,
    }
    if smoke and before is not None:
        changed = [n for n, p in parameters.items() if not torch.equal(p.detach(), before[n])]
        if not changed or not set(changed).issubset(active):
            raise RuntimeError("Unexpected inactive parameter update in Smoke")
        result.update(
            {
                "backbone_input_shape": list(all_views.shape),
                "gradient_tensors": len(active),
                "missing_gradients": 0,
                "nonfinite_gradients": 0,
                "changed_parameter_tensors": len(changed),
                "max_abs_parameter_change": max(
                    float((parameters[n].detach() - before[n]).abs().max()) for n in changed
                ),
            }
        )
    return result


def _watch_calls(model: BCLCIFARModel, optimizer: torch.optim.Optimizer) -> Counter:
    counts = Counter({"backbone": 0, "sample_mlp": 0, "prototype_mlp": 0, "optimizer": 0})

    def tally(name: str):
        def _hook(*_args):
            counts[name] += 1
        return _hook

    for mod_name in ("backbone", "sample_mlp", "prototype_mlp"):
        getattr(model, mod_name).register_forward_hook(tally(mod_name))
    optimizer.register_step_post_hook(tally("optimizer"))
    return counts


def _build_environment(
    *,
    args: argparse.Namespace,
    dataset: ObservedCIFAR10NLTDataset,
    init_sha: str,
    device: torch.device,
) -> Dict[str, object]:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    return {
        "benchmark": "cifar10n_lt_if100_worse",
        "method": args.method,
        "seed": int(args.seed),
        "num_classes": dataset.num_classes,
        "num_samples": dataset.num_samples,
        "init_state_sha256": init_sha,
        "source_sha256": _source_sha_map(),
        "indices_sha256": dataset.indices_sha256,
        "manifest_sha256": dataset.manifest_sha256,
        "observed_labels_sha256": dataset.observed_labels_sha256,
        "train_source_sha256": dataset.train_source_sha256,
        "gpu": gpu_name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "batch_size": BATCH_SIZE,
        "precision": "FP32",
        "amp": False,
        "tf32": False,
        "num_workers": 0,
        "epochs": int(args.epochs),
    }


def _run_smoke(
    *,
    args: argparse.Namespace,
    dataset: ObservedCIFAR10NLTDataset,
    init_state: Dict[str, torch.Tensor],
    env: Dict[str, object],
    device: torch.device,
    test_gate: CIFAR10TestBatchAudit,
    truth_gate: RegimeTruthGate,
) -> Dict[str, object]:
    set_seed(int(args.seed))
    model = BCLCIFARModel(num_classes=dataset.num_classes)
    model.load_state_dict(init_state, strict=True)
    model.to(device).train()

    optimizer = torch.optim.SGD(model.parameters(), lr=BASE_LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    epoch_seed = epoch_seed_for(int(args.seed), 0)
    set_seed(epoch_seed)
    generator = torch.Generator().manual_seed(epoch_seed)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        generator=generator,
        worker_init_fn=seed_worker,
    )
    views, observed, _indices = next(iter(loader))
    if len(observed) != BATCH_SIZE:
        raise RuntimeError(f"Smoke expected batch_size={BATCH_SIZE}, got {len(observed)}")

    if args.method == "original_bcl":
        criterion_lc = LogitCompensatedCE(dataset.observed_counts).to(device)
        criterion_bcl = BalancedContrastiveLoss(dataset.observed_counts, temperature=TEMPERATURE).to(device)
        step = _original_bcl_step(
            model, criterion_lc, criterion_bcl, views, observed, optimizer, device, smoke=True
        )
    else:
        ema_teacher = EMATeacher(model, decay=0.99, warmup_ramp=True)
        ema_teacher.model.to(device).eval()
        init_prior = torch.as_tensor(dataset.observed_counts, dtype=torch.float64)
        init_prior = init_prior / init_prior.sum()
        init_t = torch.eye(dataset.num_classes, dtype=torch.float64)
        correction = EstimatedTransitionForwardCorrection(init_prior, init_t).to(device)
        contrastive = NoiseAwareSoftBalancedContrastiveLossV2(
            num_classes=dataset.num_classes,
            temperature=TEMPERATURE,
            support_floor_ratio=0.5,
            denominator_epsilon=1e-6,
        ).to(device)
        v22_cfg = _build_v22_config_for_method(args.method, args)
        assert v22_cfg is not None
        v22_probs = None
        v22_stable = None
        v22_support = None
        ramp = 1.0
        if args.method in ("v2_2", "g2"):
            v22_probs = torch.full((len(observed), dataset.num_classes), 1.0 / dataset.num_classes, dtype=torch.float32)
            v22_stable = torch.ones(len(observed), dtype=torch.bool)
            v22_support = torch.full((dataset.num_classes,), 10.0, dtype=torch.float32)
        step = _v2_step(
            model,
            ema_teacher,
            correction,
            contrastive,
            views,
            observed,
            optimizer,
            device,
            num_classes=dataset.num_classes,
            semantic_ramp=ramp,
            v22_cfg=v22_cfg,
            v22_active=(args.method in ("v2_2", "g2")),
            v22_teacher_bal_probs=v22_probs,
            v22_sample_stable=v22_stable,
            v22_class_anchor_support=v22_support,
            smoke=True,
        )

    receipt = {
        **env,
        "smoke_only": True,
        "passed": True,
        "optimizer_updates": 1,
        "official_test_opens": test_gate.opens,
        "official_test_denied": test_gate.denied,
        "truth_opens": truth_gate.opens,
        "truth_denied": truth_gate.denied,
        **step,
    }
    json_dump(args.output / "smoke_receipt.json", receipt)
    return receipt


def _run_offline_truth_audit(
    *,
    output_dir: Path,
    dataset: ObservedCIFAR10NLTDataset,
    regime_dir: Path,
    truth_gate: RegimeTruthGate,
    frozen_predictions: List[Dict[str, object]],
    em_snapshots: List[Dict[str, object]],
) -> Dict[str, object]:
    with truth_gate.offline_audit():
        truth_dir = regime_dir / "truth"
        clean_labels = np.load(truth_dir / "clean_labels.npy", allow_pickle=False).astype(np.int64)
        is_noisy = np.load(truth_dir / "is_noisy.npy", allow_pickle=False).astype(np.bool_)
        true_t = np.load(truth_dir / "true_transition.npy", allow_pickle=False).astype(np.float64)
        clean_counts = np.load(truth_dir / "clean_counts.npy", allow_pickle=False).astype(np.int64)

    groups = {"Overall": np.arange(dataset.num_classes, dtype=np.int64), **dataset.metric_groups}
    pred_rows = []
    for meta in frozen_predictions:
        data = np.load(meta["path"], allow_pickle=False)
        if not np.array_equal(data["original_train_index"], dataset.indices):
            raise RuntimeError("Saved prediction index alignment mismatch")
        row: Dict[str, object] = {"epoch": int(meta["epoch"])}
        tags = [("student", data["student_predicted_class"])]
        if "ema_predicted_class" in data:
            tags.append(("ema_teacher", data["ema_predicted_class"]))
        for tag, pred in tags:
            clean_acc: Dict[str, object] = {}
            mem_rate: Dict[str, object] = {}
            for gname, class_ids in groups.items():
                sg = np.isin(clean_labels, class_ids)
                cmask = sg & (~is_noisy)
                nmask = sg & is_noisy
                c_tot = int(cmask.sum())
                n_tot = int(nmask.sum())
                c_ok = int((pred[cmask] == clean_labels[cmask]).sum())
                n_mem = int((pred[nmask] == dataset.observed[nmask]).sum())
                clean_acc[gname] = {
                    "correct": c_ok,
                    "total": c_tot,
                    "accuracy_percent": 100.0 * c_ok / max(c_tot, 1),
                }
                mem_rate[gname] = {
                    "predicted_as_observed": n_mem,
                    "total_noisy": n_tot,
                    "memorization_rate_percent": 100.0 * n_mem / max(n_tot, 1),
                }
            row[f"{tag}_clean_accuracy"] = clean_acc
            row[f"{tag}_noisy_memorization_rate"] = mem_rate
        pred_rows.append(row)

    true_prior = clean_counts.astype(np.float64) / float(clean_counts.sum())
    est_rows = []
    for snap in em_snapshots:
        with np.load(snap["path"], allow_pickle=False) as s:
            blended_p = s["blended_prior"].astype(np.float64)
            blended_t = s["blended_transition"].astype(np.float64)
        kl = float(np.sum(true_prior * np.log(np.clip(true_prior, 1e-12, None) / np.clip(blended_p, 1e-12, None))))
        row_tv = float(0.5 * np.abs(blended_t - true_t).sum(axis=1).mean())
        est_rows.append(
            {
                "epoch": int(snap["epoch"]),
                "blended_prior_kl": kl,
                "blended_row_tv": row_tv,
            }
        )

    summary = {
        "offline_truth_only": True,
        "truth_opens": truth_gate.opens,
        "truth_denied": truth_gate.denied,
        "subset_realized_noise_rate": float(is_noisy.mean()),
        "train_checkpoint_diagnostics": pred_rows,
        "estimator_diagnostics": est_rows,
    }
    json_dump(output_dir / "offline_truth_diagnostics.json", summary)
    return summary


def train_and_evaluate(args: argparse.Namespace) -> Dict[str, object]:
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA device requested but not available")
    device = torch.device(args.device)
    configure_fp32_determinism(device)

    data_root = args.data_root.expanduser().resolve()
    stage1_root = args.stage1_data_root.expanduser().resolve()
    indices_file = (
        args.indices_file.expanduser().resolve()
        if args.indices_file is not None
        else stage1_root / "cifar10n_lt_if100_train_indices_seed0.npy"
    )
    regime_dir = stage1_root / args.regime

    test_gate = CIFAR10TestBatchAudit(data_root)
    truth_gate = RegimeTruthGate(regime_dir)
    try:
        return _train_and_evaluate_inner(args, device, data_root, indices_file, regime_dir, test_gate, truth_gate)
    finally:
        truth_gate.retire()
        test_gate.retire()


def _train_and_evaluate_inner(
    args: argparse.Namespace,
    device: torch.device,
    data_root: Path,
    indices_file: Path,
    regime_dir: Path,
    test_gate: CIFAR10TestBatchAudit,
    truth_gate: RegimeTruthGate,
) -> Dict[str, object]:

    dataset = ObservedCIFAR10NLTDataset(
        data_root=data_root,
        indices_file=indices_file,
        regime_dir=regime_dir,
        split_seed=int(args.split_seed),
    )

    if not args.smoke_only and not args.allow_short_test and int(args.epochs) != EPOCHS:
        raise ValueError(f"Formal CIFAR-10N-LT run requires epochs={EPOCHS}, got {args.epochs}")

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)

    init_state, init_sha = generate_initial_model_state_k10(int(args.seed), num_classes=dataset.num_classes)
    env = _build_environment(args=args, dataset=dataset, init_sha=init_sha, device=device)

    if args.smoke_only:
        return _run_smoke(
            args=args,
            dataset=dataset,
            init_state=init_state,
            env=env,
            device=device,
            test_gate=test_gate,
            truth_gate=truth_gate,
        )

    if not args.allow_short_test:
        if args.smoke_report is None:
            raise ValueError("Formal run requires --smoke-report from a passed GPU Smoke")
        _verify_smoke_provenance(args.smoke_report.expanduser().resolve(), env)

    json_dump(args.output / "environment.json", env)
    torch.save({"model_state": init_state, "model_state_sha256": init_sha, "seed": int(args.seed)}, args.output / f"init_seed{args.seed}.pth")

    set_seed(int(args.seed))
    model = BCLCIFARModel(num_classes=dataset.num_classes)
    model.load_state_dict(init_state, strict=True)
    if state_dict_sha256(model.state_dict()) != init_sha:
        raise RuntimeError("Model initial SHA256 mismatch after load")
    model.to(device).train()

    optimizer = torch.optim.SGD(model.parameters(), lr=BASE_LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        generator=generator,
        worker_init_fn=seed_worker,
    )
    steps_per_epoch = math.ceil(dataset.num_samples / BATCH_SIZE)
    sorted_indices = np.sort(dataset.indices)

    is_orig = args.method == "original_bcl"
    v22_cfg = _build_v22_config_for_method(args.method, args)
    ema_teacher: Optional[EMATeacher] = None
    correction: Optional[EstimatedTransitionForwardCorrection] = None
    contrastive: Optional[NoiseAwareSoftBalancedContrastiveLossV2] = None
    controller: Optional[A3SoftNoJSController] = None
    v22_cache: Optional[EvalTeacherProbabilityCache] = None
    criterion_lc: Optional[LogitCompensatedCE] = None
    criterion_bcl: Optional[BalancedContrastiveLoss] = None

    if is_orig:
        criterion_lc = LogitCompensatedCE(dataset.observed_counts).to(device)
        criterion_bcl = BalancedContrastiveLoss(dataset.observed_counts, temperature=TEMPERATURE).to(device)
        cur_prior = torch.as_tensor(dataset.observed_counts, dtype=torch.float64)
        cur_prior = cur_prior / cur_prior.sum()
        cur_transition = torch.eye(dataset.num_classes, dtype=torch.float64)
    else:
        ema_teacher = EMATeacher(model, decay=0.99, warmup_ramp=True)
        ema_teacher.model.to(device).eval()
        cur_prior = torch.as_tensor(dataset.observed_counts, dtype=torch.float64)
        cur_prior = cur_prior / cur_prior.sum()
        cur_transition = torch.eye(dataset.num_classes, dtype=torch.float64)
        correction = EstimatedTransitionForwardCorrection(cur_prior, cur_transition).to(device)
        contrastive = NoiseAwareSoftBalancedContrastiveLossV2(
            num_classes=dataset.num_classes,
            temperature=TEMPERATURE,
            support_floor_ratio=0.5,
            denominator_epsilon=1e-6,
        ).to(device)
        a3_cfg = A3SoftNoJSConfig(
            warmup_epochs=int(args.warmup_epochs),
            decay_start_epoch=int(args.a3_decay_start_epoch),
            decay_end_epoch=int(args.a3_decay_end_epoch),
            base_rho=0.20,
            min_rho=0.02,
            post_freeze_rho=0.0,
            base_alpha_pi=0.35,
            base_alpha_t=0.35,
            min_alpha_t=0.05,
            post_freeze_alpha_t=0.0,
        )
        controller = A3SoftNoJSController(a3_cfg)
        assert v22_cfg is not None
        if v22_cfg.enabled:
            v22_cache = EvalTeacherProbabilityCache(
                source_indices=dataset.indices,
                observed_labels=torch.as_tensor(dataset.observed, dtype=torch.long),
            )

    # Register hooks after EMATeacher deepcopy so EMA teacher forward passes are never tallied.
    calls = _watch_calls(model, optimizer)

    ckpt_dir = args.output / "checkpoints"
    pred_dir = args.output / "predictions"
    em_dir = args.output / "em_snapshots"
    ckpt_dir.mkdir()
    pred_dir.mkdir()
    if not is_orig:
        em_dir.mkdir()

    obs_tensor = torch.as_tensor(dataset.observed, dtype=torch.long)
    obs_counts_tensor = torch.as_tensor(dataset.observed_counts, dtype=torch.float64)
    eval_ds_sorted = EvalOnlyCIFAR10Dataset(dataset.pixels, dataset.indices, dataset.eval_transform)

    raw_ckpt_epochs = [int(e) for e in CHECKPOINT_EPOCHS_DEFAULT if int(e) < int(args.epochs)]
    ckpt_epochs = set(raw_ckpt_epochs + [int(args.epochs)])

    history_rows: List[Dict[str, object]] = []
    checkpoints: List[Dict[str, object]] = []
    frozen_predictions: List[Dict[str, object]] = []
    em_snapshots: List[Dict[str, object]] = []
    total_updates = 0
    started = time.perf_counter()

    with (args.output / "history.jsonl").open("w", encoding="utf-8") as log_file:
        for epoch_index in range(int(args.epochs)):
            epoch = epoch_index + 1
            epoch_seed = epoch_seed_for(int(args.seed), epoch_index)
            set_seed(epoch_seed)
            generator.manual_seed(epoch_seed)
            lr = learning_rate_for_epoch(epoch_index)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            ramp = 1.0 if is_orig else semantic_ramp_for_epoch(
                epoch_index, int(args.warmup_epochs), int(args.semantic_ramp_epochs)
            )
            use_v22 = bool(v22_cfg is not None and v22_cfg.is_active_for_epoch(epoch))
            if use_v22 and v22_cache is not None and not v22_cache.is_initialized:
                assert ema_teacher is not None
                init_probs, _ = evaluate_deterministic_train_probs(ema_teacher.model, dataset, device)
                v22_cache.update(epoch=max(0, epoch - 1), teacher_probs=init_probs, anchor_support=None)

            prev_calls = dict(calls)
            all_indices: List[np.ndarray] = []
            label_counts = np.zeros(dataset.num_classes, dtype=np.int64)
            loss_sums = np.zeros(4, dtype=np.float64)
            correct = 0
            seen = 0
            ep_t0 = time.perf_counter()

            for views, observed, batch_indices in loader:
                all_indices.append(batch_indices.numpy().copy())
                label_counts += np.bincount(observed.numpy(), minlength=dataset.num_classes)
                if is_orig:
                    assert criterion_lc is not None and criterion_bcl is not None
                    step = _original_bcl_step(
                        model, criterion_lc, criterion_bcl, views, observed, optimizer, device
                    )
                else:
                    assert ema_teacher is not None and correction is not None and contrastive is not None and v22_cfg is not None
                    v22_probs = None
                    v22_stable = None
                    v22_anchor = None
                    if use_v22:
                        assert v22_cache is not None
                        v22_probs, v22_stable, v22_anchor = v22_cache.lookup_batch_with_reliability(
                            batch_indices,
                            observed,
                            current_epoch=epoch,
                            require_causal_history=(v22_cfg.gate_reliability_mode != "off"),
                        )
                    step = _v2_step(
                        model,
                        ema_teacher,
                        correction,
                        contrastive,
                        views,
                        observed,
                        optimizer,
                        device,
                        num_classes=dataset.num_classes,
                        semantic_ramp=ramp,
                        v22_cfg=v22_cfg,
                        v22_active=use_v22,
                        v22_teacher_bal_probs=v22_probs,
                        v22_sample_stable=v22_stable,
                        v22_class_anchor_support=v22_anchor,
                    )
                bs = len(observed)
                loss_sums += np.asarray(
                    [step["loss_lc"], step["loss_bcl"], step["loss_total"], step["loss_cons"]],
                    dtype=np.float64,
                ) * bs
                correct += int(step["observed_correct"])
                seen += bs
                total_updates += 1

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_elapsed = time.perf_counter() - ep_t0

            order = np.concatenate(all_indices)
            actual_calls = {k_name: v - prev_calls.get(k_name, 0) for k_name, v in calls.items()}
            expected_proto_calls = steps_per_epoch if (is_orig or ramp > 0.0) else 0
            if (
                seen != dataset.num_samples
                or not np.array_equal(np.sort(order), sorted_indices)
                or not np.array_equal(label_counts, dataset.observed_counts)
                or actual_calls["backbone"] != steps_per_epoch
                or actual_calls["sample_mlp"] != steps_per_epoch
                or actual_calls["prototype_mlp"] != expected_proto_calls
                or actual_calls["optimizer"] != steps_per_epoch
            ):
                raise RuntimeError(f"Epoch {epoch} sample coverage or module call mismatch: {actual_calls}")

            em_meta = None
            should_update_em = (
                not is_orig
                and epoch >= int(args.warmup_epochs)
                and epoch < int(args.epochs)
                and ((epoch - int(args.warmup_epochs)) % int(args.estimate_interval) == 0)
            )
            if should_update_em:
                assert ema_teacher is not None and correction is not None and controller is not None
                teacher_probs, _ = evaluate_deterministic_train_probs(ema_teacher.model, dataset, device)
                fit_stats = observed_fit_statistics(teacher_probs, obs_tensor)
                reference_prior = cur_prior.detach().clone()
                probs_for_est, a3_diag = controller.update_p_bar(epoch, teacher_probs)
                alpha_pi_applied, alpha_t_applied = controller.alphas_for_epoch(epoch)
                prev_raw_t = controller.prev_raw_transition_snapshot()

                est = estimate_anchored_transition_and_prior(
                    probs_for_est,
                    obs_tensor,
                    confidence_power=2.0,
                    shrinkage_mass=10.0,
                    prior_pseudocount=1.0,
                    reference_prior=reference_prior,
                )
                new_transition = blend_transition(cur_transition, est.transition, blend_alpha=alpha_t_applied)
                calibrated_prior, calibration_diag = calibrate_clean_prior(
                    obs_counts_tensor,
                    est.transition,
                    est.clean_prior,
                    prior_min=float(args.prior_min_count) / float(dataset.num_samples),
                    lambda_h=1.0,
                    max_iter=200,
                    tolerance=1e-8,
                )
                new_prior = blend_prior(cur_prior, calibrated_prior, blend_alpha=alpha_pi_applied)
                telemetry = compute_em_step_telemetry(
                    observed_counts=obs_counts_tensor,
                    cur_prior=cur_prior,
                    new_prior=new_prior,
                    raw_em_prior=est.clean_prior,
                    calibrated_prior=calibrated_prior,
                    cur_transition=cur_transition,
                    new_transition=new_transition,
                    raw_transition=est.transition,
                    prev_raw_transition=prev_raw_t,
                )
                controller.record_raw_transition(est.transition)
                cur_prior, cur_transition = new_prior, new_transition
                correction.update_transition_and_prior(cur_prior, cur_transition)

                snap_path = em_dir / f"epoch_{epoch:03d}.npz"
                with snap_path.open("xb") as sf:
                    np.savez_compressed(
                        sf,
                        raw_em_prior=est.clean_prior.cpu().numpy(),
                        raw_em_transition=est.transition.cpu().numpy(),
                        calibrated_prior=calibrated_prior.cpu().numpy(),
                        blended_prior=cur_prior.cpu().numpy(),
                        blended_transition=cur_transition.cpu().numpy(),
                        anchor_support=est.anchor_support.cpu().numpy(),
                    )
                em_snapshots.append({"epoch": epoch, "path": str(snap_path), "sha256": file_sha256(snap_path)})
                if v22_cache is not None:
                    v22_cache.update(epoch=epoch, teacher_probs=teacher_probs, anchor_support=est.anchor_support)
                em_meta = {
                    "epoch": epoch,
                    "estimated_noise_rate": est.estimated_noise_rate,
                    "calibrated_noise_rate": float(1.0 - (calibrated_prior * est.transition.diag()).sum().item()),
                    "blended_transition_frobenius_delta": telemetry["blended_transition_frobenius_delta"],
                    "prior_l1_delta": telemetry["prior_l1_delta"],
                    "f_top20": fit_stats["f_top20"],
                    "f_all_macro": fit_stats["f_all_macro"],
                    "module_a": a3_diag,
                    "calibration": calibration_diag,
                }

            proto_health = measure_prototype_and_classifier_health(model.classifier.weight, model.prototype_mlp)
            row: Dict[str, object] = {
                "epoch": epoch,
                "epoch_seed": epoch_seed,
                "lr": lr,
                "semantic_ramp": ramp,
                "v22_active": use_v22,
                "loss_lc": float(loss_sums[0] / seen),
                "loss_bcl": float(loss_sums[1] / seen),
                "loss_total": float(loss_sums[2] / seen),
                "loss_cons": float(loss_sums[3] / seen),
                "observed_train_acc": 100.0 * float(correct) / float(seen),
                "sample_count": seen,
                "unique_sample_count": int(np.unique(order).size),
                "sample_order_sha256": array_hash(order),
                "epoch_seconds": ep_elapsed,
                "proto_health": proto_health,
                "em_update": em_meta,
            }

            if epoch in ckpt_epochs:
                ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pth"
                payload: Dict[str, object] = {
                    "epoch": epoch,
                    "method": args.method,
                    "seed": int(args.seed),
                    "num_classes": dataset.num_classes,
                    "model_state": model.state_dict(),
                    "model_state_sha256": state_dict_sha256(model.state_dict()),
                    "estimated_clean_prior": cur_prior.cpu().numpy(),
                    "estimated_transition": cur_transition.cpu().numpy(),
                    "optimizer_updates": total_updates,
                }
                if ema_teacher is not None:
                    ema_state = ema_teacher.model.state_dict()
                    payload["ema_model_state"] = ema_state
                    payload["ema_state_sha256"] = state_dict_sha256(ema_state)
                with ckpt_path.open("xb") as cf:
                    torch.save(payload, cf)
                ckpt_meta = {
                    "epoch": epoch,
                    "path": str(ckpt_path),
                    "sha256": file_sha256(ckpt_path),
                    "model_state_sha256": payload["model_state_sha256"],
                    "ema_state_sha256": payload.get("ema_state_sha256"),
                }
                checkpoints.append(ckpt_meta)

                s_pred = predict_classes_sorted(model, eval_ds_sorted, device)
                pred_payload = {
                    "original_train_index": dataset.indices,
                    "student_predicted_class": s_pred,
                }
                if ema_teacher is not None:
                    pred_payload["ema_predicted_class"] = predict_classes_sorted(ema_teacher.model, eval_ds_sorted, device)
                pred_path = pred_dir / f"epoch_{epoch:03d}.npz"
                with pred_path.open("xb") as pf:
                    np.savez_compressed(pf, **pred_payload)
                frozen_predictions.append({"epoch": epoch, "path": str(pred_path), "sha256": file_sha256(pred_path)})

            log_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            log_file.flush()
            history_rows.append(row)
            if epoch == 1 or epoch % 10 == 0 or epoch in ckpt_epochs:
                print(
                    f"[{args.method} s{args.seed} Ep {epoch:03d}/{args.epochs:03d}] "
                    f"lr={lr:.4f} ramp={ramp:.2f} LC={row['loss_lc']:.4f} "
                    f"BCL={row['loss_bcl']:.4f} Cons={row['loss_cons']:.4f} ({ep_elapsed:.1f}s)",
                    flush=True,
                )

    total_seconds = time.perf_counter() - started
    if test_gate.opens or test_gate.denied or truth_gate.opens or truth_gate.denied:
        raise RuntimeError("Isolation gate violated during training loop")

    if v22_cache is not None:
        leak = v22_cache.export_leakage_audit()
        if not bool(leak["all_lookups_strictly_causal"]):
            raise RuntimeError("v22_cache failed strict causal epoch audit")
        json_dump(args.output / "v22_cache_leakage_audit.json", leak)

    truth_diag = _run_offline_truth_audit(
        output_dir=args.output,
        dataset=dataset,
        regime_dir=regime_dir,
        truth_gate=truth_gate,
        frozen_predictions=frozen_predictions,
        em_snapshots=em_snapshots,
    )

    test_summary = None
    if not args.skip_test:
        final_ckpt_meta = checkpoints[-1]
        ckpt = safe_torch_load(Path(final_ckpt_meta["path"]), torch.device("cpu"))
        student = BCLCIFARModel(num_classes=dataset.num_classes).to(device)
        student.load_state_dict(ckpt["model_state"], strict=True)
        teacher = None
        if "ema_model_state" in ckpt:
            teacher = BCLCIFARModel(num_classes=dataset.num_classes).to(device)
            teacher.load_state_dict(ckpt["ema_model_state"], strict=True)

        with test_gate.final_evaluation():
            pixels, targets, test_sha = open_cifar10_test_once(data_root)
            test_ds = TrainDiagnosticDataset(pixels, np.arange(len(targets)), dataset.eval_transform)
            student_pred = predict_classes_sorted(student, test_ds, device)
            teacher_pred = predict_classes_sorted(teacher, test_ds, device) if teacher is not None else None

        if test_gate.opens != 1 or test_gate.denied != 0:
            raise RuntimeError(f"Expected strictly 1 CIFAR-10 TEST open, observed {test_gate.opens}")

        test_summary = {
            "method": args.method,
            "seed": int(args.seed),
            "num_classes": dataset.num_classes,
            "checkpoint_sha256": final_ckpt_meta["sha256"],
            "model_state_sha256": final_ckpt_meta["model_state_sha256"],
            "ema_state_sha256": final_ckpt_meta.get("ema_state_sha256"),
            "official_test_opens": test_gate.opens,
            "official_test_denied": test_gate.denied,
            "test_file_sha256": test_sha,
            "metric_groups_policy": "rank_quantile_k10_reporting_only",
            "metric_groups": {k: v.tolist() for k, v in dataset.metric_groups.items()},
            "student": summarize_cifar10_test_predictions(
                student_pred, targets, dataset.metric_groups, dataset.num_classes
            ),
        }
        if teacher_pred is not None:
            test_summary["ema_teacher"] = summarize_cifar10_test_predictions(
                teacher_pred, targets, dataset.metric_groups, dataset.num_classes
            )
        json_dump(args.output / "final_test_metrics.json", test_summary)
        print(f"[FINAL TEST {args.method} s{args.seed}] student={test_summary['student']['metrics']}", flush=True)
        if "ema_teacher" in test_summary:
            print(f"[FINAL TEST {args.method} s{args.seed}] ema={test_summary['ema_teacher']['metrics']}", flush=True)

    run_summary = {
        **env,
        "epochs_completed": int(args.epochs),
        "total_optimizer_updates": int(total_updates),
        "total_training_seconds": float(total_seconds),
        "official_test_opens": int(test_gate.opens),
        "official_test_denied": int(test_gate.denied),
        "truth_opens": int(truth_gate.opens),
        "truth_denied": int(truth_gate.denied),
        "final_test_metrics": test_summary,
        "offline_truth_summary": truth_diag,
    }
    json_dump(args.output / "run_summary.json", run_summary)
    return run_summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated CIFAR-10N-LT IF=100 trainer.")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, choices=ALLOWED_SEEDS, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_CIFAR10_ROOT)
    parser.add_argument("--stage1-data-root", type=Path, default=DEFAULT_STAGE1_DATA_ROOT)
    parser.add_argument("--indices-file", type=Path, default=None)
    parser.add_argument("--regime", type=str, default="cifar10n_worse")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--smoke-report", type=Path, default=None)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--allow-short-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--semantic-ramp-epochs", type=int, default=20)
    parser.add_argument("--estimate-interval", type=int, default=5)
    parser.add_argument("--prior-min-count", type=float, default=5.0)
    parser.add_argument("--a3-decay-start-epoch", type=int, default=100)
    parser.add_argument("--a3-decay-end-epoch", type=int, default=160)
    parser.add_argument("--post-milestone-start-epoch", type=int, default=161)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
