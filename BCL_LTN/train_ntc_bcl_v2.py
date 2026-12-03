"""Single-pass 200-epoch online self-evolving NTC-BCL v2 trainer.

Trains CIFAR-100-LT (ResNet-32 + BCL dual projection heads) under arbitrary
unknown label noise without known noise rates, clean labels, corruption masks,
or symmetry assumptions:
1. Warmup (epochs 1..warmup_epochs): instance-only NT-Xent + observed-prior LC
   with identity transition, while continuously updating an EMA teacher.
2. Progressive self-evolution: every `estimate_interval` epochs starting at
   `warmup_epochs`, an eval-mode deterministic TRAIN pass of the EMA teacher
   produces balanced predictions p_bal(c | x) = softmax(ema_logits).
   `estimate_anchored_transition_and_prior` estimates arbitrary row-stochastic
   T[c, j] and regularized clean prior pi via visual-confidence anchoring +
   concave EM, smoothly blended into Forward Correction buffers.
3. Soft-BCL v2: detached EMA-teacher balanced soft targets q guide contrastive
   learning with progressive semantic_ramp annealing, support_floor_ratio,
   denominator_epsilon, and direction-normalized classifier weights fed to
   prototype_mlp.
4. Strict data isolation: RegimeTruthGate blocks `<regime_dir>/truth/` and
   v1 truth files until all training and frozen TRAIN predictions are complete;
   OfficialTestAudit blocks official CIFAR-100 TEST until all training and
   TRAIN diagnostics finish, opening TEST strictly once.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader

from BCL_AUDIT.cifar100lt.data import build_cifar_transforms, cifar100lt_class_counts
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_AUDIT.cifar100lt.train import (
    BASE_LR,
    BATCH_SIZE,
    CHECKPOINT_EPOCHS,
    EPOCHS,
    LAMBDA_LC,
    LR_GAMMA,
    LR_MILESTONES,
    MOMENTUM,
    MU_BCL,
    TEMPERATURE,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
    classification_logits_v1,
    compose_group_loss,
    epoch_seed_for,
    file_sha256,
    learning_rate_for_epoch,
    load_initial_model_state,
    seed_worker,
    set_seed,
    state_dict_sha256,
)
from BCL_LTN.audit_epoch160_margin_reliability import (
    EvalOnlyTrainDataset,
    load_cifar100_train_pixels_only,
)
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.mg_dtdd_detector import (
    MGDTDDConfig,
    TransitionControllerConfig,
    TransitionUpdateController,
)
from BCL_LTN.ntc_bcl_v21_a3_soft import (
    A3SoftNoJSConfig,
    A3SoftNoJSController,
    compute_em_step_telemetry,
)
from BCL_LTN.ntc_bcl_v2_losses import (
    EMATeacher,
    EstimatedTransitionForwardCorrection,
    NoiseAwareSoftBalancedContrastiveLossV2,
    blend_prior,
    blend_transition,
    blend_transition_and_prior,
    estimate_anchored_transition_and_prior,
    measure_prototype_and_classifier_health,
)
from BCL_LTN.ntc_bcl_v21_calibration import (
    calibrate_clean_prior,
    observed_fit_statistics,
)
from BCL_LTN.ntc_bcl_v21_lsrg import (
    VALID_G5_MODES,
    G5Config,
    SampleReliabilityCache,
    build_g5_config,
)
from BCL_LTN.ntc_bcl_v22_anti_mem import (
    VALID_GATE_RELIABILITY_MODES,
    VALID_V22_MODES,
    EvalTeacherProbabilityCache,
    PostMilestoneAntiMemConfig,
    build_v22_config,
    compute_reconciled_forward_and_consistency,
)
from BCL_LTN.train_noisy_bcl import (
    FIXED_INDICES_SHA256,
    FIXED_TRAIN_SOURCE_SHA256,
    OfficialTestAudit,
    TrainDiagnosticDataset,
    json_dump,
    safe_torch_load,
    write_train_diagnostics_csv,
)
from BCL_LTN.train_ntc_bcl import (
    INITIAL_STATE_SHA,
    ObservedTrainDataset,
    array_hash,
    batch_identity,
    read_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "H2T" / "data" / "cifar100"
DEFAULT_STAGE1_DATA_ROOT = ROOT / "BCL_LTN" / "outputs" / "ntc_bcl_v2_stage1_data_20261126"
DEFAULT_INDICES = (
    ROOT
    / "BCL_AUDIT"
    / "outputs"
    / "data_audit_recheck_20261122_01"
    / "cifar100lt_if100_train_indices_seed0.npy"
)
DEFAULT_BASE_ROOT = ROOT / "BCL_LTN" / "outputs" / "BCL_sym04_seed42"
LEGACY_NOISE_ROOT = ROOT / "BCL_LTN" / "data"
REGIMES = ("sym02", "sym04", "sym06", "asym04_coarse_cycle", "cifar100n_real")
SUPPORTED_SEEDS = (42, 43, 44)
N, K, SEED = 10_847, 100, 42
STEPS_PER_EPOCH = (N + BATCH_SIZE - 1) // BATCH_SIZE


def checked_file(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if file_sha256(path) != expected_sha256:
        raise RuntimeError(f"SHA256 mismatch for {path}")


class RegimeTruthGate:
    """Block truth/ and clean sidecars until TRAIN predictions are sealed."""

    def __init__(self, regime_dir: Path, legacy_noise_root: Path = LEGACY_NOISE_ROOT):
        self.truth_prefix = os.path.normcase(str((regime_dir / "truth").resolve()))
        self.truth_sep = self.truth_prefix + os.sep
        self.legacy_targets = {
            os.path.normcase(str((legacy_noise_root / name).resolve()))
            for name in ("clean_labels.npy", "is_noisy.npy")
        }
        self.opens = 0
        self.denied = 0
        self.allowed = False
        self._hook_installed = False

    def install(self) -> None:
        if not self._hook_installed:
            sys.addaudithook(self._audit)
            self._hook_installed = True

    def _is_protected(self, raw_path) -> bool:
        if not isinstance(raw_path, (str, bytes)):
            return False
        norm = os.path.normcase(os.path.abspath(os.fsdecode(raw_path)))
        return (
            norm == self.truth_prefix
            or norm.startswith(self.truth_sep)
            or norm in self.legacy_targets
        )

    def _audit(self, event, args) -> None:
        if event not in ("open", "os.listdir", "os.scandir") or not args:
            return
        if self._is_protected(args[0]):
            if not self.allowed:
                self.denied += 1
                raise RuntimeError("Regime truth path was accessed before prediction freeze")
            if event == "open":
                self.opens += 1

    @contextmanager
    def offline_only(self):
        if self.opens or self.denied:
            raise RuntimeError("Unclean sample-truth access history before offline diagnostics")
        self.allowed = True
        try:
            yield
        finally:
            self.allowed = False


def semantic_ramp_for_epoch(
    epoch_index: int, warmup_epochs: int, semantic_ramp_epochs: int
) -> float:
    """Compute progressive semantic contrastive strength in [0, 1]."""
    if epoch_index < warmup_epochs:
        return 0.0
    if semantic_ramp_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch_index - warmup_epochs + 1) / float(semantic_ramp_epochs))


def load_regime_observed_inputs(
    regime_dir: Path, data_root: Path, indices_file: Path
) -> Tuple[ObservedTrainDataset, np.ndarray, Dict[str, object]]:
    """Load CIFAR-100-LT TRAIN pixels and observed labels only (never truth/)."""
    manifest_path = regime_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = read_json(manifest_path)
    if int(manifest.get("num_samples", -1)) != N or int(manifest.get("num_classes", -1)) != K:
        raise RuntimeError(f"Unexpected regime dimensions in {manifest_path}")
    if manifest.get("indices_sha256") != FIXED_INDICES_SHA256:
        raise RuntimeError("Regime manifest indices_sha256 mismatch")

    observed_name = str(manifest.get("observed_labels_file", "observed_labels.npy"))
    observed_path = regime_dir / observed_name
    checked_file(observed_path, str(manifest["observed_labels_sha256"]))
    checked_file(indices_file, FIXED_INDICES_SHA256)
    for name, digest in FIXED_TRAIN_SOURCE_SHA256.items():
        checked_file(data_root / "cifar-100-python" / name, digest)

    indices = np.load(indices_file, allow_pickle=False)
    observed = np.load(observed_path, allow_pickle=False)
    if (
        indices.shape != (N,)
        or indices.dtype != np.int64
        or np.unique(indices).size != N
        or np.any((indices < 0) | (indices >= 50_000))
    ):
        raise RuntimeError("Invalid fixed CIFAR-100-LT IF=100 indices")
    if observed.shape != (N,) or observed.dtype != np.int64 or np.any((observed < 0) | (observed >= K)):
        raise RuntimeError("Invalid observed labels array")
    counts = np.bincount(observed, minlength=K)
    if counts.tolist() != manifest["observed_class_counts"]:
        raise RuntimeError("Observed class counts differ from manifest")

    pixels = load_cifar100_train_pixels_only(data_root)
    dataset = ObservedTrainDataset(pixels, indices, observed, build_cifar_transforms())
    return dataset, counts, manifest


def verified_seed42_initialization(base_root: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Restore the locked Seed-42 BCLCIFARModel initialization matching BCL and v1."""
    init_file = base_root / "init_seed42.pth"
    if init_file.is_file():
        state = load_initial_model_state(init_file, expected_seed=SEED, expected_sha256=INITIAL_STATE_SHA)
        source = {"source": str(init_file), "file_sha256": file_sha256(init_file)}
    else:
        set_seed(SEED)
        state = BCLCIFARModel().state_dict()
        source = {"source": "set_seed(42) + BCLCIFARModel"}
    actual = state_dict_sha256(state)
    if actual != INITIAL_STATE_SHA:
        raise RuntimeError(f"Initial Seed-42 SHA256 mismatch: {actual} != {INITIAL_STATE_SHA}")
    return state, {**source, "model_state_sha256": actual}


def _generate_deterministic_initial_state(seed: int) -> Tuple[Dict[str, torch.Tensor], str]:
    """Deterministically generate a detached CPU BCLCIFARModel state_dict and SHA256."""
    set_seed(int(seed))
    model = BCLCIFARModel()
    state = {name: tensor.detach().clone().cpu() for name, tensor in model.state_dict().items()}
    return state, state_dict_sha256(state)


def verified_paired_initialization(
    base_root: Path, seed: int = SEED
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Restore or create-once/verify paired BCLCIFARModel initialization for seed in {42, 43, 44}."""
    seed_val = int(seed)
    if seed_val not in SUPPORTED_SEEDS:
        raise ValueError(f"Unsupported seed {seed_val}; expected one of {SUPPORTED_SEEDS}")
    if seed_val == 42:
        state, meta = verified_seed42_initialization(base_root)
        return state, {
            **meta,
            "seed": 42,
            "initialization_method": "verified_seed42_initialization",
        }

    ref_state, expected_sha = _generate_deterministic_initial_state(seed_val)
    if expected_sha == INITIAL_STATE_SHA:
        raise RuntimeError(f"Seed {seed_val} initial SHA256 unexpectedly collides with Seed 42")

    init_file = base_root / f"init_seed{seed_val}.pth"
    if init_file.exists():
        if not init_file.is_file():
            raise RuntimeError(f"Paired initialization path is not a regular file: {init_file}")
    else:
        base_root.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": seed_val,
            "model_state": ref_state,
            "model_state_sha256": expected_sha,
        }
        with init_file.open("xb") as stream:
            torch.save(payload, stream)

    # Strict fail-closed verification on every run (existing or freshly created).
    ckpt = safe_torch_load(init_file, torch.device("cpu"))
    if (
        not isinstance(ckpt, dict)
        or "seed" not in ckpt
        or "model_state" not in ckpt
        or "model_state_sha256" not in ckpt
    ):
        raise RuntimeError(f"Paired initial checkpoint missing required keys: {init_file}")
    loaded_state = load_initial_model_state(
        init_file, expected_seed=seed_val, expected_sha256=expected_sha
    )
    loaded_sha = state_dict_sha256(loaded_state)
    if loaded_sha != expected_sha:
        raise RuntimeError(f"Loaded Seed-{seed_val} SHA256 mismatch: {loaded_sha} != {expected_sha}")
    return loaded_state, {
        "source": str(init_file),
        "file_sha256": file_sha256(init_file),
        "model_state_sha256": loaded_sha,
        "seed": seed_val,
        "initialization_method": f"deterministic_paired_seed{seed_val}_checkpoint",
    }


def make_train_loader(dataset: ObservedTrainDataset) -> Tuple[DataLoader, torch.Generator]:
    generator = torch.Generator()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        worker_init_fn=seed_worker,
    )
    return loader, generator


def configure_fp32_determinism(device: torch.device) -> None:
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_epoch(
    epoch_index: int,
    generator: torch.Generator,
    optimizer: torch.optim.Optimizer,
    seed: int = SEED,
):
    epoch_seed = epoch_seed_for(int(seed), epoch_index)
    set_seed(epoch_seed)
    generator.manual_seed(epoch_seed)
    lr = learning_rate_for_epoch(epoch_index)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return epoch_seed, lr


def watch_calls(model: BCLCIFARModel, optimizer: torch.optim.Optimizer) -> Counter:
    counts = Counter({"backbone": 0, "sample_mlp": 0, "prototype_mlp": 0, "optimizer": 0})

    def tally(name: str):
        def hook(*_args):
            counts[name] += 1
        return hook

    for name in ("backbone", "sample_mlp", "prototype_mlp"):
        getattr(model, name).register_forward_hook(tally(name))
    optimizer.register_step_post_hook(tally("optimizer"))
    return counts


def sgd_step_v2(
    model: BCLCIFARModel,
    ema_teacher: EMATeacher,
    views: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    observed: torch.Tensor,
    correction: EstimatedTransitionForwardCorrection,
    contrastive: NoiseAwareSoftBalancedContrastiveLossV2,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    semantic_ramp: float,
    q_temperature: float,
    prototype_input_mode: str,
    fc_sample_weights: Optional[torch.Tensor] = None,
    bcl_reliability_gate: Optional[torch.Tensor] = None,
    v22_cfg: Optional[PostMilestoneAntiMemConfig] = None,
    v22_active: bool = False,
    v22_teacher_bal_probs: Optional[torch.Tensor] = None,
    v22_sample_stable: Optional[torch.Tensor] = None,
    v22_class_anchor_support: Optional[torch.Tensor] = None,
    smoke: bool = False,
) -> Dict[str, object]:
    """Run one matched 3-view FP32 forward-backward-SGD step and update EMA teacher."""
    if prototype_input_mode not in ("direction", "raw"):
        raise ValueError("prototype_input_mode must be 'direction' or 'raw'")
    if v22_active:
        if v22_cfg is None or not v22_cfg.enabled:
            raise ValueError("v22_active=True requires an enabled PostMilestoneAntiMemConfig")
        if v22_teacher_bal_probs is None:
            raise ValueError("v22_active=True requires v22_teacher_bal_probs")
        if fc_sample_weights is not None:
            raise ValueError("v22 post-milestone mode cannot be combined with G5 fc_sample_weights")
    observed = observed.to(device, non_blocking=True)
    gpu_views = [v.to(device, non_blocking=True) for v in views]
    batch_size = int(observed.shape[0])
    if (
        len(gpu_views) != 3
        or any(v.shape != (batch_size, 3, 32, 32) or v.dtype != torch.float32 for v in gpu_views)
        or observed.dtype != torch.long
    ):
        raise RuntimeError("Invalid three-view FP32 TRAIN batch")

    optimizer.zero_grad(set_to_none=True)
    all_views = torch.cat(gpu_views, dim=0)
    features, raw_logits, _, _ = model(all_views, compute_contrastive=False)
    sample_embeddings = model.sample_mlp(features)
    v1_logits = classification_logits_v1(raw_logits, batch_size)
    _, view2_emb, view3_emb = sample_embeddings.split(batch_size, dim=0)
    two_views = torch.stack((view2_emb, view3_emb), dim=1)

    expected_unused = semantic_ramp == 0.0
    if expected_unused:
        bcl_loss, bcl_diag = contrastive(
            None, two_views, semantic_ramp=0.0, return_diagnostics=True
        )
    else:
        proto_input = (
            F.normalize(model.classifier.weight, dim=1)
            if prototype_input_mode == "direction"
            else model.classifier.weight
        )
        prototypes = model.prototype_mlp(proto_input)
        with torch.no_grad():
            _, teacher_raw, _, _ = ema_teacher.model(all_views, compute_contrastive=False)
            teacher_three = teacher_raw.detach().reshape(3, batch_size, K).mean(dim=0)
            q = F.softmax(teacher_three / float(q_temperature), dim=1)
        bcl_loss, bcl_diag = contrastive(
            prototypes,
            two_views,
            q,
            semantic_ramp=semantic_ramp,
            sample_reliability_gate=bcl_reliability_gate,
            return_diagnostics=True,
        )

    if v22_active:
        assert v22_cfg is not None and v22_teacher_bal_probs is not None
        lc_loss, cons_loss, v22_diag = compute_reconciled_forward_and_consistency(
            v1_logits,
            v22_teacher_bal_probs,
            observed,
            correction,
            v22_cfg,
            sample_stable_mask=v22_sample_stable,
            class_anchor_support=v22_class_anchor_support,
        )
        total_loss = (
            compose_group_loss("BCL", lc_loss, bcl_loss)
            + float(v22_cfg.consistency_weight) * cons_loss
        )
        ema_decay_step: Optional[float] = float(v22_cfg.post_freeze_ema_decay)
    else:
        lc_loss = correction(v1_logits, observed, sample_weights=fc_sample_weights)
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

    loss_vec = torch.stack((lc_loss.detach(), bcl_loss.detach(), total_loss.detach()))
    if (
        loss_vec.dtype != torch.float32
        or raw_logits.dtype != torch.float32
        or not bool(torch.isfinite(loss_vec).all())
    ):
        raise RuntimeError(f"Non-finite or non-FP32 loss at ramp={semantic_ramp}")

    total_loss.backward()

    parameters = dict(model.named_parameters())
    expected_none = {
        name for name in parameters if expected_unused and name.startswith("prototype_mlp.")
    }
    actual_none = {name for name, p in parameters.items() if p.grad is None}
    if actual_none != expected_none:
        raise RuntimeError(
            f"Gradient connectivity mismatch (ramp={semantic_ramp}): "
            f"expected None={sorted(expected_none)}, got {sorted(actual_none)}"
        )
    active = {name: p for name, p in parameters.items() if name not in expected_none}
    flat_grads = torch.cat([p.grad.detach().flatten() for p in active.values()])
    if not bool(torch.isfinite(flat_grads).all()):
        bad = [n for n, p in active.items() if not bool(torch.isfinite(p.grad).all())]
        raise RuntimeError(f"Non-finite active gradients: {bad}")

    if smoke:
        before = {name: p.detach().clone() for name, p in parameters.items()}

    optimizer.step()
    ema_alpha = ema_teacher.update(model, decay_override=ema_decay_step)

    result: Dict[str, object] = {
        "loss_lc": float(loss_vec[0].item()),
        "loss_bcl": float(loss_vec[1].item()),
        "loss_total": float(loss_vec[2].item()),
        "observed_correct": int((v1_logits.detach().argmax(1) == observed).sum().item()),
        "ema_alpha": float(ema_alpha),
        **bcl_diag,
        **v22_diag,
    }
    if smoke:
        flat_after = torch.cat([p.detach().flatten() for p in parameters.values()])
        if not bool(torch.isfinite(flat_after).all()):
            raise RuntimeError("Non-finite parameters after Smoke SGD")
        changed = [n for n, p in parameters.items() if not torch.equal(p.detach(), before[n])]
        if not changed or not set(changed).issubset(active):
            raise RuntimeError("Unexpected inactive parameter update during Smoke")
        for prefix in (
            "backbone.",
            "classifier.",
            "sample_mlp.",
            *(("prototype_mlp.",) if not expected_unused else ()),
        ):
            if not any(n.startswith(prefix) for n in changed):
                raise RuntimeError(f"No Smoke parameter update in active branch {prefix}")
        result.update(
            {
                "active_gradient_tensors": len(active),
                "expected_grad_none": sorted(actual_none),
                "changed_parameter_tensors": len(changed),
                "max_abs_parameter_change": max(
                    float((parameters[n].detach() - before[n]).abs().max()) for n in changed
                ),
                "raw_three_view_logits_sha256": array_hash(raw_logits.detach().cpu().numpy()),
            }
        )
    return result


@torch.inference_mode()
def evaluate_deterministic_train_probabilities(
    eval_model: BCLCIFARModel, dataset: ObservedTrainDataset, device: torch.device
) -> Tuple[torch.Tensor, np.ndarray]:
    """Deterministic eval pass on fixed TRAIN images; returns (probs [N, K], predicted [N])."""
    was_training = eval_model.training
    before_sha = state_dict_sha256(eval_model.state_dict())
    eval_model.eval()
    try:
        eval_ds = EvalOnlyTrainDataset(
            dataset.pixels, dataset.indices, dataset.eval_transform
        )
        loader = DataLoader(
            eval_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        logits_all = np.empty((N, K), dtype=np.float32)
        seen = np.zeros(N, dtype=np.bool_)
        for images, positions in loader:
            pos = positions.numpy()
            if seen[pos].any():
                raise RuntimeError("Duplicate TRAIN position during eval")
            _, logits, _, _ = eval_model(
                images.to(device, non_blocking=True), compute_contrastive=False
            )
            if logits.shape != (len(pos), K) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Model produced invalid TRAIN logits")
            logits_all[pos] = logits.float().cpu().numpy()
            seen[pos] = True
        if not seen.all():
            raise RuntimeError("Eval pass missed TRAIN positions")
    finally:
        eval_model.train(was_training)

    if state_dict_sha256(eval_model.state_dict()) != before_sha:
        raise RuntimeError("Eval pass mutated model weights or BN running stats")
    logits_t = torch.from_numpy(logits_all).to(torch.float64)
    probs = F.softmax(logits_t, dim=1)
    predicted = logits_all.argmax(axis=1).astype(np.int64)
    return probs, predicted


@torch.inference_mode()
def predict_classes(
    eval_model: BCLCIFARModel, loader_dataset, device: torch.device
) -> np.ndarray:
    """Deterministic top-1 prediction on a TrainDiagnosticDataset."""
    was_training = eval_model.training
    before_sha = state_dict_sha256(eval_model.state_dict())
    eval_model.eval()
    preds = []
    try:
        loader = DataLoader(
            loader_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        for images, _indices in loader:
            _, logits, _, _ = eval_model(
                images.to(device, non_blocking=True), compute_contrastive=False
            )
            preds.append(logits.argmax(dim=1).cpu().numpy())
    finally:
        eval_model.train(was_training)
    if state_dict_sha256(eval_model.state_dict()) != before_sha:
        raise RuntimeError("Prediction mutated model state")
    return np.concatenate(preds, axis=0).astype(np.int64)


def build_training_objects(
    init_state: Dict[str, torch.Tensor],
    observed_counts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    *,
    expected_init_sha256: Optional[str] = None,
):
    seed_val = int(getattr(args, "seed", SEED))
    set_seed(seed_val)
    model = BCLCIFARModel()
    model.load_state_dict(init_state, strict=True)
    expected_sha = (
        expected_init_sha256
        if expected_init_sha256 is not None
        else state_dict_sha256(init_state)
    )
    if state_dict_sha256(model.state_dict()) != expected_sha:
        raise RuntimeError(f"Restored model initial SHA256 mismatch for seed {seed_val}")
    model.to(device).train()

    ema_teacher = EMATeacher(model, decay=args.ema_decay, warmup_ramp=True)
    ema_teacher.model.to(device).eval()

    init_prior = torch.as_tensor(observed_counts, dtype=torch.float64)
    init_prior = init_prior / init_prior.sum()
    init_transition = torch.eye(K, dtype=torch.float64)
    correction = EstimatedTransitionForwardCorrection(init_prior, init_transition).to(device)
    contrastive = NoiseAwareSoftBalancedContrastiveLossV2(
        num_classes=K,
        temperature=TEMPERATURE,
        support_floor_ratio=args.support_floor_ratio,
        denominator_epsilon=args.denominator_epsilon,
    ).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=BASE_LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    return model, ema_teacher, correction, contrastive, optimizer, init_prior, init_transition


def build_transition_controller(
    args: argparse.Namespace,
) -> Optional[Union[TransitionUpdateController, A3SoftNoJSController]]:
    """Instantiate configured Module A controller ('mg_dtdd', 'a3_soft_nojs_continuous', or None)."""
    mode = getattr(args, "module_a_mode", "none")
    if mode == "a3_soft_nojs_continuous":
        cfg = A3SoftNoJSConfig(
            warmup_epochs=int(getattr(args, "warmup_epochs", 20)),
            decay_start_epoch=int(getattr(args, "a3_decay_start_epoch", 100)),
            decay_end_epoch=int(getattr(args, "a3_decay_end_epoch", 160)),
            base_rho=float(getattr(args, "a3_rho_base", 0.20)),
            min_rho=float(getattr(args, "a3_rho_min", 0.02)),
            post_freeze_rho=float(getattr(args, "a3_rho_post_freeze", 0.0)),
            base_alpha_pi=float(getattr(args, "a3_alpha_pi", 0.35)),
            base_alpha_t=float(getattr(args, "a3_alpha_t_base", 0.35)),
            min_alpha_t=float(getattr(args, "a3_alpha_t_min", 0.05)),
            post_freeze_alpha_t=float(getattr(args, "a3_alpha_t_post_freeze", 0.0)),
        )
        return A3SoftNoJSController(cfg)
    if mode != "mg_dtdd":
        return None
    det_cfg = MGDTDDConfig(
        f_top20_threshold=args.mg_f_top20_threshold,
        f_all_macro_threshold=args.mg_f_all_threshold,
        window_steps=args.mg_window_steps,
        quantile=args.mg_quantile,
        min_history_windows=args.mg_min_history_windows,
        warmup_epochs=args.warmup_epochs,
        semantic_ramp_epochs=args.semantic_ramp_epochs,
        estimate_interval=args.estimate_interval,
        num_classes=K,
    )
    ctrl_cfg = TransitionControllerConfig(
        base_alpha_pi=args.transition_blend,
        base_alpha_t=args.transition_blend,
        pending_alpha_t=args.mg_pending_transition_blend,
        confirmed_alpha_t=args.mg_confirmed_transition_blend,
        recovery_alpha_t=args.mg_recovery_transition_blend,
        min_quarantine_steps=args.mg_min_quarantine_steps,
        max_quarantine_steps=args.mg_max_quarantine_steps,
        recovery_stable_steps=args.mg_recovery_stable_steps,
    )
    return TransitionUpdateController(det_cfg, ctrl_cfg)


def resolve_calibration_transition_source(
    args: argparse.Namespace,
    controller: Optional[Union[TransitionUpdateController, A3SoftNoJSController]] = None,
) -> str:
    """Resolve which transition matrix ('raw' or 'effective') feeds calibrate_clean_prior()."""
    explicit = getattr(args, "prior_calibration_transition_source", None)
    if bool(getattr(args, "legacy_v2_em", False)):
        if getattr(args, "_prior_calibration_transition_source_explicit", False) or explicit is not None:
            raise ValueError(
                "--legacy-v2-em forbids --prior-calibration-transition-source"
            )
        return "not_applied_legacy_v2"
    mode = getattr(args, "module_a_mode", "none")
    is_a3_soft = (
        isinstance(controller, A3SoftNoJSController)
        or mode == "a3_soft_nojs_continuous"
    )
    is_mg = isinstance(controller, TransitionUpdateController) or mode == "mg_dtdd"
    if is_a3_soft:
        if explicit is not None and explicit != "raw":
            raise ValueError(
                "A3_soft_noJS_continuous requires --prior-calibration-transition-source raw"
            )
        return "raw"
    if explicit is None:
        return "effective" if is_mg else "raw"
    if is_mg and explicit != "effective":
        raise ValueError(
            "MG-DTDD transition controller requires --prior-calibration-transition-source effective"
        )
    if explicit not in ("raw", "effective"):
        raise ValueError(f"Unsupported calibration transition source: {explicit}")
    return str(explicit)


def execute_legacy_v2_em_update(
    *,
    epoch: int,
    probs: torch.Tensor,
    obs_tensor: torch.Tensor,
    observed_counts_tensor: torch.Tensor,
    cur_prior: torch.Tensor,
    cur_transition: torch.Tensor,
    args: argparse.Namespace,
    prev_raw_transition: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Run bc222c34 NTC-BCL v2 EM update: reference_prior=None, no prior calibration, alpha=0.35."""
    del epoch
    if str(getattr(args, "module_a_mode", "none")) != "none":
        raise RuntimeError("legacy_v2_em requires module_a_mode='none'")
    if str(getattr(args, "g5_mode", "off")) != "off":
        raise RuntimeError("legacy_v2_em requires g5_mode='off'")
    if not math.isclose(float(args.transition_blend), 0.35, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError("legacy_v2_em requires transition_blend=0.35")

    # Telemetry-only fit diagnostics; does not affect EM estimates.
    fit_stats = observed_fit_statistics(probs, obs_tensor)
    est = estimate_anchored_transition_and_prior(
        probs,
        obs_tensor,
        confidence_power=args.confidence_power,
        shrinkage_mass=args.shrinkage_mass,
        prior_pseudocount=args.prior_pseudocount,
        reference_prior=None,
    )
    blend_alpha = float(args.transition_blend)
    new_prior, new_transition = blend_transition_and_prior(
        cur_prior,
        cur_transition,
        est.clean_prior,
        est.transition,
        blend_alpha=blend_alpha,
    )
    # Compatibility placeholder only; prior calibration is explicitly not applied in legacy_v2.
    uncalibrated_prior_copy = est.clean_prior.detach().clone()
    telemetry = compute_em_step_telemetry(
        observed_counts=observed_counts_tensor,
        cur_prior=cur_prior,
        new_prior=new_prior,
        raw_em_prior=est.clean_prior,
        calibrated_prior=uncalibrated_prior_copy,
        cur_transition=cur_transition,
        new_transition=new_transition,
        raw_transition=est.transition,
        prev_raw_transition=prev_raw_transition,
    )
    return {
        "em_mode": "legacy_v2",
        "piw_applied": False,
        "calibration_applied": False,
        "fit_stats": fit_stats,
        "reference_prior": None,
        "est": est,
        "calibrated_prior": uncalibrated_prior_copy,
        "calibration_diag": {
            "calibration_applied": False,
            "reason": "not_applied_legacy_v2",
        },
        "calibration_transition": None,
        "calibration_transition_source": "not_applied_legacy_v2",
        "calibrated_noise_rate": None,
        "new_prior": new_prior,
        "new_transition": new_transition,
        "alpha_pi_applied": blend_alpha,
        "alpha_t_applied": blend_alpha,
        "telemetry": telemetry,
        "module_a": None,
    }


def dispatch_em_update(
    *,
    epoch: int,
    probs: torch.Tensor,
    obs_tensor: torch.Tensor,
    observed_counts_tensor: torch.Tensor,
    cur_prior: torch.Tensor,
    cur_transition: torch.Tensor,
    args: argparse.Namespace,
    controller: Optional[Union[TransitionUpdateController, A3SoftNoJSController]],
    prev_raw_transition: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Route EM update strictly to legacy_v2_em or controlled v2.1 update."""
    if bool(getattr(args, "legacy_v2_em", False)):
        if controller is not None:
            raise RuntimeError("legacy_v2_em forbids any Module A transition controller")
        return execute_legacy_v2_em_update(
            epoch=epoch,
            probs=probs,
            obs_tensor=obs_tensor,
            observed_counts_tensor=observed_counts_tensor,
            cur_prior=cur_prior,
            cur_transition=cur_transition,
            args=args,
            prev_raw_transition=prev_raw_transition,
        )
    return execute_controlled_em_update(
        epoch=epoch,
        probs=probs,
        obs_tensor=obs_tensor,
        observed_counts_tensor=observed_counts_tensor,
        cur_prior=cur_prior,
        cur_transition=cur_transition,
        args=args,
        controller=controller,
    )


def execute_controlled_em_update(
    *,
    epoch: int,
    probs: torch.Tensor,
    obs_tensor: torch.Tensor,
    observed_counts_tensor: torch.Tensor,
    cur_prior: torch.Tensor,
    cur_transition: torch.Tensor,
    args: argparse.Namespace,
    controller: Optional[Union[TransitionUpdateController, A3SoftNoJSController]],
) -> Dict[str, object]:
    """Run unified EM update: optional A3_soft_noJS_continuous p_bar, PiW-EstT, B2+Floor prior calibration, and blending."""
    fit_stats = observed_fit_statistics(probs, obs_tensor)
    reference_prior = cur_prior.detach().clone()

    a3_diag: Optional[Dict[str, object]] = None
    prev_raw_t: Optional[torch.Tensor] = None
    if isinstance(controller, A3SoftNoJSController):
        probs_for_est, a3_diag = controller.update_p_bar(epoch, probs)
        alpha_pi_applied, alpha_t_applied = controller.alphas_for_epoch(epoch)
        prev_raw_t = controller.prev_raw_transition_snapshot()
    else:
        probs_for_est = probs
        if controller is None:
            alpha_pi_applied = float(args.transition_blend)
            alpha_t_applied = float(args.transition_blend)
        else:
            alpha_pi_applied, alpha_t_applied = controller.current_alphas()

    est = estimate_anchored_transition_and_prior(
        probs_for_est,
        obs_tensor,
        confidence_power=args.confidence_power,
        shrinkage_mass=args.shrinkage_mass,
        prior_pseudocount=args.prior_pseudocount,
        reference_prior=reference_prior,
    )

    cal_source = resolve_calibration_transition_source(args, controller)

    # Keep G3-E (controller=None, cal_source='effective', alpha=0.35) bitwise identical
    # to G4 during NORMAL by sharing exact blend_transition -> calibrate -> blend_prior order.
    # For G3 and Estimator-only (A3_soft_noJS_continuous, cal_source='raw'), calibrate_clean_prior uses T_raw.
    new_transition = blend_transition(
        cur_transition,
        est.transition,
        blend_alpha=alpha_t_applied,
    )
    calibration_transition = new_transition if cal_source == "effective" else est.transition
    calibrated_prior, calibration_diag = calibrate_clean_prior(
        observed_counts_tensor,
        calibration_transition,
        est.clean_prior,
        prior_min=float(args.prior_min_count) / float(N),
        lambda_h=args.prior_calibration_lambda,
        max_iter=args.prior_calibration_max_iter,
        tolerance=args.prior_calibration_tolerance,
    )
    new_prior = blend_prior(
        cur_prior,
        calibrated_prior,
        blend_alpha=alpha_pi_applied,
    )
    telemetry = compute_em_step_telemetry(
        observed_counts=observed_counts_tensor,
        cur_prior=cur_prior,
        new_prior=new_prior,
        raw_em_prior=est.clean_prior,
        calibrated_prior=calibrated_prior,
        cur_transition=cur_transition,
        new_transition=new_transition,
        raw_transition=est.transition,
        prev_raw_transition=prev_raw_t,
    )

    if isinstance(controller, A3SoftNoJSController):
        assert a3_diag is not None
        controller.record_raw_transition(est.transition)
        ctrl_dict: Optional[Dict[str, object]] = {**a3_diag, **telemetry}
    elif isinstance(controller, TransitionUpdateController):
        ctrl_step = controller.observe_update(
            epoch=epoch,
            f_top20=float(fit_stats["f_top20"]),
            f_all_macro=float(fit_stats["f_all_macro"]),
            raw_prior=est.clean_prior.cpu().numpy(),
            raw_transition=est.transition.cpu().numpy(),
            blended_prior=new_prior.cpu().numpy(),
            blended_transition=new_transition.cpu().numpy(),
            alpha_t_applied=alpha_t_applied,
        )
        ctrl_dict = asdict(ctrl_step)
    else:
        ctrl_dict = None

    calibrated_noise_rate = float(
        1.0 - (calibrated_prior * calibration_transition.diag()).sum().item()
    )
    return {
        "em_mode": "controlled_v21",
        "piw_applied": True,
        "calibration_applied": True,
        "fit_stats": fit_stats,
        "reference_prior": reference_prior,
        "est": est,
        "calibrated_prior": calibrated_prior,
        "calibration_diag": calibration_diag,
        "calibration_transition": calibration_transition,
        "calibration_transition_source": cal_source,
        "calibrated_noise_rate": calibrated_noise_rate,
        "new_prior": new_prior,
        "new_transition": new_transition,
        "alpha_pi_applied": alpha_pi_applied,
        "alpha_t_applied": alpha_t_applied,
        "telemetry": telemetry,
        "module_a": ctrl_dict,
    }


def run_gpu_smoke(
    output_dir: Path,
    dataset: ObservedTrainDataset,
    observed_counts: np.ndarray,
    init_state: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    provenance: Dict[str, object],
    device: torch.device,
    truth_gate: RegimeTruthGate,
    test_gate: OfficialTestAudit,
) -> Dict[str, object]:
    """Run 1-batch FP32 Smoke on both warmup (ramp=0) and semantic (ramp>0) + EM check."""
    torch.cuda.empty_cache()
    g5_cfg = build_g5_config(args)
    v22_cfg = build_v22_config(args)
    seed_val = int(getattr(args, "seed", SEED))
    expected_init_sha = str(
        provenance.get("init_model_state_sha256")
        or provenance.get("init", {}).get("model_state_sha256")
        or state_dict_sha256(init_state)
    )
    g5_smoke_em: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    v22_smoke_anchor: Optional[torch.Tensor] = None
    records = {}
    for phase_name, epoch_idx, ramp_val in (
        ("warmup_instance", 0, 0.0),
        ("semantic_active", max(1, args.warmup_epochs), 0.5),
    ):
        model, ema_teacher, correction, contrastive, optimizer, cur_pi, cur_t = (
            build_training_objects(
                init_state,
                observed_counts,
                args,
                device,
                expected_init_sha256=expected_init_sha,
            )
        )
        calls = watch_calls(model, optimizer)
        loader, generator = make_train_loader(dataset)
        epoch_seed, lr = seed_epoch(epoch_idx, generator, optimizer, seed=seed_val)
        views, observed, indices = next(iter(loader))
        if len(observed) != BATCH_SIZE or indices.unique().numel() != BATCH_SIZE:
            raise RuntimeError("Smoke batch is not a full unique 256-sample batch")

        proto_before = state_dict_sha256(model.prototype_mlp.state_dict())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        step = sgd_step_v2(
            model,
            ema_teacher,
            views,
            observed,
            correction,
            contrastive,
            optimizer,
            device,
            semantic_ramp=ramp_val,
            q_temperature=args.q_temperature,
            prototype_input_mode=args.prototype_input_mode,
            smoke=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        peak_gpu_mem = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        proto_unchanged = state_dict_sha256(model.prototype_mlp.state_dict()) == proto_before
        expected_calls = {
            "backbone": 1,
            "sample_mlp": 1,
            "prototype_mlp": 0 if ramp_val == 0.0 else 1,
            "optimizer": 1,
        }
        sgd_calls = dict(calls)
        if sgd_calls != expected_calls:
            raise RuntimeError(f"Smoke call count mismatch in {phase_name}: {sgd_calls}")
        if ramp_val == 0.0 and not proto_unchanged:
            raise RuntimeError("prototype_mlp changed during instance warmup Smoke")

        em_test = None
        if phase_name == "semantic_active":
            probs, _ = evaluate_deterministic_train_probabilities(
                ema_teacher.model, dataset, device
            )
            obs_t = torch.from_numpy(dataset.observed).long()
            smoke_ctrl = None if bool(getattr(args, "legacy_v2_em", False)) else build_transition_controller(args)
            upd = dispatch_em_update(
                epoch=max(1, args.warmup_epochs),
                probs=probs,
                obs_tensor=obs_t,
                observed_counts_tensor=torch.as_tensor(observed_counts, dtype=torch.float64),
                cur_prior=cur_pi,
                cur_transition=cur_t,
                args=args,
                controller=smoke_ctrl,
            )
            est = upd["est"]
            new_pi = upd["new_prior"]
            new_t = upd["new_transition"]
            correction.update_transition_and_prior(new_pi, new_t)
            g5_smoke_em = (probs.detach().clone(), new_pi.detach().clone(), new_t.detach().clone())
            v22_smoke_anchor = est.anchor_support.detach().clone()
            health = measure_prototype_and_classifier_health(
                model.classifier.weight, model.prototype_mlp
            )
            module_a_state_summary = None
            if isinstance(smoke_ctrl, A3SoftNoJSController):
                serialized = smoke_ctrl.state_dict()
                restored_ctrl = A3SoftNoJSController(smoke_ctrl.config)
                restored_ctrl.load_state_dict(serialized)
                if (
                    restored_ctrl.p_bar_sha256() != smoke_ctrl.p_bar_sha256()
                    or restored_ctrl.last_epoch != smoke_ctrl.last_epoch
                    or restored_ctrl.step_count != smoke_ctrl.step_count
                    or restored_ctrl.prev_raw_transition_snapshot() is None
                ):
                    raise RuntimeError("A3_soft_noJS_continuous state serialization round-trip mismatch in smoke")
                p_bar_np = serialized["p_bar"]
                module_a_state_summary = {
                    "mode": str(serialized["mode"]),
                    "initialized": bool(serialized["initialized"]),
                    "last_epoch": serialized["last_epoch"],
                    "step_count": int(serialized["step_count"]),
                    "p_bar_shape": list(p_bar_np.shape) if p_bar_np is not None else None,
                    "p_bar_sha256": smoke_ctrl.p_bar_sha256(),
                    "has_prev_raw_transition": serialized.get("prev_raw_transition") is not None,
                    "state_roundtrip_passed": True,
                }
            em_test = {
                "em_mode": upd.get("em_mode", "controlled_v21"),
                "piw_applied": bool(upd.get("piw_applied", True)),
                "calibration_applied": bool(upd.get("calibration_applied", True)),
                "raw_em_noise_rate": est.estimated_noise_rate,
                "calibrated_noise_rate": upd["calibrated_noise_rate"],
                "calibration_transition_source": upd["calibration_transition_source"],
                "alpha_pi_applied": upd["alpha_pi_applied"],
                "alpha_t_applied": upd["alpha_t_applied"],
                "anchor_support_min": float(est.anchor_support.min().item()),
                "anchor_support_median": float(est.anchor_support.median().item()),
                "anchor_support_max": float(est.anchor_support.max().item()),
                "telemetry": upd["telemetry"],
                "module_a": upd["module_a"],
                "module_a_state_summary": module_a_state_summary,
                "student_state_sha256": state_dict_sha256(model.state_dict()),
                "ema_state_sha256": state_dict_sha256(ema_teacher.model.state_dict()),
                "em_iterations": est.iterations,
                "em_converged": est.converged,
                "blended_prior_min": float(new_pi.min().item()),
                "prior_calibration": upd["calibration_diag"],
                **upd["fit_stats"],
                "classifier_norm_min": health["classifier_weight_norm_min"],
                "dir_mean_offdiag_cosine": health["dir_mean_offdiag_cosine"],
            }

        if truth_gate.opens or truth_gate.denied or test_gate.opens or test_gate.denied:
            raise RuntimeError("Isolation gate violated during GPU Smoke")

        records[phase_name] = {
            "passed": True,
            "epoch_index": epoch_idx,
            "epoch_seed": epoch_seed,
            "lr": lr,
            "semantic_ramp": ramp_val,
            "identity": batch_identity(views, observed, indices),
            "actual_calls": sgd_calls,
            "prototype_state_unchanged": proto_unchanged,
            "seconds": elapsed,
            "peak_gpu_memory_bytes": peak_gpu_mem,
            "em_check": em_test,
            **step,
        }
        print(
            f"[SMOKE v2:{phase_name}] LC={step['loss_lc']:.4f} BCL={step['loss_bcl']:.4f} "
            f"calls={sgd_calls}",
            flush=True,
        )
        del model, ema_teacher, correction, contrastive, optimizer

    if g5_cfg.enabled:
        if g5_smoke_em is None:
            raise RuntimeError("G5 smoke requires semantic_active EM update")
        s_probs, s_pi, s_t = g5_smoke_em
        model, ema_teacher, correction, contrastive, optimizer, _, _ = (
            build_training_objects(
                init_state,
                observed_counts,
                args,
                device,
                expected_init_sha256=expected_init_sha,
            )
        )
        correction.update_transition_and_prior(s_pi, s_t)
        g5_cache = SampleReliabilityCache(dataset.indices, torch.from_numpy(dataset.observed).long())
        g5_init = g5_cache.update_from_em(
            epoch=g5_cfg.init_em_epoch,
            teacher_probs=s_probs,
            clean_prior=s_pi,
            transition=s_t,
            cfg=g5_cfg,
        )
        calls = watch_calls(model, optimizer)
        loader, generator = make_train_loader(dataset)
        ep_idx = g5_cfg.start_epoch - 1
        epoch_seed, lr = seed_epoch(ep_idx, generator, optimizer, seed=seed_val)
        views, observed, indices = next(iter(loader))
        g_batch, _ = g5_cache.lookup_batch(indices, observed)
        if g_batch.requires_grad or not bool(torch.isfinite(g_batch).all()):
            raise RuntimeError("G5 smoke gate weights must be finite and detached")
        if bool((g_batch < g5_cfg.w_min - 1e-6).any()) or bool((g_batch > 1.0 + 1e-6).any()):
            raise RuntimeError("G5 smoke gate weights fell outside [w_min, 1.0]")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        step = sgd_step_v2(
            model,
            ema_teacher,
            views,
            observed,
            correction,
            contrastive,
            optimizer,
            device,
            semantic_ramp=1.0,
            q_temperature=args.q_temperature,
            prototype_input_mode=args.prototype_input_mode,
            fc_sample_weights=(g_batch if g5_cfg.use_fc_weight else None),
            bcl_reliability_gate=(g_batch if g5_cfg.use_bcl_gate else None),
            smoke=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        if abs(float(step["instance_positive_mass_min"]) - 1.0) > 1e-6:
            raise RuntimeError(f"G5 must keep instance positive weight=1.0, got {step['instance_positive_mass_min']}")
        if truth_gate.opens or truth_gate.denied or test_gate.opens or test_gate.denied:
            raise RuntimeError("Isolation gate violated during G5 GPU Smoke")
        records["g5_active"] = {
            "passed": True,
            "g5_mode": g5_cfg.mode,
            "epoch_index": ep_idx,
            "epoch_seed": epoch_seed,
            "lr": lr,
            "semantic_ramp": 1.0,
            "identity": batch_identity(views, observed, indices),
            "actual_calls": dict(calls),
            "seconds": elapsed,
            "g5_init": g5_init,
            **step,
        }
        print(
            f"[SMOKE v2:g5_active({g5_cfg.mode})] LC={step['loss_lc']:.4f} BCL={step['loss_bcl']:.4f} "
            f"g_mean={step['g5_gate_mean']:.4f} inst_pos={step['instance_positive_mass_min']:.3f}",
            flush=True,
        )
        del model, ema_teacher, correction, contrastive, optimizer

    if v22_cfg.enabled and g5_smoke_em is not None:
        s_probs, s_pi, s_t = g5_smoke_em
        model, ema_teacher, correction, contrastive, optimizer, _, _ = build_training_objects(
            init_state,
            observed_counts,
            args,
            device,
            expected_init_sha256=expected_init_sha,
        )
        correction.update_transition_and_prior(s_pi, s_t)
        v22_cache = EvalTeacherProbabilityCache(
            dataset.indices, torch.from_numpy(dataset.observed).long()
        )
        warm_ep = max(2, args.warmup_epochs)
        prev_ep = max(1, warm_ep - max(1, int(args.estimate_interval)))
        v22_cache.update(epoch=prev_ep, teacher_probs=s_probs, anchor_support=v22_smoke_anchor)
        v22_cache.update(epoch=warm_ep, teacher_probs=s_probs, anchor_support=v22_smoke_anchor)
        calls = watch_calls(model, optimizer)
        loader, generator = make_train_loader(dataset)
        ep_idx = max(warm_ep, v22_cfg.start_epoch - 1)
        epoch_seed, lr = seed_epoch(ep_idx, generator, optimizer, seed=seed_val)
        views, observed, indices = next(iter(loader))
        v22_batch, v22_stab, v22_anc = v22_cache.lookup_batch_with_reliability(
            indices,
            observed,
            current_epoch=ep_idx + 1,
            require_causal_history=(v22_cfg.gate_reliability_mode != "off"),
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        step = sgd_step_v2(
            model,
            ema_teacher,
            views,
            observed,
            correction,
            contrastive,
            optimizer,
            device,
            semantic_ramp=1.0,
            q_temperature=args.q_temperature,
            prototype_input_mode=args.prototype_input_mode,
            v22_cfg=v22_cfg,
            v22_active=True,
            v22_teacher_bal_probs=v22_batch,
            v22_sample_stable=v22_stab,
            v22_class_anchor_support=v22_anc,
            smoke=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        if abs(float(step["ema_alpha"]) - float(v22_cfg.post_freeze_ema_decay)) > 1e-12:
            raise RuntimeError(
                f"v22 post-freeze EMA decay mismatch: got {step['ema_alpha']}, expected {v22_cfg.post_freeze_ema_decay}"
            )
        if not 0.0 <= float(step["v22_beta_mean"]) <= float(v22_cfg.beta_max) + 1e-6:
            raise RuntimeError(f"v22_beta_mean out of bounds: {step['v22_beta_mean']}")
        if v22_cfg.support_scope != "both":
            fc_rel_support = float(step["v22_fc_rel_support_mean"])
            cons_rel_support = float(step["v22_cons_rel_support_mean"])
            fc_gate_mean = float(step["v22_fc_gate_mean"])
            cons_gate_mean = float(step["v22_cons_gate_mean"])
            if not all(
                math.isfinite(v) and 0.0 <= v <= 1.0
                for v in (fc_rel_support, cons_rel_support, fc_gate_mean, cons_gate_mean)
            ):
                raise RuntimeError("R3 Smoke path telemetry must be finite and lie in [0, 1]")
            if v22_cfg.support_scope == "fc_only" and abs(cons_rel_support - 1.0) > 1e-6:
                raise RuntimeError("R3 FC-only Smoke must leave KL support multiplier at 1.0")
            if v22_cfg.support_scope == "kl_only" and abs(fc_rel_support - 1.0) > 1e-6:
                raise RuntimeError("R3 KL-only Smoke must leave FC support multiplier at 1.0")
        if truth_gate.opens or truth_gate.denied or test_gate.opens or test_gate.denied:
            raise RuntimeError("Isolation gate violated during v22 GPU Smoke")
        records["v22_active"] = {
            "passed": True,
            "v22_mode": v22_cfg.mode,
            "gate_reliability_mode": v22_cfg.gate_reliability_mode,
            "support_scope": v22_cfg.support_scope,
            "epoch_index": ep_idx,
            "epoch_seed": epoch_seed,
            "lr": lr,
            "semantic_ramp": 1.0,
            "identity": batch_identity(views, observed, indices),
            "actual_calls": dict(calls),
            "seconds": elapsed,
            "v22_cache_leakage_audit": v22_cache.export_leakage_audit(),
            **step,
        }
        print(
            f"[SMOKE v22:active({v22_cfg.mode})] LC={step['loss_lc']:.4f} Cons={step['loss_cons']:.4f} "
            f"BCL={step['loss_bcl']:.4f} beta={step['v22_beta_mean']:.3f} "
            f"support_scope={v22_cfg.support_scope} ema_alpha={step['ema_alpha']:.4f}",
            flush=True,
        )
        del model, ema_teacher, correction, contrastive, optimizer

    summary = {
        "passed": True,
        "regime": args.regime,
        "seed": seed_val,
        "method_mode": provenance.get("method_mode"),
        "paired_group_id": provenance.get("paired_group_id"),
        "init_model_state_sha256": provenance.get("init_model_state_sha256"),
        "init_file_sha256": provenance.get("init_file_sha256"),
        "initialization_method": provenance.get("initialization_method"),
        "provenance": provenance,
        "official_test_opens": test_gate.opens,
        "truth_opens": truth_gate.opens,
        "phases": records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_dump(output_dir / "smoke_receipt.json", summary)
    return summary


def save_checkpoint(
    path: Path,
    model: BCLCIFARModel,
    ema_teacher: EMATeacher,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    prior: torch.Tensor,
    transition: torch.Tensor,
    epoch: int,
    updates: int,
    provenance: Dict[str, object],
    module_a_state: Optional[Dict[str, object]] = None,
    seed: int = SEED,
) -> Dict[str, object]:
    model_state = model.state_dict()
    ema_state = ema_teacher.model.state_dict()
    model_sha = state_dict_sha256(model_state)
    ema_sha = state_dict_sha256(ema_state)
    payload: Dict[str, object] = {
        "epoch": epoch,
        "seed": int(seed),
        "model_state": model_state,
        "model_state_sha256": model_sha,
        "ema_model_state": ema_state,
        "ema_state_sha256": ema_sha,
        "ema_meta": {
            "decay": ema_teacher.decay,
            "warmup_ramp": ema_teacher.warmup_ramp,
            "num_updates": ema_teacher.num_updates,
        },
        "estimated_clean_prior": prior.cpu().numpy(),
        "estimated_transition": transition.cpu().numpy(),
        "optimizer_state": optimizer.state_dict(),
        "optimizer_updates": updates,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "loader_generator_state": generator.get_state(),
        "provenance": provenance,
    }
    if module_a_state is not None:
        payload["module_a_state"] = module_a_state
    with path.open("xb") as stream:
        torch.save(payload, stream)
    return {
        "epoch": epoch,
        "path": str(path),
        "sha256": file_sha256(path),
        "model_state_sha256": model_sha,
        "ema_state_sha256": ema_sha,
    }


def restore_training_state_from_checkpoint(
    checkpoint_path: Path,
    *,
    model: BCLCIFARModel,
    ema_teacher: EMATeacher,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    correction: EstimatedTransitionForwardCorrection,
    device: torch.device,
    controller: Optional[Union[TransitionUpdateController, A3SoftNoJSController]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Restore model, EMA, optimizer, buffers, and Module A state from a saved checkpoint."""
    ckpt = safe_torch_load(checkpoint_path, torch.device("cpu"))
    model.load_state_dict(ckpt["model_state"], strict=True)
    ema_teacher.model.load_state_dict(ckpt["ema_model_state"], strict=True)
    ema_meta = ckpt.get("ema_meta", {})
    if "num_updates" in ema_meta:
        ema_teacher.num_updates = int(ema_meta["num_updates"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    generator.set_state(ckpt["loader_generator_state"])

    cur_prior = torch.as_tensor(ckpt["estimated_clean_prior"], dtype=torch.float64)
    cur_transition = torch.as_tensor(ckpt["estimated_transition"], dtype=torch.float64)
    correction.update_transition_and_prior(cur_prior, cur_transition)

    if isinstance(controller, A3SoftNoJSController):
        if "module_a_state" not in ckpt:
            raise RuntimeError(
                "Checkpoint missing required module_a_state for A3_soft_noJS_continuous resume"
            )
        controller.load_state_dict(ckpt["module_a_state"])
    return cur_prior, cur_transition, int(ckpt["epoch"]), int(ckpt["optimizer_updates"])


def compute_subset_diagnostics(
    prediction: np.ndarray,
    clean: np.ndarray,
    noisy_mask: np.ndarray,
    observed: np.ndarray,
    groups: Dict[str, np.ndarray],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    clean_acc = {}
    wrong_mem = {}
    for name, classes in groups.items():
        source = np.isin(clean, classes)
        good = source & (~noisy_mask)
        flipped = source & noisy_mask
        nc, nn_cnt = int(good.sum()), int(flipped.sum())
        correct = int((prediction[good] == clean[good]).sum()) if nc > 0 else 0
        memorized = int((prediction[flipped] == observed[flipped]).sum()) if nn_cnt > 0 else 0
        clean_acc[name] = {
            "correct": correct,
            "total": nc,
            "accuracy_percent": (100.0 * correct / nc) if nc > 0 else 0.0,
        }
        wrong_mem[name] = {
            "predicted_as_corrupted_observed_label": memorized,
            "total_noisy_examples": nn_cnt,
            "memorization_rate_percent": (100.0 * memorized / nn_cnt) if nn_cnt > 0 else 0.0,
        }
    return clean_acc, wrong_mem


def offline_truth_and_estimator_audit(
    output_dir: Path,
    dataset: ObservedTrainDataset,
    regime_dir: Path,
    frozen_predictions: List[Dict[str, object]],
    em_snapshots: List[Dict[str, object]],
    truth_gate: RegimeTruthGate,
) -> Dict[str, object]:
    """Audit frozen TRAIN predictions and online EM trajectory against sealed truth."""
    truth_dir = regime_dir / "truth"
    with truth_gate.offline_only():
        t_manifest = read_json(truth_dir / "truth_manifest.json")
        clean_path = truth_dir / "clean_labels.npy"
        noisy_path = truth_dir / "is_noisy.npy"
        trans_path = truth_dir / "true_transition.npy"
        checked_file(clean_path, str(t_manifest["clean_labels_sha256"]))
        checked_file(noisy_path, str(t_manifest["is_noisy_sha256"]))
        checked_file(trans_path, str(t_manifest["true_transition_sha256"]))
        clean = np.load(clean_path, allow_pickle=False)
        noisy_mask = np.load(noisy_path, allow_pickle=False)
        true_t = np.load(trans_path, allow_pickle=False)

    clean_counts = np.bincount(clean, minlength=K)
    if (
        clean.shape != (N,)
        or noisy_mask.shape != (N,)
        or not np.array_equal(noisy_mask, clean != dataset.observed)
        or clean_counts.tolist() != t_manifest["clean_class_counts"]
    ):
        raise RuntimeError("Truth array integrity mismatch")

    pi_true = clean_counts.astype(np.float64) / float(N)
    groups = {"Overall": np.arange(K), **group_class_ids(clean_counts)}

    student_rows = []
    ema_rows = []
    diag_dir = output_dir / "train_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    for entry in frozen_predictions:
        pred_path = Path(entry["prediction_path"])
        checked_file(pred_path, str(entry["prediction_sha256"]))
        with np.load(pred_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["original_train_index"], dataset.indices):
                raise RuntimeError("Frozen prediction indices mismatch")
            s_pred = saved["student_predicted_class"]
            e_pred = saved["ema_predicted_class"]
        s_clean, s_mem = compute_subset_diagnostics(
            s_pred, clean, noisy_mask, dataset.observed, groups
        )
        e_clean, e_mem = compute_subset_diagnostics(
            e_pred, clean, noisy_mask, dataset.observed, groups
        )
        row = {
            "epoch": entry["epoch"],
            "samples": N,
            "model_state_unchanged": True,
            "model_state_sha256": entry["model_state_sha256"],
            "ema_state_sha256": entry["ema_state_sha256"],
            "prediction_sha256": entry["prediction_sha256"],
            "clean_subset_accuracy": s_clean,
            "noisy_subset_wrong_label_memorization_rate": s_mem,
            "ema_clean_subset_accuracy": e_clean,
            "ema_noisy_subset_wrong_label_memorization_rate": e_mem,
        }
        json_dump(diag_dir / f"epoch_{entry['epoch']:03d}.json", row)
        student_rows.append(row)
        ema_rows.append(
            {
                "epoch": entry["epoch"],
                "clean_subset_accuracy": e_clean,
                "noisy_subset_wrong_label_memorization_rate": e_mem,
            }
        )
    write_train_diagnostics_csv(output_dir / "train_diagnostics.csv", student_rows)

    em_audit_rows = []
    pi_eps = 1e-12
    prev_t_hat: Optional[np.ndarray] = None
    prev_raw_t_hat: Optional[np.ndarray] = None
    many_ids = groups["Many"]
    med_ids = groups["Medium"]
    few_ids = groups["Few"]
    few_to_med_true = float(true_t[np.ix_(few_ids, med_ids)].sum(axis=1).mean())
    for snap in em_snapshots:
        est_dir = Path(snap["snapshot_path"])
        with np.load(est_dir, allow_pickle=False) as arr:
            pi_hat = arr["blended_prior"].astype(np.float64)
            t_hat = arr["blended_transition"].astype(np.float64)
            raw_pi = arr["raw_em_prior"].astype(np.float64)
            raw_t = arr["raw_em_transition"].astype(np.float64)
            calibrated_pi = arr["calibrated_prior"].astype(np.float64)
            if "calibration_applied" in arr.files:
                cal_applied = bool(arr["calibration_applied"].item())
            elif "calibration_transition_source" in arr.files:
                cal_applied = (
                    str(arr["calibration_transition_source"].item()) != "not_applied_legacy_v2"
                )
            else:
                cal_applied = True
            if "calibration_transition_source" in arr.files:
                cal_source = str(arr["calibration_transition_source"].item())
                cal_t = t_hat if cal_source == "effective" else raw_t
            else:
                cal_t = t_hat if "alpha_t_applied" in arr.files else raw_t
        pi_kl = float(np.sum(pi_true * np.log((pi_true + pi_eps) / (pi_hat + pi_eps))))
        raw_kl = float(np.sum(pi_true * np.log((pi_true + pi_eps) / (raw_pi + pi_eps))))
        calibrated_kl = (
            float(np.sum(pi_true * np.log((pi_true + pi_eps) / (calibrated_pi + pi_eps))))
            if cal_applied
            else None
        )
        t_fro_prev = (
            None if prev_t_hat is None else float(np.linalg.norm(t_hat - prev_t_hat, ord="fro"))
        )
        raw_t_fro_prev = (
            None
            if prev_raw_t_hat is None
            else float(np.linalg.norm(raw_t - prev_raw_t_hat, ord="fro"))
        )
        prev_t_hat = t_hat.copy()
        prev_raw_t_hat = raw_t.copy()
        many_mean = float(pi_hat[many_ids].mean())
        many_sum = float(pi_hat[many_ids].sum())
        em_audit_rows.append(
            {
                "epoch": snap["epoch"],
                "calibration_applied": cal_applied,
                "realized_noise_rate": float(t_manifest["realized_noise_rate"]),
                "raw_estimated_noise_rate": float(1.0 - np.dot(raw_pi, np.diag(raw_t))),
                "calibrated_estimated_noise_rate": (
                    float(1.0 - np.dot(calibrated_pi, np.diag(cal_t)))
                    if cal_applied
                    else None
                ),
                "blended_estimated_noise_rate": float(1.0 - np.dot(pi_hat, np.diag(t_hat))),
                "blended_T_mae": float(np.mean(np.abs(t_hat - true_t))),
                "blended_T_diag_mae": float(np.mean(np.abs(np.diag(t_hat) - np.diag(true_t)))),
                "blended_row_tv_mean": float(np.mean(0.5 * np.abs(t_hat - true_t).sum(axis=1))),
                "blended_prior_mae": float(np.mean(np.abs(pi_hat - pi_true))),
                "blended_prior_kl": pi_kl,
                "raw_prior_kl": raw_kl,
                "raw_prior_mae": float(np.mean(np.abs(raw_pi - pi_true))),
                "raw_prior_min": float(raw_pi.min()),
                "calibrated_prior_mae": (
                    float(np.mean(np.abs(calibrated_pi - pi_true))) if cal_applied else None
                ),
                "calibrated_prior_kl": calibrated_kl,
                "calibrated_prior_min": float(calibrated_pi.min()) if cal_applied else None,
                "blended_prior_min": float(pi_hat.min()),
                "few_to_many_prior_mean_ratio": float(pi_hat[few_ids].mean() / many_mean) if many_mean > 0 else None,
                "few_to_many_prior_mass_ratio": float(pi_hat[few_ids].sum() / many_sum) if many_sum > 0 else None,
                "few_to_medium_transition_mass_est": float(t_hat[np.ix_(few_ids, med_ids)].sum(axis=1).mean()),
                "few_to_medium_transition_mass_true": few_to_med_true,
                "blended_many_T_diag_mae": float(np.mean(np.abs(np.diag(t_hat)[many_ids] - np.diag(true_t)[many_ids]))),
                "blended_med_T_diag_mae": float(np.mean(np.abs(np.diag(t_hat)[med_ids] - np.diag(true_t)[med_ids]))),
                "blended_few_T_diag_mae": float(np.mean(np.abs(np.diag(t_hat)[few_ids] - np.diag(true_t)[few_ids]))),
                "blended_many_row_tv_mean": float(np.mean(0.5 * np.abs(t_hat[many_ids] - true_t[many_ids]).sum(axis=1))),
                "blended_med_row_tv_mean": float(np.mean(0.5 * np.abs(t_hat[med_ids] - true_t[med_ids]).sum(axis=1))),
                "blended_few_row_tv_mean": float(np.mean(0.5 * np.abs(t_hat[few_ids] - true_t[few_ids]).sum(axis=1))),
                "blended_many_prior_mae": float(np.mean(np.abs(pi_hat[many_ids] - pi_true[many_ids]))),
                "blended_med_prior_mae": float(np.mean(np.abs(pi_hat[med_ids] - pi_true[med_ids]))),
                "blended_few_prior_mae": float(np.mean(np.abs(pi_hat[few_ids] - pi_true[few_ids]))),
                "blended_transition_frobenius_delta_from_prev": t_fro_prev,
                "raw_transition_frobenius_delta_from_prev": raw_t_fro_prev,
            }
        )
    json_dump(output_dir / "online_em_truth_audit.json", {"rows": em_audit_rows})

    g5_audit_rows = []
    g5_dir = output_dir / "g5_snapshots"
    if g5_dir.is_dir():
        g5_paths = sorted(g5_dir.glob("epoch_*.npz"))
        if g5_paths:
            clean_mask = ~noisy_mask
            clean_arr = clean.astype(np.int64)
            obs_arr = dataset.observed.astype(np.int64)
            few_to_med = noisy_mask & np.isin(clean_arr, groups["Few"]) & np.isin(obs_arr, groups["Medium"])
            subsets = (
                ("Clean_Overall", clean_mask),
                ("Clean_Many", clean_mask & np.isin(clean_arr, groups["Many"])),
                ("Clean_Medium", clean_mask & np.isin(clean_arr, groups["Medium"])),
                ("Clean_Few", clean_mask & np.isin(clean_arr, groups["Few"])),
                ("Noisy_Overall", noisy_mask),
                ("Noisy_Many", noisy_mask & np.isin(clean_arr, groups["Many"])),
                ("Noisy_Medium", noisy_mask & np.isin(clean_arr, groups["Medium"])),
                ("Noisy_Few", noisy_mask & np.isin(clean_arr, groups["Few"])),
                ("Noisy_Few_to_Medium", few_to_med),
            )
            for g5_path in g5_paths:
                with np.load(g5_path, allow_pickle=False) as garr:
                    if not np.array_equal(garr["original_train_index"], dataset.indices):
                        raise RuntimeError(f"G5 snapshot indices mismatch in {g5_path}")
                    r_arr = garr["r_bayes_clean"].astype(np.float64)
                    g_arr = garr["g_weight"].astype(np.float64)
                    ep_val = int(garr["epoch"].item())
                subset_stats = {}
                for sname, smask in subsets:
                    cnt = int(smask.sum())
                    if cnt > 0:
                        subset_stats[sname] = {
                            "count": cnt,
                            "g_mean": float(g_arr[smask].mean()),
                            "r_mean": float(r_arr[smask].mean()),
                            "r_lt_05_pct": float(100.0 * (r_arr[smask] < 0.5).mean()),
                            "r_lt_02_pct": float(100.0 * (r_arr[smask] < 0.2).mean()),
                        }
                g5_audit_rows.append({"epoch": ep_val, "subsets": subset_stats})
            json_dump(output_dir / "g5_offline_truth_audit.json", {"rows": g5_audit_rows})

    return {
        "realized_noise_rate": float(t_manifest["realized_noise_rate"]),
        "student_rows": student_rows,
        "ema_rows": ema_rows,
        "em_audit_rows": em_audit_rows,
        "g5_audit_rows": g5_audit_rows,
        "truth_opens": truth_gate.opens,
    }


def open_official_test_once(data_root: Path):
    filename, expected_md5 = torchvision.datasets.CIFAR100.test_list[0]
    if filename != "test":
        raise RuntimeError("Unexpected CIFAR-100 TEST filename")
    payload = (data_root / "cifar-100-python" / filename).read_bytes()
    if hashlib.md5(payload).hexdigest() != expected_md5:
        raise RuntimeError("Official CIFAR-100 TEST MD5 mismatch")
    data = pickle.loads(payload, encoding="bytes")
    pixels = np.asarray(data.get(b"data", data.get("data")))
    targets = np.asarray(data.get(b"fine_labels", data.get("fine_labels")), dtype=np.int64)
    if (
        pixels.shape != (10_000, 3072)
        or pixels.dtype != np.uint8
        or targets.shape != (10_000,)
        or np.any((targets < 0) | (targets >= K))
        or not np.all(np.bincount(targets, minlength=K) == 100)
    ):
        raise RuntimeError("Unexpected CIFAR-100 TEST contents")
    pixels = pixels.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    return pixels, targets, hashlib.sha256(payload).hexdigest()


def evaluate_final_test_once(
    output_dir: Path,
    eval_transform,
    data_root: Path,
    final_checkpoint: Dict[str, object],
    device: torch.device,
    test_gate: OfficialTestAudit,
) -> Dict[str, object]:
    if test_gate.opens or test_gate.denied:
        raise RuntimeError("Official TEST gate already has an access event")
    ckpt = safe_torch_load(Path(final_checkpoint["path"]), torch.device("cpu"))
    student = BCLCIFARModel().to(device)
    student.load_state_dict(ckpt["model_state"], strict=True)
    teacher = BCLCIFARModel().to(device)
    teacher.load_state_dict(ckpt["ema_model_state"], strict=True)

    with test_gate.final_evaluation():
        pixels, targets, test_sha = open_official_test_once(data_root)
        test_ds = TrainDiagnosticDataset(pixels, np.arange(len(targets)), eval_transform)
        student_pred = predict_classes(student, test_ds, device)
        teacher_pred = predict_classes(teacher, test_ds, device)

    if test_gate.opens != 1 or test_gate.denied:
        raise RuntimeError(f"Expected strictly 1 TEST open, observed {test_gate.opens}")

    groups = group_class_ids(cifar100lt_class_counts())

    def summarize(pred: np.ndarray) -> Dict[str, object]:
        correct = np.bincount(targets[pred == targets], minlength=K)
        metrics = {
            "Overall": 100.0 * int(correct.sum()) / len(targets),
            **{name: float(correct[ids].mean()) for name, ids in groups.items()},
        }
        return {"metrics": metrics, "per_class_correct": correct.tolist()}

    result = {
        "checkpoint_sha256": final_checkpoint["sha256"],
        "model_state_sha256": final_checkpoint["model_state_sha256"],
        "ema_state_sha256": final_checkpoint["ema_state_sha256"],
        "official_test_opens": test_gate.opens,
        "test_file_sha256": test_sha,
        "student": summarize(student_pred),
        "ema_teacher": summarize(teacher_pred),
    }
    json_dump(output_dir / "final_test_metrics.json", result)
    print(f"[FINAL TEST] student={result['student']['metrics']}", flush=True)
    print(f"[FINAL TEST] ema_teacher={result['ema_teacher']['metrics']}", flush=True)
    return result


def write_v2_report(
    output_dir: Path,
    args: argparse.Namespace,
    history_rows: List[Dict[str, object]],
    diag_summary: Dict[str, object],
    test_summary: Optional[Dict[str, object]],
) -> None:
    groups = ("Overall", "Many", "Medium", "Few")
    fit_rows = [
        (row["epoch"], row["em_update"])
        for row in history_rows
        if row.get("em_update") is not None
    ]
    is_legacy = bool(getattr(args, "legacy_v2_em", False)) or any(
        stats.get("em_mode") == "legacy_v2"
        or stats.get("calibration_transition_source") == "not_applied_legacy_v2"
        for _, stats in fit_rows
    )
    is_a3_soft = (
        not is_legacy
        and (
            getattr(args, "module_a_mode", "none") == "a3_soft_nojs_continuous"
            or getattr(args, "estimator_only", False)
            or any(
                isinstance(stats.get("module_a"), dict)
                and stats["module_a"].get("mode") == "a3_soft_nojs_continuous"
                for _, stats in fit_rows
            )
        )
    )
    is_g4 = (
        not is_legacy
        and not is_a3_soft
        and (
            getattr(args, "module_a_mode", "none") == "mg_dtdd"
            or any(stats.get("module_a") is not None for _, stats in fit_rows)
        )
    )
    g5_mode = str(getattr(args, "g5_mode", "off"))
    is_g5 = (not is_legacy) and (g5_mode != "off")
    v22_mode = str(getattr(args, "post_milestone_mode", "off"))
    is_v22 = (not is_legacy) and (v22_mode != "off" or bool(getattr(args, "v22_stabilized", False)))
    is_g3e = (
        not is_legacy
        and not is_g4
        and not is_a3_soft
        and (
            getattr(args, "prior_calibration_transition_source", None) == "effective"
            or any(stats.get("calibration_transition_source") == "effective" for _, stats in fit_rows)
        )
    )
    g5_tags = {"fc": "G5-FC", "fc_cc": "G5-FC-CC", "bcl": "G5-BCL", "joint": "G5-Joint"}
    version_tag = (
        "Legacy"
        if is_legacy
        else (
            "Stabilized"
            if is_v22
            else (
                g5_tags.get(g5_mode)
                if is_g5
                else (
                    "Estimator-only"
                    if is_a3_soft
                    else ("G4" if is_g4 else ("G3-E" if is_g3e else "G3"))
                )
            )
        )
    )
    support_scope = str(getattr(args, "v22_support_scope", "both"))
    support_scope_note = (
        f", support_scope=`{support_scope}`" if support_scope != "both" else ""
    )
    v22_line = (
        f"- Module v2.2 (`{v22_mode}`, gate_reliability=`{getattr(args, 'v22_gate_reliability_mode', 'off')}`): starting Ep `{getattr(args, 'post_milestone_start_epoch', 161)}` "
        f"(post_freeze_ema_decay=`{getattr(args, 'post_freeze_ema_decay', 0.996)}`, "
        f"beta_max=`{getattr(args, 'v22_beta_max', 0.60)}`, "
        f"agreement_power=`{getattr(args, 'v22_agreement_power', 2.0)}`, "
        f"consistency_weight=`{getattr(args, 'v22_consistency_weight', 0.15)}`, "
        f"consistency_temperature=`{getattr(args, 'v22_consistency_temperature', 1.0)}`){support_scope_note}."
        if is_v22
        else None
    )
    cal_t_source = "not_applied_legacy_v2" if is_legacy else ("effective" if (is_g4 or is_g3e) else "raw")
    g5_line = (
        f"- Module G5 (`{g5_mode}`): EM-posterior semantic reliability gating starting Ep `{getattr(args, 'g5_start_epoch', 161)}` "
        f"(w_min=`{getattr(args, 'g5_w_min', 0.25)}`, refresh every EM step; instance-pair positive=1.0, support/denom invariant)."
        if is_g5
        else None
    )
    history_start_epoch = int(history_rows[0]["epoch"]) if history_rows else 1
    history_window_line = (
        f"- Logged continuation window: Epoch {history_start_epoch}–{int(history_rows[-1]['epoch'])} "
        f"(resumed from frozen Epoch {history_start_epoch - 1} checkpoint)."
        if history_start_epoch > 1 and history_rows
        else None
    )
    if is_g5 and g5_mode == "fc_cc":
        g5_line += (
            f" Class-conditional calibration: anchor_threshold={getattr(args, 'g5_cc_anchor_threshold', 0.65)}, "
            f"anchor_power={getattr(args, 'g5_cc_anchor_power', 2.0)}, "
            f"shrinkage_mass={getattr(args, 'g5_cc_shrinkage_mass', 50.0)}, "
            f"max_logit_shift={getattr(args, 'g5_cc_max_logit_shift', 0.35)}, positive-only correction."
        )
    if is_a3_soft:
        module_a_line = (
            f"- Module A (`a3_soft_nojs_continuous`, D_JS=OFF): Ep `{args.warmup_epochs}` direct p_bar init -> "
            f"rho_t(`{getattr(args, 'a3_rho_base', 0.20)}`->`{getattr(args, 'a3_rho_min', 0.02)}`->`{getattr(args, 'a3_rho_post_freeze', 0.0)}`) "
            f"| independent `alpha_pi={getattr(args, 'a3_alpha_pi', 0.35)}` "
            f"| `alpha_T` (`{getattr(args, 'a3_alpha_t_base', 0.35)}`->`{getattr(args, 'a3_alpha_t_min', 0.05)}`->`{getattr(args, 'a3_alpha_t_post_freeze', 0.0)}` "
            f"across Ep `{getattr(args, 'a3_decay_start_epoch', 100)}..{getattr(args, 'a3_decay_end_epoch', 160)}`, blended T frozen after Ep `{getattr(args, 'a3_decay_end_epoch', 160)}`; T_raw still updated from pi_ref and calibrated). "
            f"G5 / FC-CC / CNW: OFF."
        )
    elif is_g4:
        module_a_line = (
            f"- Module A (`mg_dtdd`): Maturity-Gated Dual-Transition Drift Detector + independent `alpha_T` controller "
            f"(base `alpha_pi={args.transition_blend}`, base `alpha_T={args.transition_blend}`, "
            f"`PENDING={getattr(args, 'mg_pending_transition_blend', 0.10)}`, "
            f"`CONFIRMED={getattr(args, 'mg_confirmed_transition_blend', 0.0)}`, "
            f"`RECOVERY={getattr(args, 'mg_recovery_transition_blend', 0.10)}`, "
            f"quarantine `{getattr(args, 'mg_min_quarantine_steps', 2)}-{getattr(args, 'mg_max_quarantine_steps', 3)}` steps, "
            f"recovery stable `{getattr(args, 'mg_recovery_stable_steps', 2)}` steps)."
        )
    else:
        module_a_line = "- No DEATG, no temporal probability smoothing, and no epoch-based transition freeze; fit statistics are diagnostics only."
    blend_desc = (
        f"alpha_pi={getattr(args, 'a3_alpha_pi', 0.35)}, alpha_T=A3_soft_noJS_continuous(t)"
        if is_a3_soft
        else f"transition blend={args.transition_blend}"
    )
    if is_legacy:
        lines = [
            f"# NTC-BCL v2 Legacy Report — {args.regime}",
            "",
            f"- Seed: `{getattr(args, 'seed', SEED)}`",
            f"- Epochs completed: `{args.epochs}` (warmup `{args.warmup_epochs}`, semantic ramp `{args.semantic_ramp_epochs}`, EM interval `{args.estimate_interval}`)",
            *((history_window_line,) if history_window_line is not None else ()),
            "- Unknown transition & clean prior: no true noise rate or symmetry used during training",
            f"- Prototype input mode: `{args.prototype_input_mode}` | support floor ratio: `{args.support_floor_ratio}` | EMA decay: `{args.ema_decay}`",
            f"- EM mode=legacy_v2 (`bc222c34`): PiW OFF | prior calibration OFF (`not_applied_legacy_v2`) | alpha={args.transition_blend}",
            "- Module A OFF | G5 OFF",
            "",
        ]
    else:
        lines = [
            f"# NTC-BCL {'v2.2' if is_v22 else 'v2.1'} {version_tag} Report — {args.regime}",
            "",
            f"- Seed: `{getattr(args, 'seed', SEED)}`",
            f"- Epochs completed: `{args.epochs}` (warmup `{args.warmup_epochs}`, semantic ramp `{args.semantic_ramp_epochs}`, EM interval `{args.estimate_interval}`)",
            *((history_window_line,) if history_window_line is not None else ()),
            "- Unknown transition & clean prior: no true noise rate or symmetry used during training",
            f"- Prototype input mode: `{args.prototype_input_mode}` | support floor ratio: `{args.support_floor_ratio}` | EMA decay: `{args.ema_decay}`",
            f"- Module B: PiW(raw soft support) + constrained KL + Hellinger prior calibration (lambda_h={args.prior_calibration_lambda}, pi_min={args.prior_min_count}/N, cal_T_source={cal_t_source}) + {blend_desc}",
            module_a_line,
            *( (v22_line,) if v22_line is not None else () ),
            *( (g5_line,) if g5_line is not None else () ),
            "",
        ]
    if fit_rows:
        lines.extend([
            "## Zero-Intervention Observed-Label Fit Diagnostics",
            "",
            "| Epoch | F_top20 | F_top50 | F_all_macro |",
            "| ---: | ---: | ---: | ---: |",
        ])
        for epoch, stats in fit_rows:
            lines.append(
                f"| {epoch} | {stats['f_top20']:.6f} | {stats['f_top50']:.6f} | {stats['f_all_macro']:.6f} |"
            )
        lines.append("")

    ctrl_rows = [
        (epoch, stats["module_a"], stats.get("prior_calibration"), stats.get("anchor_support_min"), stats.get("anchor_support_median"))
        for epoch, stats in fit_rows
        if stats.get("module_a") is not None
    ]
    if ctrl_rows and is_g4:
        lines.extend([
            "## Module A MG-DTDD Transition Controller Trajectory",
            "",
            "| Epoch | StateBefore->After | Event | alpha_pi | alpha_T | d3_raw_T | hist_q_raw_T | d3_blend_T | hist_q_blend_T |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for epoch, ma, _pc, _smin, _smed in ctrl_rows:
            dd = ma["detector_decision"]
            d3_r = f"{dd['d3_raw_T']:.6f}" if dd.get("d3_raw_T") is not None else "-"
            hq_r = f"{dd['hist_q_raw_T']:.6f}" if dd.get("hist_q_raw_T") is not None else "-"
            d3_b = f"{dd['d3_blended_T']:.6f}" if dd.get("d3_blended_T") is not None else "-"
            hq_b = f"{dd['hist_q_blended_T']:.6f}" if dd.get("hist_q_blended_T") is not None else "-"
            lines.append(
                f"| {epoch} | {ma['controller_state_before']}->{ma['controller_state_after']} | "
                f"{ma['controller_event']} | {ma['alpha_pi_applied']:.2f} | {ma['alpha_t_applied']:.2f} | "
                f"{d3_r} | {hq_r} | {d3_b} | {hq_b} |"
            )
        lines.append("")
    elif ctrl_rows and is_a3_soft:
        lines.extend([
            "## Module A A3_soft_noJS_continuous + Module B Trajectory",
            "",
            "| Epoch | Phase | rho_t | p_bar Fro Delta | alpha_pi | alpha_T | Blended T Fro Delta | Raw T Fro Delta | pi L1 Delta | B2 L1 Delta | KKT Res | FW Gap | Floor Active | obs_Few/Many | obs_Few->Med |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for epoch, ma, pc, _smin, _smed in ctrl_rows:
            pc_d = pc or {}
            kkt_s = f"{pc_d['kkt_residual']:.2e}" if "kkt_residual" in pc_d else "-"
            fw_s = f"{pc_d['frank_wolfe_gap']:.2e}" if "frank_wolfe_gap" in pc_d else "-"
            fl_s = str(pc_d.get("active_floor_count", "-"))
            raw_fro = ma.get("raw_transition_frobenius_delta")
            raw_fro_s = f"{raw_fro:.6f}" if raw_fro is not None else "-"
            fm_val = ma.get("obs_proxy_few_to_many_prior_mean_ratio")
            fm_s = f"{fm_val:.4f}" if fm_val is not None else "-"
            f2m_val = ma.get("obs_proxy_few_to_medium_transition_mass")
            f2m_s = f"{f2m_val:.4f}" if f2m_val is not None else "-"
            lines.append(
                f"| {epoch} | {ma['alpha_t_phase']} | {ma['rho_t_applied']:.4f} | "
                f"{ma['p_bar_step_fro_delta']:.6f} | {ma['alpha_pi_scheduled']:.2f} | "
                f"{ma['alpha_t_scheduled']:.4f} | {ma['blended_transition_frobenius_delta']:.6f} | "
                f"{raw_fro_s} | {ma['prior_l1_delta']:.6f} | {ma['calibration_prior_l1_delta']:.6f} | "
                f"{kkt_s} | {fw_s} | {fl_s} | {fm_s} | {f2m_s} |"
            )
        lines.append("")

    if test_summary is not None:
        lines.extend(["## Official TEST Metrics", "", "| Evaluator | Overall | Many | Medium | Few |", "| --- | ---: | ---: | ---: | ---: |"])
        for tag in ("student", "ema_teacher"):
            m = test_summary[tag]["metrics"]
            lines.append(f"| {tag} | " + " | ".join(f"{m[g]:.2f}%" for g in groups) + " |")
        lines.append("")

    lines.extend(["## TRAIN Clean Accuracy & Memorization", "", "| Epoch | Student Clean (O/Ma/Me/Fe) | Student Mem% | EMA Clean (O/Ma/Me/Fe) | EMA Mem% |", "| ---: | --- | ---: | --- | ---: |"])
    for row in diag_summary["student_rows"]:
        sc = " / ".join(f"{row['clean_subset_accuracy'][g]['accuracy_percent']:.2f}" for g in groups)
        ec = " / ".join(f"{row['ema_clean_subset_accuracy'][g]['accuracy_percent']:.2f}" for g in groups)
        sm = row["noisy_subset_wrong_label_memorization_rate"]["Overall"]["memorization_rate_percent"]
        em = row["ema_noisy_subset_wrong_label_memorization_rate"]["Overall"]["memorization_rate_percent"]
        lines.append(f"| {row['epoch']} | {sc} | {sm:.2f}% | {ec} | {em:.2f}% |")

    if diag_summary["em_audit_rows"]:
        last_em = diag_summary["em_audit_rows"][-1]
        extra_truth_lines = []
        if "blended_row_tv_mean" in last_em:
            f2m_est = last_em.get("few_to_medium_transition_mass_est")
            f2m_true = last_em.get("few_to_medium_transition_mass_true")
            fm_mass = last_em.get("few_to_many_prior_mass_ratio")
            fm_mean = last_em.get("few_to_many_prior_mean_ratio")
            extra_truth_lines.append(
                f"- Final blended `T` Row-TV mean: `{last_em['blended_row_tv_mean']:.4f}` | "
                f"Few->Med mass (est/true): `{f2m_est:.4f}` / `{f2m_true:.4f}` | "
                f"pi Few/Many (mass/mean ratio): `{fm_mass:.4f}` / `{fm_mean:.4f}`"
            )
        post160_deltas = [
            float(r["blended_transition_frobenius_delta_from_prev"])
            for r in diag_summary["em_audit_rows"]
            if int(r["epoch"]) > 160 and r.get("blended_transition_frobenius_delta_from_prev") is not None
        ]
        post160_raw_deltas = [
            float(r["raw_transition_frobenius_delta_from_prev"])
            for r in diag_summary["em_audit_rows"]
            if int(r["epoch"]) > 160 and r.get("raw_transition_frobenius_delta_from_prev") is not None
        ]
        if post160_deltas:
            raw_post160_str = (
                f" | max `||T_raw^(t) - T_raw^(t-5)||_F`: `{max(post160_raw_deltas):.6e}`"
                if post160_raw_deltas
                else ""
            )
            extra_truth_lines.append(
                f"- Post-Epoch-160 max blended `||T_t - T_{{t-5}}||_F`: `{max(post160_deltas):.6e}`{raw_post160_str}"
            )
        cal_rate = last_em.get("calibrated_estimated_noise_rate")
        cal_mae = last_em.get("calibrated_prior_mae")
        cal_kl = last_em.get("calibrated_prior_kl")
        cal_applied = bool(last_em.get("calibration_applied", cal_rate is not None)) and not is_legacy
        if cal_applied and cal_rate is not None and cal_mae is not None and cal_kl is not None:
            noise_line = (
                f"- Estimated noise raw / calibrated / blended (Epoch {last_em['epoch']}): "
                f"`{last_em['raw_estimated_noise_rate']:.4f}` / `{cal_rate:.4f}` / `{last_em['blended_estimated_noise_rate']:.4f}`"
            )
            mae_line = f"- Prior MAE (raw / calibrated / blended): `{last_em['raw_prior_mae']:.5f}` / `{cal_mae:.5f}` / `{last_em['blended_prior_mae']:.5f}`"
            kl_line = f"- Prior KL (raw / calibrated / blended): `{last_em['raw_prior_kl']:.5f}` / `{cal_kl:.5f}` / `{last_em['blended_prior_kl']:.5f}` | Min blended prior: `{last_em['blended_prior_min']:.2e}`"
        else:
            noise_line = (
                f"- Estimated noise raw / blended (Epoch {last_em['epoch']}, prior calibration OFF): "
                f"`{last_em['raw_estimated_noise_rate']:.4f}` / `{last_em['blended_estimated_noise_rate']:.4f}`"
            )
            mae_line = f"- Prior MAE (raw / blended): `{last_em['raw_prior_mae']:.5f}` / `{last_em['blended_prior_mae']:.5f}`"
            kl_line = f"- Prior KL (raw / blended): `{last_em['raw_prior_kl']:.5f}` / `{last_em['blended_prior_kl']:.5f}` | Min blended prior: `{last_em['blended_prior_min']:.2e}`"
        lines.extend([
            "",
            "## Online Anchored EM Evolution (Offline Truth Audit)",
            "",
            f"- Realized dataset noise: `{diag_summary['realized_noise_rate']:.4f}`",
            noise_line,
            f"- Final blended `T` MAE: `{last_em['blended_T_mae']:.6f}` | `T` diag MAE: `{last_em['blended_T_diag_mae']:.4f}`",
            mae_line,
            kl_line,
            *extra_truth_lines,
            "",
        ])

    g5_online_rows = [
        (epoch, stats["g5_update"])
        for epoch, stats in fit_rows
        if stats.get("g5_update") is not None
    ]
    if g5_online_rows:
        lines.extend([
            "## Module G5 Online Posterior Gate Trajectory",
            "",
            "| Epoch | r mean | r median | r<0.5 N | r<0.2 N | g mean | g min | g median |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for epoch, g5m in g5_online_rows:
            lines.append(
                f"| {epoch} | {g5m['r_mean']:.4f} | {g5m['r_median']:.4f} | {g5m['r_lt_05_count']} | "
                f"{g5m['r_lt_02_count']} | {g5m['g_mean']:.4f} | {g5m['g_min']:.4f} | {g5m['g_median']:.4f} |"
            )
        lines.append("")

    g5_audit_rows = diag_summary.get("g5_audit_rows") or []
    if g5_audit_rows:
        lines.extend([
            "## Offline Clean vs Noisy G5 Gate Protection Audit",
            "",
            "| Epoch | Clean O/Ma/Me/Fe mean g | Noisy O/Ma/Me/Fe mean g | Noisy Few->Med (N / mean g / r<0.5%) |",
            "| ---: | --- | --- | --- |",
        ])
        for grow in g5_audit_rows:
            sub = grow["subsets"]
            cln_s = " / ".join(
                f"{sub[k]['g_mean']:.3f}" if k in sub else "-"
                for k in ("Clean_Overall", "Clean_Many", "Clean_Medium", "Clean_Few")
            )
            nsy_s = " / ".join(
                f"{sub[k]['g_mean']:.3f}" if k in sub else "-"
                for k in ("Noisy_Overall", "Noisy_Many", "Noisy_Medium", "Noisy_Few")
            )
            fm = sub.get("Noisy_Few_to_Medium")
            fm_s = f"{fm['count']} / {fm['g_mean']:.3f} / {fm['r_lt_05_pct']:.1f}%" if fm else "-"
            lines.append(f"| {grow['epoch']} | {cln_s} | {nsy_s} | {fm_s} |")
        lines.append("")

    last = history_rows[-1]
    proto = last["prototype_health"]
    inst_min = last.get("instance_positive_mass_min", 1.0)
    sem_mean = last.get("semantic_positive_mass_mean", max(0.0, float(last["anchor_positive_mass_mean"]) - 1.0))
    g5_ep_mean = last.get("g5_gate_mean", 1.0)
    lines.extend([
        "## Prototype & Contrastive Health (Final Epoch)",
        "",
        f"- Classifier `||W_c||` min / median / max: `{proto['classifier_weight_norm_min']:.4f}` / `{proto['classifier_weight_norm_median']:.4f}` / `{proto['classifier_weight_norm_max']:.4f}` (small weights <0.15: `{proto['small_weight_count']}`)",
        f"- Prototype off-diag cosine (dir input) mean / max: `{proto['dir_mean_offdiag_cosine']:.4f}` / `{proto['dir_max_offdiag_cosine']:.4f}`",
        f"- Prototype off-diag cosine (raw input) mean / max: `{proto['raw_mean_offdiag_cosine']:.4f}` / `{proto['raw_max_offdiag_cosine']:.4f}`",
        f"- Soft-BCL q entropy mean: `{last['q_entropy_mean']:.4f}` | min denominator weight: `{last['denominator_weight_min']:.4f}` | anchor pos mass: `{last['anchor_positive_mass_mean']:.4f}` | instance pos min: `{inst_min:.4f}` | semantic pos mean: `{sem_mean:.4f}` | final gate mean: `{g5_ep_mean:.4f}`",
    ])
    g5_report_names = {
        "fc": "NTC_BCL_V21_G5_FC_REPORT.md",
        "fc_cc": "NTC_BCL_V21_G5_FC_CC_REPORT.md",
        "bcl": "NTC_BCL_V21_G5_BCL_REPORT.md",
        "joint": "NTC_BCL_V21_G5_JOINT_REPORT.md",
    }
    report_name = (
        "NTC_BCL_V2_LEGACY_REPORT.md"
        if is_legacy
        else (
            "NTC_BCL_V22_STABILIZED_REPORT.md"
            if is_v22
            else (
                g5_report_names[g5_mode]
                if is_g5
                else (
                    "NTC_BCL_V21_ESTIMATOR_ONLY_REPORT.md"
                    if is_a3_soft
                    else (
                        "NTC_BCL_V21_G4_REPORT.md"
                        if is_g4
                        else ("NTC_BCL_V21_G3E_REPORT.md" if is_g3e else "NTC_BCL_V21_G3_REPORT.md")
                    )
                )
            )
        )
    )
    (output_dir / report_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_source_provenance() -> Dict[str, object]:
    """Capture git branch/HEAD, dirty paths, and SHA256 hashes of v2 source files."""
    tracked_sources = (
        "BCL_LTN/ntc_bcl_v2_losses.py",
        "BCL_LTN/train_ntc_bcl_v2.py",
        "BCL_LTN/noise_transition_estimator.py",
        "BCL_LTN/ntc_bcl_v21_calibration.py",
        "BCL_LTN/mg_dtdd_detector.py",
        "BCL_LTN/ntc_bcl_v21_lsrg.py",
        "BCL_LTN/ntc_bcl_v21_a3_soft.py",
        "BCL_LTN/ntc_bcl_v22_anti_mem.py",
    )
    git_branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True
    ).strip()
    git_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    git_dirty_raw = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *tracked_sources], cwd=ROOT, text=True
    )
    dirty_lines = [line for line in git_dirty_raw.splitlines() if line.strip()]
    source_sha256 = {
        rel: file_sha256(ROOT / rel) for rel in tracked_sources if (ROOT / rel).is_file()
    }
    return {
        "git_branch": git_branch,
        "git_head": git_head,
        "v2_source_dirty": bool(dirty_lines),
        "v2_source_status": dirty_lines,
        "v2_source_sha256": source_sha256,
    }


def resolve_method_mode(args: argparse.Namespace) -> str:
    """Return canonical method label for paired auditing and provenance."""
    if bool(getattr(args, "legacy_v2_em", False)):
        return "legacy_v2"
    if bool(getattr(args, "v22_stabilized", False)) or (
        getattr(args, "post_milestone_mode", "off") != "off"
    ):
        gate_rel = str(getattr(args, "v22_gate_reliability_mode", "off"))
        if gate_rel == "r1":
            return "v23_r1_gate_reliability"
        if gate_rel == "r2":
            support_scope = str(getattr(args, "v22_support_scope", "both"))
            if support_scope == "fc_only":
                return "v23_r3_fc_only_support_gate"
            if support_scope == "kl_only":
                return "v23_r3_kl_only_support_gate"
            return "v23_r2_gate_reliability_support"
        return "v22_stabilized"
    if bool(getattr(args, "estimator_only", False)) or (
        getattr(args, "module_a_mode", "none") == "a3_soft_nojs_continuous"
    ):
        return "estimator_only"
    g5_mode = str(getattr(args, "g5_mode", "off"))
    if g5_mode != "off":
        return f"g5_{g5_mode}"
    if getattr(args, "module_a_mode", "none") == "mg_dtdd":
        return "g4"
    return "g3e" if getattr(args, "prior_calibration_transition_source", None) == "effective" else "g3"


def resolve_paired_group_id(regime: str, seed: int) -> str:
    """Return deterministic pairing identifier shared across methods with the same seed."""
    return f"{regime}_seed{int(seed)}"


def train_v2(args: argparse.Namespace) -> None:
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {args.output}")
    device = torch.device(args.device)
    configure_fp32_determinism(device)

    seed_val = int(getattr(args, "seed", SEED))
    is_legacy = bool(getattr(args, "legacy_v2_em", False))
    regime_dir = args.stage1_data_root / args.regime
    truth_gate = RegimeTruthGate(regime_dir)
    truth_gate.install()
    test_gate = OfficialTestAudit(args.data_root)

    source_prov = collect_source_provenance()
    dataset, observed_counts, regime_manifest = load_regime_observed_inputs(
        regime_dir, args.data_root, args.indices_file
    )
    cal_transition_source = resolve_calibration_transition_source(args)
    g5_cfg = build_g5_config(args)
    v22_cfg = build_v22_config(args)
    resume_ckpt_path = getattr(args, "resume_checkpoint", None)
    if resume_ckpt_path is not None and not bool(getattr(args, "skip_test", False)):
        raise ValueError("--resume-checkpoint requires --skip-test (official TEST requires full pass)")
    if is_legacy:
        if getattr(args, "estimator_only", False):
            raise ValueError("--legacy-v2-em and --estimator-only are mutually exclusive")
        if getattr(args, "v22_stabilized", False) or v22_cfg.enabled:
            raise ValueError("--legacy-v2-em cannot be combined with v2.2 post-milestone mode")
        if getattr(args, "module_a_mode", "none") != "none":
            raise ValueError("--legacy-v2-em requires --module-a-mode none")
        if g5_cfg.enabled:
            raise ValueError("--legacy-v2-em requires --g5-mode off")
    if getattr(args, "estimator_only", False) and g5_cfg.enabled:
        raise ValueError("Estimator-only mode requires G5 to be OFF")
    if v22_cfg.enabled and g5_cfg.enabled:
        raise ValueError("v2.2 post-milestone mode requires G5 to be OFF")
    init_state, init_meta = verified_paired_initialization(args.base_root, seed_val)
    method_mode = resolve_method_mode(args)
    paired_group_id = resolve_paired_group_id(args.regime, seed_val)
    indices_sha = str(regime_manifest.get("indices_sha256") or FIXED_INDICES_SHA256)
    obs_sha = str(regime_manifest["observed_labels_sha256"])
    provenance = {
        **source_prov,
        "regime": args.regime,
        "seed": seed_val,
        "init_model_state_sha256": init_meta["model_state_sha256"],
        "init_file_sha256": init_meta["file_sha256"],
        "initialization_method": init_meta["initialization_method"],
        "method_mode": method_mode,
        "paired_group_id": paired_group_id,
        "regime_manifest_observed_sha256": obs_sha,
        "indices_sha256": indices_sha,
        "observed_labels_sha256": obs_sha,
        "PiW_applied": not is_legacy,
        "prior_calibration_applied": not is_legacy,
        "em_mode": "legacy_v2" if is_legacy else "controlled_v21",
        "legacy_v2_em": is_legacy,
        "module_a_mode": getattr(args, "module_a_mode", "none"),
        "g5_mode": g5_cfg.mode,
        "v22_mode": v22_cfg.mode,
        "resumed_from_checkpoint": str(resume_ckpt_path) if resume_ckpt_path is not None else None,
        "init": init_meta,
        "hyperparams": {
            "seed": seed_val,
            "epochs": args.epochs,
            "warmup_epochs": args.warmup_epochs,
            "semantic_ramp_epochs": args.semantic_ramp_epochs,
            "estimate_interval": args.estimate_interval,
            "ema_decay": args.ema_decay,
            "confidence_power": args.confidence_power,
            "shrinkage_mass": args.shrinkage_mass,
            "prior_pseudocount": args.prior_pseudocount,
            "transition_blend": args.transition_blend,
            "legacy_v2_em": is_legacy,
            "em_mode": "legacy_v2" if is_legacy else "controlled_v21",
            "PiW_applied": not is_legacy,
            "prior_calibration_applied": not is_legacy,
            "estimator_only": bool(getattr(args, "estimator_only", False)),
            "module_a_mode": getattr(args, "module_a_mode", "none"),
            "prior_calibration_transition_source": cal_transition_source,
            "module_b": (
                "none_legacy_v2"
                if is_legacy
                else "PiW(raw_S)+KL-Hellinger_prior_calibration+safe_floor"
            ),
            "prior_calibration_lambda_h": None if is_legacy else args.prior_calibration_lambda,
            "prior_min_count": None if is_legacy else args.prior_min_count,
            "prior_min_probability": None if is_legacy else (float(args.prior_min_count) / float(N)),
            "prior_calibration_max_iter": None if is_legacy else args.prior_calibration_max_iter,
            "prior_calibration_tolerance": None if is_legacy else args.prior_calibration_tolerance,
            "support_floor_ratio": args.support_floor_ratio,
            "denominator_epsilon": args.denominator_epsilon,
            "q_temperature": args.q_temperature,
            "prototype_input_mode": args.prototype_input_mode,
            "g5_mode": g5_cfg.mode,
            "g5_start_epoch": g5_cfg.start_epoch,
            "g5_w_min": g5_cfg.w_min,
            "g5_eps": g5_cfg.eps,
            "g5_cc_anchor_threshold": g5_cfg.cc_anchor_threshold,
            "g5_cc_anchor_power": g5_cfg.cc_anchor_power,
            "g5_cc_shrinkage_mass": g5_cfg.cc_shrinkage_mass,
            "g5_cc_max_logit_shift": g5_cfg.cc_max_logit_shift,
            "g5_cc_min_anchor_mass": g5_cfg.cc_min_anchor_mass,
            "g5_cc_many_count_threshold": g5_cfg.cc_many_count_threshold,
            "g5_cc_few_count_threshold": g5_cfg.cc_few_count_threshold,
            "v22_stabilized": bool(getattr(args, "v22_stabilized", False)),
            "v22_config": v22_cfg.to_dict(),
        },
    }
    if getattr(args, "module_a_mode", "none") == "a3_soft_nojs_continuous":
        provenance["hyperparams"]["module_a_config"] = {
            "controller": "A3_soft_noJS_continuous",
            "d_js_enabled": False,
            "warmup_epochs": args.warmup_epochs,
            "decay_start_epoch": getattr(args, "a3_decay_start_epoch", 100),
            "decay_end_epoch": getattr(args, "a3_decay_end_epoch", 160),
            "rho_base": getattr(args, "a3_rho_base", 0.20),
            "rho_min": getattr(args, "a3_rho_min", 0.02),
            "rho_post_freeze": getattr(args, "a3_rho_post_freeze", 0.0),
            "alpha_pi": getattr(args, "a3_alpha_pi", 0.35),
            "alpha_t_base": getattr(args, "a3_alpha_t_base", 0.35),
            "alpha_t_min": getattr(args, "a3_alpha_t_min", 0.05),
            "alpha_t_post_freeze": getattr(args, "a3_alpha_t_post_freeze", 0.0),
        }
    elif getattr(args, "module_a_mode", "none") == "mg_dtdd":
        provenance["hyperparams"]["module_a_config"] = {
            "detector": "MG-DTDD",
            "f_top20_threshold": args.mg_f_top20_threshold,
            "f_all_macro_threshold": args.mg_f_all_threshold,
            "window_steps": args.mg_window_steps,
            "quantile": args.mg_quantile,
            "min_history_windows": args.mg_min_history_windows,
            "pending_alpha_t": args.mg_pending_transition_blend,
            "confirmed_alpha_t": args.mg_confirmed_transition_blend,
            "recovery_alpha_t": args.mg_recovery_transition_blend,
            "min_quarantine_steps": args.mg_min_quarantine_steps,
            "max_quarantine_steps": args.mg_max_quarantine_steps,
            "recovery_stable_steps": args.mg_recovery_stable_steps,
        }

    if args.smoke_only:
        run_gpu_smoke(
            args.output,
            dataset,
            observed_counts,
            init_state,
            args,
            provenance,
            device,
            truth_gate,
            test_gate,
        )
        return

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output / "checkpoints"
    ckpt_dir.mkdir()
    em_dir = args.output / "em_snapshots"
    em_dir.mkdir()
    pred_dir = args.output / "train_predictions"
    pred_dir.mkdir()
    g5_dir = (args.output / "g5_snapshots") if g5_cfg.enabled else None
    if g5_dir is not None:
        g5_dir.mkdir()

    model, ema_teacher, correction, contrastive, optimizer, cur_prior, cur_transition = (
        build_training_objects(
            init_state,
            observed_counts,
            args,
            device,
            expected_init_sha256=str(init_meta["model_state_sha256"]),
        )
    )
    controller = None if is_legacy else build_transition_controller(args)
    observed_counts_tensor = torch.as_tensor(observed_counts, dtype=torch.float64)
    calls = watch_calls(model, optimizer)
    loader, generator = make_train_loader(dataset)
    obs_tensor = torch.from_numpy(dataset.observed).long()
    g5_cache = SampleReliabilityCache(dataset.indices, obs_tensor) if g5_cfg.enabled else None
    v22_cache = EvalTeacherProbabilityCache(dataset.indices, obs_tensor) if v22_cfg.enabled else None
    sorted_indices = np.sort(dataset.indices)

    ckpt_epochs = sorted(
        {ep for ep in CHECKPOINT_EPOCHS if ep <= args.epochs} | {args.epochs}
    )
    checkpoints, frozen_predictions, em_snapshots, history_rows = [], [], [], []
    eval_ds = TrainDiagnosticDataset(
        dataset.pixels, dataset.indices, dataset.eval_transform
    )
    eval_ds_sorted = eval_ds
    prev_raw_t_for_legacy: Optional[torch.Tensor] = None

    total_updates = 0
    start_epoch_index = 0
    if resume_ckpt_path is not None:
        cur_prior, cur_transition, resumed_epoch, total_updates = restore_training_state_from_checkpoint(
            resume_ckpt_path,
            model=model,
            ema_teacher=ema_teacher,
            optimizer=optimizer,
            generator=generator,
            correction=correction,
            device=device,
            controller=controller,
        )
        if resumed_epoch <= 0 or resumed_epoch >= args.epochs:
            raise ValueError(
                f"resumed_epoch={resumed_epoch} must be in [1, {args.epochs - 1}]"
            )
        start_epoch_index = int(resumed_epoch)
        provenance["resumed_from_epoch"] = int(resumed_epoch)

    started = time.perf_counter()
    with (args.output / "history.jsonl").open("x", encoding="utf-8") as log_file:
        for epoch_index in range(start_epoch_index, args.epochs):
            epoch = epoch_index + 1
            epoch_seed, lr = seed_epoch(epoch_index, generator, optimizer, seed=seed_val)
            ramp = semantic_ramp_for_epoch(
                epoch_index, args.warmup_epochs, args.semantic_ramp_epochs
            )
            prev_calls = calls.copy()
            loss_sums = np.zeros(4, dtype=np.float64)
            q_entropy_sum = 0.0
            pos_mass_sum = 0.0
            inst_mass_min = float("inf")
            sem_mass_sum = 0.0
            g5_gate_sum = 0.0
            g5_gate_min = float("inf")
            g5_eff_rel_sum = 0.0
            v22_s_ratio_sum = 0.0
            v22_raw_beta_sum = 0.0
            v22_beta_sum = 0.0
            v22_agree_sum = 0.0
            v22_rel_conf_sum = 0.0
            v22_rel_stable_sum = 0.0
            v22_rel_support_sum = 0.0
            v22_stable_sum = 0.0
            v22_fc_rel_support_sum = 0.0
            v22_cons_rel_support_sum = 0.0
            v22_fc_gate_sum = 0.0
            v22_cons_gate_sum = 0.0
            v22_path_telemetry_seen = False
            denom_min = float("inf")
            seen = correct = 0
            all_indices = []
            label_counts = np.zeros(K, dtype=np.int64)
            use_g5_this_epoch = g5_cfg.enabled and (epoch >= g5_cfg.start_epoch)
            use_v22_this_epoch = v22_cfg.is_active_for_epoch(epoch)
            if use_v22_this_epoch:
                assert v22_cache is not None
                if not v22_cache.is_initialized:
                    if v22_cfg.gate_reliability_mode != "off":
                        raise RuntimeError(
                            "R1/R2 post-milestone gating requires a pre-activation causal "
                            "probability-cache history; resume early enough to rebuild at least "
                            "two strictly past EM snapshots (for the Seed 44 R3 protocol, resume "
                            "from the frozen Ep100 checkpoint and replay Ep101-160)."
                        )
                    init_probs, _ = evaluate_deterministic_train_probabilities(
                        ema_teacher.model, dataset, device
                    )
                    v22_cache.update(
                        epoch=max(0, epoch - 1),
                        teacher_probs=init_probs,
                        anchor_support=None,
                    )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            ep_t0 = time.perf_counter()

            for views, observed, indices in loader:
                all_indices.append(indices.numpy().copy())
                label_counts += np.bincount(observed.numpy(), minlength=K)
                fc_weights = None
                bcl_gate = None
                v22_probs = None
                v22_stable = None
                v22_anchor = None
                if use_g5_this_epoch:
                    g_batch, _ = g5_cache.lookup_batch(indices, observed)
                    if g5_cfg.use_fc_weight:
                        fc_weights = g_batch
                    if g5_cfg.use_bcl_gate:
                        bcl_gate = g_batch
                if use_v22_this_epoch:
                    assert v22_cache is not None
                    v22_probs, v22_stable, v22_anchor = v22_cache.lookup_batch_with_reliability(
                        indices,
                        observed,
                        current_epoch=epoch,
                        require_causal_history=(v22_cfg.gate_reliability_mode != "off"),
                    )
                step = sgd_step_v2(
                    model,
                    ema_teacher,
                    views,
                    observed,
                    correction,
                    contrastive,
                    optimizer,
                    device,
                    semantic_ramp=ramp,
                    q_temperature=args.q_temperature,
                    prototype_input_mode=args.prototype_input_mode,
                    fc_sample_weights=fc_weights,
                    bcl_reliability_gate=bcl_gate,
                    v22_cfg=v22_cfg,
                    v22_active=use_v22_this_epoch,
                    v22_teacher_bal_probs=v22_probs,
                    v22_sample_stable=v22_stable,
                    v22_class_anchor_support=v22_anchor,
                )
                bs = len(observed)
                loss_sums += np.asarray([step["loss_lc"], step["loss_bcl"], step["loss_total"], step["loss_cons"]]) * bs
                q_entropy_sum += step["q_entropy_mean"] * bs
                pos_mass_sum += step["anchor_positive_mass_mean"] * bs
                inst_mass_min = min(inst_mass_min, float(step["instance_positive_mass_min"]))
                sem_mass_sum += float(step["semantic_positive_mass_mean"]) * bs
                g5_gate_sum += float(step["g5_gate_mean"]) * bs
                g5_gate_min = min(g5_gate_min, float(step["g5_gate_min"]))
                g5_eff_rel_sum += float(step["g5_effective_reliability_mean"]) * bs
                v22_s_ratio_sum += float(step["v22_s_ratio_mean"]) * bs
                v22_raw_beta_sum += float(step["v22_raw_beta_mean"]) * bs
                v22_beta_sum += float(step["v22_beta_mean"]) * bs
                v22_agree_sum += float(step["v22_agree_fraction"]) * bs
                v22_rel_conf_sum += float(step["v22_rel_conf_mean"]) * bs
                v22_rel_stable_sum += float(step["v22_rel_stable_mean"]) * bs
                v22_rel_support_sum += float(step["v22_rel_support_mean"]) * bs
                v22_stable_sum += float(step["v22_stable_fraction"]) * bs
                if "v22_fc_rel_support_mean" in step:
                    v22_fc_rel_support_sum += float(step["v22_fc_rel_support_mean"]) * bs
                    v22_cons_rel_support_sum += float(step["v22_cons_rel_support_mean"]) * bs
                    v22_fc_gate_sum += float(step["v22_fc_gate_mean"]) * bs
                    v22_cons_gate_sum += float(step["v22_cons_gate_mean"]) * bs
                    v22_path_telemetry_seen = True
                denom_min = min(denom_min, step["denominator_weight_min"])
                correct += step["observed_correct"]
                seen += bs
                total_updates += 1

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_elapsed = time.perf_counter() - ep_t0

            order = np.concatenate(all_indices)
            actual_calls = {k_name: v - prev_calls[k_name] for k_name, v in calls.items()}
            expected_calls = {
                "backbone": STEPS_PER_EPOCH,
                "sample_mlp": STEPS_PER_EPOCH,
                "prototype_mlp": 0 if ramp == 0.0 else STEPS_PER_EPOCH,
                "optimizer": STEPS_PER_EPOCH,
            }
            if (
                seen != N
                or not np.array_equal(np.sort(order), sorted_indices)
                or not np.array_equal(label_counts, observed_counts)
                or actual_calls != expected_calls
            ):
                raise RuntimeError(f"Epoch {epoch} coverage or call mismatch: {actual_calls}")

            proto_health = measure_prototype_and_classifier_health(
                model.classifier.weight, model.prototype_mlp
            )

            em_meta = None
            should_update_em = (
                epoch >= args.warmup_epochs
                and epoch < args.epochs
                and ((epoch - args.warmup_epochs) % args.estimate_interval == 0)
            )
            if should_update_em:
                teacher_probs, _ = evaluate_deterministic_train_probabilities(
                    ema_teacher.model, dataset, device
                )
                upd = dispatch_em_update(
                    epoch=epoch,
                    probs=teacher_probs,
                    obs_tensor=obs_tensor,
                    observed_counts_tensor=observed_counts_tensor,
                    cur_prior=cur_prior,
                    cur_transition=cur_transition,
                    args=args,
                    controller=controller,
                    prev_raw_transition=prev_raw_t_for_legacy,
                )
                fit_stats = upd["fit_stats"]
                reference_prior = upd["reference_prior"]
                est = upd["est"]
                prev_raw_t_for_legacy = est.transition.detach().clone()
                calibrated_prior = upd["calibrated_prior"]
                calibration_diag = upd["calibration_diag"]
                new_prior = upd["new_prior"]
                new_transition = upd["new_transition"]
                prior_delta = float((new_prior - cur_prior).abs().max().item())
                trans_delta = float((new_transition - cur_transition).abs().max().item())
                cur_prior, cur_transition = new_prior, new_transition
                correction.update_transition_and_prior(cur_prior, cur_transition)

                snap_path = em_dir / f"epoch_{epoch:03d}.npz"
                telemetry = upd["telemetry"]
                snap_extra: Dict[str, object] = {
                    "calibration_applied": np.asarray(
                        bool(upd.get("calibration_applied", True)), dtype=np.bool_
                    ),
                    "blended_transition_frobenius_delta": np.asarray(
                        telemetry["blended_transition_frobenius_delta"], dtype=np.float64
                    ),
                    "prior_l1_delta": np.asarray(telemetry["prior_l1_delta"], dtype=np.float64),
                    "calibration_prior_l1_delta": np.asarray(
                        telemetry["calibration_prior_l1_delta"], dtype=np.float64
                    ),
                }
                if reference_prior is not None:
                    snap_extra["reference_prior"] = reference_prior.cpu().numpy()
                if telemetry.get("raw_transition_frobenius_delta") is not None:
                    snap_extra["raw_transition_frobenius_delta"] = np.asarray(
                        telemetry["raw_transition_frobenius_delta"], dtype=np.float64
                    )
                if (
                    upd["module_a"] is not None
                    and upd["module_a"].get("mode") == "a3_soft_nojs_continuous"
                ):
                    snap_extra["rho_t_applied"] = np.asarray(
                        upd["module_a"]["rho_t_applied"], dtype=np.float64
                    )
                    snap_extra["p_bar_step_fro_delta"] = np.asarray(
                        upd["module_a"]["p_bar_step_fro_delta"], dtype=np.float64
                    )
                with snap_path.open("xb") as sf:
                    np.savez_compressed(
                        sf,
                        raw_em_prior=est.clean_prior.cpu().numpy(),
                        raw_em_transition=est.transition.cpu().numpy(),
                        calibrated_prior=calibrated_prior.cpu().numpy(),
                        blended_prior=cur_prior.cpu().numpy(),
                        blended_transition=cur_transition.cpu().numpy(),
                        anchor_support=est.anchor_support.cpu().numpy(),
                        f_top20=np.asarray(fit_stats["f_top20"], dtype=np.float64),
                        f_top50=np.asarray(fit_stats["f_top50"], dtype=np.float64),
                        f_all_macro=np.asarray(fit_stats["f_all_macro"], dtype=np.float64),
                        alpha_pi_applied=np.asarray(upd["alpha_pi_applied"], dtype=np.float64),
                        alpha_t_applied=np.asarray(upd["alpha_t_applied"], dtype=np.float64),
                        calibration_transition_source=np.asarray(upd["calibration_transition_source"]),
                        **snap_extra,
                    )
                g5_meta = None
                if v22_cache is not None:
                    v22_cache.update(
                        epoch=epoch,
                        teacher_probs=teacher_probs,
                        anchor_support=est.anchor_support,
                    )
                if g5_cfg.enabled and epoch >= g5_cfg.init_em_epoch:
                    g5_meta = g5_cache.update_from_em(
                        epoch=epoch,
                        teacher_probs=teacher_probs,
                        clean_prior=cur_prior,
                        transition=cur_transition,
                        cfg=g5_cfg,
                    )
                    g5_snap_path = g5_dir / f"epoch_{epoch:03d}.npz"
                    with g5_snap_path.open("xb") as gf:
                        np.savez_compressed(
                            gf,
                            epoch=np.asarray(epoch, dtype=np.int64),
                            original_train_index=dataset.indices,
                            r_bayes_clean=g5_cache.r_values.cpu().numpy(),
                            r_calibrated=g5_cache.calibrated_r_values.cpu().numpy(),
                            g_raw_weight=g5_cache.raw_weights.cpu().numpy(),
                            g_weight=g5_cache.weights.cpu().numpy(),
                            **(
                                {
                                    "p_clean_group_probabilities": g5_cache.group_probabilities.cpu().numpy(),
                                    "group_logit_offsets": g5_cache.group_offsets.cpu().numpy(),
                                }
                                if g5_cfg.use_class_conditional_calibration
                                else {}
                            ),
                        )
                    g5_meta["snapshot_path"] = str(g5_snap_path)
                    g5_meta["snapshot_sha256"] = file_sha256(g5_snap_path)

                em_meta = {
                    "epoch": epoch,
                    "em_mode": upd.get("em_mode", "controlled_v21"),
                    "piw_applied": bool(upd.get("piw_applied", True)),
                    "calibration_applied": bool(upd.get("calibration_applied", True)),
                    "student_state_sha256": state_dict_sha256(model.state_dict()),
                    "ema_state_sha256": state_dict_sha256(ema_teacher.model.state_dict()),
                    "raw_estimated_noise_rate": est.estimated_noise_rate,
                    "calibrated_estimated_noise_rate": upd["calibrated_noise_rate"],
                    "calibration_transition_source": upd["calibration_transition_source"],
                    "blended_estimated_noise_rate": float(
                        1.0 - (cur_prior * cur_transition.diag()).sum().item()
                    ),
                    "global_diagonal_retention": float(est.global_diagonal_retention.item()),
                    "em_iterations": est.iterations,
                    "em_converged": est.converged,
                    "em_final_delta": est.final_delta,
                    "anchor_support_min": float(est.anchor_support.min().item()),
                    "anchor_support_median": float(est.anchor_support.median().item()),
                    "anchor_support_max": float(est.anchor_support.max().item()),
                    "prior_calibration": calibration_diag,
                    **fit_stats,
                    "alpha_pi_applied": upd["alpha_pi_applied"],
                    "alpha_t_applied": upd["alpha_t_applied"],
                    "telemetry": telemetry,
                    "module_a": upd["module_a"],
                    "g5_update": g5_meta,
                    "blended_prior_min": float(cur_prior.min().item()),
                    "blended_prior_max": float(cur_prior.max().item()),
                    "prior_update_delta": prior_delta,
                    "transition_update_delta": trans_delta,
                    "blended_transition_frobenius_delta": float(
                        telemetry["blended_transition_frobenius_delta"]
                    ),
                    "blended_transition_frozen": bool(telemetry["blended_transition_frozen"]),
                    "raw_transition_frobenius_delta": telemetry["raw_transition_frobenius_delta"],
                    "prior_l1_delta": float(telemetry["prior_l1_delta"]),
                    "calibration_prior_l1_delta": float(telemetry["calibration_prior_l1_delta"]),
                    "snapshot_path": str(snap_path),
                }
                em_snapshots.append(em_meta)
                ctrl_note = ""
                if upd["module_a"] is not None:
                    ma = upd["module_a"]
                    if ma.get("mode") == "a3_soft_nojs_continuous":
                        raw_d_s = (
                            f"{ma['raw_transition_frobenius_delta']:.5f}"
                            if ma.get("raw_transition_frobenius_delta") is not None
                            else "-"
                        )
                        ctrl_note = (
                            f" a3_soft_nojs_continuous({ma['alpha_t_phase']} rho={ma['rho_t_applied']:.4f}"
                            f" p_bar_d={ma['p_bar_step_fro_delta']:.5f} a_pi={upd['alpha_pi_applied']:.2f}"
                            f" a_T={upd['alpha_t_applied']:.4f} T_blend_d={ma['blended_transition_frobenius_delta']:.5f}"
                            f" T_raw_d={raw_d_s})"
                        )
                    else:
                        ctrl_note = (
                            f" ctrl={ma['controller_state_before']}->{ma['controller_state_after']}"
                            f"({ma['controller_event']}) a_pi={upd['alpha_pi_applied']:.2f}"
                            f" a_T={upd['alpha_t_applied']:.2f}"
                        )
                g5_note = (
                    f" g5(r_mean={g5_meta['r_mean']:.3f}, r<0.5={g5_meta['r_lt_05_count']}, g_mean={g5_meta['g_mean']:.3f})"
                    if g5_meta is not None
                    else ""
                )
                print(
                    f"[EM @ Epoch {epoch:03d}] raw_noise={em_meta['raw_estimated_noise_rate']:.4f} "
                    f"blended_noise={em_meta['blended_estimated_noise_rate']:.4f} "
                    f"p_min={em_meta['blended_prior_min']:.2e} conv={est.converged}{ctrl_note}{g5_note}",
                    flush=True,
                )

            row: Dict[str, object] = {
                "epoch": epoch,
                "epoch_index": epoch_index,
                "epoch_seed": epoch_seed,
                "lr": lr,
                "semantic_ramp": ramp,
                "loss_lc": float(loss_sums[0] / seen),
                "loss_bcl": float(loss_sums[1] / seen),
                "loss_total": float(loss_sums[2] / seen),
                "loss_cons": float(loss_sums[3] / seen),
                "observed_accuracy_percent": 100.0 * correct / seen,
                "q_entropy_mean": float(q_entropy_sum / seen),
                "anchor_positive_mass_mean": float(pos_mass_sum / seen),
                "instance_positive_mass_min": float(inst_mass_min),
                "semantic_positive_mass_mean": float(sem_mass_sum / seen),
                "g5_mode": g5_cfg.mode,
                "g5_active": use_g5_this_epoch,
                "g5_gate_mean": float(g5_gate_sum / seen),
                "g5_gate_min": float(g5_gate_min),
                "g5_effective_reliability_mean": float(g5_eff_rel_sum / seen),
                "v22_mode": v22_cfg.mode,
                "v22_gate_reliability_mode": v22_cfg.gate_reliability_mode,
                "v22_active": use_v22_this_epoch,
                "v22_s_ratio_mean": float(v22_s_ratio_sum / seen),
                "v22_raw_beta_mean": float(v22_raw_beta_sum / seen),
                "v22_beta_mean": float(v22_beta_sum / seen),
                "v22_agree_fraction": float(v22_agree_sum / seen),
                "v22_rel_conf_mean": float(v22_rel_conf_sum / seen),
                "v22_rel_stable_mean": float(v22_rel_stable_sum / seen),
                "v22_rel_support_mean": float(v22_rel_support_sum / seen),
                "v22_stable_fraction": float(v22_stable_sum / seen),
                "denominator_weight_min": float(denom_min),
                "prototype_health": {
                    "classifier_weight_norm_min": proto_health["classifier_weight_norm_min"],
                    "classifier_weight_norm_median": proto_health["classifier_weight_norm_median"],
                    "classifier_weight_norm_max": proto_health["classifier_weight_norm_max"],
                    "small_weight_count": len(proto_health["small_weight_class_ids"]),
                    "raw_mean_offdiag_cosine": proto_health["raw_mean_offdiag_cosine"],
                    "raw_max_offdiag_cosine": proto_health["raw_max_offdiag_cosine"],
                    "dir_mean_offdiag_cosine": proto_health["dir_mean_offdiag_cosine"],
                    "dir_max_offdiag_cosine": proto_health["dir_max_offdiag_cosine"],
                },
                "em_update": em_meta,
                "epoch_seconds": ep_elapsed,
                "sample_order_sha256": array_hash(order),
            }
            if v22_path_telemetry_seen:
                row.update({
                    "v22_support_scope": v22_cfg.support_scope,
                    "v22_fc_rel_support_mean": float(v22_fc_rel_support_sum / seen),
                    "v22_cons_rel_support_mean": float(v22_cons_rel_support_sum / seen),
                    "v22_fc_gate_mean": float(v22_fc_gate_sum / seen),
                    "v22_cons_gate_mean": float(v22_cons_gate_sum / seen),
                })
            if epoch in ckpt_epochs:
                ckpt_path = ckpt_dir / f"epoch_{epoch:03d}.pth"
                ckpt_meta = save_checkpoint(
                    ckpt_path,
                    model,
                    ema_teacher,
                    optimizer,
                    generator,
                    cur_prior,
                    cur_transition,
                    epoch,
                    total_updates,
                    provenance,
                    module_a_state=(
                        controller.state_dict()
                        if controller is not None and hasattr(controller, "state_dict")
                        else None
                    ),
                    seed=seed_val,
                )
                checkpoints.append(ckpt_meta)
                s_pred = predict_classes(model, eval_ds_sorted, device)
                e_pred = predict_classes(ema_teacher.model, eval_ds_sorted, device)
                pred_path = pred_dir / f"epoch_{epoch:03d}.npz"
                with pred_path.open("xb") as pf:
                    np.savez_compressed(
                        pf,
                        original_train_index=dataset.indices,
                        student_predicted_class=s_pred,
                        ema_predicted_class=e_pred,
                    )
                frozen_predictions.append(
                    {
                        **ckpt_meta,
                        "prediction_path": str(pred_path),
                        "prediction_sha256": file_sha256(pred_path),
                    }
                )
                row["checkpoint"] = ckpt_meta

            log_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            log_file.flush()
            history_rows.append(row)
            if epoch == 1 or epoch % 10 == 0 or epoch in ckpt_epochs:
                print(
                    f"[Epoch {epoch:03d}/{args.epochs:03d}] lr={lr:.4f} ramp={ramp:.2f} "
                    f"LC={row['loss_lc']:.4f} BCL={row['loss_bcl']:.4f} "
                    f"dir_cos={proto_health['dir_mean_offdiag_cosine']:.4f} "
                    f"W_min={proto_health['classifier_weight_norm_min']:.3f} ({ep_elapsed:.1f}s)",
                    flush=True,
                )

    total_seconds = time.perf_counter() - started
    if truth_gate.opens or truth_gate.denied or test_gate.opens or test_gate.denied:
        raise RuntimeError("Isolation gate violated during training loop")

    if v22_cache is not None:
        leak_audit = v22_cache.export_leakage_audit()
        if not bool(leak_audit["all_lookups_strictly_causal"]):
            raise RuntimeError("v22_cache failed strict causal epoch audit")
        json_dump(args.output / "v22_cache_leakage_audit.json", leak_audit)

    json_dump(args.output / "train_predictions_frozen.json", {"predictions": frozen_predictions})
    diag_summary = offline_truth_and_estimator_audit(
        args.output, dataset, regime_dir, frozen_predictions, em_snapshots, truth_gate
    )
    test_summary = None
    if not args.skip_test:
        test_summary = evaluate_final_test_once(
            args.output,
            dataset.eval_transform,
            args.data_root,
            checkpoints[-1],
            device,
            test_gate,
        )
    write_v2_report(args.output, args, history_rows, diag_summary, test_summary)
    final_provenance = {
        **provenance,
        "epochs_completed": args.epochs,
        "total_optimizer_updates": total_updates,
        "official_test_opens": test_gate.opens,
        "truth_opens": truth_gate.opens,
    }
    json_dump(
        args.output / "run_summary.json",
        {
            "regime": args.regime,
            "seed": seed_val,
            "init_model_state_sha256": init_meta["model_state_sha256"],
            "init_file_sha256": init_meta["file_sha256"],
            "initialization_method": init_meta["initialization_method"],
            "method_mode": method_mode,
            "paired_group_id": paired_group_id,
            "regime_manifest_observed_sha256": obs_sha,
            "indices_sha256": indices_sha,
            "observed_labels_sha256": obs_sha,
            "PiW_applied": not is_legacy,
            "prior_calibration_applied": not is_legacy,
            "em_mode": "legacy_v2" if is_legacy else "controlled_v21",
            "legacy_v2_em": is_legacy,
            "git_branch": source_prov["git_branch"],
            "git_head": source_prov["git_head"],
            "v2_source_dirty": source_prov["v2_source_dirty"],
            "v2_source_sha256": source_prov["v2_source_sha256"],
            "epochs_completed": args.epochs,
            "total_optimizer_updates": total_updates,
            "total_seconds": total_seconds,
            "provenance": final_provenance,
            "checkpoints": checkpoints,
            "official_test_opens": test_gate.opens,
            "truth_opens": truth_gate.opens,
            "test_summary": test_summary,
        },
    )


def _validate_history_epoch_window(
    history_rows: List[Dict[str, object]], target_epochs: int
) -> int:
    """Validate a complete run or a contiguous resumed suffix ending at target_epochs."""
    if not history_rows:
        raise RuntimeError("Saved run history is empty")
    epochs = [int(row["epoch"]) for row in history_rows]
    first_epoch = epochs[0]
    expected = list(range(first_epoch, int(target_epochs) + 1))
    if first_epoch < 1 or epochs != expected:
        raise RuntimeError(
            "Saved run history must be a contiguous epoch suffix ending at "
            f"{target_epochs}; got first={first_epoch}, last={epochs[-1]}, rows={len(epochs)}"
        )
    return first_epoch


def _atomic_replace_run_summary_json(path: Path, value: Dict[str, object]) -> None:
    """Atomically write and validate final run_summary.json, replacing any pre-finalize copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        parsed = json.loads(tmp_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Expected JSON object in temporary summary file: {tmp_path}")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def finalize_saved_run(args: argparse.Namespace) -> None:
    """Evaluate official TEST once for an already completed training directory."""
    if not args.output.is_dir():
        raise FileNotFoundError(args.output)
    if (args.output / "final_test_metrics.json").exists():
        raise FileExistsError("final_test_metrics.json already exists; refusing re-evaluation")
    history_path = args.output / "history.jsonl"
    frozen_path = args.output / "train_predictions_frozen.json"
    em_audit_path = args.output / "online_em_truth_audit.json"
    for req in (history_path, frozen_path, em_audit_path, args.output / "train_diagnostics.csv"):
        if not req.is_file():
            raise FileNotFoundError(req)

    device = torch.device(args.device)
    configure_fp32_determinism(device)
    test_gate = OfficialTestAudit(args.data_root)

    history_rows = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    history_start_epoch = _validate_history_epoch_window(history_rows, args.epochs)
    frozen_entries = read_json(frozen_path)["predictions"]
    if not frozen_entries:
        raise RuntimeError("Saved run has no frozen prediction checkpoints")
    final_ckpt = frozen_entries[-1]
    if int(final_ckpt["epoch"]) != args.epochs:
        raise RuntimeError("Final frozen checkpoint epoch mismatch")
    checked_file(Path(final_ckpt["path"]), str(final_ckpt["sha256"]))
    saved_ckpt = safe_torch_load(Path(final_ckpt["path"]), torch.device("cpu"))
    saved_prov = dict(saved_ckpt.get("provenance") or {})
    if history_start_epoch > 1:
        resumed_from_epoch = saved_prov.get("resumed_from_epoch")
        if resumed_from_epoch is None or int(resumed_from_epoch) != history_start_epoch - 1:
            raise RuntimeError(
                "Resumed history suffix does not match final checkpoint provenance: "
                f"history starts at {history_start_epoch}, resumed_from_epoch={resumed_from_epoch}"
            )

    student_rows = [
        read_json(args.output / "train_diagnostics" / f"epoch_{int(entry['epoch']):03d}.json")
        for entry in frozen_entries
    ]
    em_audit_rows = read_json(em_audit_path)["rows"]
    g5_audit_path = args.output / "g5_offline_truth_audit.json"
    g5_audit_rows = read_json(g5_audit_path)["rows"] if g5_audit_path.is_file() else []
    diag_summary = {
        "realized_noise_rate": (
            em_audit_rows[-1]["realized_noise_rate"] if em_audit_rows else float("nan")
        ),
        "student_rows": student_rows,
        "em_audit_rows": em_audit_rows,
        "g5_audit_rows": g5_audit_rows,
    }
    test_summary = evaluate_final_test_once(
        args.output,
        build_cifar_transforms()[2],
        args.data_root,
        final_ckpt,
        device,
        test_gate,
    )
    write_v2_report(args.output, args, history_rows, diag_summary, test_summary)
    total_seconds = float(sum(float(r["epoch_seconds"]) for r in history_rows))
    total_updates = args.epochs * STEPS_PER_EPOCH
    final_prov = {
        **saved_prov,
        "epochs_completed": args.epochs,
        "total_optimizer_updates": total_updates,
        "official_test_opens": test_gate.opens,
        "truth_opens": int(saved_prov.get("truth_opens", 0)),
    }
    _atomic_replace_run_summary_json(
        args.output / "run_summary.json",
        {
            "regime": args.regime,
            "seed": saved_prov.get("seed", int(saved_ckpt.get("seed", getattr(args, "seed", SEED)))),
            "init_model_state_sha256": saved_prov.get("init_model_state_sha256"),
            "init_file_sha256": saved_prov.get("init_file_sha256"),
            "initialization_method": saved_prov.get("initialization_method"),
            "method_mode": saved_prov.get("method_mode"),
            "paired_group_id": saved_prov.get("paired_group_id"),
            "regime_manifest_observed_sha256": saved_prov.get("regime_manifest_observed_sha256"),
            "indices_sha256": saved_prov.get("indices_sha256"),
            "observed_labels_sha256": saved_prov.get("observed_labels_sha256"),
            "PiW_applied": saved_prov.get("PiW_applied"),
            "prior_calibration_applied": saved_prov.get("prior_calibration_applied"),
            "em_mode": saved_prov.get("em_mode"),
            "legacy_v2_em": saved_prov.get("legacy_v2_em"),
            "git_branch": saved_prov.get("git_branch"),
            "git_head": saved_prov.get("git_head"),
            "v2_source_dirty": saved_prov.get("v2_source_dirty"),
            "v2_source_sha256": saved_prov.get("v2_source_sha256"),
            "epochs_completed": args.epochs,
            "total_optimizer_updates": total_updates,
            "total_seconds": total_seconds,
            "provenance": final_prov,
            "checkpoints": [
                {
                    "epoch": e["epoch"],
                    "path": e["path"],
                    "sha256": e["sha256"],
                    "model_state_sha256": e["model_state_sha256"],
                    "ema_state_sha256": e["ema_state_sha256"],
                }
                for e in frozen_entries
            ],
            "official_test_opens": test_gate.opens,
            "truth_opens": 0,
            "test_summary": test_summary,
            "finalized_from_saved_checkpoint": True,
        },
    )


class _ExplicitFloatAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, float(values))
        setattr(namespace, f"_{self.dest}_explicit", True)


class _ExplicitStrAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, str(values))
        setattr(namespace, f"_{self.dest}_explicit", True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NTC-BCL v2 single-pass self-evolving trainer")
    parser.add_argument("--regime", choices=REGIMES, default="sym04")
    parser.add_argument("--seed", type=int, choices=SUPPORTED_SEEDS, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--stage1-data-root", type=Path, default=DEFAULT_STAGE1_DATA_ROOT)
    parser.add_argument("--indices-file", type=Path, default=DEFAULT_INDICES)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--finalize-saved", action="store_true")
    parser.add_argument(
        "--legacy-v2-em",
        action="store_true",
        help="Run exact bc222c34 Legacy NTC-BCL v2 EM (PiW OFF, prior calibration OFF, Module A OFF, G5 OFF, alpha=transition_blend).",
    )
    parser.add_argument(
        "--estimator-only",
        action="store_true",
        help="Enable unified NTC-BCL v2.1 Estimator-only preset (PiW-EstT + Hellinger B2 lambda=1 + Safe Floor m_min=5 + A3_soft_noJS_continuous + G5 OFF).",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--semantic-ramp-epochs", type=int, default=20)
    parser.add_argument("--estimate-interval", type=int, default=5)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--confidence-power", type=float, default=2.0)
    parser.add_argument("--shrinkage-mass", type=float, default=10.0)
    parser.add_argument("--prior-pseudocount", type=float, default=1.0)
    parser.add_argument("--transition-blend", type=float, default=0.35)
    parser.add_argument(
        "--lambda-h", "--prior-calibration-lambda",
        dest="prior_calibration_lambda", type=float, default=1.0,
        help="Squared Hellinger tether weight in KL(mu_obs || T.T pi) + lambda_h sum((sqrt(pi)-sqrt(pi_EM))^2).",
    )
    parser.add_argument("--prior-min-count", type=float, default=3.0, action=_ExplicitFloatAction)
    parser.add_argument("--prior-calibration-max-iter", type=int, default=200)
    parser.add_argument("--prior-calibration-tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--prior-calibration-transition-source",
        choices=("raw", "effective"),
        default=None,
        action=_ExplicitStrAction,
        help="Transition matrix passed into calibrate_clean_prior ('raw' for G3 / Estimator-only, 'effective' for G3-E / G4).",
    )
    parser.add_argument("--support-floor-ratio", type=float, default=0.5)
    parser.add_argument("--denominator-epsilon", type=float, default=1e-6)
    parser.add_argument("--q-temperature", type=float, default=1.0)
    parser.add_argument("--prototype-input-mode", choices=("direction", "raw"), default="direction")
    parser.add_argument(
        "--module-a-mode",
        choices=("none", "mg_dtdd", "a3_soft_nojs_continuous"),
        default="none",
        action=_ExplicitStrAction,
    )
    parser.add_argument("--a3-decay-start-epoch", type=int, default=100)
    parser.add_argument("--a3-decay-end-epoch", type=int, default=160)
    parser.add_argument("--a3-rho-base", type=float, default=0.20)
    parser.add_argument("--a3-rho-min", type=float, default=0.02)
    parser.add_argument("--a3-rho-post-freeze", type=float, default=0.0)
    parser.add_argument("--a3-alpha-t-base", type=float, default=0.35)
    parser.add_argument("--a3-alpha-t-min", type=float, default=0.05)
    parser.add_argument("--a3-alpha-t-post-freeze", type=float, default=0.0)
    parser.add_argument("--a3-alpha-pi", type=float, default=0.35)
    parser.add_argument("--mg-f-top20-threshold", type=float, default=0.50)
    parser.add_argument("--mg-f-all-threshold", type=float, default=0.40)
    parser.add_argument("--mg-window-steps", type=int, default=3)
    parser.add_argument("--mg-quantile", type=float, default=0.90)
    parser.add_argument("--mg-min-history-windows", type=int, default=5)
    parser.add_argument("--mg-pending-transition-blend", type=float, default=0.10)
    parser.add_argument("--mg-confirmed-transition-blend", type=float, default=0.0)
    parser.add_argument("--mg-recovery-transition-blend", type=float, default=0.10)
    parser.add_argument("--mg-min-quarantine-steps", type=int, default=2)
    parser.add_argument("--mg-max-quarantine-steps", type=int, default=3)
    parser.add_argument("--mg-recovery-stable-steps", type=int, default=2)
    parser.add_argument("--g5-mode", choices=VALID_G5_MODES, default="off")
    parser.add_argument("--g5-start-epoch", type=int, default=161)
    parser.add_argument("--g5-w-min", type=float, default=0.25)
    parser.add_argument("--g5-eps", type=float, default=1e-12)
    parser.add_argument("--g5-cc-anchor-threshold", type=float, default=0.65)
    parser.add_argument("--g5-cc-anchor-power", type=float, default=2.0)
    parser.add_argument("--g5-cc-shrinkage-mass", type=float, default=50.0)
    parser.add_argument("--g5-cc-max-logit-shift", type=float, default=0.35)
    parser.add_argument("--g5-cc-min-anchor-mass", type=float, default=10.0)
    parser.add_argument("--g5-cc-many-count-threshold", type=float, default=100.0)
    parser.add_argument("--g5-cc-few-count-threshold", type=float, default=20.0)
    parser.add_argument(
        "--v22-stabilized",
        action="store_true",
        help="Enable unified NTC-BCL v2.2 (v2.1 Estimator-only + post-milestone Slow-EMA, Teacher-Reconciled Forward Loss, and Balanced KL Consistency).",
    )
    parser.add_argument(
        "--post-milestone-mode",
        choices=VALID_V22_MODES,
        default="off",
        action=_ExplicitStrAction,
    )
    parser.add_argument("--post-milestone-start-epoch", type=int, default=161)
    parser.add_argument("--post-freeze-ema-decay", type=float, default=0.996)
    parser.add_argument("--v22-beta-max", type=float, default=0.60)
    parser.add_argument("--v22-agreement-power", type=float, default=2.0)
    parser.add_argument("--v22-consistency-weight", type=float, default=0.15)
    parser.add_argument("--v22-consistency-temperature", type=float, default=1.0)
    parser.add_argument(
        "--v22-gate-reliability-mode",
        choices=VALID_GATE_RELIABILITY_MODES,
        default="off",
    )
    parser.add_argument("--v22-conf-threshold", type=float, default=0.50)
    parser.add_argument("--v22-unstable-multiplier", type=float, default=0.25)
    parser.add_argument("--v22-support-tau", type=float, default=4.0)
    parser.add_argument("--v22-support-floor", type=float, default=0.25)
    parser.add_argument(
        "--v22-support-scope",
        choices=("both", "fc_only", "kl_only"),
        default="both",
        help="Route R2 class-support scaling to both paths, FC-only, or KL-only.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume branch experiments (--skip-test required).",
    )
    args = parser.parse_args(argv)
    if args.v22_support_scope != "both" and args.v22_gate_reliability_mode != "r2":
        raise ValueError("--v22-support-scope fc_only/kl_only requires --v22-gate-reliability-mode r2")
    if (
        args.v22_support_scope != "both"
        and not args.v22_stabilized
        and args.post_milestone_mode != "reconciled_cons"
    ):
        raise ValueError(
            "--v22-support-scope fc_only/kl_only requires an active post-milestone mode "
            "(--v22-stabilized or --post-milestone-mode reconciled_cons)"
        )
    if args.resume_checkpoint is not None and not args.skip_test:
        raise ValueError("--resume-checkpoint requires --skip-test (official TEST requires full 200-epoch pass)")
    if args.v22_stabilized:
        if args.legacy_v2_em:
            raise ValueError("--legacy-v2-em and --v22-stabilized are mutually exclusive")
        if (
            getattr(args, "_post_milestone_mode_explicit", False)
            and args.post_milestone_mode != "reconciled_cons"
        ):
            raise ValueError("--v22-stabilized requires --post-milestone-mode reconciled_cons")
        args.estimator_only = True
        args.post_milestone_mode = "reconciled_cons"
    if args.legacy_v2_em:
        if args.estimator_only:
            raise ValueError("--legacy-v2-em and --estimator-only are mutually exclusive")
        if args.post_milestone_mode != "off":
            raise ValueError("--legacy-v2-em requires --post-milestone-mode off")
        if args.g5_mode != "off":
            raise ValueError("--legacy-v2-em requires --g5-mode off")
        if args.module_a_mode != "none":
            raise ValueError("--legacy-v2-em requires --module-a-mode none")
        if getattr(args, "_prior_calibration_transition_source_explicit", False):
            raise ValueError(
                "--legacy-v2-em forbids passing --prior-calibration-transition-source"
            )
        if not math.isclose(float(args.transition_blend), 0.35, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("--legacy-v2-em requires --transition-blend 0.35")
        args.module_a_mode = "none"
    if args.estimator_only:
        if args.g5_mode != "off":
            raise ValueError("Estimator-only mode forbids enabling G5 (--g5-mode must be off)")
        if (
            getattr(args, "_module_a_mode_explicit", False)
            and args.module_a_mode != "a3_soft_nojs_continuous"
        ):
            raise ValueError(
                "Estimator-only mode requires --module-a-mode a3_soft_nojs_continuous"
            )
        if (
            getattr(args, "_prior_calibration_transition_source_explicit", False)
            and args.prior_calibration_transition_source != "raw"
        ):
            raise ValueError("Estimator-only mode requires --prior-calibration-transition-source raw")
        args.module_a_mode = "a3_soft_nojs_continuous"
        args.prior_calibration_transition_source = "raw"
        if not getattr(args, "_prior_min_count_explicit", False):
            args.prior_min_count = 5.0
    if args.module_a_mode == "a3_soft_nojs_continuous" and args.g5_mode != "off":
        raise ValueError("A3_soft_noJS_continuous Estimator-only mode requires --g5-mode off")
    if args.post_milestone_mode != "off" and args.g5_mode != "off":
        raise ValueError("v2.2 post-milestone mode requires --g5-mode off")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.finalize_saved:
        finalize_saved_run(args)
    else:
        train_v2(args)


if __name__ == "__main__":
    main()
