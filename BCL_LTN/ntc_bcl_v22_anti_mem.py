"""NTC-BCL v2.2 post-milestone anti-memorization and classifier stabilization.

This module leaves the audited v2.1 Estimator-only online EM pipeline
(PiW-EstT + Hellinger B2 + Safe Floor + A3_soft_noJS_continuous) untouched and
protects the low-LR post-milestone phase (epochs > 160, after blended T freezes
and LR drops 10x) against wrong-label memorization without distorting clean
training samples:

1. Slow-EMA Teacher Stabilization: increases EMA momentum decay (default 0.998)
   once LR drops so Soft-BCL targets q track steady clean progress without
   chasing rapid per-sample memorization spikes.
2. Deterministic Eval-Teacher Disagreement Gating + Reconciled Forward Loss:
   reuses the clean deterministic EMA probabilities (already computed every
   EM update on non-Cutout/non-SimCLR eval views) via a verified index cache,
   computes a prior-balanced visual consensus ratio
       s_i = p_eval_bal(y_obs_i | x_i) / max_c p_eval_bal(c | x_i)
   and convex contradiction gate
       g_i = (1 - s_i) ** agreement_power,   beta_i = beta_max * g_i.
   Agreed clean samples (s_i = 1, g_i = 0) retain 100% standard Forward
   Correction with zero consistency drag; visually contradicted outliers shift
   toward the eval-teacher observed-space predictive distribution
   (T_hat.T @ p_clean^eval) paired with outlier-gated balanced KL consistency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from BCL_LTN.ntc_bcl_v2_losses import EstimatedTransitionForwardCorrection

VALID_V22_MODES = ("off", "reconciled_cons")


@dataclass(frozen=True)
class PostMilestoneAntiMemConfig:
    """Configuration for post-milestone classifier and Soft-BCL stabilization."""

    mode: str = "off"
    start_epoch: int = 161
    post_freeze_ema_decay: float = 0.996
    beta_max: float = 0.60
    agreement_power: float = 2.0
    consistency_weight: float = 0.15
    consistency_temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_V22_MODES:
            raise ValueError(
                f"post_milestone_mode must be one of {VALID_V22_MODES}, got {self.mode!r}"
            )
        if int(self.start_epoch) < 1:
            raise ValueError(f"post_milestone_start_epoch must be >= 1, got {self.start_epoch}")
        decay = float(self.post_freeze_ema_decay)
        if not math.isfinite(decay) or not 0.0 <= decay < 1.0:
            raise ValueError(
                f"post_freeze_ema_decay must be finite in [0, 1), got {self.post_freeze_ema_decay}"
            )
        beta = float(self.beta_max)
        if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
            raise ValueError(f"v22_beta_max must be finite in [0, 1], got {self.beta_max}")
        power = float(self.agreement_power)
        if not math.isfinite(power) or power <= 0.0:
            raise ValueError(
                f"v22_agreement_power must be finite and positive, got {self.agreement_power}"
            )
        cons_w = float(self.consistency_weight)
        if not math.isfinite(cons_w) or cons_w < 0.0:
            raise ValueError(
                f"v22_consistency_weight must be finite and non-negative, got {self.consistency_weight}"
            )
        cons_t = float(self.consistency_temperature)
        if not math.isfinite(cons_t) or cons_t <= 0.0:
            raise ValueError(
                f"v22_consistency_temperature must be finite and positive, got {self.consistency_temperature}"
            )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def is_active_for_epoch(self, epoch: int) -> bool:
        return self.enabled and int(epoch) >= int(self.start_epoch)

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "start_epoch": int(self.start_epoch),
            "post_freeze_ema_decay": float(self.post_freeze_ema_decay),
            "beta_max": float(self.beta_max),
            "agreement_power": float(self.agreement_power),
            "consistency_weight": float(self.consistency_weight),
            "consistency_temperature": float(self.consistency_temperature),
        }


class EvalTeacherProbabilityCache:
    """Verified source_index -> position cache of deterministic EMA train probabilities."""

    def __init__(self, source_indices, observed_labels: torch.Tensor):
        idx_t = torch.as_tensor(source_indices, dtype=torch.long).detach().cpu()
        obs_t = observed_labels.detach().cpu().to(torch.long)
        if idx_t.ndim != 1 or idx_t.numel() == 0 or obs_t.shape != idx_t.shape:
            raise ValueError("source_indices and observed_labels must have matching 1-D shapes")
        if bool(torch.any(idx_t < 0)) or torch.unique(idx_t).numel() != idx_t.numel():
            raise ValueError("source_indices must contain unique non-negative integers")

        self.dataset_indices = idx_t.clone()
        self.expected_observed = obs_t.clone()
        self.num_samples = int(idx_t.numel())
        self.max_source_index = int(idx_t.max().item())

        lut = torch.full((self.max_source_index + 1,), -1, dtype=torch.long)
        lut[idx_t] = torch.arange(self.num_samples, dtype=torch.long)
        self.source_to_pos = lut

        self.eval_probs: Optional[torch.Tensor] = None
        self.last_updated_epoch: Optional[int] = None

    @property
    def is_initialized(self) -> bool:
        return self.eval_probs is not None

    @torch.no_grad()
    def update(self, *, epoch: int, teacher_probs: torch.Tensor) -> None:
        probs = teacher_probs.detach().to(device="cpu", dtype=torch.float32)
        if probs.ndim != 2 or probs.shape[0] != self.num_samples or probs.shape[1] < 2:
            raise ValueError(
                f"teacher_probs must have shape [{self.num_samples}, K>=2], got {tuple(probs.shape)}"
            )
        if not bool(torch.isfinite(probs).all()) or bool(torch.any(probs < 0.0)):
            raise ValueError("teacher_probs must be finite and non-negative")
        row_sums = probs.sum(dim=1, keepdim=True)
        if bool(torch.any(row_sums <= 0.0)):
            raise ValueError("teacher_probs rows must have positive sum")
        self.eval_probs = probs / row_sums
        self.last_updated_epoch = int(epoch)

    @torch.no_grad()
    def lookup_batch(
        self,
        batch_source_indices: torch.Tensor,
        batch_observed: torch.Tensor,
    ) -> torch.Tensor:
        if self.eval_probs is None:
            raise RuntimeError("EvalTeacherProbabilityCache queried before initialization")
        src = batch_source_indices.detach().cpu().to(torch.long)
        obs = batch_observed.detach().cpu().to(torch.long)
        if src.ndim != 1 or obs.shape != src.shape:
            raise ValueError("Batch source indices and observed labels must share shape [B]")
        if bool(torch.any((src < 0) | (src > self.max_source_index))):
            raise RuntimeError("Batch source index out of valid dataset range")
        pos = self.source_to_pos[src]
        if bool(torch.any(pos < 0)):
            raise RuntimeError("Batch source index missing from training split LUT")
        if not torch.equal(self.expected_observed[pos], obs):
            raise RuntimeError("v22 source_index->position lookup failed observed label parity check")
        return self.eval_probs[pos].detach().clone()


def build_v22_config(args) -> PostMilestoneAntiMemConfig:
    """Build validated PostMilestoneAntiMemConfig from CLI/mock args."""
    return PostMilestoneAntiMemConfig(
        mode=str(getattr(args, "post_milestone_mode", "off")),
        start_epoch=int(getattr(args, "post_milestone_start_epoch", 161)),
        post_freeze_ema_decay=float(getattr(args, "post_freeze_ema_decay", 0.996)),
        beta_max=float(getattr(args, "v22_beta_max", 0.60)),
        agreement_power=float(getattr(args, "v22_agreement_power", 2.0)),
        consistency_weight=float(getattr(args, "v22_consistency_weight", 0.15)),
        consistency_temperature=float(getattr(args, "v22_consistency_temperature", 1.0)),
    )


def compute_reconciled_forward_and_consistency(
    v1_logits: torch.Tensor,
    teacher_bal_probs: torch.Tensor,
    observed: torch.Tensor,
    correction: EstimatedTransitionForwardCorrection,
    cfg: PostMilestoneAntiMemConfig,
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute eval-teacher reconciled forward loss and outlier-gated balanced KL consistency.

    When cfg.beta_max == 0 and cfg.consistency_weight == 0, lc_loss reduces to
    standard EstimatedTransitionForwardCorrection(v1_logits, observed).
    """
    if not cfg.enabled:
        raise ValueError("compute_reconciled_forward_and_consistency requires an active v22 config")
    if v1_logits.ndim != 2 or teacher_bal_probs.shape != v1_logits.shape:
        raise ValueError(
            f"v1_logits and teacher_bal_probs must share [B, K] shape; "
            f"got {tuple(v1_logits.shape)} vs {tuple(teacher_bal_probs.shape)}"
        )
    batch_size, num_classes = v1_logits.shape
    if observed.ndim != 1 or observed.shape[0] != batch_size:
        raise ValueError(f"observed must have shape [{batch_size}], got {tuple(observed.shape)}")
    if not bool(torch.isfinite(v1_logits).all()) or not bool(torch.isfinite(teacher_bal_probs).all()):
        raise ValueError("Inputs passed to v22 loss must be finite")

    teacher_bal = teacher_bal_probs.detach().to(device=v1_logits.device, dtype=v1_logits.dtype)
    if bool(torch.any(teacher_bal < 0.0)):
        raise ValueError("teacher_bal_probs must be non-negative")
    teacher_bal = teacher_bal / teacher_bal.sum(dim=1, keepdim=True).clamp_min(eps)
    targets = observed.to(device=v1_logits.device, dtype=torch.long)

    with torch.no_grad():
        row_idx = torch.arange(batch_size, device=v1_logits.device)
        teacher_bal_obs = teacher_bal[row_idx, targets]
        teacher_bal_max = teacher_bal.max(dim=1).values.clamp_min(eps)
        s_ratio = (teacher_bal_obs / teacher_bal_max).clamp(0.0, 1.0)
        contradiction_gate = (1.0 - s_ratio).clamp_min(0.0).pow(float(cfg.agreement_power))
        beta = float(cfg.beta_max) * contradiction_gate

        teacher_clean_joint = teacher_bal * correction.prior.to(teacher_bal).unsqueeze(0)
        teacher_clean = teacher_clean_joint / teacher_clean_joint.sum(dim=1, keepdim=True).clamp_min(eps)
        teacher_obs_probs = teacher_clean @ correction.transition.to(teacher_bal)
        teacher_obs_probs = teacher_obs_probs / teacher_obs_probs.sum(dim=1, keepdim=True).clamp_min(eps)

        obs_one_hot = F.one_hot(targets, num_classes=num_classes).to(dtype=v1_logits.dtype)
        reconciled_targets = (1.0 - beta.unsqueeze(1)) * obs_one_hot + beta.unsqueeze(1) * teacher_obs_probs
        agree_fraction = float((teacher_bal.argmax(dim=1) == targets).float().mean().item())

    stu_obs_log_probs = correction.observed_log_probabilities(v1_logits)
    lc_loss = -(reconciled_targets * stu_obs_log_probs).sum(dim=1).mean()

    tau = float(cfg.consistency_temperature)
    with torch.no_grad():
        if math.isclose(tau, 1.0, rel_tol=0.0, abs_tol=1e-12):
            teacher_bal_tau = teacher_bal
        else:
            tempered = teacher_bal.clamp_min(eps).pow(1.0 / tau)
            teacher_bal_tau = tempered / tempered.sum(dim=1, keepdim=True).clamp_min(eps)
    stu_bal_log_tau = F.log_softmax(v1_logits / tau, dim=1)
    per_sample_kl = F.kl_div(stu_bal_log_tau, teacher_bal_tau, reduction="none").sum(dim=1)
    cons_loss = (contradiction_gate * per_sample_kl).mean() * (tau * tau)

    if not bool(torch.isfinite(lc_loss)) or not bool(torch.isfinite(cons_loss)):
        raise RuntimeError("Non-finite v22 reconciled forward or consistency loss")

    diag = {
        "loss_cons": float(cons_loss.detach().item()),
        "v22_s_ratio_mean": float(s_ratio.mean().item()),
        "v22_beta_mean": float(beta.mean().item()),
        "v22_agree_fraction": agree_fraction,
    }
    return lc_loss, cons_loss, diag
