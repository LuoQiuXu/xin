"""NTC-BCL v2.2 post-milestone anti-memorization and v2.3 gate reliability.

This module leaves the audited v2.1 Estimator-only online EM pipeline
(PiW-EstT + Hellinger B2 + Safe Floor + A3_soft_noJS_continuous) untouched and
protects the low-LR post-milestone phase (epochs > 160, after blended T freezes
and LR drops 10x) against wrong-label memorization without distorting clean
training samples:

1. Slow-EMA Teacher Stabilization: increases EMA momentum decay (default 0.996)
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
3. Optional v2.3 Causal Gate Reliability Scaling:
   - R1 ("r1"): beta_i^{R1} = beta_i * r_conf_i * r_stable_i, where
       r_conf_i = clip(p_max_i / conf_threshold, 0, 1)
       r_stable_i = 1 if argmax p_{t-1}(x_i) == argmax p_t(x_i) else unstable_multiplier
     using strictly past (t-1 < t < current_epoch) EMA eval caches.
   - R2 ("r2"): by default, the same r_support(y_obs_i) multiplier scales
     both the reconciled forward-target beta and the balanced KL consistency
     gate, where r_support(c) = clip(anchor_support_t[c] / support_tau,
     support_floor, 1), using purely non-oracle training-time EM anchor support.
   - R3 support_scope ("both" | "fc_only" | "kl_only") isolates whether R2's
     class-support multiplier acts on the forward-target path, the KL path, or
     both; the default "both" preserves the exact frozen R2 behavior.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from BCL_LTN.ntc_bcl_v2_losses import EstimatedTransitionForwardCorrection

VALID_V22_MODES = ("off", "reconciled_cons")
VALID_GATE_RELIABILITY_MODES = ("off", "r1", "r2")
VALID_SUPPORT_SCOPES = ("both", "fc_only", "kl_only")


def _tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(str(arr.dtype).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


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
    gate_reliability_mode: str = "off"
    conf_threshold: float = 0.50
    unstable_multiplier: float = 0.25
    support_tau: float = 4.0
    support_floor: float = 0.25
    support_scope: str = "both"

    def __post_init__(self) -> None:
        if self.mode not in VALID_V22_MODES:
            raise ValueError(
                f"post_milestone_mode must be one of {VALID_V22_MODES}, got {self.mode!r}"
            )
        if self.gate_reliability_mode not in VALID_GATE_RELIABILITY_MODES:
            raise ValueError(
                f"gate_reliability_mode must be one of {VALID_GATE_RELIABILITY_MODES}, "
                f"got {self.gate_reliability_mode!r}"
            )
        if self.support_scope not in VALID_SUPPORT_SCOPES:
            raise ValueError(
                f"support_scope must be one of {VALID_SUPPORT_SCOPES}, got {self.support_scope!r}"
            )
        if self.support_scope != "both" and self.gate_reliability_mode != "r2":
            raise ValueError(
                "support_scope other than 'both' requires gate_reliability_mode='r2'"
            )
        if self.support_scope != "both" and self.mode != "reconciled_cons":
            raise ValueError(
                "support_scope other than 'both' requires mode='reconciled_cons'"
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
        conf_thr = float(self.conf_threshold)
        if not math.isfinite(conf_thr) or conf_thr <= 0.0 or conf_thr > 1.0:
            raise ValueError(
                f"conf_threshold must be finite in (0, 1], got {self.conf_threshold}"
            )
        unstab = float(self.unstable_multiplier)
        if not math.isfinite(unstab) or not 0.0 <= unstab <= 1.0:
            raise ValueError(
                f"unstable_multiplier must be finite in [0, 1], got {self.unstable_multiplier}"
            )
        sup_tau = float(self.support_tau)
        if not math.isfinite(sup_tau) or sup_tau <= 0.0:
            raise ValueError(f"support_tau must be finite and positive, got {self.support_tau}")
        sup_floor = float(self.support_floor)
        if not math.isfinite(sup_floor) or not 0.0 <= sup_floor <= 1.0:
            raise ValueError(f"support_floor must be finite in [0, 1], got {self.support_floor}")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def is_active_for_epoch(self, epoch: int) -> bool:
        return self.enabled and int(epoch) >= int(self.start_epoch)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "mode": self.mode,
            "start_epoch": int(self.start_epoch),
            "post_freeze_ema_decay": float(self.post_freeze_ema_decay),
            "beta_max": float(self.beta_max),
            "agreement_power": float(self.agreement_power),
            "consistency_weight": float(self.consistency_weight),
            "consistency_temperature": float(self.consistency_temperature),
            "gate_reliability_mode": self.gate_reliability_mode,
        }
        if self.support_scope != "both":
            out["support_scope"] = self.support_scope
        if self.gate_reliability_mode != "off":
            out.update({
                "conf_threshold": float(self.conf_threshold),
                "unstable_multiplier": float(self.unstable_multiplier),
                "support_tau": float(self.support_tau),
                "support_floor": float(self.support_floor),
            })
        return out


class EvalTeacherProbabilityCache:
    """Verified, strictly causal source_index -> position cache of EMA train probabilities."""

    def __init__(self, source_indices, observed_labels: torch.Tensor):
        idx_t = torch.as_tensor(source_indices, dtype=torch.long).detach().cpu()
        obs_t = observed_labels.detach().cpu().to(torch.long)
        if idx_t.ndim != 1 or idx_t.numel() == 0 or obs_t.shape != idx_t.shape:
            raise ValueError("source_indices and observed_labels must have matching 1-D shapes")
        if bool(torch.any(idx_t < 0)) or torch.unique(idx_t).numel() != idx_t.numel():
            raise ValueError("source_indices must contain unique non-negative integers")

        self.dataset_indices = idx_t.clone()
        self.expected_observed = obs_t.clone()
        self.indices_sha256 = _tensor_sha256(self.dataset_indices)
        self.observed_sha256 = _tensor_sha256(self.expected_observed)
        self.num_samples = int(idx_t.numel())
        self.max_source_index = int(idx_t.max().item())

        lut = torch.full((self.max_source_index + 1,), -1, dtype=torch.long)
        lut[idx_t] = torch.arange(self.num_samples, dtype=torch.long)
        self.source_to_pos = lut

        self.eval_probs: Optional[torch.Tensor] = None
        self.last_updated_epoch: Optional[int] = None
        self.eval_probs_sha256: Optional[str] = None

        self.prev_eval_probs: Optional[torch.Tensor] = None
        self.prev_updated_epoch: Optional[int] = None
        self.prev_probs_sha256: Optional[str] = None

        self.anchor_support: Optional[torch.Tensor] = None
        self.anchor_support_epoch: Optional[int] = None
        self.anchor_support_sha256: Optional[str] = None

        self.update_audit_log: List[Dict[str, object]] = []
        self.epoch_lookup_audit_log: List[Dict[str, object]] = []
        self._recorded_query_epochs: set[int] = set()

    @property
    def is_initialized(self) -> bool:
        return self.eval_probs is not None

    @property
    def has_stability_history(self) -> bool:
        return (
            self.eval_probs is not None
            and self.prev_eval_probs is not None
            and self.last_updated_epoch is not None
            and self.prev_updated_epoch is not None
            and self.prev_updated_epoch < self.last_updated_epoch
        )

    @torch.no_grad()
    def update(
        self,
        *,
        epoch: int,
        teacher_probs: torch.Tensor,
        anchor_support: Optional[torch.Tensor] = None,
    ) -> None:
        ep = int(epoch)
        if self.last_updated_epoch is not None and ep <= self.last_updated_epoch:
            raise RuntimeError(
                f"EvalTeacherProbabilityCache update epoch must strictly increase: "
                f"got epoch={ep} after last_updated_epoch={self.last_updated_epoch}"
            )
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
        norm_probs = (probs / row_sums).contiguous()

        if anchor_support is not None:
            anc = anchor_support.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if anc.shape != (norm_probs.shape[1],) or not bool(torch.isfinite(anc).all()):
                raise ValueError(
                    f"anchor_support must be finite with shape ({norm_probs.shape[1]},), got {tuple(anc.shape)}"
                )
            if bool(torch.any(anc < 0.0)):
                raise ValueError("anchor_support must be non-negative")
            self.anchor_support = anc
            self.anchor_support_epoch = ep
            self.anchor_support_sha256 = _tensor_sha256(anc)

        if self.eval_probs is not None:
            self.prev_eval_probs = self.eval_probs
            self.prev_updated_epoch = self.last_updated_epoch
            self.prev_probs_sha256 = self.eval_probs_sha256

        self.eval_probs = norm_probs
        self.last_updated_epoch = ep
        self.eval_probs_sha256 = _tensor_sha256(norm_probs)

        self.update_audit_log.append({
            "epoch": ep,
            "probs_sha256": self.eval_probs_sha256,
            "prev_epoch": self.prev_updated_epoch,
            "prev_probs_sha256": self.prev_probs_sha256,
            "anchor_support_epoch": self.anchor_support_epoch,
            "anchor_support_sha256": self.anchor_support_sha256,
        })

    def _resolve_positions(
        self, batch_source_indices: torch.Tensor, batch_observed: torch.Tensor
    ) -> torch.Tensor:
        if self.eval_probs is None or self.last_updated_epoch is None:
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
        return pos

    @torch.no_grad()
    def lookup_batch(
        self,
        batch_source_indices: torch.Tensor,
        batch_observed: torch.Tensor,
        *,
        current_epoch: Optional[int] = None,
    ) -> torch.Tensor:
        if current_epoch is not None:
            if self.last_updated_epoch is None or int(current_epoch) <= self.last_updated_epoch:
                raise RuntimeError(
                    f"Causal violation: query epoch={current_epoch} requires strictly earlier "
                    f"cache epoch (got last_updated_epoch={self.last_updated_epoch})"
                )
        pos = self._resolve_positions(batch_source_indices, batch_observed)
        assert self.eval_probs is not None
        return self.eval_probs[pos].detach().clone()

    @torch.no_grad()
    def lookup_batch_with_reliability(
        self,
        batch_source_indices: torch.Tensor,
        batch_observed: torch.Tensor,
        *,
        current_epoch: int,
        require_causal_history: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Look up cached eval probs along with strictly past temporal stability & support."""
        ep = int(current_epoch)
        if self.last_updated_epoch is None or ep <= self.last_updated_epoch:
            raise RuntimeError(
                f"Causal violation in gate lookup: current_epoch={ep} must exceed "
                f"last_updated_epoch={self.last_updated_epoch}"
            )
        if require_causal_history and not self.has_stability_history:
            raise RuntimeError(
                f"Missing strictly past stability cache for current_epoch={ep}: "
                f"prev_updated_epoch={self.prev_updated_epoch}, last_updated_epoch={self.last_updated_epoch}"
            )
        pos = self._resolve_positions(batch_source_indices, batch_observed)
        assert self.eval_probs is not None
        cur_probs = self.eval_probs[pos].detach().clone()

        stable_mask: Optional[torch.Tensor] = None
        if self.prev_eval_probs is not None:
            if self.prev_updated_epoch is None or self.prev_updated_epoch >= self.last_updated_epoch:
                raise RuntimeError(
                    f"Causal history order broken: prev={self.prev_updated_epoch} >= cur={self.last_updated_epoch}"
                )
            prev_pred = self.prev_eval_probs[pos].argmax(dim=1)
            cur_pred = cur_probs.argmax(dim=1)
            stable_mask = (prev_pred == cur_pred).detach().clone()

        anchor_vec = self.anchor_support.detach().clone() if self.anchor_support is not None else None
        if ep not in self._recorded_query_epochs:
            self._recorded_query_epochs.add(ep)
            self.epoch_lookup_audit_log.append({
                "query_epoch": ep,
                "used_cur_epoch": self.last_updated_epoch,
                "used_cur_sha256": self.eval_probs_sha256,
                "used_prev_epoch": self.prev_updated_epoch,
                "used_prev_sha256": self.prev_probs_sha256,
                "used_anchor_epoch": self.anchor_support_epoch,
                "used_anchor_sha256": self.anchor_support_sha256,
                "strictly_causal": bool(
                    self.last_updated_epoch < ep
                    and (self.prev_updated_epoch is None or self.prev_updated_epoch < self.last_updated_epoch)
                ),
            })
        return cur_probs, stable_mask, anchor_vec

    def export_leakage_audit(self) -> Dict[str, object]:
        """Return full causal verification record across all updates and training epochs."""
        all_causal = all(
            bool(row["strictly_causal"])
            and int(row["used_cur_epoch"]) < int(row["query_epoch"])
            and (
                row["used_prev_epoch"] is None
                or int(row["used_prev_epoch"]) < int(row["used_cur_epoch"])
            )
            for row in self.epoch_lookup_audit_log
        )
        return {
            "num_samples": self.num_samples,
            "indices_sha256": self.indices_sha256,
            "observed_sha256": self.observed_sha256,
            "uses_oracle_truth": False,
            "all_lookups_strictly_causal": all_causal,
            "num_updates": len(self.update_audit_log),
            "num_active_epochs_audited": len(self.epoch_lookup_audit_log),
            "updates": list(self.update_audit_log),
            "epoch_lookups": list(self.epoch_lookup_audit_log),
        }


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
        gate_reliability_mode=str(getattr(args, "v22_gate_reliability_mode", "off")),
        conf_threshold=float(getattr(args, "v22_conf_threshold", 0.50)),
        unstable_multiplier=float(getattr(args, "v22_unstable_multiplier", 0.25)),
        support_tau=float(getattr(args, "v22_support_tau", 4.0)),
        support_floor=float(getattr(args, "v22_support_floor", 0.25)),
        support_scope=str(getattr(args, "v22_support_scope", "both")),
    )


def compute_reconciled_forward_and_consistency(
    v1_logits: torch.Tensor,
    teacher_bal_probs: torch.Tensor,
    observed: torch.Tensor,
    correction: EstimatedTransitionForwardCorrection,
    cfg: PostMilestoneAntiMemConfig,
    *,
    sample_stable_mask: Optional[torch.Tensor] = None,
    class_anchor_support: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute reconciled FC targets and teacher-to-student balanced KL consistency.

    support_scope routes the R2 class-support multiplier independently:
    both preserves the frozen shared gate, fc_only applies support only to the
    reconciled forward-target mixture, and kl_only applies it only to the
    teacher-to-student KL consistency path. The KL direction is
    KL(teacher_bal_tau || student_bal_tau).

    When cfg.beta_max == 0 and cfg.consistency_weight == 0, lc_loss reduces to
    standard EstimatedTransitionForwardCorrection(v1_logits, observed).
    When cfg.gate_reliability_mode == "off" and support_scope is both,
    behavior matches frozen v2.2 exactly.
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
        raw_beta = float(cfg.beta_max) * contradiction_gate

        rel_mode = str(cfg.gate_reliability_mode)
        if rel_mode == "off":
            r_conf = torch.ones_like(contradiction_gate)
            r_stable = torch.ones_like(contradiction_gate)
            r_support = torch.ones_like(contradiction_gate)
            effective_gate = contradiction_gate
            stable_frac = 1.0
        else:
            if sample_stable_mask is None:
                raise ValueError(
                    f"gate_reliability_mode={rel_mode!r} requires sample_stable_mask"
                )
            stab_b = sample_stable_mask.to(device=v1_logits.device, dtype=torch.bool)
            if stab_b.shape != (batch_size,):
                raise ValueError(
                    f"sample_stable_mask must have shape [{batch_size}], got {tuple(stab_b.shape)}"
                )
            r_conf = (teacher_bal_max / float(cfg.conf_threshold)).clamp(0.0, 1.0)
            r_stable = torch.where(
                stab_b,
                torch.ones_like(r_conf),
                torch.full_like(r_conf, float(cfg.unstable_multiplier)),
            )
            stable_frac = float(stab_b.float().mean().item())
            if rel_mode == "r2":
                if class_anchor_support is None:
                    raise ValueError("gate_reliability_mode='r2' requires class_anchor_support")
                anc = class_anchor_support.to(device=v1_logits.device, dtype=v1_logits.dtype)
                if anc.shape != (num_classes,):
                    raise ValueError(
                        f"class_anchor_support must have shape ({num_classes},), got {tuple(anc.shape)}"
                    )
                obs_support = anc[targets]
                r_support = (obs_support / float(cfg.support_tau)).clamp(
                    float(cfg.support_floor), 1.0
                )
            else:
                r_support = torch.ones_like(r_conf)
            effective_gate = contradiction_gate * r_conf * r_stable * r_support

        # Preserve the exact legacy R2 multiplication path for the default
        # both scope. Independent scopes are permitted only for R2.
        if cfg.support_scope == "both":
            fc_gate = effective_gate
            cons_gate = effective_gate
        else:
            base_gate = contradiction_gate * r_conf * r_stable
            if cfg.support_scope == "fc_only":
                fc_gate = base_gate * r_support
                cons_gate = base_gate
            else:  # validated kl_only
                fc_gate = base_gate
                cons_gate = base_gate * r_support

        beta = float(cfg.beta_max) * fc_gate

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
    cons_loss = (cons_gate * per_sample_kl).mean() * (tau * tau)

    if not bool(torch.isfinite(lc_loss)) or not bool(torch.isfinite(cons_loss)):
        raise RuntimeError("Non-finite v22 reconciled forward or consistency loss")

    diag = {
        "loss_cons": float(cons_loss.detach().item()),
        "v22_s_ratio_mean": float(s_ratio.mean().item()),
        "v22_raw_beta_mean": float(raw_beta.mean().item()),
        "v22_beta_mean": float(beta.mean().item()),
        "v22_agree_fraction": agree_fraction,
        "v22_rel_conf_mean": float(r_conf.mean().item()),
        "v22_rel_stable_mean": float(r_stable.mean().item()),
        "v22_rel_support_mean": float(r_support.mean().item()),
        "v22_stable_fraction": stable_frac,
    }
    if cfg.support_scope != "both":
        ones = torch.ones_like(r_support)
        fc_rel_support = r_support if cfg.support_scope == "fc_only" else ones
        cons_rel_support = r_support if cfg.support_scope == "kl_only" else ones
        diag.update({
            "v22_fc_rel_support_mean": float(fc_rel_support.mean().item()),
            "v22_cons_rel_support_mean": float(cons_rel_support.mean().item()),
            "v22_fc_gate_mean": float(fc_gate.mean().item()),
            "v22_cons_gate_mean": float(cons_gate.mean().item()),
        })
    return lc_loss, cons_loss, diag
