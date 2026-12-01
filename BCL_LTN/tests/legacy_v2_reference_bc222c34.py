"""Frozen legacy NTC-BCL v2 EM reference verbatim from commit bc222c341463b6aaf98fe039adb98527c76cbcb8.

# Source commit: bc222c341463b6aaf98fe039adb98527c76cbcb8
# Purpose: Test-only independent oracle for legacy EM equivalence (no imports from ntc_bcl_v2_losses.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from BCL_LTN.noise_transition_estimator import (
    _global_template,
    _normalize_rows,
    _validate_inputs,
)

SOURCE_COMMIT = "bc222c341463b6aaf98fe039adb98527c76cbcb8"


@dataclass
class AnchoredTransitionEstimate:
    """Outputs of one online anchored-T + regularized-prior EM update (bc222c34)."""

    transition: torch.Tensor
    clean_prior: torch.Tensor
    posterior_clean: torch.Tensor
    anchor_support: torch.Tensor
    effective_support: torch.Tensor
    global_diagonal_retention: torch.Tensor
    global_support_class_ids: torch.Tensor
    estimated_noise_rate: float
    iterations: int
    converged: bool
    final_delta: float


@torch.no_grad()
def estimate_anchored_transition_and_prior(
    teacher_probabilities: torch.Tensor,
    observed_labels: torch.Tensor,
    *,
    confidence_power: float = 2.0,
    shrinkage_mass: float = 10.0,
    high_support_fraction: float = 0.35,
    min_high_support_classes: int = 5,
    prior_pseudocount: float = 1.0,
    max_iter: int = 200,
    tolerance: float = 1e-6,
    initial_prior: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> AnchoredTransitionEstimate:
    """Verbatim bc222c34 visual-confidence anchored T + regularized prior EM."""
    probs, observed = _validate_inputs(
        teacher_probabilities.detach().to(torch.float64), observed_labels
    )
    scalar_values = (
        confidence_power,
        shrinkage_mass,
        high_support_fraction,
        prior_pseudocount,
        tolerance,
        eps,
    )
    if not all(math.isfinite(float(v)) for v in scalar_values):
        raise ValueError("Estimator hyperparameters must be finite")
    if confidence_power < 0 or shrinkage_mass < 0 or prior_pseudocount < 0:
        raise ValueError(
            "confidence_power, shrinkage_mass and prior_pseudocount must be non-negative"
        )
    if not 0.0 < high_support_fraction <= 1.0:
        raise ValueError("high_support_fraction must be in (0, 1]")
    if min_high_support_classes < 1 or max_iter < 1 or tolerance <= 0 or eps <= 0:
        raise ValueError(
            "min_high_support_classes, max_iter, tolerance and eps must be positive"
        )

    n, k = probs.shape
    dtype, device = probs.dtype, probs.device

    max_prob = probs.max(dim=1).values
    visual_reliability = ((max_prob - 1.0 / k) / (1.0 - 1.0 / k)).clamp_min(0.0)
    if float(confidence_power) > 0.0:
        sample_weights = visual_reliability.pow(float(confidence_power))
        if float(sample_weights.sum().item()) <= eps:
            sample_weights = torch.ones(n, dtype=dtype, device=device)
    else:
        sample_weights = torch.ones(n, dtype=dtype, device=device)

    anchor_weights = probs * sample_weights.unsqueeze(1)
    observed_one_hot = F.one_hot(observed, k).to(dtype=dtype)
    anchor_counts = anchor_weights.T @ observed_one_hot
    anchor_support = anchor_weights.sum(0)

    template, global_diagonal, high_ids = _global_template(
        anchor_counts,
        anchor_support,
        high_support_fraction=high_support_fraction,
        min_high_support_classes=min_high_support_classes,
        eps=eps,
    )
    empirical = _normalize_rows(anchor_counts, eps=eps)
    shrink = anchor_support / (anchor_support + float(shrinkage_mass)).clamp_min(eps)
    transition = _normalize_rows(
        shrink.unsqueeze(1) * empirical + (1.0 - shrink).unsqueeze(1) * template,
        eps=eps,
    )

    if initial_prior is None:
        prior = torch.full((k,), 1.0 / k, dtype=dtype, device=device)
    else:
        prior = torch.as_tensor(initial_prior, dtype=dtype, device=device).detach().clone()
        if (
            prior.shape != (k,)
            or not bool(torch.isfinite(prior).all())
            or bool((prior <= 0).any())
            or bool(prior.sum() <= 0)
        ):
            raise ValueError("initial_prior must be a finite positive [K] vector")
        prior = prior / prior.sum()

    likelihood = transition[:, observed].T
    converged = False
    final_delta = float("inf")
    actual_iterations = 0
    for iteration in range(1, int(max_iter) + 1):
        previous_prior = prior.clone()
        joint = probs * prior.unsqueeze(0) * likelihood
        mass = joint.sum(dim=1, keepdim=True)
        if bool((mass <= eps).any()):
            raise RuntimeError("Anchored EM E-step posterior has zero mass")
        posterior = joint / mass

        prior = posterior.sum(dim=0) + float(prior_pseudocount)
        prior = prior.clamp_min(eps)
        prior = prior / prior.sum()

        final_delta = float((prior - previous_prior).abs().max().item())
        actual_iterations = iteration
        if final_delta <= float(tolerance):
            converged = True
            break

    joint = probs * prior.unsqueeze(0) * likelihood
    mass = joint.sum(dim=1, keepdim=True)
    if bool((mass <= eps).any()):
        raise RuntimeError("Anchored EM final posterior has zero mass")
    posterior = joint / mass
    effective_support = posterior.sum(dim=0)
    est_noise = float(1.0 - (prior * transition.diag()).sum().item())

    return AnchoredTransitionEstimate(
        transition=transition,
        clean_prior=prior,
        posterior_clean=posterior,
        anchor_support=anchor_support,
        effective_support=effective_support,
        global_diagonal_retention=global_diagonal,
        global_support_class_ids=high_ids,
        estimated_noise_rate=est_noise,
        iterations=actual_iterations,
        converged=converged,
        final_delta=final_delta,
    )


@torch.no_grad()
def blend_transition_and_prior(
    current_prior: torch.Tensor,
    current_transition: torch.Tensor,
    target_prior: torch.Tensor,
    target_transition: torch.Tensor,
    *,
    blend_alpha: float = 0.35,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Verbatim bc222c34 convex EM smoothing toward newest estimate."""
    if not math.isfinite(blend_alpha) or not 0.0 < blend_alpha <= 1.0:
        raise ValueError("blend_alpha must be in (0, 1]")
    alpha = float(blend_alpha)
    cur_pi = torch.as_tensor(current_prior, dtype=torch.float64)
    tgt_pi = torch.as_tensor(target_prior, dtype=torch.float64, device=cur_pi.device)
    cur_t = torch.as_tensor(current_transition, dtype=torch.float64, device=cur_pi.device)
    tgt_t = torch.as_tensor(target_transition, dtype=torch.float64, device=cur_pi.device)

    if cur_pi.ndim != 1 or tgt_pi.shape != cur_pi.shape:
        raise ValueError("Prior vectors must be matching 1-D tensors")
    k = cur_pi.numel()
    if cur_t.shape != (k, k) or tgt_t.shape != (k, k):
        raise ValueError("Transition matrices must have matching [K, K] shapes")

    cur_pi = cur_pi / cur_pi.sum().clamp_min(eps)
    tgt_pi = tgt_pi / tgt_pi.sum().clamp_min(eps)
    cur_t = _normalize_rows(cur_t, eps=eps)
    tgt_t = _normalize_rows(tgt_t, eps=eps)

    new_pi = ((1.0 - alpha) * cur_pi + alpha * tgt_pi).clamp_min(eps)
    new_pi = new_pi / new_pi.sum()
    new_t = _normalize_rows((1.0 - alpha) * cur_t + alpha * tgt_t, eps=eps)
    return new_pi, new_t
