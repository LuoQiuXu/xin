"""Module A A3_soft_noJS_continuous temporal estimator stabilization and step telemetry.

Implements the audited v2.1 Estimator-only continuous temporal smoothing and
transition blend schedule finalized as ``A3_soft_noJS_continuous`` on branch
``research/ntc-bcl-v21-estimator-only-integration-20261201`` (a distinct
continuous cosine + post-Ep160 freeze variant rather than a reproduction of the
discrete 4-checkpoint ``task-886`` ``A3_soft`` probe):

1. Probability-level temporal anchor ``p_bar`` on balanced EMA predictions
   ``p_bal = softmax(z_EMA)``:
   - First EM update (``epoch == warmup_epochs``): ``p_bar^(20) = p_bal^(20)``.
   - Subsequent updates (every ``estimate_interval`` epochs):
     ``p_bar^(t) = (1 - rho_t) * p_bar^(t-5) + rho_t * p_bal^(t)``,
     with ``rho_t = 0.20`` for ``20 < t <= 100``, cosine decay
     ``0.20 * [0.1 + 0.9 * (1 + cos(pi * (t - 100) / 60)) / 2]`` for
     ``100 < t <= 160`` (endpoint ``0.02`` at Epoch 160), and ``0.0`` after 160.
2. Independent blending coefficients:
   - Clean prior ``pi`` keeps fixed ``alpha_pi = 0.35``.
   - Transition matrix ``T`` uses ``alpha_T(t) = 0.35`` for ``t <= 100``,
     cosine decay ``0.05 + 0.30 * (1 + cos(pi * (t - 100) / 60)) / 2`` for
     ``100 < t <= 160`` (endpoint ``0.05`` at Epoch 160), and ``0.0`` after 160
     (freezing blended ``T`` consumed by Forward Correction strictly from Epoch 165 onward).
   - Note: after Epoch 160, ``p_bar`` and blended ``T`` remain strictly frozen
     (``blended_transition_frozen=True``), while ``T_raw`` is still recomputed
     from the updated ``pi_ref`` for ``calibrate_clean_prior()`` and tracked
     explicitly via ``raw_transition_frobenius_delta``.
3. ``D_JS`` sample drift weighting, ``g_i`` gating, Kish ESS, and G5 sample
   weights are all strictly OFF.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def _validate_unit_rate(name: str, value: float) -> None:
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be finite and lie in [0, 1], got {value!r}")


def _piecewise_cosine_schedule(
    epoch: int,
    *,
    decay_start_epoch: int,
    decay_end_epoch: int,
    base_value: float,
    min_value: float,
    post_freeze_value: float,
) -> Tuple[float, str]:
    """Evaluate a constant -> cosine-decay -> post-freeze scalar schedule."""
    ep = int(epoch)
    if ep <= int(decay_start_epoch):
        return float(base_value), "constant"
    if ep <= int(decay_end_epoch):
        progress = float(ep - int(decay_start_epoch)) / float(
            int(decay_end_epoch) - int(decay_start_epoch)
        )
        cos_weight = 0.5 * (1.0 + math.cos(math.pi * progress))
        value = float(min_value) + (float(base_value) - float(min_value)) * cos_weight
        return value, "cosine_decay"
    return float(post_freeze_value), "post_freeze"


def _normalize_balanced_probs(p_bal: torch.Tensor, *, eps: float) -> torch.Tensor:
    """Validate finite non-negative row-stochastic [N, K] float64 tensor."""
    if not isinstance(p_bal, torch.Tensor) or p_bal.ndim != 2:
        raise ValueError("p_bal must be a 2-D tensor of shape [N, K]")
    if p_bal.shape[0] == 0 or p_bal.shape[1] < 2:
        raise ValueError("p_bal must have N >= 1 and K >= 2")
    p64 = p_bal.detach().to(device=torch.device("cpu"), dtype=torch.float64)
    if not bool(torch.isfinite(p64).all()) or bool((p64 < -eps).any()):
        raise ValueError("p_bal must be finite and non-negative")
    p64 = p64.clamp_min(0.0)
    row_sums = p64.sum(dim=1, keepdim=True)
    if bool((row_sums <= eps).any()):
        raise ValueError("p_bal rows must have positive probability mass")
    if bool(((row_sums - 1.0).abs() > 1e-3).any()):
        raise ValueError("p_bal rows must sum to approximately 1.0")
    return p64 / row_sums


@dataclass(frozen=True)
class A3SoftNoJSConfig:
    """Hyperparameters for A3_soft_noJS_continuous temporal anchoring and T blend decay."""

    warmup_epochs: int = 20
    decay_start_epoch: int = 100
    decay_end_epoch: int = 160
    base_rho: float = 0.20
    min_rho: float = 0.02
    post_freeze_rho: float = 0.0
    base_alpha_pi: float = 0.35
    base_alpha_t: float = 0.35
    min_alpha_t: float = 0.05
    post_freeze_alpha_t: float = 0.0
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if int(self.warmup_epochs) < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")
        if int(self.warmup_epochs) > int(self.decay_start_epoch):
            raise ValueError(
                f"Require warmup_epochs <= decay_start_epoch, got {self.warmup_epochs} > {self.decay_start_epoch}"
            )
        if int(self.decay_start_epoch) >= int(self.decay_end_epoch):
            raise ValueError(
                f"Require decay_start_epoch < decay_end_epoch, got {self.decay_start_epoch} >= {self.decay_end_epoch}"
            )
        for name in (
            "base_rho",
            "min_rho",
            "post_freeze_rho",
            "base_alpha_pi",
            "base_alpha_t",
            "min_alpha_t",
            "post_freeze_alpha_t",
        ):
            _validate_unit_rate(name, getattr(self, name))
        if float(self.min_rho) > float(self.base_rho):
            raise ValueError("min_rho cannot exceed base_rho")
        if float(self.min_alpha_t) > float(self.base_alpha_t):
            raise ValueError("min_alpha_t cannot exceed base_alpha_t")
        if not math.isfinite(float(self.eps)) or float(self.eps) <= 0.0:
            raise ValueError("eps must be finite and strictly positive")


class A3SoftNoJSController:
    """Stateful single-pass controller for A3_soft_noJS_continuous p_bar, T_raw history, and (alpha_pi, alpha_T)."""

    def __init__(self, config: Optional[A3SoftNoJSConfig] = None) -> None:
        self.config: A3SoftNoJSConfig = config or A3SoftNoJSConfig()
        self._p_bar: Optional[torch.Tensor] = None
        self._prev_raw_transition: Optional[torch.Tensor] = None
        self.last_epoch: Optional[int] = None
        self.step_count: int = 0

    @property
    def initialized(self) -> bool:
        return self._p_bar is not None

    def p_bar_snapshot(self) -> Optional[torch.Tensor]:
        """Return detached float64 CPU copy of current p_bar if initialized."""
        return None if self._p_bar is None else self._p_bar.detach().clone()

    def prev_raw_transition_snapshot(self) -> Optional[torch.Tensor]:
        """Return detached float64 CPU copy of previous T_raw if recorded."""
        return None if self._prev_raw_transition is None else self._prev_raw_transition.detach().clone()

    @torch.no_grad()
    def record_raw_transition(self, raw_transition: torch.Tensor) -> None:
        """Store T_raw from the latest EM step for computing Delta T_raw on the next step."""
        raw_t = raw_transition.detach().to(device=torch.device("cpu"), dtype=torch.float64)
        if raw_t.ndim != 2 or raw_t.shape[0] != raw_t.shape[1] or not bool(torch.isfinite(raw_t).all()):
            raise ValueError("raw_transition must be a finite square [K, K] matrix")
        self._prev_raw_transition = raw_t.clone()

    def p_bar_sha256(self) -> Optional[str]:
        if self._p_bar is None:
            return None
        arr = np.ascontiguousarray(self._p_bar.numpy(), dtype=np.float64)
        return hashlib.sha256(arr.tobytes()).hexdigest()

    def rho_for_epoch(
        self, epoch: int, *, initialized: Optional[bool] = None
    ) -> Tuple[float, str]:
        """Return (rho_t, phase_label) for the given EM update epoch."""
        is_init = self.initialized if initialized is None else bool(initialized)
        if not is_init:
            return 1.0, "init"
        return _piecewise_cosine_schedule(
            int(epoch),
            decay_start_epoch=self.config.decay_start_epoch,
            decay_end_epoch=self.config.decay_end_epoch,
            base_value=self.config.base_rho,
            min_value=self.config.min_rho,
            post_freeze_value=self.config.post_freeze_rho,
        )

    def alpha_t_for_epoch(self, epoch: int) -> Tuple[float, str]:
        """Return (alpha_T(t), phase_label) for the given EM update epoch."""
        return _piecewise_cosine_schedule(
            int(epoch),
            decay_start_epoch=self.config.decay_start_epoch,
            decay_end_epoch=self.config.decay_end_epoch,
            base_value=self.config.base_alpha_t,
            min_value=self.config.min_alpha_t,
            post_freeze_value=self.config.post_freeze_alpha_t,
        )

    def alphas_for_epoch(self, epoch: int) -> Tuple[float, float]:
        """Return (alpha_pi, alpha_T) to apply on this EM update."""
        alpha_t, _ = self.alpha_t_for_epoch(int(epoch))
        return float(self.config.base_alpha_pi), float(alpha_t)

    @torch.no_grad()
    def update_p_bar(
        self, epoch: int, p_bal: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Advance p_bar once for a strictly increasing EM epoch without D_JS."""
        ep = int(epoch)
        if self.last_epoch is not None and ep <= self.last_epoch:
            raise ValueError(
                f"A3_soft_noJS EM epochs must be strictly increasing (anti-duplicate guard): "
                f"got {ep} after {self.last_epoch}"
            )
        p_now = _normalize_balanced_probs(p_bal, eps=self.config.eps)

        if self._p_bar is None:
            if ep < int(self.config.warmup_epochs):
                raise ValueError(
                    f"Initial A3_soft_noJS_continuous EM update epoch {ep} precedes warmup_epochs={self.config.warmup_epochs}"
                )
            p_bar_new = p_now.clone()
            initialized_directly = True
            rho_t, rho_phase = 1.0, "init"
            step_fro = 0.0
            step_max_abs = 0.0
            step_mean_l1 = 0.0
        else:
            if p_now.shape != self._p_bar.shape:
                raise ValueError(
                    f"p_bal shape {tuple(p_now.shape)} does not match initialized p_bar shape {tuple(self._p_bar.shape)}"
                )
            initialized_directly = False
            rho_t, rho_phase = self.rho_for_epoch(ep, initialized=True)
            if rho_t == 0.0:
                p_bar_new = self._p_bar.clone()
                step_fro = 0.0
                step_max_abs = 0.0
                step_mean_l1 = 0.0
            else:
                p_bar_new = (1.0 - float(rho_t)) * self._p_bar + float(rho_t) * p_now
                p_bar_new = p_bar_new / p_bar_new.sum(dim=1, keepdim=True).clamp_min(self.config.eps)
                step_diff = p_bar_new - self._p_bar
                step_fro = float(torch.linalg.norm(step_diff, ord="fro").item())
                step_max_abs = float(step_diff.abs().max().item())
                step_mean_l1 = float(step_diff.abs().sum(dim=1).mean().item())

        vs_p_bal_fro = float(torch.linalg.norm(p_bar_new - p_now, ord="fro").item())
        row_sum_max_err = float((p_bar_new.sum(dim=1) - 1.0).abs().max().item())
        alpha_t, alpha_t_phase = self.alpha_t_for_epoch(ep)
        alpha_pi = float(self.config.base_alpha_pi)

        self._p_bar = p_bar_new
        self.last_epoch = ep
        self.step_count += 1

        diag: Dict[str, object] = {
            "mode": "a3_soft_nojs_continuous",
            "d_js_enabled": False,
            "epoch": ep,
            "step_index": self.step_count,
            "p_bar_initialized_directly": initialized_directly,
            "rho_t_applied": float(rho_t),
            "rho_phase": rho_phase,
            "alpha_pi_scheduled": alpha_pi,
            "alpha_t_scheduled": float(alpha_t),
            "alpha_t_phase": alpha_t_phase,
            "blended_t_scheduled_freeze": bool(alpha_t == 0.0),
            "p_bar_frozen": bool(not initialized_directly and rho_t == 0.0),
            "p_bar_step_fro_delta": step_fro,
            "p_bar_step_max_abs_delta": step_max_abs,
            "p_bar_step_mean_l1_delta": step_mean_l1,
            "p_bar_vs_p_bal_fro_delta": vs_p_bal_fro,
            "p_bar_row_sum_max_err": row_sum_max_err,
            "p_bar_sha256": self.p_bar_sha256(),
        }
        return p_bar_new.to(device=p_bal.device, dtype=torch.float64), diag

    def state_dict(self) -> Dict[str, object]:
        """Serialize complete controller state including float64 p_bar and prev_raw_transition."""
        return {
            "mode": "a3_soft_nojs_continuous",
            "config": asdict(self.config),
            "initialized": self.initialized,
            "last_epoch": self.last_epoch,
            "step_count": int(self.step_count),
            "p_bar": None if self._p_bar is None else self._p_bar.cpu().numpy().copy(),
            "prev_raw_transition": (
                None
                if self._prev_raw_transition is None
                else self._prev_raw_transition.cpu().numpy().copy()
            ),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore controller state exactly from state_dict()."""
        if not isinstance(state, dict) or state.get("mode") != "a3_soft_nojs_continuous":
            raise ValueError("Invalid state_dict for A3SoftNoJSController")
        saved_cfg = A3SoftNoJSConfig(**dict(state["config"]))
        if saved_cfg != self.config:
            raise ValueError(
                f"Checkpoint A3SoftNoJSConfig {saved_cfg} mismatches active config {self.config}"
            )
        raw_p_bar = state.get("p_bar")
        if bool(state.get("initialized", False)):
            if raw_p_bar is None:
                raise ValueError("Initialized A3SoftNoJSController state_dict is missing p_bar")
            tensor_p = torch.as_tensor(np.asarray(raw_p_bar, dtype=np.float64), dtype=torch.float64)
            if (
                tensor_p.ndim != 2
                or tensor_p.shape[0] == 0
                or tensor_p.shape[1] < 2
                or not bool(torch.isfinite(tensor_p).all())
                or bool((tensor_p < 0.0).any())
                or bool(((tensor_p.sum(dim=1) - 1.0).abs() > 1e-6).any())
            ):
                raise ValueError("Invalid serialized p_bar tensor in state_dict")
            self._p_bar = tensor_p.detach().clone()
        else:
            if raw_p_bar is not None:
                raise ValueError("Uninitialized A3SoftNoJSController state_dict unexpectedly carries p_bar")
            self._p_bar = None
        raw_prev_t = state.get("prev_raw_transition")
        if raw_prev_t is None:
            self._prev_raw_transition = None
        else:
            tensor_rt = torch.as_tensor(np.asarray(raw_prev_t, dtype=np.float64), dtype=torch.float64)
            if (
                tensor_rt.ndim != 2
                or tensor_rt.shape[0] != tensor_rt.shape[1]
                or not bool(torch.isfinite(tensor_rt).all())
            ):
                raise ValueError("Invalid serialized prev_raw_transition tensor in state_dict")
            self._prev_raw_transition = tensor_rt.detach().clone()
        last_ep = state.get("last_epoch")
        self.last_epoch = None if last_ep is None else int(last_ep)
        self.step_count = int(state.get("step_count", 0))


@torch.no_grad()
def compute_em_step_telemetry(
    *,
    observed_counts: torch.Tensor,
    cur_prior: torch.Tensor,
    new_prior: torch.Tensor,
    raw_em_prior: torch.Tensor,
    calibrated_prior: torch.Tensor,
    cur_transition: torch.Tensor,
    new_transition: torch.Tensor,
    raw_transition: torch.Tensor,
    prev_raw_transition: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Compute truth-free EM update deltas and observed-count proxy summaries."""
    cur_p = cur_prior.detach().to(dtype=torch.float64, device="cpu")
    new_p = new_prior.detach().to(dtype=torch.float64, device="cpu")
    em_p = raw_em_prior.detach().to(dtype=torch.float64, device="cpu")
    cal_p = calibrated_prior.detach().to(dtype=torch.float64, device="cpu")
    cur_t = cur_transition.detach().to(dtype=torch.float64, device="cpu")
    new_t = new_transition.detach().to(dtype=torch.float64, device="cpu")
    raw_t = raw_transition.detach().to(dtype=torch.float64, device="cpu")
    obs_c = observed_counts.detach().to(dtype=torch.float64, device="cpu")

    t_diff = new_t - cur_t
    p_diff = new_p - cur_p
    cal_diff = cal_p - em_p
    t_fro = float(torch.linalg.norm(t_diff, ord="fro").item())
    raw_t_fro: Optional[float] = None
    if prev_raw_transition is not None:
        prev_rt = prev_raw_transition.detach().to(dtype=torch.float64, device="cpu")
        raw_t_fro = float(torch.linalg.norm(raw_t - prev_rt, ord="fro").item())

    # Truth-free observed-frequency proxy groups strictly computed from public observed TRAIN counts.
    many_mask = obs_c >= 100.0
    med_mask = (obs_c >= 20.0) & (obs_c < 100.0)
    few_mask = obs_c < 20.0
    obs_few_many_mean_ratio: Optional[float] = None
    obs_few_many_mass_ratio: Optional[float] = None
    obs_few_to_med_mass: Optional[float] = None
    obs_few_to_med_raw_mass: Optional[float] = None
    if bool(many_mask.any()) and bool(few_mask.any()):
        many_mean = float(new_p[many_mask].mean().item())
        many_sum = float(new_p[many_mask].sum().item())
        few_mean = float(new_p[few_mask].mean().item())
        few_sum = float(new_p[few_mask].sum().item())
        if many_mean > 0.0:
            obs_few_many_mean_ratio = few_mean / many_mean
        if many_sum > 0.0:
            obs_few_many_mass_ratio = few_sum / many_sum
        if bool(med_mask.any()):
            obs_few_to_med_mass = float(new_t[few_mask][:, med_mask].sum(dim=1).mean().item())
            obs_few_to_med_raw_mass = float(raw_t[few_mask][:, med_mask].sum(dim=1).mean().item())

    return {
        "blended_transition_frobenius_delta": t_fro,
        "blended_transition_max_abs_delta": float(t_diff.abs().max().item()),
        "blended_transition_frozen": bool(t_fro == 0.0),
        "raw_transition_frobenius_delta": raw_t_fro,
        "prior_l1_delta": float(p_diff.abs().sum().item()),
        "prior_l2_delta": float(torch.linalg.norm(p_diff, ord=2).item()),
        "prior_max_abs_delta": float(p_diff.abs().max().item()),
        "calibration_prior_l1_delta": float(cal_diff.abs().sum().item()),
        "calibration_prior_l2_delta": float(torch.linalg.norm(cal_diff, ord=2).item()),
        "obs_proxy_few_class_count": int(few_mask.sum().item()),
        "obs_proxy_medium_class_count": int(med_mask.sum().item()),
        "obs_proxy_many_class_count": int(many_mask.sum().item()),
        "obs_proxy_few_to_many_prior_mean_ratio": obs_few_many_mean_ratio,
        "obs_proxy_few_to_many_prior_mass_ratio": obs_few_many_mass_ratio,
        "obs_proxy_few_to_medium_transition_mass": obs_few_to_med_mass,
        "obs_proxy_few_to_medium_raw_transition_mass": obs_few_to_med_raw_mass,
    }
