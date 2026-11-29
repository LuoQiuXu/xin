"""Maturity-Gated Dual-Transition Drift Detector (MG-DTDD) for NTC-BCL v2.1.

Purely causal, label-free online detector that monitors:
1. Maturity gate: two consecutive EM updates satisfy f_top20 >= theta_20 and
   f_all_macro >= theta_all (macro observed-label fit rates, with optional
   chance correction (f - 1/K) / (1 - 1/K)).
2. Exact symmetric decomposition of estimated noise-rate change:
       Delta eta = Delta eta_T + Delta eta_pi
   across both raw and blended (pi, T) trajectories.
3. Dual-T 3-step cumulative drift beyond strictly causal historical quantiles,
   together with persistent 3-step downward direction in raw_eta.
4. Two-phase state machine (NORMAL -> PENDING -> CONFIRMED / CANCELLED).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def _validate_prob_and_transition(
    prior: np.ndarray,
    transition: np.ndarray,
    name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(prior, dtype=np.float64)
    t = np.asarray(transition, dtype=np.float64)
    if p.ndim != 1 or p.size < 2:
        raise ValueError(f"{name} prior must be 1-D with K >= 2")
    k = p.size
    if t.shape != (k, k):
        raise ValueError(f"{name} transition must have shape ({k}, {k})")
    if not np.isfinite(p).all() or np.any(p < 0) or abs(float(p.sum()) - 1.0) > 1e-6:
        raise ValueError(f"{name} prior must be finite, non-negative, and sum to 1")
    if (
        not np.isfinite(t).all()
        or np.any(t < 0)
        or not np.allclose(t.sum(axis=1), np.ones(k, dtype=np.float64), atol=1e-6, rtol=0.0)
    ):
        raise ValueError(f"{name} transition must be finite and row-stochastic")
    return p, t


def decompose_noise_rate_delta(
    prior_prev: np.ndarray,
    transition_prev: np.ndarray,
    prior_cur: np.ndarray,
    transition_cur: np.ndarray,
) -> Tuple[float, float, float]:
    """Decompose eta_cur - eta_prev = delta_eta_T + delta_eta_pi exactly.

    With eta = 1 - pi^T diag(T):
        delta_eta_T  = -0.5 * (pi_cur + pi_prev)^T (diag(T_cur) - diag(T_prev))
        delta_eta_pi = -0.5 * (pi_cur - pi_prev)^T (diag(T_cur) + diag(T_prev))
    so delta_eta_T + delta_eta_pi equals eta_cur - eta_prev identically.
    """
    p0, t0 = _validate_prob_and_transition(prior_prev, transition_prev, "prev")
    p1, t1 = _validate_prob_and_transition(prior_cur, transition_cur, "cur")
    if p0.shape != p1.shape:
        raise ValueError("prev and cur priors must have matching shape")

    d0 = np.diag(t0)
    d1 = np.diag(t1)
    eta_prev = float(1.0 - np.dot(p0, d0))
    eta_cur = float(1.0 - np.dot(p1, d1))
    delta_total = eta_cur - eta_prev
    delta_t = float(-0.5 * np.dot(p1 + p0, d1 - d0))
    delta_pi = float(-0.5 * np.dot(p1 - p0, d1 + d0))
    return delta_total, delta_t, delta_pi


@dataclass(frozen=True)
class MGDTDDConfig:
    f_top20_threshold: float = 0.50
    f_all_macro_threshold: float = 0.40
    window_steps: int = 3
    quantile: float = 0.90
    min_history_windows: int = 5
    warmup_epochs: int = 20
    semantic_ramp_epochs: int = 20
    estimate_interval: int = 5
    rolling_history_windows: Optional[int] = None
    use_chance_corrected_maturity: bool = False
    num_classes: int = 100

    def __post_init__(self) -> None:
        if not 0.0 <= self.f_top20_threshold <= 1.0 or not 0.0 <= self.f_all_macro_threshold <= 1.0:
            raise ValueError("Maturity thresholds must lie in [0, 1]")
        if self.window_steps < 2 or self.min_history_windows < 1:
            raise ValueError("window_steps >= 2 and min_history_windows >= 1 required")
        if not 0.0 < self.quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        if self.estimate_interval < 1 or self.warmup_epochs < 0 or self.semantic_ramp_epochs < 0:
            raise ValueError("Invalid schedule parameters")
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if self.rolling_history_windows is not None and self.rolling_history_windows < self.min_history_windows:
            raise ValueError("rolling_history_windows must be >= min_history_windows")

    @property
    def first_post_ramp_window_epoch(self) -> int:
        """First epoch whose 3-step cumulative window lies strictly after semantic ramp.

        Transition steps s > warmup + semantic_ramp begin at
        warmup + semantic_ramp + interval, so a `window_steps`-long window
        completes at warmup + semantic_ramp + window_steps * interval (= 55 under
        warmup=20, ramp=20, interval=5, window_steps=3).
        """
        return (
            self.warmup_epochs
            + self.semantic_ramp_epochs
            + self.window_steps * self.estimate_interval
        )


@dataclass(frozen=True)
class MGDTDDDecision:
    epoch: int
    f_top20: float
    f_all_macro: float
    current_mature: bool
    mature: bool
    raw_eta: float
    blended_eta: float
    d_raw_eta: Optional[float]
    d_raw_T: Optional[float]
    d_raw_pi: Optional[float]
    d_blended_eta: Optional[float]
    d_blended_T: Optional[float]
    d_blended_pi: Optional[float]
    persistent_eta_direction: bool
    d3_raw_T: Optional[float]
    d3_blended_T: Optional[float]
    hist_q_raw_T: Optional[float]
    hist_q_blended_T: Optional[float]
    history_window_count: int
    raw_T_drift: bool
    blended_T_drift: bool
    raw_T_stable: bool
    history_recorded: bool
    candidate: bool
    confirmed_this_step: bool
    cancelled_this_step: bool
    state: str
    transition_event: str


class MGDTDDDetector:
    """Causal stateful MG-DTDD shadow/online detector."""

    def __init__(self, config: Optional[MGDTDDConfig] = None):
        self.config = config or MGDTDDConfig()
        self.state: str = "NORMAL"
        self._epochs: List[int] = []
        self._raw_etas: List[float] = []
        self._blended_etas: List[float] = []
        self._prev_raw: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._prev_blended: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._prev_mature: bool = False
        self._step_d_raw_t: List[float] = []
        self._step_d_blended_t: List[float] = []
        self._hist_d3_raw_t: List[float] = []
        self._hist_d3_blended_t: List[float] = []

    def _maturity_value(self, raw_value: float) -> float:
        if not self.config.use_chance_corrected_maturity:
            return raw_value
        chance = 1.0 / float(self.config.num_classes)
        return (raw_value - chance) / (1.0 - chance)

    def _is_mature(self, f_top20: float, f_all_macro: float) -> bool:
        if not math.isfinite(f_top20) or not math.isfinite(f_all_macro):
            raise ValueError("Fit diagnostics must be finite")
        f20_m = self._maturity_value(float(f_top20))
        fall_m = self._maturity_value(float(f_all_macro))
        return (
            f20_m >= self.config.f_top20_threshold
            and fall_m >= self.config.f_all_macro_threshold
        )

    def _causal_quantile(self, values: List[float]) -> Optional[float]:
        if len(values) < self.config.min_history_windows:
            return None
        window = (
            values[-self.config.rolling_history_windows :]
            if self.config.rolling_history_windows is not None
            else values
        )
        return float(np.quantile(np.abs(np.asarray(window, dtype=np.float64)), self.config.quantile))

    def reset_recent_window_for_rearm(self) -> None:
        """Clear recent mixed-alpha step buffers while preserving P90 history & anchors."""
        if self._raw_etas:
            self._raw_etas = self._raw_etas[-1:]
        if self._blended_etas:
            self._blended_etas = self._blended_etas[-1:]
        self._step_d_raw_t.clear()
        self._step_d_blended_t.clear()
        self._prev_mature = False
        self.state = "NORMAL"

    def observe(
        self,
        *,
        epoch: int,
        f_top20: float,
        f_all_macro: float,
        raw_prior: np.ndarray,
        raw_transition: np.ndarray,
        blended_prior: np.ndarray,
        blended_transition: np.ndarray,
        record_history: bool = True,
        armed: bool = True,
    ) -> MGDTDDDecision:
        """Advance detector from EM probability/transition arrays (strictly causal)."""
        rp, rt = _validate_prob_and_transition(raw_prior, raw_transition, "raw")
        bp, bt = _validate_prob_and_transition(blended_prior, blended_transition, "blended")

        raw_eta = float(1.0 - np.dot(rp, np.diag(rt)))
        blended_eta = float(1.0 - np.dot(bp, np.diag(bt)))
        d_raw_eta: Optional[float] = None
        d_raw_t: Optional[float] = None
        d_raw_pi: Optional[float] = None
        d_blended_eta: Optional[float] = None
        d_blended_t: Optional[float] = None
        d_blended_pi: Optional[float] = None

        if self._prev_raw is not None and self._prev_blended is not None:
            d_raw_eta, d_raw_t, d_raw_pi = decompose_noise_rate_delta(
                self._prev_raw[0], self._prev_raw[1], rp, rt
            )
            d_blended_eta, d_blended_t, d_blended_pi = decompose_noise_rate_delta(
                self._prev_blended[0], self._prev_blended[1], bp, bt
            )

        decision = self.observe_from_scalars(
            epoch=epoch,
            f_top20=f_top20,
            f_all_macro=f_all_macro,
            raw_eta=raw_eta,
            blended_eta=blended_eta,
            d_raw_eta=d_raw_eta,
            d_raw_T=d_raw_t,
            d_raw_pi=d_raw_pi,
            d_blended_eta=d_blended_eta,
            d_blended_T=d_blended_t,
            d_blended_pi=d_blended_pi,
            record_history=record_history,
            armed=armed,
        )
        self._prev_raw = (rp.copy(), rt.copy())
        self._prev_blended = (bp.copy(), bt.copy())
        return decision

    def observe_from_scalars(
        self,
        *,
        epoch: int,
        f_top20: float,
        f_all_macro: float,
        raw_eta: float,
        blended_eta: float,
        d_raw_eta: Optional[float],
        d_raw_T: Optional[float],
        d_raw_pi: Optional[float],
        d_blended_eta: Optional[float],
        d_blended_T: Optional[float],
        d_blended_pi: Optional[float],
        record_history: bool = True,
        armed: bool = True,
    ) -> MGDTDDDecision:
        """Advance detector from already-computed decomposition scalars (CSV replay)."""
        if self._epochs and epoch <= self._epochs[-1]:
            raise ValueError(f"Epochs must be strictly increasing: got {epoch} after {self._epochs[-1]}")
        current_mature = self._is_mature(f_top20, f_all_macro)
        mature = bool(current_mature and self._prev_mature)
        if d_raw_T is not None and d_blended_T is not None:
            self._step_d_raw_t.append(float(d_raw_T))
            self._step_d_blended_t.append(float(d_blended_T))

        self._epochs.append(int(epoch))
        self._raw_etas.append(float(raw_eta))
        self._blended_etas.append(float(blended_eta))

        w = self.config.window_steps
        persistent_eta_direction = False
        if len(self._raw_etas) >= w + 1:
            seq = self._raw_etas[-(w + 1) :]
            persistent_eta_direction = all(seq[j] < seq[j - 1] for j in range(1, len(seq)))

        d3_raw_t: Optional[float] = None
        d3_blended_t: Optional[float] = None
        if len(self._step_d_raw_t) >= w:
            d3_raw_t = float(sum(self._step_d_raw_t[-w:]))
            d3_blended_t = float(sum(self._step_d_blended_t[-w:]))

        hist_q_raw_t = self._causal_quantile(self._hist_d3_raw_t)
        hist_q_blended_t = self._causal_quantile(self._hist_d3_blended_t)
        hist_count = len(self._hist_d3_raw_t)

        raw_t_drift = bool(
            d3_raw_t is not None and hist_q_raw_t is not None and d3_raw_t < -hist_q_raw_t
        )
        blended_t_drift = bool(
            d3_blended_t is not None
            and hist_q_blended_t is not None
            and d3_blended_t < -hist_q_blended_t
        )
        raw_t_stable = bool(
            d3_raw_t is not None
            and hist_q_raw_t is not None
            and d3_raw_t >= -hist_q_raw_t
            and current_mature
        )
        candidate = bool(mature and persistent_eta_direction and raw_t_drift and blended_t_drift)

        confirmed_this_step = False
        cancelled_this_step = False
        prev_state = self.state
        if not armed:
            next_state = prev_state
            event = "DISARMED_MONITOR"
        elif prev_state == "CONFIRMED":
            next_state = "CONFIRMED"
            event = "STAY_CONFIRMED"
        elif prev_state == "PENDING":
            confirm_ok = (
                d_raw_eta is not None
                and d_raw_T is not None
                and d_blended_T is not None
                and d_raw_eta < 0.0
                and d_raw_T < 0.0
                and d_blended_T < 0.0
                and current_mature
            )
            if confirm_ok:
                next_state = "CONFIRMED"
                event = "CONFIRMED"
                confirmed_this_step = True
            else:
                next_state = "CANCELLED"
                event = "CANCELLED"
                cancelled_this_step = True
        else:
            if candidate:
                next_state = "PENDING"
                event = "ENTER_PENDING"
            else:
                next_state = "NORMAL"
                event = "STAY_NORMAL"

        self.state = next_state
        self._prev_mature = current_mature
        history_recorded = bool(
            record_history
            and d3_raw_t is not None
            and d3_blended_t is not None
            and epoch >= self.config.first_post_ramp_window_epoch
        )
        if history_recorded:
            self._hist_d3_raw_t.append(d3_raw_t)
            self._hist_d3_blended_t.append(d3_blended_t)

        return MGDTDDDecision(
            epoch=int(epoch),
            f_top20=float(f_top20),
            f_all_macro=float(f_all_macro),
            current_mature=current_mature,
            mature=mature,
            raw_eta=float(raw_eta),
            blended_eta=float(blended_eta),
            d_raw_eta=float(d_raw_eta) if d_raw_eta is not None else None,
            d_raw_T=float(d_raw_T) if d_raw_T is not None else None,
            d_raw_pi=float(d_raw_pi) if d_raw_pi is not None else None,
            d_blended_eta=float(d_blended_eta) if d_blended_eta is not None else None,
            d_blended_T=float(d_blended_T) if d_blended_T is not None else None,
            d_blended_pi=float(d_blended_pi) if d_blended_pi is not None else None,
            persistent_eta_direction=persistent_eta_direction,
            d3_raw_T=d3_raw_t,
            d3_blended_T=d3_blended_t,
            hist_q_raw_T=hist_q_raw_t,
            hist_q_blended_T=hist_q_blended_t,
            history_window_count=hist_count,
            raw_T_drift=raw_t_drift,
            blended_T_drift=blended_t_drift,
            raw_T_stable=raw_t_stable,
            history_recorded=history_recorded,
            candidate=candidate,
            confirmed_this_step=confirmed_this_step,
            cancelled_this_step=cancelled_this_step,
            state=next_state,
            transition_event=event,
        )


@dataclass(frozen=True)
class TransitionControllerConfig:
    base_alpha_pi: float = 0.35
    base_alpha_t: float = 0.35
    pending_alpha_t: float = 0.10
    confirmed_alpha_t: float = 0.0
    recovery_alpha_t: float = 0.10
    min_quarantine_steps: int = 2
    max_quarantine_steps: int = 3
    recovery_stable_steps: int = 2

    def __post_init__(self) -> None:
        for name, val in (
            ("base_alpha_pi", self.base_alpha_pi),
            ("base_alpha_t", self.base_alpha_t),
            ("pending_alpha_t", self.pending_alpha_t),
            ("confirmed_alpha_t", self.confirmed_alpha_t),
            ("recovery_alpha_t", self.recovery_alpha_t),
        ):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.min_quarantine_steps < 1 or self.max_quarantine_steps < self.min_quarantine_steps:
            raise ValueError("Require 1 <= min_quarantine_steps <= max_quarantine_steps")
        if self.recovery_stable_steps < 1:
            raise ValueError("recovery_stable_steps must be >= 1")


@dataclass(frozen=True)
class TransitionControllerStep:
    epoch: int
    controller_state_before: str
    controller_state_after: str
    controller_event: str
    alpha_pi_applied: float
    alpha_t_applied: float
    next_alpha_pi: float
    next_alpha_t: float
    history_eligible: bool
    quarantine_steps_taken: int
    quarantine_raw_stable_streak: int
    recovery_raw_stable_streak: int
    detector_decision: MGDTDDDecision


class TransitionUpdateController:
    """Finite-quarantine, recoverable transition-blend controller driven by MG-DTDD.

    Separation of concerns:
    - MGDTDDDetector detects causal drift and tracks pre-intervention P90 history.
    - TransitionUpdateController governs alpha_T across NORMAL / PENDING /
      CONFIRMED / RECOVERY while keeping alpha_pi independent (0.35) and
      preventing non-NORMAL updates from contaminating the P90 baseline.
    """

    def __init__(
        self,
        detector_config: Optional[MGDTDDConfig] = None,
        controller_config: Optional[TransitionControllerConfig] = None,
    ):
        self.detector = MGDTDDDetector(detector_config)
        self.config = controller_config or TransitionControllerConfig()
        self.state: str = "NORMAL"
        self._next_alpha_t: float = float(self.config.base_alpha_t)
        self.quarantine_steps_taken: int = 0
        self.quarantine_raw_stable_streak: int = 0
        self.recovery_raw_stable_streak: int = 0

    def current_alphas(self) -> Tuple[float, float]:
        """Return (alpha_pi, alpha_t) to apply on the upcoming EM update."""
        return float(self.config.base_alpha_pi), float(self._next_alpha_t)

    def _advance_state_machine(
        self,
        prev_state: str,
        alpha_pi_applied: float,
        alpha_t_applied: float,
        history_eligible: bool,
        det_dec: MGDTDDDecision,
    ) -> TransitionControllerStep:
        if prev_state == "NORMAL":
            if det_dec.transition_event == "ENTER_PENDING":
                self.state = "PENDING"
                self._next_alpha_t = float(self.config.pending_alpha_t)
                event = "NORMAL_TO_PENDING"
            else:
                self.state = "NORMAL"
                self._next_alpha_t = float(self.config.base_alpha_t)
                event = "STAY_NORMAL"
        elif prev_state == "PENDING":
            if det_dec.transition_event == "CONFIRMED":
                self.state = "CONFIRMED"
                self.quarantine_steps_taken = 0
                self.quarantine_raw_stable_streak = 0
                self._next_alpha_t = float(self.config.confirmed_alpha_t)
                event = "PENDING_TO_CONFIRMED"
            else:
                self.state = "NORMAL"
                self.detector.reset_recent_window_for_rearm()
                self._next_alpha_t = float(self.config.base_alpha_t)
                event = "PENDING_TO_CANCELLED"
        elif prev_state == "CONFIRMED":
            self.quarantine_steps_taken += 1
            if det_dec.raw_T_stable:
                self.quarantine_raw_stable_streak += 1
            else:
                self.quarantine_raw_stable_streak = 0
            early_exit = (
                self.quarantine_steps_taken >= self.config.min_quarantine_steps
                and self.quarantine_raw_stable_streak >= self.config.recovery_stable_steps
            )
            max_exit = self.quarantine_steps_taken >= self.config.max_quarantine_steps
            if early_exit or max_exit:
                self.state = "RECOVERY"
                self.recovery_raw_stable_streak = 0
                self._next_alpha_t = float(self.config.recovery_alpha_t)
                event = "CONFIRMED_TO_RECOVERY_STABLE" if early_exit else "CONFIRMED_TO_RECOVERY_MAX_STEPS"
            else:
                self.state = "CONFIRMED"
                self._next_alpha_t = float(self.config.confirmed_alpha_t)
                event = "STAY_CONFIRMED"
        elif prev_state == "RECOVERY":
            if det_dec.raw_T_stable:
                self.recovery_raw_stable_streak += 1
            else:
                self.recovery_raw_stable_streak = 0
            if self.recovery_raw_stable_streak >= self.config.recovery_stable_steps:
                self.state = "NORMAL"
                self.detector.reset_recent_window_for_rearm()
                self._next_alpha_t = float(self.config.base_alpha_t)
                event = "RECOVERY_TO_NORMAL"
            else:
                self.state = "RECOVERY"
                self._next_alpha_t = float(self.config.recovery_alpha_t)
                event = "STAY_RECOVERY"
        else:
            raise RuntimeError(f"Unknown controller state: {prev_state}")

        return TransitionControllerStep(
            epoch=det_dec.epoch,
            controller_state_before=prev_state,
            controller_state_after=self.state,
            controller_event=event,
            alpha_pi_applied=alpha_pi_applied,
            alpha_t_applied=alpha_t_applied,
            next_alpha_pi=float(self.config.base_alpha_pi),
            next_alpha_t=float(self._next_alpha_t),
            history_eligible=history_eligible,
            quarantine_steps_taken=self.quarantine_steps_taken,
            quarantine_raw_stable_streak=self.quarantine_raw_stable_streak,
            recovery_raw_stable_streak=self.recovery_raw_stable_streak,
            detector_decision=det_dec,
        )

    def observe_update(
        self,
        *,
        epoch: int,
        f_top20: float,
        f_all_macro: float,
        raw_prior: np.ndarray,
        raw_transition: np.ndarray,
        blended_prior: np.ndarray,
        blended_transition: np.ndarray,
        alpha_t_applied: Optional[float] = None,
    ) -> TransitionControllerStep:
        """Advance controller after applying current_alphas() to compute blended (pi, T)."""
        prev_state = self.state
        applied_t = float(self._next_alpha_t if alpha_t_applied is None else alpha_t_applied)
        applied_pi = float(self.config.base_alpha_pi)
        history_eligible = bool(
            prev_state == "NORMAL"
            and math.isclose(applied_t, self.config.base_alpha_t, rel_tol=0.0, abs_tol=1e-12)
        )
        armed = prev_state in ("NORMAL", "PENDING")
        det_dec = self.detector.observe(
            epoch=epoch,
            f_top20=f_top20,
            f_all_macro=f_all_macro,
            raw_prior=raw_prior,
            raw_transition=raw_transition,
            blended_prior=blended_prior,
            blended_transition=blended_transition,
            record_history=history_eligible,
            armed=armed,
        )
        return self._advance_state_machine(
            prev_state, applied_pi, applied_t, history_eligible, det_dec
        )
