from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from BCL_LTN import train_ntc_bcl_v2 as train_mod
from BCL_LTN.mg_dtdd_detector import (
    MGDTDDConfig,
    TransitionControllerConfig,
    TransitionUpdateController,
)
from BCL_LTN.ntc_bcl_v2_losses import blend_transition
from BCL_LTN.ntc_bcl_v21_calibration import calibrate_clean_prior


def _uniform_diag_transition(diag_val: float, k: int = 5) -> np.ndarray:
    t = np.full((k, k), (1.0 - diag_val) / float(k - 1), dtype=np.float64)
    np.fill_diagonal(t, diag_val)
    return t


def _make_controller(
    *,
    min_history_windows: int = 3,
    min_quarantine_steps: int = 2,
    max_quarantine_steps: int = 3,
    recovery_stable_steps: int = 2,
) -> TransitionUpdateController:
    det_cfg = MGDTDDConfig(
        f_top20_threshold=0.50,
        f_all_macro_threshold=0.40,
        window_steps=3,
        quantile=0.90,
        min_history_windows=min_history_windows,
        warmup_epochs=0,
        semantic_ramp_epochs=0,
        estimate_interval=5,
        num_classes=5,
    )
    ctrl_cfg = TransitionControllerConfig(
        base_alpha_pi=0.35,
        base_alpha_t=0.35,
        pending_alpha_t=0.10,
        confirmed_alpha_t=0.0,
        recovery_alpha_t=0.10,
        min_quarantine_steps=min_quarantine_steps,
        max_quarantine_steps=max_quarantine_steps,
        recovery_stable_steps=recovery_stable_steps,
    )
    return TransitionUpdateController(det_cfg, ctrl_cfg)


def _step_synthetic_controller(
    ctrl: TransitionUpdateController,
    *,
    epoch: int,
    raw_diag: float,
    cur_t: np.ndarray,
    prior: np.ndarray,
    f_top20: float = 0.65,
    f_all_macro: float = 0.50,
) -> tuple[object, np.ndarray]:
    alpha_pi, alpha_t = ctrl.current_alphas()
    raw_t = _uniform_diag_transition(raw_diag, k=cur_t.shape[0])
    new_t_t = blend_transition(
        torch.from_numpy(cur_t),
        torch.from_numpy(raw_t),
        blend_alpha=alpha_t,
    )
    new_t = new_t_t.numpy()
    step = ctrl.observe_update(
        epoch=epoch,
        f_top20=f_top20,
        f_all_macro=f_all_macro,
        raw_prior=prior,
        raw_transition=raw_t,
        blended_prior=prior,
        blended_transition=new_t,
    )
    assert step.alpha_pi_applied == pytest.approx(0.35, abs=1e-12)
    assert step.alpha_t_applied == pytest.approx(alpha_t, abs=1e-12)
    return step, new_t


def _warm_normal_history(ctrl: TransitionUpdateController) -> tuple[int, np.ndarray, np.ndarray]:
    k = 5
    prior = np.array([0.40, 0.25, 0.15, 0.12, 0.08], dtype=np.float64)
    cur_t = _uniform_diag_transition(0.55, k=k)
    # Build > min_history_windows post-ramp clean history windows with bounded small swings,
    # ending with two upward-eta (downward-diag) steps so drift counter starts cleanly at 0.
    raw_diags = [0.55, 0.555, 0.548, 0.552, 0.549, 0.553, 0.551, 0.547]
    ep = 10
    for d in raw_diags:
        ep += 5
        step, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=d, cur_t=cur_t, prior=prior)
        assert step.controller_state_after == "NORMAL"
        assert step.controller_event == "STAY_NORMAL"
        assert step.history_eligible is True
    return ep, cur_t, prior


def test_g4_full_state_machine_delays_quarantine_recovery_and_retrigger():
    ctrl = _make_controller(min_history_windows=3, min_quarantine_steps=2, max_quarantine_steps=3, recovery_stable_steps=2)
    ep, cur_t, prior = _warm_normal_history(ctrl)
    hist_len_before = len(ctrl.detector._hist_d3_raw_t)
    assert hist_len_before >= 4

    # 3 consecutive decreases in raw_eta (increasing raw_diag) trigger NORMAL -> PENDING.
    # Contract (1): entry step applies 0.35 and schedules 0.10 for NEXT update.
    cur_diag = 0.547
    for idx, delta in enumerate((0.025, 0.030, 0.035)):
        ep += 5
        cur_diag += delta
        step, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
        assert step.alpha_t_applied == pytest.approx(0.35, abs=1e-12)
        assert step.history_eligible is True
        if idx < 2:
            assert step.controller_state_after == "NORMAL"
        else:
            assert step.controller_state_before == "NORMAL"
            assert step.controller_state_after == "PENDING"
            assert step.controller_event == "NORMAL_TO_PENDING"
            assert step.next_alpha_t == pytest.approx(0.10, abs=1e-12)

    hist_after_enter_pending = len(ctrl.detector._hist_d3_raw_t)
    assert hist_after_enter_pending == hist_len_before + 3

    # Contract (2) & (10): PENDING step applies 0.10; confirms on continued drift -> next is 0.0; P90 NOT updated.
    ep += 5
    cur_diag += 0.040
    step, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step.controller_state_before == "PENDING"
    assert step.controller_state_after == "CONFIRMED"
    assert step.controller_event == "PENDING_TO_CONFIRMED"
    assert step.alpha_t_applied == pytest.approx(0.10, abs=1e-12)
    assert step.next_alpha_t == pytest.approx(0.0, abs=1e-12)
    assert step.history_eligible is False
    assert len(ctrl.detector._hist_d3_raw_t) == hist_after_enter_pending

    # Contract (3) & (6): During CONFIRMED, alpha_T == 0.0 and transition change is exact 0.0;
    # min_quarantine_steps=2 means even if raw_T immediately stabilizes on step 1, it serves at least 2 steps!
    t_frozen_ref = cur_t.copy()
    # Quarantine step 1: raw_diag stabilizes (same as prev -> d_raw_T=0 -> raw_T_stable eventually)
    ep += 5
    step_q1, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step_q1.alpha_t_applied == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(cur_t, t_frozen_ref)
    assert step_q1.controller_state_after == "CONFIRMED"
    assert step_q1.controller_event == "STAY_CONFIRMED"
    assert step_q1.quarantine_steps_taken == 1
    assert step_q1.history_eligible is False

    # Quarantine step 2: force drift again to verify stay in CONFIRMED up to max_quarantine_steps=3
    ep += 5
    cur_diag += 0.030
    step_q2, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step_q2.alpha_t_applied == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(cur_t, t_frozen_ref)
    assert step_q2.controller_state_after == "CONFIRMED"
    assert step_q2.controller_event == "STAY_CONFIRMED"
    assert step_q2.quarantine_steps_taken == 2

    # Quarantine step 3: STILL drifting, max_quarantine_steps=3 forces exit to RECOVERY!
    ep += 5
    cur_diag += 0.030
    step_q3, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step_q3.alpha_t_applied == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(cur_t, t_frozen_ref)
    assert step_q3.controller_state_after == "RECOVERY"
    assert step_q3.controller_event == "CONFIRMED_TO_RECOVERY_MAX_STEPS"
    assert step_q3.next_alpha_t == pytest.approx(0.10, abs=1e-12)
    assert step_q3.history_eligible is False

    # Contract (7) & (8): RECOVERY applies alpha_t = 0.10; stays RECOVERY if raw_T still drifts,
    # then 2 consecutive raw_T_stable updates restore NORMAL (alpha_T = 0.35) while keeping P90 history!
    ep += 5
    cur_diag += 0.025  # still drifting -> d3_raw_T negative -> raw_T_stable=False
    step_r0, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step_r0.controller_state_before == "RECOVERY"
    assert step_r0.controller_state_after == "RECOVERY"
    assert step_r0.controller_event == "STAY_RECOVERY"
    assert step_r0.alpha_t_applied == pytest.approx(0.10, abs=1e-12)
    assert step_r0.history_eligible is False

    # Now hold raw_diag constant for 3 steps so d3_raw_T rises above -q_raw_T (raw_T_stable=True)
    hist_snapshot = list(ctrl.detector._hist_d3_raw_t)
    ep += 5
    step_r1, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step_r1.alpha_t_applied == pytest.approx(0.10, abs=1e-12)
    assert len(ctrl.detector._hist_d3_raw_t) == hist_after_enter_pending  # zero P90 pollution

    # Wait until we observe 2 consecutive raw_T_stable steps in RECOVERY
    stable_seen = 1 if step_r1.detector_decision.raw_T_stable else 0
    last_rec = step_r1
    for _ in range(4):
        if last_rec.controller_state_after == "NORMAL":
            break
        ep += 5
        last_rec, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
        if last_rec.detector_decision.raw_T_stable:
            stable_seen += 1
        else:
            stable_seen = 0
        assert last_rec.history_eligible is False

    assert last_rec.controller_state_before == "RECOVERY"
    assert last_rec.controller_state_after == "NORMAL"
    assert last_rec.controller_event == "RECOVERY_TO_NORMAL"
    assert last_rec.next_alpha_t == pytest.approx(0.35, abs=1e-12)
    assert stable_seen == 2
    assert list(ctrl.detector._hist_d3_raw_t) == hist_snapshot
    assert ctrl.detector._step_d_raw_t == []
    assert ctrl.detector._step_d_blended_t == []

    # Contract (9): Re-trigger after recovering to NORMAL works cleanly
    # First 2 mature clean NORMAL steps (alpha_t = 0.35), then 3 drift steps
    for _ in range(2):
        ep += 5
        step_clean, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
        assert step_clean.alpha_t_applied == pytest.approx(0.35, abs=1e-12)
        assert step_clean.history_eligible is True
        assert step_clean.controller_state_after == "NORMAL"

    re_entered = False
    for delta in (0.04, 0.04, 0.04, 0.04):
        ep += 5
        cur_diag += delta
        step_re, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
        if step_re.controller_state_after == "PENDING":
            re_entered = True
            assert step_re.controller_event == "NORMAL_TO_PENDING"
            assert step_re.next_alpha_t == pytest.approx(0.10, abs=1e-12)
            break
    assert re_entered is True


def test_confirmed_early_exit_at_min_quarantine_steps():
    ctrl = _make_controller(min_history_windows=3, min_quarantine_steps=2, max_quarantine_steps=3, recovery_stable_steps=2)
    ep, cur_t, prior = _warm_normal_history(ctrl)
    # Trigger drift and confirm
    cur_diag = 0.551
    for delta in (0.025, 0.030, 0.035, 0.040):
        ep += 5
        cur_diag += delta
        step, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step.controller_state_after == "CONFIRMED"

    # Drop raw_diag back down on quarantine steps 1 & 2 -> raw_T_stable=True on BOTH
    cur_diag = 0.55
    ep += 5
    q1, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert q1.detector_decision.raw_T_stable is True
    assert q1.controller_state_after == "CONFIRMED"  # min_quarantine_steps=2 not yet met!

    ep += 5
    q2, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert q2.detector_decision.raw_T_stable is True
    assert q2.controller_state_after == "RECOVERY"
    assert q2.controller_event == "CONFIRMED_TO_RECOVERY_STABLE"
    assert q2.next_alpha_t == pytest.approx(0.10, abs=1e-12)


def test_pending_to_cancelled_restores_normal_and_rearms_cleanly():
    ctrl = _make_controller(min_history_windows=3)
    ep, cur_t, prior = _warm_normal_history(ctrl)
    cur_diag = 0.551
    for delta in (0.025, 0.030, 0.035):
        ep += 5
        cur_diag += delta
        step, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert step.controller_state_after == "PENDING"
    hist_snapshot = list(ctrl.detector._hist_d3_raw_t)

    # Reverse direction -> PENDING_TO_CANCELLED
    ep += 5
    cur_diag -= 0.030
    cancel_step, cur_t = _step_synthetic_controller(ctrl, epoch=ep, raw_diag=cur_diag, cur_t=cur_t, prior=prior)
    assert cancel_step.controller_state_before == "PENDING"
    assert cancel_step.controller_state_after == "NORMAL"
    assert cancel_step.controller_event == "PENDING_TO_CANCELLED"
    assert cancel_step.alpha_t_applied == pytest.approx(0.10, abs=1e-12)
    assert cancel_step.next_alpha_t == pytest.approx(0.35, abs=1e-12)
    assert cancel_step.history_eligible is False
    assert list(ctrl.detector._hist_d3_raw_t) == hist_snapshot
    assert ctrl.detector._step_d_raw_t == []
    assert ctrl.detector._step_d_blended_t == []


def test_execute_controlled_em_update_confirmed_freeze_and_t_effective_calibration(monkeypatch: pytest.MonkeyPatch):
    """Contracts (3), (4), (5): freeze T bit-exact, update prior, calibrate & compute rate on T_effective."""
    k = 10
    n_per_class = torch.tensor([60, 50, 40, 35, 30, 25, 20, 15, 12, 8], dtype=torch.float64)
    total_n = int(n_per_class.sum().item())
    monkeypatch.setattr(train_mod, "N", total_n)

    obs_labels = torch.cat([torch.full((int(c.item()),), i, dtype=torch.long) for i, c in enumerate(n_per_class)])
    probs = torch.full((total_n, k), 0.01 / float(k - 1), dtype=torch.float64)
    probs[torch.arange(total_n), obs_labels] = 0.99
    # Slight perturbation so raw est.transition != cur_transition
    probs[:, 0] += 0.02
    probs = probs / probs.sum(dim=1, keepdim=True)

    cur_prior = torch.full((k,), 1.0 / float(k), dtype=torch.float64)
    cur_transition = torch.eye(k, dtype=torch.float64) * 0.6 + (1.0 - torch.eye(k, dtype=torch.float64)) * (0.4 / float(k - 1))

    ctrl = _make_controller(min_history_windows=3)
    # Force controller directly into next-step CONFIRMED (alpha_T = 0.0)
    ctrl.state = "CONFIRMED"
    ctrl._next_alpha_t = 0.0

    args = SimpleNamespace(
        confidence_power=2.0,
        shrinkage_mass=10.0,
        prior_pseudocount=1.0,
        prior_min_count=3.0,
        prior_calibration_lambda=1.0,
        prior_calibration_max_iter=200,
        prior_calibration_tolerance=1e-8,
        transition_blend=0.35,
    )
    upd = train_mod.execute_controlled_em_update(
        epoch=180,
        probs=probs,
        obs_tensor=obs_labels,
        observed_counts_tensor=n_per_class,
        cur_prior=cur_prior,
        cur_transition=cur_transition,
        args=args,
        controller=ctrl,
    )

    assert upd["alpha_pi_applied"] == pytest.approx(0.35, abs=1e-12)
    assert upd["alpha_t_applied"] == pytest.approx(0.0, abs=1e-12)
    # Contract (3): Exact T freeze
    assert torch.equal(upd["new_transition"], cur_transition)
    assert (upd["new_transition"] - cur_transition).abs().max().item() == 0.0
    # Contract (4): Prior still updates normally and lies on valid bounded simplex
    assert not torch.allclose(upd["new_prior"], cur_prior)
    assert upd["new_prior"].sum().item() == pytest.approx(1.0, abs=1e-9)
    assert upd["new_prior"].min().item() >= (3.0 / float(total_n)) - 1e-12
    # Contract (5): calibrate_clean_prior used T_effective (= cur_transition), NOT raw est.transition!
    assert torch.equal(upd["calibration_transition"], upd["new_transition"])
    expected_cal_pi, _ = calibrate_clean_prior(
        n_per_class,
        cur_transition,
        upd["est"].clean_prior,
        prior_min=3.0 / float(total_n),
        lambda_h=1.0,
        max_iter=200,
        tolerance=1e-8,
    )
    assert torch.allclose(upd["calibrated_prior"], expected_cal_pi, atol=1e-12)
    expected_cal_noise = float(1.0 - (expected_cal_pi * cur_transition.diag()).sum().item())
    assert upd["calibrated_noise_rate"] == pytest.approx(expected_cal_noise, abs=1e-12)


def test_g4_cli_args_and_provenance_sources():
    args = train_mod.parse_args(["--output", "out_g4", "--module-a-mode", "mg_dtdd"])
    assert args.module_a_mode == "mg_dtdd"
    assert train_mod.resolve_calibration_transition_source(args) == "effective"
    assert args.mg_pending_transition_blend == pytest.approx(0.10)
    assert args.mg_confirmed_transition_blend == pytest.approx(0.0)
    assert args.mg_recovery_transition_blend == pytest.approx(0.10)
    assert args.mg_min_quarantine_steps == 2
    assert args.mg_max_quarantine_steps == 3
    assert args.mg_recovery_stable_steps == 2

    args_g3 = train_mod.parse_args(["--output", "out_g3"])
    assert train_mod.resolve_calibration_transition_source(args_g3) == "raw"

    args_g3e = train_mod.parse_args([
        "--output", "out_g3e", "--module-a-mode", "none",
        "--prior-calibration-transition-source", "effective",
    ])
    assert train_mod.resolve_calibration_transition_source(args_g3e) == "effective"

    bad_args = train_mod.parse_args([
        "--output", "out_bad", "--module-a-mode", "mg_dtdd",
        "--prior-calibration-transition-source", "raw",
    ])
    with pytest.raises(ValueError):
        train_mod.resolve_calibration_transition_source(bad_args)

    prov = train_mod.collect_source_provenance()
    assert "BCL_LTN/mg_dtdd_detector.py" in prov["v2_source_sha256"]


def test_g3e_matches_g4_normal_bitwise_and_writes_g3e_report(monkeypatch: pytest.MonkeyPatch, tmp_path):
    k = 10
    n_per_class = torch.tensor([60, 50, 40, 35, 30, 25, 20, 15, 12, 8], dtype=torch.float64)
    total_n = int(n_per_class.sum().item())
    monkeypatch.setattr(train_mod, "N", total_n)

    obs_labels = torch.cat([torch.full((int(c.item()),), i, dtype=torch.long) for i, c in enumerate(n_per_class)])
    probs = torch.full((total_n, k), 0.02 / float(k - 1), dtype=torch.float64)
    probs[torch.arange(total_n), obs_labels] = 0.98
    probs[:, 0] += 0.03
    probs = probs / probs.sum(dim=1, keepdim=True)

    cur_prior = n_per_class / float(total_n)
    cur_transition = torch.eye(k, dtype=torch.float64)

    common = dict(
        confidence_power=2.0,
        shrinkage_mass=10.0,
        prior_pseudocount=1.0,
        prior_min_count=3.0,
        prior_calibration_lambda=1.0,
        prior_calibration_max_iter=200,
        prior_calibration_tolerance=1e-8,
        transition_blend=0.35,
    )
    args_g3 = SimpleNamespace(module_a_mode="none", prior_calibration_transition_source="raw", **common)
    args_g3e = SimpleNamespace(module_a_mode="none", prior_calibration_transition_source="effective", **common)
    args_g4 = SimpleNamespace(module_a_mode="mg_dtdd", prior_calibration_transition_source=None, **common)

    ctrl = _make_controller(min_history_windows=5)
    u_g3 = train_mod.execute_controlled_em_update(
        epoch=20, probs=probs, obs_tensor=obs_labels, observed_counts_tensor=n_per_class,
        cur_prior=cur_prior, cur_transition=cur_transition, args=args_g3, controller=None,
    )
    u_g3e = train_mod.execute_controlled_em_update(
        epoch=20, probs=probs, obs_tensor=obs_labels, observed_counts_tensor=n_per_class,
        cur_prior=cur_prior, cur_transition=cur_transition, args=args_g3e, controller=None,
    )
    u_g4 = train_mod.execute_controlled_em_update(
        epoch=20, probs=probs, obs_tensor=obs_labels, observed_counts_tensor=n_per_class,
        cur_prior=cur_prior, cur_transition=cur_transition, args=args_g4, controller=ctrl,
    )

    assert u_g3["calibration_transition_source"] == "raw"
    assert u_g3e["calibration_transition_source"] == "effective"
    assert u_g4["calibration_transition_source"] == "effective"
    assert u_g4["module_a"]["controller_state_after"] == "NORMAL"
    assert torch.equal(u_g3e["new_transition"], u_g4["new_transition"])
    assert torch.equal(u_g3e["calibrated_prior"], u_g4["calibrated_prior"])
    assert torch.equal(u_g3e["new_prior"], u_g4["new_prior"])
    assert u_g3e["calibrated_noise_rate"] == u_g4["calibrated_noise_rate"]
    # G3 (raw) must already differ from G3-E / G4 (effective) at Ep20
    assert not torch.allclose(u_g3["calibrated_prior"], u_g3e["calibrated_prior"])

    # Verify write_v2_report creates NTC_BCL_V21_G3E_REPORT.md for G3-E runs
    full_args = train_mod.parse_args([
        "--output", str(tmp_path), "--module-a-mode", "none",
        "--prior-calibration-transition-source", "effective",
    ])
    em_entry = {
        "raw_estimated_noise_rate": u_g3e["est"].estimated_noise_rate,
        "calibrated_estimated_noise_rate": u_g3e["calibrated_noise_rate"],
        "calibration_transition_source": "effective",
        "blended_estimated_noise_rate": 0.25,
        "blended_prior_min": float(u_g3e["new_prior"].min().item()),
        **u_g3e["fit_stats"],
        "module_a": None,
    }
    hist = [{
        "epoch": 20, "q_entropy_mean": 0.5, "denominator_weight_min": 1.0,
        "anchor_positive_mass_mean": 0.2, "em_update": em_entry,
        "prototype_health": {
            "classifier_weight_norm_min": 0.5, "classifier_weight_norm_median": 0.8,
            "classifier_weight_norm_max": 1.2, "small_weight_count": 0,
            "dir_mean_offdiag_cosine": 0.1, "dir_max_offdiag_cosine": 0.2,
            "raw_mean_offdiag_cosine": 0.1, "raw_max_offdiag_cosine": 0.2,
        },
    }]
    train_mod.write_v2_report(tmp_path, full_args, hist, {"student_rows": [], "em_audit_rows": [], "realized_noise_rate": 0.4}, None)
    rep_path = tmp_path / "NTC_BCL_V21_G3E_REPORT.md"
    assert rep_path.is_file()
    assert "NTC-BCL v2.1 G3-E Report" in rep_path.read_text(encoding="utf-8")
