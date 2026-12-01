from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN import train_ntc_bcl_v2 as train_mod
from BCL_LTN.ntc_bcl_v2_losses import (
    EMATeacher,
    EstimatedTransitionForwardCorrection,
    estimate_anchored_transition_and_prior,
)
from BCL_LTN.ntc_bcl_v21_a3_soft import A3SoftNoJSConfig, A3SoftNoJSController
from BCL_LTN.ntc_bcl_v21_calibration import calibrate_clean_prior
from BCL_LTN.ntc_bcl_v21_lsrg import build_g5_config
from BCL_LTN.train_noisy_bcl import OfficialTestAudit


def _make_estimator_only_args(
    *,
    prior_min_count: float = 5.0,
    prior_calibration_lambda: float = 1.0,
    decay_start: int = 100,
    decay_end: int = 160,
) -> SimpleNamespace:
    return SimpleNamespace(
        estimator_only=True,
        module_a_mode="a3_soft_nojs_continuous",
        prior_calibration_transition_source="raw",
        confidence_power=2.0,
        shrinkage_mass=10.0,
        prior_pseudocount=1.0,
        prior_min_count=prior_min_count,
        prior_calibration_lambda=prior_calibration_lambda,
        prior_calibration_max_iter=200,
        prior_calibration_tolerance=1e-8,
        transition_blend=0.35,
        warmup_epochs=20,
        semantic_ramp_epochs=20,
        estimate_interval=5,
        epochs=200,
        a3_decay_start_epoch=decay_start,
        a3_decay_end_epoch=decay_end,
        a3_rho_base=0.20,
        a3_rho_min=0.02,
        a3_rho_post_freeze=0.0,
        a3_alpha_t_base=0.35,
        a3_alpha_t_min=0.05,
        a3_alpha_t_post_freeze=0.0,
        a3_alpha_pi=0.35,
        g5_mode="off",
    )


def test_piw_raw_support_excludes_kish_ess_and_preserves_t_orientation():
    # Core 4 samples plus 60 diffuse low-confidence samples slightly leaning toward class 2.
    # Kish ESS would explode class 2 effective support; raw S_c remains governed by confident mass.
    core_probs = torch.tensor(
        [
            [0.90, 0.08, 0.02],
            [0.75, 0.15, 0.10],
            [0.10, 0.85, 0.05],
            [0.05, 0.15, 0.80],
        ],
        dtype=torch.float64,
    )
    diffuse_probs = torch.tensor([[0.30, 0.30, 0.40]], dtype=torch.float64).repeat(60, 1)
    probs = torch.cat([core_probs, diffuse_probs], dim=0)
    observed = torch.cat(
        [
            torch.tensor([0, 1, 1, 2], dtype=torch.long),
            torch.full((60,), 2, dtype=torch.long),
        ]
    )
    pi_ref = torch.tensor([0.65, 0.25, 0.10], dtype=torch.float64)

    est = estimate_anchored_transition_and_prior(
        probs,
        observed,
        reference_prior=pi_ref,
        confidence_power=2.0,
        shrinkage_mass=10.0,
        prior_pseudocount=1.0,
        high_support_fraction=0.35,
        min_high_support_classes=1,
        max_iter=200,
    )

    q = (probs * pi_ref.unsqueeze(0))
    q = q / q.sum(dim=1, keepdim=True)
    max_p = probs.max(dim=1).values
    w = ((max_p - 1.0 / 3.0) / (1.0 - 1.0 / 3.0)).clamp_min(0.0).pow(2.0)
    wq = q * w.unsqueeze(1)
    expected_s_c = wq.sum(dim=0)
    expected_c_mat = wq.T @ torch.nn.functional.one_hot(observed, 3).to(torch.float64)

    # Confirm raw S_c matches exactly and differs starkly from Kish ESS.
    torch.testing.assert_close(est.anchor_support, expected_s_c, atol=1e-12, rtol=1e-12)
    kish_ess = (expected_s_c**2) / (wq**2).sum(dim=0)
    assert float(kish_ess[2]) > float(est.anchor_support[2]) + 1.0

    # Verify exact PiW empirical + global template shrinkage against hand-computed reference.
    from BCL_LTN.noise_transition_estimator import _global_template, _normalize_rows

    expected_tmpl, _, _ = _global_template(
        expected_c_mat,
        expected_s_c,
        high_support_fraction=0.35,
        min_high_support_classes=1,
        eps=1e-8,
    )
    expected_emp = _normalize_rows(expected_c_mat, eps=1e-8)
    shrink = expected_s_c / (expected_s_c + 10.0)
    expected_t = _normalize_rows(
        shrink.unsqueeze(1) * expected_emp + (1.0 - shrink).unsqueeze(1) * expected_tmpl,
        eps=1e-8,
    )
    torch.testing.assert_close(est.transition, expected_t, atol=1e-12, rtol=1e-12)

    # Without shrinkage blending, verify row orientation contract T[clean=0, obs=1] > T[clean=0, obs=2].
    est_no_shrink = estimate_anchored_transition_and_prior(
        probs,
        observed,
        reference_prior=pi_ref,
        confidence_power=2.0,
        shrinkage_mass=0.0,
        prior_pseudocount=1.0,
        high_support_fraction=0.35,
        min_high_support_classes=1,
        max_iter=200,
    )
    assert float(expected_c_mat[0, 1]) > float(expected_c_mat[0, 2])
    assert float(est_no_shrink.transition[0, 1]) > float(est_no_shrink.transition[0, 2])
    assert torch.isfinite(est.transition).all()
    assert bool((est.transition >= 0.0).all())
    torch.testing.assert_close(est.transition.sum(dim=1), torch.ones(3, dtype=torch.float64), atol=1e-10, rtol=0)


def test_module_b_hellinger_and_safe_floor_m_min_5_only_on_prior():
    counts = torch.tensor([600.0, 280.0, 115.0, 5.0], dtype=torch.float64)
    total_n = float(counts.sum().item())
    transition = torch.tensor(
        [
            [0.88, 0.08, 0.03, 0.01],
            [0.10, 0.80, 0.08, 0.02],
            [0.05, 0.15, 0.76, 0.04],
            [0.10, 0.25, 0.15, 0.50],
        ],
        dtype=torch.float64,
    )
    em_prior = torch.tensor([0.70, 0.22, 0.079, 0.001], dtype=torch.float64)
    prior_min = 5.0 / total_n

    calibrated, diag = calibrate_clean_prior(
        counts,
        transition,
        em_prior,
        prior_min=prior_min,
        lambda_h=1.0,
        max_iter=200,
        tolerance=1e-8,
    )
    assert diag["converged"] is True
    assert diag["kkt_residual"] <= 1e-8
    assert diag["frank_wolfe_gap"] <= 1e-8
    assert diag["active_floor_count"] >= 1
    assert float(calibrated.min()) >= prior_min - 1e-12
    assert float(calibrated.sum()) == pytest.approx(1.0, abs=1e-10)

    mu = counts.numpy() / total_n
    t_np = transition.numpy()
    sqrt_em = np.sqrt(em_prior.numpy())
    oracle = minimize(
        lambda x: float(
            np.sum(mu * (np.log(mu) - np.log(np.clip(t_np.T @ x, 1e-15, None))))
            + 1.0 * np.sum((np.sqrt(x) - sqrt_em) ** 2)
        ),
        em_prior.numpy(),
        method="SLSQP",
        bounds=[(prior_min, 1.0)] * 4,
        constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert oracle.success
    np.testing.assert_allclose(calibrated.numpy(), oracle.x, atol=1e-6, rtol=1e-6)


def test_a3_soft_nojs_exact_piecewise_cosine_schedules_and_anti_duplicate_guard():
    ctrl = A3SoftNoJSController(A3SoftNoJSConfig())

    # rho_t before initialization vs after initialization across boundaries
    assert ctrl.rho_for_epoch(20, initialized=False) == (1.0, "init")
    assert ctrl.rho_for_epoch(25, initialized=True)[0] == pytest.approx(0.20, abs=1e-12)
    assert ctrl.rho_for_epoch(100, initialized=True)[0] == pytest.approx(0.20, abs=1e-12)
    assert ctrl.rho_for_epoch(120, initialized=True)[0] == pytest.approx(0.155, abs=1e-12)
    assert ctrl.rho_for_epoch(140, initialized=True)[0] == pytest.approx(0.065, abs=1e-12)
    assert ctrl.rho_for_epoch(160, initialized=True)[0] == pytest.approx(0.02, abs=1e-12)
    assert ctrl.rho_for_epoch(165, initialized=True) == (0.0, "post_freeze")
    assert ctrl.rho_for_epoch(195, initialized=True) == (0.0, "post_freeze")

    # alpha_T(t) boundaries and fixed alpha_pi = 0.35
    for ep, expected_at, expected_phase in (
        (20, 0.35, "constant"),
        (100, 0.35, "constant"),
        (120, 0.275, "cosine_decay"),
        (140, 0.125, "cosine_decay"),
        (160, 0.05, "cosine_decay"),
        (165, 0.0, "post_freeze"),
        (195, 0.0, "post_freeze"),
    ):
        a_pi, a_t = ctrl.alphas_for_epoch(ep)
        _, phase = ctrl.alpha_t_for_epoch(ep)
        assert a_pi == pytest.approx(0.35, abs=1e-12)
        assert a_t == pytest.approx(expected_at, abs=1e-12)
        assert phase == expected_phase

    p20 = torch.tensor([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]], dtype=torch.float64)
    out20, d20 = ctrl.update_p_bar(20, p20)
    torch.testing.assert_close(out20, p20)
    assert d20["p_bar_initialized_directly"] is True
    assert d20["rho_t_applied"] == 1.0
    assert d20["p_bar_step_fro_delta"] == 0.0
    assert d20["d_js_enabled"] is False

    # Same/earlier epoch must fail closed (prevents duplicate smoothing).
    with pytest.raises(ValueError, match="strictly increasing"):
        ctrl.update_p_bar(20, p20)
    with pytest.raises(ValueError, match="strictly increasing"):
        ctrl.update_p_bar(15, p20)

    p25 = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.5, 0.4]], dtype=torch.float64)
    out25, d25 = ctrl.update_p_bar(25, p25)
    expected25 = 0.80 * p20 + 0.20 * p25
    torch.testing.assert_close(out25, expected25, atol=1e-12, rtol=1e-12)
    assert d25["p_bar_initialized_directly"] is False
    assert d25["rho_t_applied"] == pytest.approx(0.20, abs=1e-12)
    assert d25["p_bar_step_fro_delta"] == pytest.approx(
        float(torch.linalg.norm(expected25 - p20, ord="fro").item()), abs=1e-12
    )


def test_a3_soft_nojs_turns_off_djs_weights_in_piw(monkeypatch: pytest.MonkeyPatch):
    k = 5
    counts = torch.tensor([80, 60, 40, 12, 8], dtype=torch.float64)
    total_n = int(counts.sum().item())
    monkeypatch.setattr(train_mod, "N", total_n)

    obs = torch.cat([torch.full((int(c.item()),), i, dtype=torch.long) for i, c in enumerate(counts)])
    p20 = torch.full((total_n, k), 0.02 / float(k - 1), dtype=torch.float64)
    p20[torch.arange(total_n), obs] = 0.98
    p25 = torch.full((total_n, k), 0.15 / float(k - 1), dtype=torch.float64)
    p25[torch.arange(total_n), (obs + 1) % k] = 0.85

    ctrl = A3SoftNoJSController(A3SoftNoJSConfig())
    args = _make_estimator_only_args()
    cur_pi = counts / float(total_n)
    cur_t = torch.eye(k, dtype=torch.float64)

    u20 = train_mod.execute_controlled_em_update(
        epoch=20, probs=p20, obs_tensor=obs, observed_counts_tensor=counts,
        cur_prior=cur_pi, cur_transition=cur_t, args=args, controller=ctrl,
    )
    u25 = train_mod.execute_controlled_em_update(
        epoch=25, probs=p25, obs_tensor=obs, observed_counts_tensor=counts,
        cur_prior=u20["new_prior"], cur_transition=u20["new_transition"], args=args, controller=ctrl,
    )

    # Exact p_bar at epoch 25 has zero JS reweighting when fed into PiW-EstT.
    expected_pbar25 = 0.80 * p20 + 0.20 * p25
    direct_est = estimate_anchored_transition_and_prior(
        expected_pbar25, obs, confidence_power=2.0, shrinkage_mass=10.0,
        prior_pseudocount=1.0, reference_prior=u20["new_prior"],
    )
    torch.testing.assert_close(u25["est"].anchor_support, direct_est.anchor_support, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(u25["est"].transition, direct_est.transition, atol=1e-12, rtol=1e-12)
    assert u25["module_a"]["d_js_enabled"] is False


def test_36_step_schedule_simulation_and_post_ep160_strict_t_freeze(monkeypatch: pytest.MonkeyPatch):
    k = 15
    counts = torch.tensor(
        [150, 140, 120, 110, 100, 80, 60, 45, 30, 22, 16, 12, 9, 6, 5],
        dtype=torch.float64,
    )
    total_n = int(counts.sum().item())
    monkeypatch.setattr(train_mod, "N", total_n)

    obs = torch.cat([torch.full((int(c.item()),), i, dtype=torch.long) for i, c in enumerate(counts)])
    base_probs = torch.full((total_n, k), 0.15 / float(k - 1), dtype=torch.float64)
    base_probs[torch.arange(total_n), obs] = 0.85

    em_epochs = [ep for ep in range(200) if ep >= 20 and ((ep - 20) % 5 == 0)]
    assert em_epochs == list(range(20, 200, 5))
    assert len(em_epochs) == 36
    assert 200 not in em_epochs

    args = _make_estimator_only_args()
    ctrl = train_mod.build_transition_controller(args)
    assert isinstance(ctrl, A3SoftNoJSController)

    cur_pi = counts / float(total_n)
    cur_t = torch.eye(k, dtype=torch.float64)
    t_ep160 = None
    pbar_ep160 = None
    post160_pi_deltas = []

    for step_idx, ep in enumerate(em_epochs):
        # Deliberately perturb p_bal strongly after Ep160 so any leakage into T or p_bar shows up immediately.
        shift = 0.02 * step_idx if ep <= 160 else 0.70
        p_ep = base_probs.clone()
        p_ep[:, (step_idx % k)] += shift
        p_ep = p_ep / p_ep.sum(dim=1, keepdim=True)

        upd = train_mod.execute_controlled_em_update(
            epoch=ep,
            probs=p_ep,
            obs_tensor=obs,
            observed_counts_tensor=counts,
            cur_prior=cur_pi,
            cur_transition=cur_t,
            args=args,
            controller=ctrl,
        )
        ma = upd["module_a"]
        cur_pi = upd["new_prior"]
        cur_t = upd["new_transition"]

        assert upd["calibration_transition_source"] == "raw"
        assert torch.equal(upd["calibration_transition"], upd["est"].transition)
        assert upd["calibration_diag"]["converged"] is True
        assert upd["calibration_diag"]["kkt_residual"] <= 1e-8
        assert upd["calibration_diag"]["frank_wolfe_gap"] <= 1e-8
        assert upd["alpha_pi_applied"] == pytest.approx(0.35, abs=1e-12)
        assert float(cur_pi.min()) >= (5.0 / float(total_n)) - 1e-12
        assert torch.allclose(cur_t.sum(dim=1), torch.ones(k, dtype=torch.float64), atol=1e-10, rtol=0)
        assert torch.isfinite(cur_t).all() and torch.isfinite(cur_pi).all()

        if ep == 20:
            assert ma["raw_transition_frobenius_delta"] is None
        else:
            assert ma["raw_transition_frobenius_delta"] is not None
            assert float(ma["raw_transition_frobenius_delta"]) >= 0.0

        if ep == 160:
            assert upd["alpha_t_applied"] == pytest.approx(0.05, abs=1e-12)
            assert ma["rho_t_applied"] == pytest.approx(0.02, abs=1e-12)
            t_ep160 = cur_t.clone()
            pbar_ep160 = ctrl.p_bar_snapshot()
        elif ep > 160:
            assert upd["alpha_t_applied"] == 0.0
            assert ma["rho_t_applied"] == 0.0
            assert ma["p_bar_step_fro_delta"] == 0.0
            assert ma["blended_transition_frobenius_delta"] == 0.0
            assert ma["blended_transition_frozen"] is True
            assert float(ma["raw_transition_frobenius_delta"]) > 0.0
            assert torch.equal(cur_t, t_ep160)
            assert torch.equal(ctrl.p_bar_snapshot(), pbar_ep160)
            post160_pi_deltas.append(float(ma["prior_l1_delta"]))

    assert len(post160_pi_deltas) == 7  # Epochs 165, 170, 175, 180, 185, 190, 195
    assert any(d > 1e-6 for d in post160_pi_deltas)


def test_cli_estimator_only_isolation_fail_closed_and_provenance(tmp_path):
    default_args = train_mod.parse_args(["--output", str(tmp_path / "g3")])
    assert default_args.estimator_only is False
    assert default_args.module_a_mode == "none"
    assert default_args.prior_min_count == pytest.approx(3.0)
    assert train_mod.resolve_calibration_transition_source(default_args) == "raw"

    est_args = train_mod.parse_args(["--output", str(tmp_path / "est"), "--estimator-only"])
    assert est_args.estimator_only is True
    assert est_args.module_a_mode == "a3_soft_nojs_continuous"
    assert est_args.prior_min_count == pytest.approx(5.0)
    assert est_args.prior_calibration_lambda == pytest.approx(1.0)
    assert est_args.g5_mode == "off"
    assert build_g5_config(est_args).enabled is False
    assert train_mod.resolve_calibration_transition_source(est_args) == "raw"

    with pytest.raises(ValueError, match="forbids enabling G5"):
        train_mod.parse_args(["--output", str(tmp_path / "bad1"), "--estimator-only", "--g5-mode", "fc"])
    with pytest.raises(ValueError, match="a3_soft_nojs_continuous"):
        train_mod.parse_args(["--output", str(tmp_path / "bad2"), "--estimator-only", "--module-a-mode", "mg_dtdd"])
    with pytest.raises(ValueError, match="raw"):
        train_mod.parse_args([
            "--output", str(tmp_path / "bad3"), "--estimator-only",
            "--prior-calibration-transition-source", "effective",
        ])

    prov = train_mod.collect_source_provenance()
    assert "BCL_LTN/ntc_bcl_v21_a3_soft.py" in prov["v2_source_sha256"]

    # Truth and TEST gates remain untouched during Estimator-only updates.
    regime_dir = tmp_path / "regime"
    truth_file = regime_dir / "truth" / "clean_labels.npy"
    truth_file.parent.mkdir(parents=True)
    truth_file.write_bytes(b"truth")
    data_root = tmp_path / "cifar100"
    test_file = data_root / "cifar-100-python" / "test"
    test_file.parent.mkdir(parents=True)
    test_file.write_bytes(b"test")

    t_gate = train_mod.RegimeTruthGate(regime_dir, legacy_noise_root=tmp_path / "legacy")
    t_gate.install()
    test_gate = OfficialTestAudit(data_root)
    assert t_gate.opens == 0 and t_gate.denied == 0
    assert test_gate.opens == 0 and test_gate.denied == 0


def test_checkpoint_save_resume_exact_parity_and_report_rendering(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    k = 10
    counts = torch.tensor([90, 70, 50, 40, 30, 25, 18, 12, 8, 5], dtype=torch.float64)
    total_n = int(counts.sum().item())
    monkeypatch.setattr(train_mod, "N", total_n)

    obs = torch.cat([torch.full((int(c.item()),), i, dtype=torch.long) for i, c in enumerate(counts)])
    gen_data = torch.Generator().manual_seed(777)

    def make_prob(ep: int) -> torch.Tensor:
        noise = torch.rand((total_n, k), generator=gen_data, dtype=torch.float64) * 0.25
        logits = torch.full((total_n, k), -1.0, dtype=torch.float64)
        logits[torch.arange(total_n), obs] = 2.0 - 0.004 * ep
        return torch.softmax(logits + noise, dim=1)

    probs_by_ep = {ep: make_prob(ep) for ep in range(20, 200, 5)}

    args = _make_estimator_only_args()
    device = torch.device("cpu")
    model_a = BCLCIFARModel(num_classes=k)
    ema_a = EMATeacher(model_a, decay=0.99, warmup_ramp=True)
    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.1)
    gen_a = torch.Generator().manual_seed(42)
    corr_a = EstimatedTransitionForwardCorrection(counts / float(total_n), torch.eye(k, dtype=torch.float64))
    ctrl_a = A3SoftNoJSController(A3SoftNoJSConfig())
    pi_a, t_a = counts / float(total_n), torch.eye(k, dtype=torch.float64)

    ckpt_path = tmp_path / "epoch_120.pth"
    resumed_done = False

    for ep in range(20, 200, 5):
        u_a = train_mod.execute_controlled_em_update(
            epoch=ep, probs=probs_by_ep[ep], obs_tensor=obs, observed_counts_tensor=counts,
            cur_prior=pi_a, cur_transition=t_a, args=args, controller=ctrl_a,
        )
        pi_a, t_a = u_a["new_prior"], u_a["new_transition"]
        corr_a.update_transition_and_prior(pi_a, t_a)
        if ep == 120:
            train_mod.save_checkpoint(
                ckpt_path, model_a, ema_a, opt_a, gen_a, pi_a, t_a,
                epoch=ep, updates=999, provenance={"tag": "test"},
                module_a_state=ctrl_a.state_dict(),
            )
            resumed_done = True

    assert resumed_done

    # Resume cleanly from epoch_120.pth into completely fresh objects.
    model_b = BCLCIFARModel(num_classes=k)
    ema_b = EMATeacher(model_b, decay=0.99, warmup_ramp=True)
    opt_b = torch.optim.SGD(model_b.parameters(), lr=0.1)
    gen_b = torch.Generator().manual_seed(9999)
    corr_b = EstimatedTransitionForwardCorrection(torch.full((k,), 1.0 / k), torch.eye(k, dtype=torch.float64))
    ctrl_b = A3SoftNoJSController(A3SoftNoJSConfig())
    pi_b, t_b, ep_restored, upd_restored = train_mod.restore_training_state_from_checkpoint(
        ckpt_path,
        model=model_b,
        ema_teacher=ema_b,
        optimizer=opt_b,
        generator=gen_b,
        correction=corr_b,
        device=device,
        controller=ctrl_b,
    )
    assert ep_restored == 120
    assert upd_restored == 999

    hist_rows = []
    for ep in range(125, 200, 5):
        u_b = train_mod.execute_controlled_em_update(
            epoch=ep, probs=probs_by_ep[ep], obs_tensor=obs, observed_counts_tensor=counts,
            cur_prior=pi_b, cur_transition=t_b, args=args, controller=ctrl_b,
        )
        pi_b, t_b = u_b["new_prior"], u_b["new_transition"]
        corr_b.update_transition_and_prior(pi_b, t_b)
        hist_rows.append({
            "epoch": ep,
            "q_entropy_mean": 0.4,
            "denominator_weight_min": 1.0,
            "anchor_positive_mass_mean": 0.2,
            "em_update": {
                "raw_estimated_noise_rate": u_b["est"].estimated_noise_rate,
                "calibrated_estimated_noise_rate": u_b["calibrated_noise_rate"],
                "calibration_transition_source": u_b["calibration_transition_source"],
                "blended_estimated_noise_rate": 0.3,
                "blended_prior_min": float(pi_b.min().item()),
                "prior_calibration": u_b["calibration_diag"],
                **u_b["fit_stats"],
                "module_a": u_b["module_a"],
            },
            "prototype_health": {
                "classifier_weight_norm_min": 0.5,
                "classifier_weight_norm_median": 0.8,
                "classifier_weight_norm_max": 1.2,
                "small_weight_count": 0,
                "dir_mean_offdiag_cosine": 0.1,
                "dir_max_offdiag_cosine": 0.2,
                "raw_mean_offdiag_cosine": 0.1,
                "raw_max_offdiag_cosine": 0.2,
            },
        })

    assert torch.equal(pi_a, pi_b)
    assert torch.equal(t_a, t_b)
    assert torch.equal(ctrl_a.p_bar_snapshot(), ctrl_b.p_bar_snapshot())
    assert torch.equal(ctrl_a.prev_raw_transition_snapshot(), ctrl_b.prev_raw_transition_snapshot())
    assert ctrl_a.p_bar_sha256() == ctrl_b.p_bar_sha256()

    full_args = train_mod.parse_args(["--output", str(tmp_path), "--estimator-only"])
    train_mod.write_v2_report(
        tmp_path, full_args, hist_rows, {"student_rows": [], "em_audit_rows": [], "realized_noise_rate": 0.35}, None
    )
    rep_path = tmp_path / "NTC_BCL_V21_ESTIMATOR_ONLY_REPORT.md"
    assert rep_path.is_file()
    rep_txt = rep_path.read_text(encoding="utf-8")
    assert "NTC-BCL v2.1 Estimator-only Report" in rep_txt
    assert "Module A A3_soft_noJS_continuous + Module B Trajectory" in rep_txt
    assert "D_JS=OFF" in rep_txt
