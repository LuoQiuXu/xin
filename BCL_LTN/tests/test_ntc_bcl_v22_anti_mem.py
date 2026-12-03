from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN import train_ntc_bcl_v2 as train_mod
from BCL_LTN.ntc_bcl_v2_losses import (
    EMATeacher,
    EstimatedTransitionForwardCorrection,
    NoiseAwareSoftBalancedContrastiveLossV2,
)
from BCL_LTN.ntc_bcl_v22_anti_mem import (
    EvalTeacherProbabilityCache,
    PostMilestoneAntiMemConfig,
    build_v22_config,
    compute_reconciled_forward_and_consistency,
)


def _sample_correction() -> EstimatedTransitionForwardCorrection:
    pi = torch.tensor([0.70, 0.25, 0.05], dtype=torch.float64)
    T = torch.tensor(
        [
            [0.70, 0.20, 0.10],
            [0.15, 0.65, 0.20],
            [0.10, 0.30, 0.60],
        ],
        dtype=torch.float64,
    )
    return EstimatedTransitionForwardCorrection(pi, T)


def test_v22_config_and_cli_presets(tmp_path: Path):
    args = train_mod.parse_args(
        ["--regime", "cifar100n_real", "--output", str(tmp_path / "out"), "--v22-stabilized"]
    )
    assert args.v22_stabilized is True
    assert args.estimator_only is True
    assert args.module_a_mode == "a3_soft_nojs_continuous"
    assert args.prior_calibration_transition_source == "raw"
    assert args.prior_min_count == pytest.approx(5.0)
    assert args.post_milestone_mode == "reconciled_cons"
    assert train_mod.resolve_method_mode(args) == "v22_stabilized"

    cfg = build_v22_config(args)
    assert cfg.enabled is True
    assert cfg.post_freeze_ema_decay == pytest.approx(0.996)
    assert cfg.beta_max == pytest.approx(0.60)
    assert cfg.consistency_weight == pytest.approx(0.15)
    assert cfg.is_active_for_epoch(160) is False
    assert cfg.is_active_for_epoch(161) is True

    with pytest.raises(ValueError):
        train_mod.parse_args(
            ["--output", str(tmp_path / "bad1"), "--legacy-v2-em", "--v22-stabilized"]
        )
    with pytest.raises(ValueError):
        train_mod.parse_args(
            ["--output", str(tmp_path / "bad2"), "--v22-stabilized", "--g5-mode", "fc"]
        )
    with pytest.raises(ValueError):
        train_mod.parse_args(
            ["--output", str(tmp_path / "bad3"), "--v22-stabilized", "--post-milestone-mode", "off"]
        )
    with pytest.raises(ValueError):
        train_mod.parse_args(
            ["--output", str(tmp_path / "bad4"), "--resume-checkpoint", str(tmp_path / "c.pth")]
        )


def test_eval_teacher_cache_lookup_and_parity():
    src = torch.tensor([10, 4, 25], dtype=torch.long)
    obs = torch.tensor([2, 0, 1], dtype=torch.long)
    cache = EvalTeacherProbabilityCache(src, obs)
    with pytest.raises(RuntimeError):
        cache.lookup_batch(torch.tensor([10]), torch.tensor([2]))
    probs = torch.tensor(
        [
            [0.1, 0.2, 0.7],
            [0.8, 0.1, 0.1],
            [0.2, 0.6, 0.2],
        ],
        dtype=torch.float32,
    )
    cache.update(epoch=160, teacher_probs=probs)
    got = cache.lookup_batch(torch.tensor([25, 10]), torch.tensor([1, 2]))
    assert torch.allclose(got[0], probs[2])
    assert torch.allclose(got[1], probs[0])
    with pytest.raises(RuntimeError):
        cache.lookup_batch(torch.tensor([25]), torch.tensor([0]))


def test_reconciled_loss_matches_forward_correction_at_zero_beta():
    corr = _sample_correction()
    cfg = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        beta_max=0.0,
        consistency_weight=0.0,
    )
    v1_logits = torch.tensor([[1.5, -0.4, 0.2], [-1.0, 2.0, 0.3]], dtype=torch.float32, requires_grad=True)
    teacher_probs = F.softmax(torch.tensor([[-2.0, 0.5, 3.0], [3.0, -1.0, 0.0]], dtype=torch.float32), dim=1)
    observed = torch.tensor([0, 2], dtype=torch.long)

    lc_v22, cons_v22, diag = compute_reconciled_forward_and_consistency(
        v1_logits, teacher_probs, observed, corr, cfg
    )
    lc_ref = corr(v1_logits, observed)

    assert torch.allclose(lc_v22, lc_ref, atol=1e-6)
    assert diag["v22_beta_mean"] == pytest.approx(0.0)
    assert float(cons_v22.item()) >= 0.0


def test_agreed_samples_have_zero_consistency_drag_and_outliers_are_reconciled():
    corr = _sample_correction()
    cfg = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        beta_max=0.85,
        agreement_power=2.0,
        consistency_weight=0.25,
    )
    # Single agreed clean sample (observed class 2 == argmax of teacher_probs) -> zero cons_loss, exact FC!
    p_clean = F.softmax(torch.tensor([[-2.0, -1.0, 3.0]], dtype=torch.float32), dim=1)
    v1_clean = torch.tensor([[0.2, -0.3, 1.0]], dtype=torch.float32, requires_grad=True)
    obs_clean = torch.tensor([2], dtype=torch.long)
    lc_clean, cons_clean, diag_clean = compute_reconciled_forward_and_consistency(
        v1_clean, p_clean, obs_clean, corr, cfg
    )
    assert float(cons_clean.item()) == pytest.approx(0.0, abs=1e-7)
    assert diag_clean["v22_beta_mean"] == pytest.approx(0.0, abs=1e-7)
    assert torch.allclose(lc_clean, corr(v1_clean, obs_clean), atol=1e-6)

    # Batch with head/tail symmetric disagreement: s_few == s_many -> identical beta and weaker wrong-label pull
    teacher_probs = F.softmax(
        torch.tensor(
            [
                [-1.0, -1.0, 3.0],
                [3.0, -1.0, -1.0],
                [-1.0, -1.0, 3.0],
            ],
            dtype=torch.float32,
        ),
        dim=1,
    )
    observed = torch.tensor([2, 2, 0], dtype=torch.long)
    v1_logits = torch.zeros_like(teacher_probs, requires_grad=True)
    lc_loss, cons_loss, diag = compute_reconciled_forward_and_consistency(
        v1_logits, teacher_probs, observed, corr, cfg
    )
    g_v22 = torch.autograd.grad(lc_loss + cfg.consistency_weight * cons_loss, v1_logits)[0]
    v1_ref = torch.zeros_like(teacher_probs, requires_grad=True)
    g_ref = torch.autograd.grad(corr(v1_ref, observed), v1_ref)[0]
    assert float(g_v22[1, 2].item()) > float(g_ref[1, 2].item())

    s_few = float(teacher_probs[1, 2] / teacher_probs[1].max())
    s_many = float(teacher_probs[2, 0] / teacher_probs[2].max())
    assert s_few == pytest.approx(s_many, abs=1e-6)
    expected_beta_mean = cfg.beta_max * (2.0 * ((1.0 - s_few) ** 2)) / 3.0
    assert diag["v22_beta_mean"] == pytest.approx(expected_beta_mean, abs=1e-5)


def test_ema_teacher_decay_override_and_sgd_step_v22():
    torch.manual_seed(0)
    model = BCLCIFARModel()
    ema = EMATeacher(model, decay=0.99, warmup_ramp=True)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    alpha = ema.update(model, decay_override=0.998)
    assert alpha == pytest.approx(0.998)
    with pytest.raises(ValueError):
        ema.update(model, decay_override=1.0)

    pi = torch.full((100,), 1.0 / 100.0, dtype=torch.float64)
    T = 0.7 * torch.eye(100, dtype=torch.float64) + 0.3 / 99.0 * (1.0 - torch.eye(100, dtype=torch.float64))
    corr = EstimatedTransitionForwardCorrection(pi, T)
    contrastive = NoiseAwareSoftBalancedContrastiveLossV2(num_classes=100, temperature=0.1)
    opt = torch.optim.SGD(model.parameters(), lr=0.015, momentum=0.9, weight_decay=5e-4)
    views = (
        torch.randn(8, 3, 32, 32),
        torch.randn(8, 3, 32, 32),
        torch.randn(8, 3, 32, 32),
    )
    observed = torch.randint(0, 100, (8,), dtype=torch.long)
    eval_probs = torch.full((8, 100), 0.01, dtype=torch.float32)
    cfg = PostMilestoneAntiMemConfig(mode="reconciled_cons", post_freeze_ema_decay=0.998)

    step = train_mod.sgd_step_v2(
        model,
        ema,
        views,
        observed,
        corr,
        contrastive,
        opt,
        torch.device("cpu"),
        semantic_ramp=1.0,
        q_temperature=1.0,
        prototype_input_mode="direction",
        v22_cfg=cfg,
        v22_active=True,
        v22_teacher_bal_probs=eval_probs,
        smoke=True,
    )
    assert step["ema_alpha"] == pytest.approx(0.998)
    assert math.isfinite(float(step["loss_cons"]))
    assert 0.0 <= float(step["v22_beta_mean"]) <= cfg.beta_max
    assert step["expected_grad_none"] == []

    step_warm = train_mod.sgd_step_v2(
        model,
        ema,
        views,
        observed,
        corr,
        contrastive,
        opt,
        torch.device("cpu"),
        semantic_ramp=0.0,
        q_temperature=1.0,
        prototype_input_mode="direction",
        v22_cfg=cfg,
        v22_active=True,
        v22_teacher_bal_probs=eval_probs,
        smoke=True,
    )
    assert all(n.startswith("prototype_mlp.") for n in step_warm["expected_grad_none"])
    assert len(step_warm["expected_grad_none"]) > 0


def test_correction_update_and_checkpoint_restore_device_safety(tmp_path: Path):
    corr = _sample_correction()
    pi = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    T = torch.eye(3, dtype=torch.float64)
    if torch.cuda.is_available():
        corr = corr.to("cuda:0")
        corr.update_transition_and_prior(pi.to("cuda:0"), T.to("cuda:0"))
    corr.update_transition_and_prior(pi, T)

    model = BCLCIFARModel()
    ema = EMATeacher(model, decay=0.99, warmup_ramp=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    gen = torch.Generator().manual_seed(42)
    ctrl = train_mod.A3SoftNoJSController(train_mod.A3SoftNoJSConfig())
    p_bar = torch.full((10, 100), 0.01, dtype=torch.float64)
    ctrl.update_p_bar(20, p_bar)
    ctrl.record_raw_transition(torch.eye(100, dtype=torch.float64))

    ckpt_path = tmp_path / "ckpt.pth"
    pi_100 = torch.full((100,), 0.01, dtype=torch.float64)
    T_100 = torch.eye(100, dtype=torch.float64)
    train_mod.save_checkpoint(
        ckpt_path, model, ema, opt, gen, pi_100, T_100, 160, 6880, {"mode": "test"}, module_a_state=ctrl.state_dict(), seed=43
    )
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    corr_100 = EstimatedTransitionForwardCorrection(pi_100, T_100).to(dev)
    ctrl2 = train_mod.A3SoftNoJSController(train_mod.A3SoftNoJSConfig())
    out_pi, out_t, out_ep, out_upd = train_mod.restore_training_state_from_checkpoint(
        ckpt_path,
        model=model.to(dev),
        ema_teacher=EMATeacher(model, decay=0.99),
        optimizer=opt,
        generator=gen,
        correction=corr_100,
        device=dev,
        controller=ctrl2,
    )
    assert out_ep == 160 and out_upd == 6880
    assert torch.allclose(out_pi, pi_100) and torch.allclose(out_t, T_100)


def test_v23_causal_cache_blocks_future_or_missing_history_and_logs_sha():
    src = torch.tensor([3, 8, 12], dtype=torch.long)
    obs = torch.tensor([0, 1, 2], dtype=torch.long)
    cache = EvalTeacherProbabilityCache(src, obs)
    probs_155 = torch.tensor(
        [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.2, 0.2, 0.6]],
        dtype=torch.float32,
    )
    probs_160 = torch.tensor(
        [[0.75, 0.15, 0.10], [0.60, 0.30, 0.10], [0.25, 0.20, 0.55]],
        dtype=torch.float32,
    )
    anchor_160 = torch.tensor([1.0, 4.0, 8.0], dtype=torch.float32)

    cache.update(epoch=155, teacher_probs=probs_155)
    # Require causal stability fails when only 1 snapshot exists
    with pytest.raises(RuntimeError):
        cache.lookup_batch_with_reliability(
            torch.tensor([3, 8]), torch.tensor([0, 1]), current_epoch=161, require_causal_history=True
        )
    # Non-monotonic epoch update rejected
    with pytest.raises(RuntimeError):
        cache.update(epoch=155, teacher_probs=probs_160)

    cache.update(epoch=160, teacher_probs=probs_160, anchor_support=anchor_160)
    # Same-epoch or future-cache query rejected
    with pytest.raises(RuntimeError):
        cache.lookup_batch_with_reliability(
            torch.tensor([3, 8]), torch.tensor([0, 1]), current_epoch=160, require_causal_history=True
        )

    cur_p, stab, anc = cache.lookup_batch_with_reliability(
        torch.tensor([12, 8, 3]), torch.tensor([2, 1, 0]), current_epoch=161, require_causal_history=True
    )
    assert torch.allclose(cur_p, probs_160[[2, 1, 0]])
    # id 12: argmax 2->2 (True), id 8: argmax 1->0 (False), id 3: argmax 0->0 (True)
    assert stab.tolist() == [True, False, True]
    assert torch.allclose(anc, anchor_160)

    audit = cache.export_leakage_audit()
    assert audit["uses_oracle_truth"] is False
    assert audit["all_lookups_strictly_causal"] is True
    assert audit["num_updates"] == 2
    assert audit["epoch_lookups"][0]["query_epoch"] == 161
    assert audit["epoch_lookups"][0]["used_cur_epoch"] == 160
    assert audit["epoch_lookups"][0]["used_prev_epoch"] == 155
    assert len(audit["epoch_lookups"][0]["used_cur_sha256"]) == 64


def test_v23_r1_and_r2_gate_reliability_exact_math():
    corr = _sample_correction()
    cfg_off = PostMilestoneAntiMemConfig(
        mode="reconciled_cons", beta_max=0.60, consistency_weight=0.15, gate_reliability_mode="off"
    )
    cfg_r1 = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        beta_max=0.60,
        consistency_weight=0.15,
        gate_reliability_mode="r1",
        conf_threshold=0.50,
        unstable_multiplier=0.25,
    )
    cfg_r2 = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        beta_max=0.60,
        consistency_weight=0.15,
        gate_reliability_mode="r2",
        conf_threshold=0.50,
        unstable_multiplier=0.25,
        support_tau=4.0,
        support_floor=0.25,
    )
    # Sample 0: low confidence p_max=0.40, unstable -> r_conf=0.80, r_stable=0.25, obs=2 (low anchor=0.8 -> r_sup=0.25)
    # Sample 1: high confidence p_max=0.80, stable -> r_conf=1.0, r_stable=1.0, obs=0 (high anchor=6.0 -> r_sup=1.0)
    teacher_probs = torch.tensor(
        [[0.40, 0.35, 0.25], [0.10, 0.80, 0.10]],
        dtype=torch.float32,
    )
    observed = torch.tensor([2, 0], dtype=torch.long)
    stable_mask = torch.tensor([False, True], dtype=torch.bool)
    anchor_support = torch.tensor([6.0, 4.0, 0.8], dtype=torch.float32)
    v1_logits = torch.zeros_like(teacher_probs, requires_grad=True)

    _, _, d_off = compute_reconciled_forward_and_consistency(v1_logits, teacher_probs, observed, corr, cfg_off)
    lc_r1, cons_r1, d_r1 = compute_reconciled_forward_and_consistency(
        v1_logits, teacher_probs, observed, corr, cfg_r1, sample_stable_mask=stable_mask
    )
    lc_r2, cons_r2, d_r2 = compute_reconciled_forward_and_consistency(
        v1_logits,
        teacher_probs,
        observed,
        corr,
        cfg_r2,
        sample_stable_mask=stable_mask,
        class_anchor_support=anchor_support,
    )
    assert math.isfinite(float(lc_r1.item())) and math.isfinite(float(cons_r2.item()))
    assert d_r1["v22_raw_beta_mean"] == pytest.approx(d_off["v22_beta_mean"], abs=1e-6)
    assert d_r1["v22_beta_mean"] < d_off["v22_beta_mean"]
    assert d_r2["v22_beta_mean"] < d_r1["v22_beta_mean"]
    assert d_r1["v22_rel_conf_mean"] == pytest.approx((0.80 + 1.0) / 2.0, abs=1e-6)
    assert d_r1["v22_rel_stable_mean"] == pytest.approx((0.25 + 1.0) / 2.0, abs=1e-6)
    assert d_r1["v22_rel_support_mean"] == pytest.approx(1.0, abs=1e-6)
    assert d_r2["v22_rel_support_mean"] == pytest.approx((0.25 + 1.0) / 2.0, abs=1e-6)


def test_v23_cli_and_ablation_a0_a4_presets_isolated(tmp_path: Path):
    args_r1 = train_mod.parse_args(
        ["--regime", "cifar100n_real", "--output", str(tmp_path / "r1"), "--v22-stabilized", "--v22-gate-reliability-mode", "r1"]
    )
    args_r2 = train_mod.parse_args(
        ["--regime", "cifar100n_real", "--output", str(tmp_path / "r2"), "--v22-stabilized", "--v22-gate-reliability-mode", "r2"]
    )
    assert train_mod.resolve_method_mode(args_r1) == "v23_r1_gate_reliability"
    assert train_mod.resolve_method_mode(args_r2) == "v23_r2_gate_reliability_support"

    from BCL_LTN.prepare_v22_ablation_and_lr_protocol import build_ablation_specs

    specs = build_ablation_specs(seed=44)
    assert [s["group"] for s in specs] == ["A0", "A1", "A2", "A3", "A4"]
    for s in specs:
        parsed = train_mod.parse_args(s["cli_args"])
        assert getattr(parsed, "v22_gate_reliability_mode", "off") == "off"



def _legacy_r2_shared_gate_reference(
    v1_logits: torch.Tensor,
    teacher_bal_probs: torch.Tensor,
    observed: torch.Tensor,
    correction: EstimatedTransitionForwardCorrection,
    cfg: PostMilestoneAntiMemConfig,
    *,
    sample_stable_mask: torch.Tensor,
    class_anchor_support: torch.Tensor,
    eps: float = 1e-12,
):
    """Frozen pre-R3 shared-gate equations, retained as a numerical regression oracle."""
    batch_size, num_classes = v1_logits.shape
    teacher_bal = teacher_bal_probs.detach().to(device=v1_logits.device, dtype=v1_logits.dtype)
    teacher_bal = teacher_bal / teacher_bal.sum(dim=1, keepdim=True).clamp_min(eps)
    targets = observed.to(device=v1_logits.device, dtype=torch.long)

    with torch.no_grad():
        row_idx = torch.arange(batch_size, device=v1_logits.device)
        teacher_bal_obs = teacher_bal[row_idx, targets]
        teacher_bal_max = teacher_bal.max(dim=1).values.clamp_min(eps)
        s_ratio = (teacher_bal_obs / teacher_bal_max).clamp(0.0, 1.0)
        contradiction_gate = (1.0 - s_ratio).clamp_min(0.0).pow(float(cfg.agreement_power))
        raw_beta = float(cfg.beta_max) * contradiction_gate
        stable = sample_stable_mask.to(device=v1_logits.device, dtype=torch.bool)
        r_conf = (teacher_bal_max / float(cfg.conf_threshold)).clamp(0.0, 1.0)
        r_stable = torch.where(
            stable,
            torch.ones_like(r_conf),
            torch.full_like(r_conf, float(cfg.unstable_multiplier)),
        )
        stable_frac = float(stable.float().mean().item())
        anc = class_anchor_support.to(device=v1_logits.device, dtype=v1_logits.dtype)
        r_support = (anc[targets] / float(cfg.support_tau)).clamp(
            float(cfg.support_floor), 1.0
        )
        effective_gate = contradiction_gate * r_conf * r_stable * r_support
        beta = float(cfg.beta_max) * effective_gate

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
    # F.kl_div(input=student_log_prob, target=teacher_prob) is KL(teacher || student).
    per_sample_kl = F.kl_div(stu_bal_log_tau, teacher_bal_tau, reduction="none").sum(dim=1)
    cons_loss = (effective_gate * per_sample_kl).mean() * (tau * tau)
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
    return lc_loss, cons_loss, diag


def test_v23_r3_both_scope_is_exact_legacy_shared_gate_regression():
    corr = _sample_correction()
    cfg = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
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
    teacher_probs = torch.tensor(
        [[0.60, 0.30, 0.10], [0.10, 0.70, 0.20], [0.20, 0.30, 0.50]],
        dtype=torch.float32,
    )
    observed = torch.tensor([2, 0, 1], dtype=torch.long)
    stable = torch.tensor([True, False, True], dtype=torch.bool)
    support = torch.tensor([8.0, 4.0, 0.8], dtype=torch.float32)
    logits_new = torch.tensor(
        [[0.2, -0.3, 0.8], [-0.5, 0.7, 0.1], [0.4, 0.2, -0.1]],
        dtype=torch.float32,
        requires_grad=True,
    )
    logits_ref = logits_new.detach().clone().requires_grad_(True)

    lc_new, cons_new, diag_new = compute_reconciled_forward_and_consistency(
        logits_new,
        teacher_probs,
        observed,
        corr,
        cfg,
        sample_stable_mask=stable,
        class_anchor_support=support,
    )
    lc_ref, cons_ref, diag_ref = _legacy_r2_shared_gate_reference(
        logits_ref,
        teacher_probs,
        observed,
        corr,
        cfg,
        sample_stable_mask=stable,
        class_anchor_support=support,
    )

    assert torch.equal(lc_new, lc_ref)
    assert torch.equal(cons_new, cons_ref)
    assert diag_new == diag_ref
    grad_new = torch.autograd.grad(
        lc_new + cfg.consistency_weight * cons_new, logits_new
    )[0]
    grad_ref = torch.autograd.grad(
        lc_ref + cfg.consistency_weight * cons_ref, logits_ref
    )[0]
    assert torch.equal(grad_new, grad_ref)
    assert "v22_fc_gate_mean" not in diag_new
    assert "v22_cons_gate_mean" not in diag_new
    assert "support_scope" not in cfg.to_dict()


def test_v23_r3_fc_only_and_kl_only_route_support_to_independent_paths():
    corr = _sample_correction()
    common = dict(
        mode="reconciled_cons",
        beta_max=0.60,
        agreement_power=2.0,
        consistency_weight=0.15,
        consistency_temperature=1.0,
        conf_threshold=0.50,
        unstable_multiplier=0.25,
        support_tau=4.0,
        support_floor=0.25,
    )
    cfg_r1 = PostMilestoneAntiMemConfig(**common, gate_reliability_mode="r1")
    cfg_both = PostMilestoneAntiMemConfig(
        **common, gate_reliability_mode="r2", support_scope="both"
    )
    cfg_fc = PostMilestoneAntiMemConfig(
        **common, gate_reliability_mode="r2", support_scope="fc_only"
    )
    cfg_kl = PostMilestoneAntiMemConfig(
        **common, gate_reliability_mode="r2", support_scope="kl_only"
    )
    teacher_probs = torch.tensor(
        [[0.60, 0.30, 0.10], [0.10, 0.70, 0.20]],
        dtype=torch.float32,
    )
    observed = torch.tensor([2, 0], dtype=torch.long)
    stable = torch.tensor([True, False], dtype=torch.bool)
    support = torch.tensor([8.0, 4.0, 0.8], dtype=torch.float32)
    logits = torch.tensor([[0.2, -0.3, 0.8], [-0.5, 0.7, 0.1]], dtype=torch.float32)

    lc_r1, cons_r1, _ = compute_reconciled_forward_and_consistency(
        logits, teacher_probs, observed, corr, cfg_r1, sample_stable_mask=stable
    )
    lc_both, cons_both, _ = compute_reconciled_forward_and_consistency(
        logits, teacher_probs, observed, corr, cfg_both,
        sample_stable_mask=stable, class_anchor_support=support
    )
    lc_fc, cons_fc, diag_fc = compute_reconciled_forward_and_consistency(
        logits, teacher_probs, observed, corr, cfg_fc,
        sample_stable_mask=stable, class_anchor_support=support
    )
    lc_kl, cons_kl, diag_kl = compute_reconciled_forward_and_consistency(
        logits, teacher_probs, observed, corr, cfg_kl,
        sample_stable_mask=stable, class_anchor_support=support
    )

    # FC-only is exactly the R2 FC path plus the R1 KL path.
    assert torch.equal(lc_fc, lc_both)
    assert torch.equal(cons_fc, cons_r1)
    # KL-only is exactly the R1 FC path plus the R2 KL path.
    assert torch.equal(lc_kl, lc_r1)
    assert torch.equal(cons_kl, cons_both)

    assert diag_fc["v22_fc_rel_support_mean"] == pytest.approx(0.625)
    assert diag_fc["v22_cons_rel_support_mean"] == pytest.approx(1.0)
    assert diag_kl["v22_fc_rel_support_mean"] == pytest.approx(1.0)
    assert diag_kl["v22_cons_rel_support_mean"] == pytest.approx(0.625)
    assert diag_fc["v22_fc_gate_mean"] < diag_fc["v22_cons_gate_mean"]
    assert diag_kl["v22_cons_gate_mean"] < diag_kl["v22_fc_gate_mean"]
    assert diag_fc["v22_beta_mean"] < diag_kl["v22_beta_mean"]


def test_v23_r3_support_scope_cli_validation_and_method_labels(tmp_path: Path):
    args_both = train_mod.parse_args(
        [
            "--regime", "cifar100n_real", "--output", str(tmp_path / "both"),
            "--v22-stabilized", "--v22-gate-reliability-mode", "r2",
        ]
    )
    cfg_both = build_v22_config(args_both)
    assert cfg_both.support_scope == "both"
    assert "support_scope" not in cfg_both.to_dict()
    assert train_mod.resolve_method_mode(args_both) == "v23_r2_gate_reliability_support"

    args_fc = train_mod.parse_args(
        [
            "--regime", "cifar100n_real", "--output", str(tmp_path / "fc"),
            "--v22-stabilized", "--v22-gate-reliability-mode", "r2",
            "--v22-support-scope", "fc_only",
        ]
    )
    args_kl = train_mod.parse_args(
        [
            "--regime", "cifar100n_real", "--output", str(tmp_path / "kl"),
            "--v22-stabilized", "--v22-gate-reliability-mode", "r2",
            "--v22-support-scope", "kl_only",
        ]
    )
    assert build_v22_config(args_fc).to_dict()["support_scope"] == "fc_only"
    assert build_v22_config(args_kl).to_dict()["support_scope"] == "kl_only"
    assert train_mod.resolve_method_mode(args_fc) == "v23_r3_fc_only_support_gate"
    assert train_mod.resolve_method_mode(args_kl) == "v23_r3_kl_only_support_gate"

    with pytest.raises(ValueError, match="requires --v22-gate-reliability-mode r2"):
        train_mod.parse_args(
            [
                "--regime", "cifar100n_real", "--output", str(tmp_path / "invalid"),
                "--v22-support-scope", "fc_only",
            ]
        )
    with pytest.raises(ValueError, match="requires gate_reliability_mode='r2'"):
        PostMilestoneAntiMemConfig(
            mode="reconciled_cons",
            gate_reliability_mode="r1",
            support_scope="kl_only",
        )


def test_v23_r3_sgd_step_exposes_path_specific_gate_telemetry():
    torch.manual_seed(9)
    model = BCLCIFARModel()
    ema = EMATeacher(model, decay=0.99, warmup_ramp=True)
    pi = torch.full((100,), 1.0 / 100.0, dtype=torch.float64)
    eye = torch.eye(100, dtype=torch.float64)
    transition = 0.7 * eye + 0.3 / 99.0 * (1.0 - eye)
    correction = EstimatedTransitionForwardCorrection(pi, transition)
    contrastive = NoiseAwareSoftBalancedContrastiveLossV2(
        num_classes=100, temperature=0.1
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.015, momentum=0.9, weight_decay=5e-4
    )
    views = (
        torch.randn(8, 3, 32, 32),
        torch.randn(8, 3, 32, 32),
        torch.randn(8, 3, 32, 32),
    )
    observed = torch.arange(8, dtype=torch.long)
    teacher_logits = torch.zeros(8, 100, dtype=torch.float32)
    teacher_logits[:, 0] = 4.0
    teacher_probs = F.softmax(teacher_logits, dim=1)
    stable = torch.ones(8, dtype=torch.bool)
    support = torch.full((100,), 0.5, dtype=torch.float32)
    cfg = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        gate_reliability_mode="r2",
        support_tau=4.0,
        support_floor=0.25,
        support_scope="fc_only",
    )

    step = train_mod.sgd_step_v2(
        model,
        ema,
        views,
        observed,
        correction,
        contrastive,
        optimizer,
        torch.device("cpu"),
        semantic_ramp=1.0,
        q_temperature=1.0,
        prototype_input_mode="direction",
        v22_cfg=cfg,
        v22_active=True,
        v22_teacher_bal_probs=teacher_probs,
        v22_sample_stable=stable,
        v22_class_anchor_support=support,
        smoke=True,
    )
    assert step["v22_fc_rel_support_mean"] == pytest.approx(0.25)
    assert step["v22_cons_rel_support_mean"] == pytest.approx(1.0)
    assert "v22_fc_gate_mean" in step
    assert "v22_cons_gate_mean" in step
    assert step["expected_grad_none"] == []


def test_resume_finalizer_accepts_only_full_or_contiguous_epoch_suffixes():
    full = [{"epoch": ep} for ep in range(1, 201)]
    resumed = [{"epoch": ep} for ep in range(161, 201)]
    assert train_mod._validate_history_epoch_window(full, 200) == 1
    assert train_mod._validate_history_epoch_window(resumed, 200) == 161
    with pytest.raises(RuntimeError, match="contiguous epoch suffix"):
        train_mod._validate_history_epoch_window(
            [{"epoch": 161}, {"epoch": 163}, {"epoch": 164}], 164
        )
    with pytest.raises(RuntimeError, match="contiguous epoch suffix"):
        train_mod._validate_history_epoch_window([{"epoch": 161}], 200)


def test_v23_r3_nondefault_scope_requires_active_post_milestone_mode(tmp_path: Path):
    with pytest.raises(ValueError, match="requires an active post-milestone mode"):
        train_mod.parse_args(
            [
                "--regime", "cifar100n_real", "--output", str(tmp_path / "inactive"),
                "--v22-gate-reliability-mode", "r2", "--v22-support-scope", "fc_only",
            ]
        )
    with pytest.raises(ValueError, match="requires mode='reconciled_cons'"):
        PostMilestoneAntiMemConfig(
            mode="off",
            gate_reliability_mode="r2",
            support_scope="fc_only",
        )


def test_finalize_atomic_run_summary_replace_preserves_json_dump_exclusivity(tmp_path: Path, monkeypatch):
    from BCL_LTN.train_noisy_bcl import json_dump

    run_dir = tmp_path / "skip_test_run"
    (run_dir / "train_diagnostics").mkdir(parents=True)
    summary_path = run_dir / "run_summary.json"
    pre_finalize = {"official_test_opens": 0, "test_summary": None, "epochs_completed": 200}
    json_dump(summary_path, pre_finalize)

    # Generic json_dump must retain exclusive fail-if-exists behavior.
    with pytest.raises(FileExistsError):
        json_dump(summary_path, {"official_test_opens": 1})

    # Atomic helper safely updates existing run_summary.json without temp leftovers.
    train_mod._atomic_replace_run_summary_json(
        summary_path,
        {"official_test_opens": 1, "test_summary": {"ema_teacher": {"metrics": {"Overall": 42.0}}}},
    )
    updated = json.loads(summary_path.read_text(encoding="utf-8"))
    assert updated["official_test_opens"] == 1
    assert updated["test_summary"]["ema_teacher"]["metrics"]["Overall"] == pytest.approx(42.0)
    assert list(run_dir.glob("*.tmp")) == []

    # End-to-end finalize_saved_run test with mocked evaluation (no TEST/truth disk open).
    (run_dir / "history.jsonl").write_text(
        "\n".join(json.dumps({"epoch": ep, "epoch_seconds": 1.0}) for ep in range(101, 201)) + "\n",
        encoding="utf-8",
    )
    (run_dir / "train_diagnostics.csv").write_text("epoch\n200\n", encoding="utf-8")
    (run_dir / "online_em_truth_audit.json").write_text(
        json.dumps({"rows": [{"realized_noise_rate": 0.36}]}), encoding="utf-8"
    )
    (run_dir / "train_diagnostics" / "epoch_200.json").write_text(
        json.dumps({"epoch": 200}), encoding="utf-8"
    )
    ckpt_path = run_dir / "checkpoints" / "epoch_200.pth"
    ckpt_path.parent.mkdir(parents=True)
    ckpt_path.write_bytes(b"mock-ckpt")
    (run_dir / "train_predictions_frozen.json").write_text(
        json.dumps({
            "predictions": [{
                "epoch": 200,
                "path": str(ckpt_path),
                "sha256": "abc",
                "model_state_sha256": "m200",
                "ema_state_sha256": "e200",
            }]
        }),
        encoding="utf-8",
    )

    class _FakeTestAudit:
        def __init__(self, _root):
            self.opens = 0

    monkeypatch.setattr(train_mod, "OfficialTestAudit", _FakeTestAudit)
    monkeypatch.setattr(train_mod, "checked_file", lambda _p, _s: None)
    monkeypatch.setattr(
        train_mod,
        "safe_torch_load",
        lambda _p, _d: {
            "seed": 42,
            "provenance": {
                "seed": 42,
                "resumed_from_epoch": 100,
                "method_mode": "v23_r1_gate_reliability",
                "truth_opens": 7,
            },
        },
    )
    monkeypatch.setattr(train_mod, "build_cifar_transforms", lambda: (None, None, None))
    monkeypatch.setattr(train_mod, "write_v2_report", lambda *a, **k: None)

    def _fake_eval(out_dir, _tf, _root, _ckpt, _dev, gate):
        gate.opens = 1
        summary = {"official_test_opens": 1, "ema_teacher": {"metrics": {"Overall": 42.5}}}
        json_dump(out_dir / "final_test_metrics.json", summary)
        return summary

    monkeypatch.setattr(train_mod, "evaluate_final_test_once", _fake_eval)

    args = train_mod.parse_args(
        [
            "--regime", "cifar100n_real",
            "--seed", "42",
            "--epochs", "200",
            "--output", str(run_dir),
            "--finalize-saved",
            "--device", "cpu",
        ]
    )
    train_mod.finalize_saved_run(args)
    final_rs = json.loads(summary_path.read_text(encoding="utf-8"))
    assert final_rs["official_test_opens"] == 1
    assert final_rs["finalized_from_saved_checkpoint"] is True
    assert final_rs["test_summary"]["ema_teacher"]["metrics"]["Overall"] == pytest.approx(42.5)
    assert final_rs["provenance"]["resumed_from_epoch"] == 100
