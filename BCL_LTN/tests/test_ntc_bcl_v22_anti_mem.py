from __future__ import annotations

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
