from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from BCL_LTN import train_ntc_bcl_v2 as train_mod
from BCL_LTN.ntc_bcl_v21_lsrg import (
    G5Config,
    SampleReliabilityCache,
    build_g5_config,
    compute_em_bayes_clean_posterior,
)
from BCL_LTN.ntc_bcl_v2_losses import (
    EstimatedTransitionForwardCorrection,
    NoiseAwareSoftBalancedContrastiveLossV2,
)


def test_compute_em_bayes_clean_posterior_matches_exact_bayes_and_bounds():
    logits = torch.tensor(
        [
            [3.0, 0.5, -1.0],
            [-1.0, 0.2, 3.5],
            [1.0, 1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    probs = F.softmax(logits, dim=1)
    obs = torch.tensor([0, 0, 2], dtype=torch.long)
    pi = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    trans = torch.tensor(
        [
            [0.80, 0.15, 0.05],
            [0.10, 0.75, 0.15],
            [0.20, 0.20, 0.60],
        ],
        dtype=torch.float64,
    )

    out = compute_em_bayes_clean_posterior(probs, obs, pi, trans, w_min=0.25, eps=1e-12)
    r = out["r"]
    g = out["g"]
    gamma = out["gamma"]

    assert not r.requires_grad and not g.requires_grad and not gamma.requires_grad
    assert torch.all((g >= 0.25 - 1e-6) & (g <= 1.0 + 1e-6))

    # Analytical Bayes clean posterior from log-space logits + log(pi)
    p_clean_ref = F.softmax(logits + pi.log(), dim=1)
    joint_ref = p_clean_ref * trans[:, obs].T
    gamma_ref = joint_ref / (joint_ref.sum(dim=1, keepdim=True) + 1e-12)
    r_ref = gamma_ref[torch.arange(3), obs]
    g_ref = 0.25 + 0.75 * r_ref

    assert torch.allclose(gamma, gamma_ref.float(), atol=1e-6)
    assert torch.allclose(r, r_ref.float(), atol=1e-6)
    assert torch.allclose(g, g_ref.float(), atol=1e-6)
    assert float(r[0]) > 0.90
    assert float(r[1]) < 0.20


def test_sample_reliability_cache_source_index_lut_and_parity_rejection():
    source_indices = torch.tensor([40001, 12, 999, 17, 25000], dtype=torch.long)
    observed = torch.tensor([0, 2, 1, 2, 0], dtype=torch.long)
    cache = SampleReliabilityCache(source_indices, observed)
    cfg = G5Config(mode="bcl", start_epoch=161, w_min=0.25)

    with pytest.raises(RuntimeError, match="before EM initialization"):
        cache.lookup_batch(torch.tensor([12]), torch.tensor([2]))

    probs = torch.tensor(
        [
            [0.85, 0.10, 0.05],
            [0.05, 0.85, 0.10],  # noisy wrt obs=2
            [0.05, 0.90, 0.05],
            [0.10, 0.10, 0.80],
            [0.70, 0.20, 0.10],
        ],
        dtype=torch.float64,
    )
    pi = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    trans = torch.tensor(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ],
        dtype=torch.float64,
    )
    meta = cache.update_from_em(epoch=160, teacher_probs=probs, clean_prior=pi, transition=trans, cfg=cfg)
    assert meta["epoch"] == 160
    assert 0.25 <= meta["g_min"] <= meta["g_mean"] <= meta["g_max"] <= 1.0

    # Shuffled batch source indices must map back to exact positions
    batch_src = torch.tensor([17, 12, 40001], dtype=torch.long)
    batch_obs = torch.tensor([2, 2, 0], dtype=torch.long)
    g_b, r_b = cache.lookup_batch(batch_src, batch_obs)
    assert torch.allclose(g_b, cache.weights[torch.tensor([3, 1, 0])])
    assert torch.allclose(r_b, cache.r_values[torch.tensor([3, 1, 0])])
    assert not g_b.requires_grad and not r_b.requires_grad
    assert float(r_b[1]) < float(r_b[0])

    # Unmapped source index inside valid range fails
    with pytest.raises(RuntimeError, match="missing"):
        cache.lookup_batch(torch.tensor([100]), torch.tensor([0]))

    # Corrupted observed label fails parity check
    with pytest.raises(RuntimeError, match="parity check"):
        cache.lookup_batch(torch.tensor([12]), torch.tensor([1]))


def test_soft_bcl_v2_g5_gate_preserves_instance_weight_and_support_denominator():
    torch.manual_seed(7)
    k, b, d = 4, 4, 8
    protos = F.normalize(torch.randn(k, d), dim=1).requires_grad_(True)
    two_views = F.normalize(torch.randn(b, 2, d), dim=2).requires_grad_(True)
    q = torch.tensor(
        [
            [0.90, 0.05, 0.03, 0.02],
            [0.85, 0.05, 0.05, 0.05],
            [0.10, 0.70, 0.10, 0.10],
            [0.05, 0.05, 0.85, 0.05],
        ],
        dtype=torch.float32,
    )
    loss_fn = NoiseAwareSoftBalancedContrastiveLossV2(
        k, temperature=0.1, support_floor_ratio=0.5, denominator_epsilon=1e-6
    )

    l_none, d_none = loss_fn(protos, two_views, q, semantic_ramp=1.0, return_diagnostics=True)
    l_ones, d_ones = loss_fn(
        protos,
        two_views,
        q,
        semantic_ramp=1.0,
        sample_reliability_gate=torch.ones(b),
        return_diagnostics=True,
    )
    assert torch.allclose(l_none, l_ones, atol=1e-6)
    assert d_none["semantic_positive_mass_mean"] == pytest.approx(d_ones["semantic_positive_mass_mean"], abs=1e-6)

    gates = torch.tensor([0.25, 0.90, 0.50, 1.00], dtype=torch.float32, requires_grad=True)
    l_gated, d_gated = loss_fn(
        protos,
        two_views,
        q,
        semantic_ramp=1.0,
        sample_reliability_gate=gates,
        return_diagnostics=True,
    )
    assert d_gated["instance_positive_mass_min"] == pytest.approx(1.0, abs=1e-6)
    assert d_gated["instance_positive_mass_max"] == pytest.approx(1.0, abs=1e-6)
    assert d_gated["g5_gate_mean"] == pytest.approx(float(gates.detach().mean()), abs=1e-6)
    assert d_gated["g5_gate_min"] == pytest.approx(0.25, abs=1e-6)
    assert d_gated["semantic_positive_mass_mean"] < d_none["semantic_positive_mass_mean"]

    # Manual check against exact equation:
    # W_ij = (q_i^T q_j) rho_i rho_j g_i g_j, W_ik = q_ik rho_i g_i, W_{i, i_bar} = 1.0
    g_det = gates.detach()
    rho = loss_fn.confidence_reliability(q) * g_det
    cand_q = torch.cat((q, q, torch.eye(k)), dim=0)
    anch_q = torch.cat((q, q), dim=0)
    cand_r = torch.cat((rho, rho, torch.ones(k)), dim=0)
    anch_r = torch.cat((rho, rho), dim=0)
    num_a = 2 * b
    mask = torch.ones((num_a, num_a + k))
    idx = torch.arange(num_a)
    mask[idx, idx] = 0.0
    w_pos = (anch_q @ cand_q.T) * anch_r.unsqueeze(1) * cand_r.unsqueeze(0)
    paired = (idx + b) % num_a
    w_pos[idx, paired] = 1.0
    w_pos = w_pos * mask
    occ = cand_q.sum(dim=0)
    eff_occ = torch.maximum(occ, torch.maximum(occ.new_tensor(1.0), occ.mean() * 0.5))
    denom_w = ((cand_q @ eff_occ).unsqueeze(0) - w_pos).clamp_min(1e-6)
    feats = torch.cat((two_views[:, 0], two_views[:, 1]), dim=0)
    all_f = torch.cat((feats, protos), dim=0)
    lgt = (feats @ all_f.T) / 0.1
    lgt = lgt - lgt.max(dim=1, keepdim=True).values.detach()
    log_p = lgt - torch.log((torch.exp(lgt) * mask / denom_w).sum(dim=1, keepdim=True))
    expected_loss = -((w_pos * log_p).sum(dim=1) / w_pos.sum(dim=1)).mean()
    assert torch.allclose(l_gated, expected_loss, atol=1e-6)
    # Gates must be detached internally (no gradient flows to gates)
    l_gated.backward()
    assert gates.grad is None


def test_fc_forward_correction_weighted_vs_unweighted_exact():
    torch.manual_seed(11)
    pi = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    trans = torch.tensor(
        [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
        dtype=torch.float64,
    )
    fc = EstimatedTransitionForwardCorrection(pi, trans)
    logits = torch.randn(5, 3, requires_grad=True)
    obs = torch.tensor([0, 2, 1, 0, 1], dtype=torch.long)

    base_loss = fc(logits, obs)
    ones_loss = fc(logits, obs, sample_weights=torch.ones(5))
    scaled_ones = fc(logits, obs, sample_weights=torch.full((5,), 0.4))
    assert torch.allclose(base_loss, ones_loss, atol=1e-6)
    assert torch.allclose(base_loss, scaled_ones, atol=1e-6)

    weights = torch.tensor([0.25, 0.8, 0.4, 1.0, 0.6], dtype=torch.float32, requires_grad=True)
    weighted = fc(logits, obs, sample_weights=weights)
    with torch.no_grad():
        per_sample = torch.stack([fc(logits[i : i + 1], obs[i : i + 1]) for i in range(5)])
        expected = (weights.detach() * per_sample).sum() / weights.detach().sum()
    assert torch.allclose(weighted, expected, atol=1e-6)
    weighted.backward()
    assert weights.grad is None
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())


def test_g5_cli_config_schedule_validation_and_provenance():
    args_off = train_mod.parse_args(["--output", "out_off"])
    cfg_off = build_g5_config(args_off)
    assert not cfg_off.enabled
    assert cfg_off.mode == "off"

    args_bcl = train_mod.parse_args([
        "--output", "out_bcl",
        "--g5-mode", "bcl",
        "--g5-start-epoch", "161",
        "--g5-w-min", "0.25",
    ])
    cfg_bcl = build_g5_config(args_bcl)
    assert cfg_bcl.enabled and cfg_bcl.use_bcl_gate and not cfg_bcl.use_fc_weight
    assert cfg_bcl.init_em_epoch == 160

    bad_schedule = train_mod.parse_args([
        "--output", "out_bad_sched",
        "--g5-mode", "bcl",
        "--g5-start-epoch", "162",
    ])
    with pytest.raises(ValueError, match="EM update epoch"):
        build_g5_config(bad_schedule)

    bad_wmin = train_mod.parse_args([
        "--output", "out_bad_w",
        "--g5-mode", "fc",
        "--g5-w-min", "0.0",
    ])
    with pytest.raises(ValueError, match="w_min"):
        build_g5_config(bad_wmin)

    prov = train_mod.collect_source_provenance()
    assert "BCL_LTN/ntc_bcl_v21_lsrg.py" in prov["v2_source_sha256"]


def test_g5_ablation_parity_checker_and_markdown_builder(tmp_path):
    import json
    import numpy as np
    from BCL_LTN.audit_v21_g5_ablation import (
        build_g5_ablation_markdown,
        verify_pre_gate_causal_parity,
    )

    def make_run(dir_path, diverge_at_161: bool):
        (dir_path / "em_snapshots").mkdir(parents=True, exist_ok=True)
        ckpts = []
        for ep in (40, 100, 160, 180, 200):
            tag = f"{ep}_{'div' if (diverge_at_161 and ep >= 180) else 'same'}"
            ckpts.append({
                "epoch": ep,
                "model_state_sha256": f"m_{tag}",
                "ema_state_sha256": f"e_{tag}",
            })
        summary = {
            "provenance": {
                "v2_source_dirty": False,
                "regime_manifest_observed_sha256": "obs_sha",
                "init": {"model_state_sha256": "init_sha"},
            },
            "checkpoints": ckpts,
        }
        (dir_path / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        hist_lines = []
        for ep in range(1, 201):
            lc = 1.0 + (0.05 if (diverge_at_161 and ep >= 161) else 0.0)
            hist_lines.append(json.dumps({
                "epoch": ep,
                "loss_lc": lc,
                "loss_bcl": 2.0,
                "sample_order_sha256": f"ord_{ep}",
            }))
        (dir_path / "history.jsonl").write_text("\n".join(hist_lines) + "\n", encoding="utf-8")
        for ep in range(20, 161, 5):
            np.savez(
                dir_path / "em_snapshots" / f"epoch_{ep:03d}.npz",
                blended_transition=np.eye(3, dtype=np.float64),
                blended_prior=np.array([0.5, 0.3, 0.2], dtype=np.float64),
            )

    base = tmp_path / "a0"
    arm = tmp_path / "a2"
    make_run(base, diverge_at_161=False)
    make_run(arm, diverge_at_161=True)
    parity = verify_pre_gate_causal_parity(base, arm, start_epoch=161)
    assert parity["ep1_to_160_max_loss_diff"] == 0.0
    assert parity["ep1_to_160_sample_order_all_eq"] is True
    assert parity["ep20_to_160_max_em_T_diff"] == 0.0
    assert parity["first_sgd_loss_diff_epoch"] == 161
    assert parity["checkpoints"]["160"]["model_sha_eq"] is True
    assert parity["checkpoints"]["180"]["model_sha_eq"] is False

    md = build_g5_ablation_markdown({
        "official_test_opens": 0,
        "truth_opens": 1,
        "pre_gate_causal_parity": {"A2_G5_BCL": parity},
        "arms": [{
            "arm": "A0_G3E",
            "student_overall": 42.0, "student_many": 55.0, "student_medium": 44.0, "student_few": 24.0,
            "ema_overall": 42.0, "ema_many": 55.0, "ema_medium": 44.0, "ema_few": 24.0,
            "ep200_student_mem_pct": 33.0, "ep200_ema_mem_pct": 33.0,
            "ep160_to_200_new_mem": 600, "ep160_to_200_forgotten_mem": 100,
            "ep200_few_to_med_mem_of_51": 21, "ep200_clean_train_few": 70.0,
            "ep200_dir_cos_mean": 0.04, "ep200_semantic_pos_mass": 2.9, "ep200_instance_pos_min": 1.0,
            "ep200_clean_train_overall": 85.0, "ep200_clean_train_many": 86.0, "ep200_clean_train_medium": 80.0,
        }],
        "factorial_2x2_effects": {
            "student_overall": {
                "delta_a2_vs_a0": 0.14, "delta_a1_vs_a0": 0.65, "delta_a3_vs_a0": 0.56,
                "fc_main_effect": 0.54, "bcl_main_effect": 0.02, "interaction": -0.23,
            }
        },
        "resonance_buckets": [{
            "arm": "A0_G3E", "epoch": 200,
            "Neither_count": 100, "Neither_pct": 50.0,
            "Student_only_count": 10, "Student_only_pct": 5.0,
            "Teacher_only_count": 10, "Teacher_only_pct": 5.0,
            "Both_count": 80, "Both_pct": 40.0,
        }],
        "gate_protection": [{
            "arm": "A2_G5_BCL", "epoch": 160,
            "clean_overall_g": 0.94, "clean_many_g": 0.95, "clean_medium_g": 0.88, "clean_few_g": 0.78,
            "noisy_overall_g": 0.60, "noisy_few_to_med_g": 0.68, "noisy_few_to_med_r_lt_05_pct": 43.1,
        }],
    })
    assert "Strict Pre-Gate Causal Parity Check" in md
    assert "2x2 Factorial Main Effects" in md


def test_class_conditional_calibration_lifts_underconfident_few_without_reordering_within_group():
    from BCL_LTN.ntc_bcl_v21_lsrg import calibrate_class_conditional_reliability

    # For this six-row unit fixture, thresholds 2.0 / 0.5 create all three groups.
    pi = torch.tensor([0.60, 0.20, 0.15, 0.05], dtype=torch.float64)
    r = torch.tensor([0.90, 0.80, 0.70, 0.60, 0.50, 0.60], dtype=torch.float64)
    p_clean = torch.tensor(
        [
            [0.95, 0.02, 0.02, 0.01],
            [0.90, 0.05, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.80, 0.10, 0.05],
            [0.02, 0.03, 0.90, 0.05],
            [0.02, 0.03, 0.05, 0.90],
        ],
        dtype=torch.float64,
    )
    out = calibrate_class_conditional_reliability(
        r,
        p_clean,
        pi,
        w_min=0.25,
        anchor_threshold=0.55,
        anchor_power=2.0,
        shrinkage_mass=1.0,
        max_logit_shift=0.50,
        min_anchor_mass=0.0,
        many_count_threshold=2.0,
        few_count_threshold=0.5,
    )
    assert not out["r_calibrated"].requires_grad
    assert torch.all(out["group_offsets"] >= 0.0)
    assert torch.all(out["group_offsets"] <= 0.50 + 1e-6)
    assert float(out["group_offsets"][2]) > 0.0
    assert float(out["r_calibrated"][-1]) > float(r[-1])
    assert torch.all(out["g_calibrated"] >= 0.25 - 1e-6)
    assert torch.all(out["g_calibrated"] <= 1.0 + 1e-6)

    # For samples with the same hard group membership, calibration is monotone
    # in raw reliability (no within-group rank inversion).
    many_rows = out["group_probabilities"][:, 0] > 0.8
    many_raw = r[many_rows]
    many_cal = out["r_calibrated"][many_rows]
    order = torch.argsort(many_raw)
    assert torch.all(many_cal[order][1:] >= many_cal[order][:-1])


def test_class_conditional_calibration_is_identity_when_anchor_support_is_insufficient():
    from BCL_LTN.ntc_bcl_v21_lsrg import calibrate_class_conditional_reliability

    pi = torch.tensor([0.60, 0.20, 0.15, 0.05], dtype=torch.float64)
    r = torch.full((6,), 0.30, dtype=torch.float64)
    p_clean = torch.full((6, 4), 0.25, dtype=torch.float64)
    out = calibrate_class_conditional_reliability(
        r,
        p_clean,
        pi,
        min_anchor_mass=10.0,
        many_count_threshold=2.0,
        few_count_threshold=0.5,
    )
    assert torch.equal(out["group_offsets"], torch.zeros(3))
    assert torch.allclose(out["r_calibrated"], r.float(), atol=1e-6)


def test_fc_cc_g5_cache_returns_calibrated_gate_but_raw_reliability():
    source_indices = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.long)
    observed = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    cache = SampleReliabilityCache(source_indices, observed)
    cfg = G5Config(
        mode="fc_cc",
        start_epoch=161,
        w_min=0.25,
        cc_anchor_threshold=0.55,
        cc_shrinkage_mass=1.0,
        cc_min_anchor_mass=0.0,
        cc_many_count_threshold=2.0,
        cc_few_count_threshold=0.5,
    )
    probs = torch.tensor(
        [
            [0.95, 0.02, 0.02, 0.01],
            [0.90, 0.05, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.80, 0.10, 0.05],
            [0.02, 0.03, 0.90, 0.05],
            [0.02, 0.03, 0.80, 0.15],
            [0.02, 0.03, 0.05, 0.90],
            [0.02, 0.03, 0.10, 0.85],
        ],
        dtype=torch.float64,
    )
    pi = torch.tensor([0.60, 0.20, 0.15, 0.05], dtype=torch.float64)
    transition = torch.eye(4, dtype=torch.float64)
    meta = cache.update_from_em(
        epoch=160,
        teacher_probs=probs,
        clean_prior=pi,
        transition=transition,
        cfg=cfg,
    )
    gate, raw_r = cache.lookup_batch(source_indices, observed)
    assert gate.shape == raw_r.shape == (8,)
    assert torch.allclose(gate, cache.weights)
    assert torch.allclose(raw_r, cache.r_values)
    assert cache.raw_weights is not None
    assert cache.calibrated_r_values is not None
    assert cache.group_probabilities is not None
    assert cache.group_offsets is not None
    assert "cc_group_offsets" in meta
    assert not gate.requires_grad


def test_g5_fc_cc_config_validation_and_cli_defaults():
    args = train_mod.parse_args([
        "--output", "unused",
        "--g5-mode", "fc_cc",
    ])
    cfg = build_g5_config(args)
    assert cfg.mode == "fc_cc"
    assert cfg.use_fc_weight is True
    assert cfg.use_bcl_gate is False
    assert cfg.use_class_conditional_calibration is True
    assert cfg.cc_anchor_threshold == pytest.approx(0.65)
    with pytest.raises(ValueError, match="anchor_threshold"):
        G5Config(mode="fc_cc", cc_anchor_threshold=1.0)
