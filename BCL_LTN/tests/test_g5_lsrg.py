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
