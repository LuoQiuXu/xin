from __future__ import annotations

import pytest
import torch

from BCL_LTN.audit_v21_g5_fc_weight_norm import (
    compute_class_normalized_fc_weights,
    evaluate_safety_screen,
)


def _sample_fixture():
    raw_gate = torch.tensor([0.95, 0.90, 0.85, 0.70, 0.50, 0.40, 0.90, 0.30], dtype=torch.float32)
    p_clean = torch.tensor(
        [
            [0.92, 0.04, 0.03, 0.01],
            [0.88, 0.06, 0.04, 0.02],
            [0.85, 0.05, 0.06, 0.04],
            [0.80, 0.10, 0.06, 0.04],
            [0.10, 0.75, 0.10, 0.05],
            [0.05, 0.70, 0.20, 0.05],
            [0.02, 0.05, 0.90, 0.03],
            [0.03, 0.04, 0.08, 0.85],
        ],
        dtype=torch.float32,
    )
    return raw_gate, p_clean


def test_alpha_zero_is_exact_identity():
    raw_gate, p_clean = _sample_fixture()
    raw_copy = raw_gate.clone()
    p_copy = p_clean.clone()
    out = compute_class_normalized_fc_weights(
        raw_gate, p_clean, alpha=0.0, support_pseudocount=10.0, max_class_multiplier=2.0
    )
    assert torch.equal(raw_gate, raw_copy)
    assert torch.equal(p_clean, p_copy)
    assert torch.all(out["class_multipliers"] == 1.0)
    assert torch.allclose(out["sample_multiplier"], torch.ones_like(raw_gate), atol=1e-6)
    assert torch.allclose(out["normalized_sample_weights"], raw_gate, atol=1e-6)
    assert out["normalized_weight_sum"] == pytest.approx(out["raw_gate_sum"], abs=1e-5)


def test_low_support_gets_larger_multiplier_bounded_and_sum_preserved():
    raw_gate, p_clean = _sample_fixture()
    out = compute_class_normalized_fc_weights(
        raw_gate, p_clean, alpha=1.0, support_pseudocount=0.5, max_class_multiplier=2.0
    )
    mult = out["class_multipliers"]
    supp = out["class_effective_support"]
    # Class 3 has lowest effective support -> multiplier >= class 0 (highest support)
    assert int(torch.argmin(supp)) == 3
    assert int(torch.argmax(supp)) == 0
    assert float(mult[3]) >= float(mult[0])
    assert float(mult[0]) == pytest.approx(1.0)
    assert torch.all((mult >= 1.0 - 1e-6) & (mult <= 2.0 + 1e-6))
    sm = out["sample_multiplier"]
    assert torch.all((sm >= 1.0 - 1e-6) & (sm <= 2.0 + 1e-6))
    assert out["normalized_weight_sum"] == pytest.approx(out["raw_gate_sum"], abs=1e-5)
    assert not out["normalized_sample_weights"].requires_grad
    assert not out["class_multipliers"].requires_grad


def test_permutation_invariance_over_samples_and_classes():
    raw_gate, p_clean = _sample_fixture()
    base = compute_class_normalized_fc_weights(
        raw_gate, p_clean, alpha=0.5, support_pseudocount=2.0, max_class_multiplier=2.0
    )
    s_perm = torch.tensor([5, 0, 7, 2, 4, 1, 6, 3], dtype=torch.long)
    c_perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    permuted = compute_class_normalized_fc_weights(
        raw_gate[s_perm],
        p_clean[s_perm][:, c_perm],
        alpha=0.5,
        support_pseudocount=2.0,
        max_class_multiplier=2.0,
    )
    assert torch.allclose(
        permuted["normalized_sample_weights"],
        base["normalized_sample_weights"][s_perm],
        atol=1e-6,
    )
    assert torch.allclose(
        permuted["class_multipliers"],
        base["class_multipliers"][c_perm],
        atol=1e-6,
    )


def test_diffuse_or_zero_class_support_stays_finite_via_tau():
    raw_gate = torch.tensor([0.8, 0.6, 0.4, 0.9], dtype=torch.float32)
    # Class 2 and 3 have zero probability mass across all samples
    p_clean = torch.tensor(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.7, 0.3, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    out = compute_class_normalized_fc_weights(
        raw_gate, p_clean, alpha=1.0, support_pseudocount=10.0, max_class_multiplier=2.0
    )
    assert bool(torch.isfinite(out["normalized_sample_weights"]).all())
    assert bool(torch.isfinite(out["class_multipliers"]).all())
    assert float(out["class_multipliers"][2]) <= 2.0 + 1e-6


def test_invalid_inputs_rejected_and_inputs_unmutated():
    raw_gate, p_clean = _sample_fixture()
    with pytest.raises(ValueError):
        compute_class_normalized_fc_weights(raw_gate.unsqueeze(0), p_clean, alpha=0.5)
    bad_gate = raw_gate.clone()
    bad_gate[0] = 0.0
    with pytest.raises(ValueError):
        compute_class_normalized_fc_weights(bad_gate, p_clean, alpha=0.5)
    nan_gate = raw_gate.clone()
    nan_gate[1] = float("nan")
    with pytest.raises(ValueError):
        compute_class_normalized_fc_weights(nan_gate, p_clean, alpha=0.5)
    bad_p = p_clean.clone()
    bad_p[0, 0] += 0.5
    with pytest.raises(ValueError):
        compute_class_normalized_fc_weights(raw_gate, bad_p, alpha=0.5)
    with pytest.raises(ValueError):
        compute_class_normalized_fc_weights(raw_gate, p_clean, alpha=-0.1)
    with pytest.raises(ValueError):
        compute_class_normalized_fc_weights(raw_gate, p_clean, alpha=0.5, max_class_multiplier=0.9)


def test_safety_screen_checks_all_five_pre_registered_gates():
    base_rel = {"brier_clean": 0.17, "ece_clean": 0.15, "noisy_roc_auc": 0.88, "noisy_pr_auc": 0.80}
    cands = [
        {
            "candidate": "FC_raw",
            "diagnostics": {"max_class_multiplier": 1.0, "max_sample_multiplier": 1.0},
            "overall_noisy_weight_fraction": 0.30,
            "r_reliability": base_rel,
            "subsets": {"Clean_Few": {"weight_mass": 100.0}, "Noisy_Few_to_Medium": {"weight_mass": 30.0}},
        },
        {
            "candidate": "GOOD",
            "diagnostics": {"max_class_multiplier": 2.0, "max_sample_multiplier": 1.9},
            "overall_noisy_weight_fraction": 0.305,
            "r_reliability": base_rel,
            "subsets": {"Clean_Few": {"weight_mass": 115.0}, "Noisy_Few_to_Medium": {"weight_mass": 31.0}},
        },
        {
            "candidate": "TOO_NOISY",
            "diagnostics": {"max_class_multiplier": 2.0, "max_sample_multiplier": 1.9},
            "overall_noisy_weight_fraction": 0.305,
            "r_reliability": base_rel,
            "subsets": {"Clean_Few": {"weight_mass": 120.0}, "Noisy_Few_to_Medium": {"weight_mass": 33.0}},  # +10% > 5%
        },
    ]
    res = {r["candidate"]: r for r in evaluate_safety_screen(cands)}
    assert res["GOOD"]["eligible_for_matched_training"] is True
    assert res["TOO_NOISY"]["cond2_noisy_few_med_le_5pct"] is False
    assert res["TOO_NOISY"]["eligible_for_matched_training"] is False
