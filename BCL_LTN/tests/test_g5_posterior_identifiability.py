from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from BCL_LTN import audit_v21_g5_posterior_identifiability as mod
from BCL_LTN.ntc_bcl_v21_lsrg import compute_em_bayes_clean_posterior
from BCL_LTN.train_ntc_bcl_v2 import RegimeTruthGate


def _make_synthetic_inputs():
    p_bal = F.softmax(
        torch.tensor(
            [
                [3.0, 0.5, -1.0],
                [-0.5, 2.2, 0.1],
                [0.2, 0.3, 2.5],
                [2.0, 1.9, -2.0],
                [-1.5, 0.4, 1.7],
            ],
            dtype=torch.float64,
        ),
        dim=1,
    )
    observed = torch.tensor([0, 1, 0, 1, 2], dtype=torch.long)
    pi_hat = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float64)
    t_hat = torch.tensor(
        [
            [0.80, 0.15, 0.05],
            [0.10, 0.75, 0.15],
            [0.35, 0.25, 0.40],
        ],
        dtype=torch.float64,
    )
    pi_oracle = torch.tensor([0.50, 0.30, 0.20], dtype=torch.float64)
    t_oracle = torch.tensor(
        [
            [0.70, 0.25, 0.05],
            [0.05, 0.85, 0.10],
            [0.60, 0.10, 0.30],
        ],
        dtype=torch.float64,
    )
    return p_bal, observed, pi_hat, t_hat, pi_oracle, t_oracle


def test_exact_row_orientation_clean_observed():
    # Clean class 0 frequently flips to observed class 1 (row 0, col 1 = 0.7),
    # while clean class 1 almost never flips to class 0 (row 1, col 0 = 0.05).
    clean = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2], dtype=np.int64)
    observed = np.array([1, 1, 1, 0, 1, 1, 1, 1, 2, 1, 2, 0], dtype=np.int64)
    built = mod.build_oracle_prior_and_transition(clean, observed, num_classes=3, smoothing=0.5)

    counts = built["empirical_transition_counts"]
    assert counts.tolist() == [
        [1, 4, 0],  # clean=0 -> obs in {0,1,2}
        [0, 4, 1],  # clean=1 -> obs in {0,1,2}
        [1, 0, 1],  # clean=2 -> obs in {0,1,2}
    ]
    t_emp = built["t_empirical"]
    t_ora = built["t_oracle"]
    assert np.allclose(t_emp.sum(axis=1), np.ones(3), atol=1e-12)
    assert np.allclose(t_ora.sum(axis=1), np.ones(3), atol=1e-12)
    # Verify T[clean=0, obs=1] > T[clean=1, obs=0], distinguishing row vs col orientation
    assert t_emp[0, 1] == pytest.approx(0.8)
    assert t_emp[1, 0] == pytest.approx(0.0)
    assert t_ora[0, 1] > t_ora[1, 0]


def test_posterior_normalization_and_r_equals_gamma_observed():
    p_bal, obs, pi_hat, t_hat, _, _ = _make_synthetic_inputs()
    out = mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_hat, w_min=0.25, eps=1e-12)
    gamma = out["gamma"]
    p_clean = out["p_clean"]
    r = out["r"]
    g = out["g"]

    assert torch.allclose(p_clean.sum(dim=1), torch.ones(p_bal.shape[0]), atol=1e-6)
    assert torch.allclose(gamma.sum(dim=1), torch.ones(p_bal.shape[0]), atol=1e-6)
    assert torch.allclose(r, gamma[torch.arange(p_bal.shape[0]), obs], atol=1e-7)
    assert torch.allclose(g, 0.25 + 0.75 * r, atol=1e-7)


def test_ee_reproduces_compute_em_bayes_clean_posterior_exactly():
    p_bal, obs, pi_hat, t_hat, _, _ = _make_synthetic_inputs()
    ref = compute_em_bayes_clean_posterior(p_bal, obs, pi_hat, t_hat, w_min=0.25, eps=1e-12)
    cf = mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_hat, w_min=0.25, eps=1e-12)

    for key in ("p_clean", "gamma", "r", "g"):
        assert torch.allclose(cf[key], ref[key], atol=1e-7, rtol=0.0)


def test_eo_changes_only_transition_holding_p_bal_and_pi_fixed():
    p_bal, obs, pi_hat, t_hat, _, t_oracle = _make_synthetic_inputs()
    ee = mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_hat)
    eo = mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_oracle)

    # Because pi is identical and p_bal is identical, p_clean must be bitwise identical.
    assert torch.equal(ee["p_clean"], eo["p_clean"])
    # Because T changed on sample transitions, gamma and r change accordingly.
    assert not torch.allclose(ee["gamma"], eo["gamma"])
    assert not torch.allclose(ee["r"], eo["r"])


def test_oe_changes_only_prior_holding_p_bal_and_t_fixed():
    p_bal, obs, pi_hat, t_hat, pi_oracle, _ = _make_synthetic_inputs()
    ee = mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_hat)
    oe = mod.compute_posterior_counterfactual(p_bal, obs, pi_oracle, t_hat)

    # Prior change must change p_clean.
    assert not torch.allclose(ee["p_clean"], oe["p_clean"])
    # Hand-verify O/E uses pi_oracle with t_hat identically.
    p_clean_expected = (p_bal * pi_oracle.unsqueeze(0))
    p_clean_expected = p_clean_expected / p_clean_expected.sum(dim=1, keepdim=True)
    joint = p_clean_expected * t_hat[:, obs].T
    gamma_expected = joint / (joint.sum(dim=1, keepdim=True) + 1e-12)
    assert torch.allclose(oe["gamma"], gamma_expected.float(), atol=1e-6)


def test_oracle_t_pi_never_constructed_before_truth_access(tmp_path: Path):
    regime_dir = tmp_path / "cifar100n_real"
    truth_dir = regime_dir / "truth"
    truth_dir.mkdir(parents=True)
    np.save(truth_dir / "clean_labels.npy", np.array([0, 1, 2], dtype=np.int64))
    np.save(truth_dir / "is_noisy.npy", np.array([False, True, False], dtype=bool))
    (truth_dir / "truth_manifest.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    gate = RegimeTruthGate(regime_dir)
    gate.install()

    # Before entering offline_only(), reading truth arrays to construct oracle T/pi must fail closed.
    with pytest.raises(RuntimeError, match="before prediction freeze"):
        clean = np.load(truth_dir / "clean_labels.npy", allow_pickle=False)
        mod.build_oracle_prior_and_transition(clean, np.array([0, 2, 2], dtype=np.int64), num_classes=3)
    assert gate.opens == 0
    assert gate.denied == 1

    # Once inside offline_only() with a clean history, gate grants controlled single-phase access.
    gate.denied = 0
    with gate.offline_only():
        clean = np.load(truth_dir / "clean_labels.npy", allow_pickle=False)
        oracle = mod.build_oracle_prior_and_transition(clean, np.array([0, 2, 2], dtype=np.int64), num_classes=3)
    assert gate.opens == 1
    assert np.all(np.isfinite(oracle["t_oracle"]))
    assert np.all(np.isfinite(oracle["pi_oracle"]))


def test_low_support_smoothing_remains_finite():
    # Class 2 has clean support=1; K=10 classes where some classes only appear once or cleanly.
    clean = np.array([0] * 10 + [1] * 5 + [2] * 1, dtype=np.int64)
    obs = np.array([0] * 9 + [1] + [1] * 4 + [2] + [1], dtype=np.int64)
    built = mod.build_oracle_prior_and_transition(clean, obs, num_classes=3, smoothing=0.5)
    t_ora = built["t_oracle"]
    pi_ora = built["pi_oracle"]

    assert np.all(np.isfinite(t_ora)) and np.all(t_ora > 0.0)
    assert np.all(np.isfinite(pi_ora)) and np.all(pi_ora > 0.0)
    assert np.allclose(t_ora.sum(axis=1), np.ones(3), atol=1e-12)
    assert pi_ora.sum() == pytest.approx(1.0)
    # Clean support recorded faithfully (unsmoothed vs smoothed distinction visible)
    assert built["empirical_clean_counts"].tolist() == [10, 5, 1]
    assert built["empirical_transition_counts"][2, 1] == 1


def test_invalid_shapes_nonfinite_zero_rows_rejected():
    p_bal, obs, pi_hat, t_hat, _, _ = _make_synthetic_inputs()

    # Zero row in transition matrix
    t_zero = t_hat.clone()
    t_zero[2, :] = 0.0
    with pytest.raises(ValueError, match="zero-sum row"):
        mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_zero)

    # Non-stochastic transition rows (column-normalized transpose test)
    t_bad_sum = torch.tensor(
        [
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.3],
            [0.2, 0.2, 0.2],
        ],
        dtype=torch.float64,
    )
    with pytest.raises(ValueError, match="sum to 1"):
        mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_bad_sum)

    # Non-finite p_bal / pi / T
    p_nan = p_bal.clone()
    p_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        mod.compute_posterior_counterfactual(p_nan, obs, pi_hat, t_hat)

    pi_inf = pi_hat.clone()
    pi_inf[0] = float("inf")
    with pytest.raises(ValueError, match="positive finite"):
        mod.compute_posterior_counterfactual(p_bal, obs, pi_inf, t_hat)

    # Shape mismatches & invalid labels
    with pytest.raises(ValueError):
        mod.compute_posterior_counterfactual(p_bal[:, :2], obs, pi_hat, t_hat)
    with pytest.raises(ValueError):
        mod.compute_posterior_counterfactual(p_bal, obs[:-1], pi_hat, t_hat)
    obs_bad = obs.clone()
    obs_bad[0] = 3
    with pytest.raises(ValueError, match="out-of-range"):
        mod.compute_posterior_counterfactual(p_bal, obs_bad, pi_hat, t_hat)

    # Zero clean row in build_oracle_prior_and_transition
    with pytest.raises(ValueError, match="zero-support"):
        mod.build_oracle_prior_and_transition(
            np.array([0, 0, 1], dtype=np.int64),
            np.array([0, 1, 1], dtype=np.int64),
            num_classes=3,
        )


def test_deterministic_bootstrap_reproducibility():
    clean_r = np.array([0.85, 0.72, 0.91, 0.64, 0.55, 0.78, 0.81, 0.69], dtype=np.float64)
    noisy_r = np.array([0.62, 0.45, 0.70, 0.38, 0.58, 0.41], dtype=np.float64)
    b1 = mod.stratified_bootstrap_pairwise_auroc(clean_r, noisy_r, seed=42, n_replicates=200)
    b2 = mod.stratified_bootstrap_pairwise_auroc(clean_r, noisy_r, seed=42, n_replicates=200)
    assert b1 == b2
    assert b1["retained_replicates"] == 200
    assert 0.0 <= b1["ci_95_low"] <= b1["ci_95_high"] <= 1.0

    cand_clean = np.clip(clean_r + 0.03, 0.0, 1.0)
    cand_noisy = np.clip(noisy_r - 0.05, 0.0, 1.0)
    d1 = mod.stratified_bootstrap_paired_auroc_diff(
        cand_clean, cand_noisy, clean_r, noisy_r, seed=42, n_replicates=200
    )
    d2 = mod.stratified_bootstrap_paired_auroc_diff(
        cand_clean, cand_noisy, clean_r, noisy_r, seed=42, n_replicates=200
    )
    assert d1 == d2
    assert d1["retained_replicates"] == 200


def test_inputs_not_mutated():
    p_bal, obs, pi_hat, t_hat, _, _ = _make_synthetic_inputs()
    p_copy = p_bal.clone()
    obs_copy = obs.clone()
    pi_copy = pi_hat.clone()
    t_copy = t_hat.clone()

    mod.compute_posterior_counterfactual(p_bal, obs, pi_hat, t_hat)
    assert torch.equal(p_bal, p_copy)
    assert torch.equal(obs, obs_copy)
    assert torch.equal(pi_hat, pi_copy)
    assert torch.equal(t_hat, t_copy)

    clean_np = np.array([0, 0, 1, 2, 2], dtype=np.int64)
    obs_np = np.array([0, 1, 1, 2, 0], dtype=np.int64)
    c_before = clean_np.copy()
    o_before = obs_np.copy()
    mod.build_oracle_prior_and_transition(clean_np, obs_np, num_classes=3, smoothing=0.5)
    assert np.array_equal(clean_np, c_before)
    assert np.array_equal(obs_np, o_before)


def test_pre_registered_decision_gate_outcomes_a_b_c_d():
    def make_epoch_payload(cf_map, nfm_map, auroc_map):
        cf_mask = np.array([True, True, False, False], dtype=bool)
        nfm_mask = np.array([False, False, True, True], dtype=bool)
        conds = {}
        r_arrays = {}
        for cname in mod.CONDITION_ORDER:
            cf_r = cf_map[cname]
            nfm_r = nfm_map[cname]
            au = auroc_map[cname]
            conds[cname] = {
                "subsets": {
                    "Clean_Few": {"mean_r": cf_r},
                    "Noisy_Few_to_Medium": {"mean_r": nfm_r},
                },
                "pairwise_discrimination": {
                    "Clean_Few_vs_Noisy_Few_to_Medium": {"auroc": au},
                },
            }
            r_arrays[cname] = np.array([cf_r + 0.02, cf_r - 0.02, nfm_r + 0.02, nfm_r - 0.02], dtype=np.float64)
        return {
            "conditions": conds,
            "_r_arrays": r_arrays,
            "_cf_mask": cf_mask,
            "_nfm_mask": nfm_mask,
        }

    base_cf = {"E/E": 0.71, "E/O": 0.70, "O/E": 0.65, "O/O": 0.72}
    # Outcome A: E/O drops NFM by >=0.10, preserves CF >=-0.03, and raises AUROC >=+0.05
    out_a = mod.evaluate_pre_registered_decision(
        {
            160: make_epoch_payload(
                base_cf,
                {"E/E": 0.57, "E/O": 0.40, "O/E": 0.56, "O/O": 0.42},
                {"E/E": 0.62, "E/O": 0.70, "O/E": 0.63, "O/O": 0.72},
            )
        },
        bootstrap_replicates=50,
    )
    assert out_a["outcome"] == "A"

    # Outcome C: only O/O passes
    out_c = mod.evaluate_pre_registered_decision(
        {
            160: make_epoch_payload(
                {"E/E": 0.71, "E/O": 0.70, "O/E": 0.71, "O/O": 0.70},
                {"E/E": 0.57, "E/O": 0.52, "O/E": 0.54, "O/O": 0.42},
                {"E/E": 0.62, "E/O": 0.64, "O/E": 0.63, "O/O": 0.70},
            )
        },
        bootstrap_replicates=50,
    )
    assert out_c["outcome"] == "C"

    # Outcome D: even O/O fails
    out_d = mod.evaluate_pre_registered_decision(
        {
            160: make_epoch_payload(
                {"E/E": 0.71, "E/O": 0.70, "O/E": 0.71, "O/O": 0.70},
                {"E/E": 0.57, "E/O": 0.54, "O/E": 0.55, "O/O": 0.52},
                {"E/E": 0.62, "E/O": 0.63, "O/E": 0.63, "O/O": 0.64},
            )
        },
        bootstrap_replicates=50,
    )
    assert out_d["outcome"] == "D"

