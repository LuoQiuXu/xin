"""Compatibility tests verifying --legacy-v2-em matches bc222c34 EM within 1e-12."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import BCL_LTN.train_ntc_bcl_v2 as train_v2_mod
from BCL_LTN.tests import legacy_v2_reference_bc222c34 as ref_bc222c34


def _synthetic_longtail_batch(seed: int = 20261202, n: int = 1024, k: int = 100):
    rng = np.random.default_rng(seed)
    counts = np.linspace(40.0, 2.0, num=k, dtype=np.float64)
    class_probs = counts / counts.sum()
    clean = rng.choice(k, size=n, p=class_probs)
    noise_mask = rng.random(n) < 0.35
    obs = clean.copy()
    obs[noise_mask] = rng.integers(0, k, size=int(noise_mask.sum()))
    logits = rng.normal(0.0, 0.4, size=(n, k))
    logits[np.arange(n), clean] += rng.uniform(1.0, 3.2, size=n)
    probs = torch.softmax(torch.from_numpy(logits).to(torch.float64), dim=1)
    obs_tensor = torch.from_numpy(obs).long()
    obs_counts = torch.bincount(obs_tensor, minlength=k).to(torch.float64)
    return probs, obs_tensor, obs_counts


def test_legacy_reference_helper_has_no_v21_losses_dependency() -> None:
    ref_path = ROOT / "BCL_LTN" / "tests" / "legacy_v2_reference_bc222c34.py"
    text = ref_path.read_text(encoding="utf-8")
    assert "bc222c341463b6aaf98fe039adb98527c76cbcb8" in text
    tree = ast.parse(text)
    imported_modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.append(node.module)
    assert not any("ntc_bcl_v2_losses" in m for m in imported_modules)
    assert not any("ntc_bcl_v21" in m for m in imported_modules)


def test_legacy_v2_em_matches_bc222c34_single_and_multistep_within_1e12(tmp_path: Path) -> None:
    probs_base, obs_tensor, obs_counts = _synthetic_longtail_batch()
    k = probs_base.shape[1]
    args = train_v2_mod.parse_args(
        ["--legacy-v2-em", "--seed", "43", "--output", str(tmp_path / "leg")]
    )

    cur_pi_actual = obs_counts / obs_counts.sum()
    cur_t_actual = torch.eye(k, dtype=torch.float64)
    cur_pi_ref = cur_pi_actual.clone()
    cur_t_ref = cur_t_actual.clone()

    prev_raw_t = None
    max_errors = {
        "clean_prior": 0.0,
        "transition": 0.0,
        "anchor_support": 0.0,
        "posterior_clean": 0.0,
        "new_prior": 0.0,
        "new_transition": 0.0,
    }
    rng = torch.Generator().manual_seed(17)
    for step_idx in range(5):
        if step_idx == 0:
            probs = probs_base
        else:
            delta = 0.08 * torch.randn(probs_base.shape, generator=rng, dtype=torch.float64)
            probs = torch.softmax(probs_base.clamp_min(1e-12).log() + delta, dim=1)

        upd = train_v2_mod.dispatch_em_update(
            epoch=20 + 5 * step_idx,
            probs=probs,
            obs_tensor=obs_tensor,
            observed_counts_tensor=obs_counts,
            cur_prior=cur_pi_actual,
            cur_transition=cur_t_actual,
            args=args,
            controller=None,
            prev_raw_transition=prev_raw_t,
        )
        assert upd["em_mode"] == "legacy_v2"
        assert upd["piw_applied"] is False
        assert upd["calibration_applied"] is False
        assert upd["reference_prior"] is None
        assert upd["module_a"] is None
        assert upd["calibration_transition_source"] == "not_applied_legacy_v2"

        est_ref = ref_bc222c34.estimate_anchored_transition_and_prior(
            probs,
            obs_tensor,
            confidence_power=args.confidence_power,
            shrinkage_mass=args.shrinkage_mass,
            prior_pseudocount=args.prior_pseudocount,
        )
        new_pi_ref, new_t_ref = ref_bc222c34.blend_transition_and_prior(
            cur_pi_ref,
            cur_t_ref,
            est_ref.clean_prior,
            est_ref.transition,
            blend_alpha=0.35,
        )

        pairs = {
            "clean_prior": (upd["est"].clean_prior, est_ref.clean_prior),
            "transition": (upd["est"].transition, est_ref.transition),
            "anchor_support": (upd["est"].anchor_support, est_ref.anchor_support),
            "posterior_clean": (upd["est"].posterior_clean, est_ref.posterior_clean),
            "new_prior": (upd["new_prior"], new_pi_ref),
            "new_transition": (upd["new_transition"], new_t_ref),
        }
        for name, (actual, expected) in pairs.items():
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            diff = float((actual - expected).abs().max().item())
            max_errors[name] = max(max_errors[name], diff)

        prev_raw_t = upd["est"].transition.detach().clone()
        cur_pi_actual, cur_t_actual = upd["new_prior"], upd["new_transition"]
        cur_pi_ref, cur_t_ref = new_pi_ref, new_t_ref

    assert max(max_errors.values()) <= 1e-12


def test_legacy_v2_em_skips_calibration_piw_a3_and_g5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probs, obs_tensor, obs_counts = _synthetic_longtail_batch(n=256, k=20)
    k = probs.shape[1]
    args = train_v2_mod.parse_args(
        ["--legacy-v2-em", "--seed", "44", "--output", str(tmp_path / "leg")]
    )

    calibration_calls = 0

    def forbid_calibration(*_args, **_kwargs):
        nonlocal calibration_calls
        calibration_calls += 1
        raise AssertionError("calibrate_clean_prior must not be called in --legacy-v2-em")

    monkeypatch.setattr(train_v2_mod, "calibrate_clean_prior", forbid_calibration)

    seen_ref_priors = []
    orig_est = train_v2_mod.estimate_anchored_transition_and_prior

    def spy_est(*call_args, **call_kwargs):
        seen_ref_priors.append(call_kwargs.get("reference_prior", "__MISSING__"))
        return orig_est(*call_args, **call_kwargs)

    monkeypatch.setattr(train_v2_mod, "estimate_anchored_transition_and_prior", spy_est)

    monkeypatch.setattr(
        train_v2_mod,
        "A3SoftNoJSController",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("A3 must not be instantiated")),
    )

    cur_pi = obs_counts / obs_counts.sum()
    cur_t = torch.eye(k, dtype=torch.float64)
    upd = train_v2_mod.dispatch_em_update(
        epoch=20,
        probs=probs,
        obs_tensor=obs_tensor,
        observed_counts_tensor=obs_counts,
        cur_prior=cur_pi,
        cur_transition=cur_t,
        args=args,
        controller=None,
    )
    assert calibration_calls == 0
    assert seen_ref_priors == [None]
    assert upd["piw_applied"] is False
    assert upd["calibration_applied"] is False

    # Passing any controller or non-0.35 transition_blend under legacy_v2_em must fail closed.
    with pytest.raises(RuntimeError, match="legacy_v2_em forbids"):
        train_v2_mod.dispatch_em_update(
            epoch=20,
            probs=probs,
            obs_tensor=obs_tensor,
            observed_counts_tensor=obs_counts,
            cur_prior=cur_pi,
            cur_transition=cur_t,
            args=args,
            controller=object(),  # type: ignore[arg-type]
        )
    bad_args = train_v2_mod.parse_args(
        ["--legacy-v2-em", "--seed", "44", "--output", str(tmp_path / "leg_bad")]
    )
    bad_args.transition_blend = 0.5
    with pytest.raises(RuntimeError, match="transition_blend=0.35"):
        train_v2_mod.dispatch_em_update(
            epoch=20,
            probs=probs,
            obs_tensor=obs_tensor,
            observed_counts_tensor=obs_counts,
            cur_prior=cur_pi,
            cur_transition=cur_t,
            args=bad_args,
            controller=None,
        )


def test_legacy_cli_parameter_constraints_and_report(tmp_path: Path) -> None:
    out_dir = str(tmp_path / "out")

    # Mutually exclusive with --estimator-only.
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_v2_mod.parse_args(["--legacy-v2-em", "--estimator-only", "--output", out_dir])

    # Illegal Module A under Legacy.
    with pytest.raises(ValueError, match="module-a-mode"):
        train_v2_mod.parse_args(
            ["--legacy-v2-em", "--module-a-mode", "a3_soft_nojs_continuous", "--output", out_dir]
        )
    with pytest.raises(ValueError, match="module-a-mode"):
        train_v2_mod.parse_args(["--legacy-v2-em", "--module-a-mode", "mg_dtdd", "--output", out_dir])

    # Illegal G5 modes under Legacy.
    for g5 in ("fc", "fc_cc", "bcl", "joint"):
        with pytest.raises(ValueError, match="g5-mode"):
            train_v2_mod.parse_args(["--legacy-v2-em", "--g5-mode", g5, "--output", out_dir])

    # Forbids passing prior calibration transition source or non-0.35 transition_blend.
    with pytest.raises(ValueError, match="prior-calibration-transition-source"):
        train_v2_mod.parse_args(
            [
                "--legacy-v2-em",
                "--prior-calibration-transition-source",
                "raw",
                "--output",
                out_dir,
            ]
        )
    with pytest.raises(ValueError, match="transition-blend"):
        train_v2_mod.parse_args(
            [
                "--legacy-v2-em",
                "--transition-blend",
                "0.5",
                "--output",
                out_dir,
            ]
        )

    # Legal Legacy configuration with explicit --module-a-mode none --g5-mode off.
    leg_args = train_v2_mod.parse_args(
        [
            "--regime",
            "cifar100n_real",
            "--seed",
            "43",
            "--legacy-v2-em",
            "--module-a-mode",
            "none",
            "--g5-mode",
            "off",
            "--output",
            out_dir,
        ]
    )
    assert leg_args.legacy_v2_em is True
    assert leg_args.seed == 43
    assert leg_args.module_a_mode == "none"
    assert leg_args.g5_mode == "off"

    # Existing estimator-only constraints must continue to fail when violated.
    with pytest.raises(ValueError, match="G5"):
        train_v2_mod.parse_args(["--estimator-only", "--g5-mode", "fc", "--output", out_dir])
    with pytest.raises(ValueError, match="module-a-mode"):
        train_v2_mod.parse_args(["--estimator-only", "--module-a-mode", "none", "--output", out_dir])
    with pytest.raises(ValueError, match="prior-calibration-transition-source"):
        train_v2_mod.parse_args(
            [
                "--estimator-only",
                "--prior-calibration-transition-source",
                "effective",
                "--output",
                out_dir,
            ]
        )

    # Legacy report writes dedicated NTC_BCL_V2_LEGACY_REPORT.md without calibrated claims.
    report_dir = tmp_path / "legacy_report"
    report_dir.mkdir()
    history_rows = [
        {
            "epoch": 200,
            "em_update": {
                "em_mode": "legacy_v2",
                "calibration_applied": False,
                "calibration_transition_source": "not_applied_legacy_v2",
                "raw_estimated_noise_rate": 0.31,
                "blended_estimated_noise_rate": 0.30,
                "blended_prior_min": 0.001,
                "alpha_pi_applied": 0.35,
                "alpha_t_applied": 0.35,
                "f_top20": 0.5,
                "f_top50": 0.4,
                "f_all_macro": 0.3,
                "blended_transition_frobenius_delta": 0.01,
            },
            "prototype_health": {
                "classifier_weight_norm_min": 0.5,
                "classifier_weight_norm_median": 0.8,
                "classifier_weight_norm_max": 1.2,
                "small_weight_count": 0,
                "dir_mean_offdiag_cosine": 0.02,
                "dir_max_offdiag_cosine": 0.1,
                "raw_mean_offdiag_cosine": 0.03,
                "raw_max_offdiag_cosine": 0.12,
            },
            "q_entropy_mean": 1.0,
            "denominator_weight_min": 0.5,
            "anchor_positive_mass_mean": 2.0,
        }
    ]
    diag_summary = {
        "realized_noise_rate": 0.3597,
        "student_rows": [],
        "em_audit_rows": [
            {
                "epoch": 200,
                "calibration_applied": False,
                "raw_estimated_noise_rate": 0.31,
                "calibrated_estimated_noise_rate": None,
                "blended_estimated_noise_rate": 0.30,
                "blended_T_mae": 0.007,
                "blended_T_diag_mae": 0.15,
                "raw_prior_mae": 0.003,
                "calibrated_prior_mae": None,
                "blended_prior_mae": 0.003,
                "raw_prior_kl": 0.09,
                "calibrated_prior_kl": None,
                "blended_prior_kl": 0.09,
                "blended_prior_min": 0.001,
            }
        ],
        "g5_audit_rows": [],
    }
    train_v2_mod.write_v2_report(report_dir, leg_args, history_rows, diag_summary, None)
    leg_report = report_dir / "NTC_BCL_V2_LEGACY_REPORT.md"
    assert leg_report.is_file()
    content = leg_report.read_text(encoding="utf-8")
    assert "NTC-BCL v2 Legacy Report" in content
    assert "EM mode=legacy_v2" in content
    assert "PiW OFF" in content
    assert "prior calibration OFF" in content
    assert "Module A OFF" in content
    assert "G5 OFF" in content
    assert "alpha=0.35" in content
    assert "Estimator-only" not in content
