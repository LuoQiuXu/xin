from __future__ import annotations

import json
from pathlib import Path

import pytest

from BCL_LTN import audit_v23_g1_g2_multiseed as audit_mod


def _write_fake_run(
    run_dir: Path,
    *,
    arm: str,
    seed: int,
    ema_metrics: dict,
    stu_metrics: dict,
    ema_zero_cls: list[int] = (),
    stu_zero_cls: list[int] = (),
    ep160_stu_sha: str | None = None,
    official_opens: int = 1,
    mark_smoke: bool = False,
) -> None:
    (run_dir / "train_diagnostics").mkdir(parents=True, exist_ok=True)
    if mark_smoke:
        (run_dir / "smoke_receipt.json").write_text("{}", encoding="utf-8")

    mode_map = {
        "v2.1": "controlled_v21_estimator_only",
        "v2.2": "v22_stabilized",
        "G1": "v23_r1_gate_reliability",
        "G2": "v23_r2_gate_reliability_support",
    }
    ep160_s = ep160_stu_sha or audit_mod.EXPECTED_EP160_SHAS[seed]["model_state_sha256"]
    ep160_e = audit_mod.EXPECTED_EP160_SHAS[seed]["ema_state_sha256"]

    rs = {
        "regime": "cifar100n_real",
        "seed": seed,
        "method_mode": mode_map[arm],
        "epochs_completed": 200,
        "official_test_opens": official_opens,
        "v2_source_dirty": False,
        "git_head": "deadbeef",
        "observed_labels_sha256": audit_mod.EXPECTED_OBSERVED_SHA256,
        "indices_sha256": audit_mod.EXPECTED_INDICES_SHA256,
        "init_model_state_sha256": audit_mod.EXPECTED_INIT_MODEL_SHA256[seed],
        "provenance": {
            "seed": seed,
            "resumed_from_epoch": 100 if (arm in ("G1", "G2") and seed in (42, 43)) else None,
            "hyperparams": {"v22_config": {"gate_reliability_mode": "r1" if arm == "G1" else "r2"}},
        },
        "checkpoints": [
            {"epoch": 160, "sha256": "c160", "model_state_sha256": ep160_s, "ema_state_sha256": ep160_e},
            {"epoch": 200, "sha256": f"c200_{arm}_{seed}", "model_state_sha256": f"m200_{arm}_{seed}", "ema_state_sha256": f"e200_{arm}_{seed}"},
        ],
    }
    (run_dir / "run_summary.json").write_text(json.dumps(rs), encoding="utf-8")

    ema_pc = [50] * 100
    for cid in ema_zero_cls:
        ema_pc[cid] = 0
    stu_pc = [50] * 100
    for cid in stu_zero_cls:
        stu_pc[cid] = 0

    ft = {
        "official_test_opens": official_opens,
        "test_file_sha256": audit_mod.EXPECTED_TEST_FILE_SHA256,
        "checkpoint_sha256": f"c200_{arm}_{seed}",
        "model_state_sha256": f"m200_{arm}_{seed}",
        "ema_state_sha256": f"e200_{arm}_{seed}",
        "ema_teacher": {"metrics": ema_metrics, "per_class_correct": ema_pc},
        "student": {"metrics": stu_metrics, "per_class_correct": stu_pc},
    }
    (run_dir / "final_test_metrics.json").write_text(json.dumps(ft), encoding="utf-8")

    start_ep = 101 if (arm in ("G1", "G2") and seed in (42, 43)) else 1
    hist_lines = []
    for ep in range(start_ep, 201):
        row = {"epoch": ep, "sample_order_sha256": f"so_{seed}_{ep}"}
        if arm in ("G1", "G2") and ep >= 161:
            row.update({
                "v22_raw_beta_mean": 0.18,
                "v22_beta_mean": 0.14 if arm == "G1" else 0.13,
                "v22_rel_conf_mean": 0.92,
                "v22_rel_stable_mean": 0.91,
                "v22_rel_support_mean": 1.0 if arm == "G1" else 0.96,
                "loss_cons": 0.23 if arm == "G1" else 0.21,
            })
        hist_lines.append(json.dumps(row))
    (run_dir / "history.jsonl").write_text("\n".join(hist_lines) + "\n", encoding="utf-8")

    diag200 = {
        "clean_subset_accuracy": {"Overall": {"accuracy_percent": 82.0}, "Few": {"accuracy_percent": 59.0}},
        "ema_clean_subset_accuracy": {"Overall": {"accuracy_percent": 82.1}, "Few": {"accuracy_percent": 60.0}},
        "noisy_subset_wrong_label_memorization_rate": {"Overall": {"memorization_rate_percent": 30.2}},
        "ema_noisy_subset_wrong_label_memorization_rate": {"Overall": {"memorization_rate_percent": 30.0}},
    }
    (run_dir / "train_diagnostics" / "epoch_200.json").write_text(json.dumps(diag200), encoding="utf-8")

    if arm in ("G1", "G2"):
        lookups = [
            {
                "query_epoch": ep,
                "used_cur_epoch": 160 if ep == 161 else ep - 1,
                "used_prev_epoch": 155 if ep == 161 else ep - 5,
                "strictly_causal": True,
            }
            for ep in range(161, 201)
        ]
        (run_dir / "v22_cache_leakage_audit.json").write_text(
            json.dumps({
                "uses_oracle_truth": False,
                "all_lookups_strictly_causal": True,
                "epoch_lookups": lookups,
            }),
            encoding="utf-8",
        )


def _build_fixture(tmp_path: Path, *, g2_few_bonus: float = 0.80, corrupt: str = "") -> dict[str, dict[int, Path]]:
    run_dirs: dict[str, dict[int, Path]] = {a: {} for a in ("v2.1", "v2.2", "G1", "G2")}
    for seed in (42, 43, 44):
        for arm in ("v2.1", "v2.2", "G1", "G2"):
            d = tmp_path / arm / str(seed)
            run_dirs[arm][seed] = d
            base_o = 42.0 if arm in ("v2.1", "v2.2") else 42.1
            few = 25.0
            if arm == "G2":
                few += g2_few_bonus
            _write_fake_run(
                d,
                arm=arm,
                seed=seed,
                ema_metrics={"Overall": base_o, "Many": 55.0, "Medium": 44.0, "Few": few},
                stu_metrics={"Overall": base_o, "Many": 55.0, "Medium": 44.0, "Few": few - 0.1},
                ep160_stu_sha="badsha" if (corrupt == "ep160" and arm == "G2" and seed == 43) else None,
                official_opens=2 if (corrupt == "opens" and arm == "G1" and seed == 42) else 1,
                mark_smoke=(corrupt == "smoke" and arm == "G1" and seed == 42),
            )
    return run_dirs


def test_multiseed_audit_selects_g2_and_handles_missing_posthoc(tmp_path: Path):
    run_dirs = _build_fixture(tmp_path / "case1", g2_few_bonus=0.80)
    out = tmp_path / "out1"
    bundle = audit_mod.run_multiseed_audit(run_dirs, out, posthoc_json_path=None)
    assert bundle["all_runs_valid"] is True
    assert bundle["precommitted_selection"]["final_recommended_method"] == "G2"
    # Without posthoc JSON, NoisyRec/obsFew remain NA (None) cleanly.
    assert bundle["arm_stats"]["G2"]["ema_mem_obs_few"]["mean"] is None
    assert bundle["arm_stats"]["G2"]["ema_clean_overall"]["mean"] == pytest.approx(82.1)
    for fname in (
        "V23_G1_G2_MULTISEED_AUDIT.json",
        "V23_G1_G2_MULTISEED_CONFIRMATION_REPORT.md",
        "v23_g1_g2_multiseed_metrics.csv",
        "v23_g1_g2_multiseed_paired_deltas.csv",
    ):
        assert (out / fname).is_file()


def test_multiseed_audit_falls_back_to_g1_when_g2_few_gain_below_threshold(tmp_path: Path):
    run_dirs = _build_fixture(tmp_path / "case2", g2_few_bonus=0.10)
    out = tmp_path / "out2"
    bundle = audit_mod.run_multiseed_audit(run_dirs, out, posthoc_json_path=None)
    assert bundle["all_runs_valid"] is True
    assert bundle["precommitted_selection"]["g2_passed_precommitted_gate"] is False
    assert bundle["precommitted_selection"]["final_recommended_method"] == "G1"


@pytest.mark.parametrize("corrupt", ("ep160", "opens", "smoke"))
def test_multiseed_audit_marks_invalid_on_protocol_violations(tmp_path: Path, corrupt: str):
    run_dirs = _build_fixture(tmp_path / f"case_{corrupt}", corrupt=corrupt)
    out = tmp_path / f"out_{corrupt}"
    bundle = audit_mod.run_multiseed_audit(run_dirs, out, posthoc_json_path=None)
    assert bundle["all_runs_valid"] is False
    assert bundle["precommitted_selection"]["final_recommended_method"] == "INVALID"
