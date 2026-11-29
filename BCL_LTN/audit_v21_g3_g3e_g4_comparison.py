"""Strict bit-identity audit & three-way G3 / G3-E / G4 attribution (purely offline).

Reads ONLY completed G3, G3-E, and G4 run directories plus sealed TRAIN truth under
RegimeTruthGate (never opening official CIFAR-100 TEST).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from BCL_LTN.audit_v21_g4_comparison import (
    export_em_group_trajectory,
    export_history_csv,
    load_regime_truth_arrays,
)
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, json_dump
from BCL_LTN.train_ntc_bcl_v2 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_STAGE1_DATA_ROOT,
    RegimeTruthGate,
    read_json,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3E_THREEWAY_AUDIT_20261129"

RUNS = {
    "cifar100n_real": {
        "g3": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_cifar100n_real_seed42_20261127",
        "g3e": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3E_cifar100n_real_seed42_20261129",
        "g4": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_cifar100n_real_seed42_20261129",
    },
    "sym04": {
        "g3": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_sym04_seed42_20261127",
        "g3e": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3E_sym04_seed42_20261129",
        "g4": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_sym04_seed42_20261129",
    },
}


def verify_g3e_vs_g4_identity(regime: str, g3e_dir: Path, g4_dir: Path) -> Dict[str, object]:
    """Verify exact SHA256, EM snapshot, SGD loss, and TEST parity per causal boundary."""
    s_g3e = read_json(g3e_dir / "run_summary.json")
    s_g4 = read_json(g4_dir / "run_summary.json")
    ckpt_g3e = {int(c["epoch"]): c for c in s_g3e["checkpoints"]}
    ckpt_g4 = {int(c["epoch"]): c for c in s_g4["checkpoints"]}

    ckpt_matches = {}
    for ep in sorted(ckpt_g4):
        c3e, c4 = ckpt_g3e[ep], ckpt_g4[ep]
        ckpt_matches[str(ep)] = {
            "model_sha_eq": c3e["model_state_sha256"] == c4["model_state_sha256"],
            "ema_sha_eq": c3e["ema_state_sha256"] == c4["ema_state_sha256"],
            "g3e_model_sha": c3e["model_state_sha256"],
            "g4_model_sha": c4["model_state_sha256"],
        }

    h_g3e = {
        int(r["epoch"]): r
        for r in (json.loads(l) for l in (g3e_dir / "history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    h_g4 = {
        int(r["epoch"]): r
        for r in (json.loads(l) for l in (g4_dir / "history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }

    ep_1_175_max_loss_diff = 0.0
    ep_1_175_sample_order_all_eq = True
    first_sgd_loss_diff_epoch = None
    for ep in range(1, 201):
        r3e, r4 = h_g3e[ep], h_g4[ep]
        diff = max(abs(r3e["loss_lc"] - r4["loss_lc"]), abs(r3e["loss_bcl"] - r4["loss_bcl"]))
        if ep <= 175:
            ep_1_175_max_loss_diff = max(ep_1_175_max_loss_diff, diff)
            if r3e["sample_order_sha256"] != r4["sample_order_sha256"]:
                ep_1_175_sample_order_all_eq = False
        if first_sgd_loss_diff_epoch is None and diff > 0.0:
            first_sgd_loss_diff_epoch = ep

    em_epochs = sorted(ep for ep, r in h_g4.items() if r.get("em_update") is not None)
    ep_20_170_max_t_diff = 0.0
    ep_20_170_max_pi_diff = 0.0
    ep_175_raw_t_diff = None
    ep_175_raw_pi_diff = None
    ep_175_blended_t_diff = None
    first_em_blended_t_diff_epoch = None
    max_all_em_t_diff = 0.0
    max_all_em_pi_diff = 0.0
    for ep in em_epochs:
        with np.load(g3e_dir / "em_snapshots" / f"epoch_{ep:03d}.npz", allow_pickle=False) as z3e, np.load(
            g4_dir / "em_snapshots" / f"epoch_{ep:03d}.npz", allow_pickle=False
        ) as z4:
            rt_d = float(np.max(np.abs(z3e["raw_em_transition"] - z4["raw_em_transition"])))
            rp_d = float(np.max(np.abs(z3e["raw_em_prior"] - z4["raw_em_prior"])))
            bt_d = float(np.max(np.abs(z3e["blended_transition"] - z4["blended_transition"])))
            bp_d = float(np.max(np.abs(z3e["blended_prior"] - z4["blended_prior"])))
        max_all_em_t_diff = max(max_all_em_t_diff, bt_d)
        max_all_em_pi_diff = max(max_all_em_pi_diff, bp_d)
        if ep <= 170:
            ep_20_170_max_t_diff = max(ep_20_170_max_t_diff, bt_d)
            ep_20_170_max_pi_diff = max(ep_20_170_max_pi_diff, bp_d)
        if ep == 175:
            ep_175_raw_t_diff = rt_d
            ep_175_raw_pi_diff = rp_d
            ep_175_blended_t_diff = bt_d
        if first_em_blended_t_diff_epoch is None and bt_d > 0.0:
            first_em_blended_t_diff_epoch = ep

    t3e = read_json(g3e_dir / "final_test_metrics.json")
    t4 = read_json(g4_dir / "final_test_metrics.json")
    test_exact_eq = (
        t3e["student"]["per_class_correct"] == t4["student"]["per_class_correct"]
        and t3e["ema_teacher"]["per_class_correct"] == t4["ema_teacher"]["per_class_correct"]
    )

    if regime == "sym04":
        passed = (
            all(v["model_sha_eq"] and v["ema_sha_eq"] for v in ckpt_matches.values())
            and first_sgd_loss_diff_epoch is None
            and first_em_blended_t_diff_epoch is None
            and max_all_em_t_diff == 0.0
            and max_all_em_pi_diff == 0.0
            and test_exact_eq
        )
    else:
        passed = (
            all(ckpt_matches[str(ep)]["model_sha_eq"] and ckpt_matches[str(ep)]["ema_sha_eq"] for ep in (40, 100, 160))
            and ep_1_175_max_loss_diff == 0.0
            and ep_1_175_sample_order_all_eq
            and ep_20_170_max_t_diff == 0.0
            and ep_20_170_max_pi_diff == 0.0
            and ep_175_raw_t_diff == 0.0
            and ep_175_raw_pi_diff == 0.0
            and first_em_blended_t_diff_epoch == 175
            and first_sgd_loss_diff_epoch == 176
        )

    return {
        "contract_passed": passed,
        "checkpoint_sha_matches": ckpt_matches,
        "ep_1_175_max_sgd_loss_diff": ep_1_175_max_loss_diff,
        "ep_1_175_sample_order_all_eq": ep_1_175_sample_order_all_eq,
        "first_sgd_loss_diff_epoch": first_sgd_loss_diff_epoch,
        "ep_20_170_max_blended_T_diff": ep_20_170_max_t_diff,
        "ep_20_170_max_blended_pi_diff": ep_20_170_max_pi_diff,
        "ep_175_raw_T_diff": ep_175_raw_t_diff,
        "ep_175_raw_pi_diff": ep_175_raw_pi_diff,
        "ep_175_blended_T_diff": ep_175_blended_t_diff,
        "first_em_blended_T_diff_epoch": first_em_blended_t_diff_epoch,
        "max_all_em_blended_T_diff": max_all_em_t_diff,
        "max_all_em_blended_pi_diff": max_all_em_pi_diff,
        "test_per_class_exact_eq": test_exact_eq,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    truth_gates = {r: RegimeTruthGate(DEFAULT_STAGE1_DATA_ROOT / r) for r in RUNS}
    for g in truth_gates.values():
        g.install()
    test_gate = OfficialTestAudit(DEFAULT_DATA_ROOT)

    comp: Dict[str, object] = {}
    md_lines = [
        "# NTC-BCL v2.1 Three-Way Causal Attribution: G3 vs G3-E vs G4",
        "",
        "- **G3 (`978b077`)**: Raw-`T` prior calibration, `alpha_pi = alpha_T = 0.35`, no MG-DTDD",
        "- **G3-E (`50d57e9`)**: Effective-`T` prior calibration, `alpha_pi = alpha_T = 0.35`, no MG-DTDD",
        "- **G4 (`2d55433`)**: Effective-`T` prior calibration + MG-DTDD independent `alpha_T` controller",
        "- `Delta_calibration = G3-E - G3` | `Delta_controller = G4 - G3-E`",
        "",
    ]

    for regime in ("cifar100n_real", "sym04"):
        d_g3, d_g3e, d_g4 = RUNS[regime]["g3"], RUNS[regime]["g3e"], RUNS[regime]["g4"]
        export_history_csv(d_g3e)
        clean_counts, pi_true, t_ref, t_emp, groups = load_regime_truth_arrays(regime, truth_gates[regime])
        g3e_traj = export_em_group_trajectory(d_g3e, clean_counts, pi_true, t_ref, t_emp, groups)

        parity = verify_g3e_vs_g4_identity(regime, d_g3e, d_g4)
        traj_by_tag = {
            "g3": {int(r["epoch"]): {k: float(v) for k, v in r.items() if k != "epoch"} for r in csv.DictReader((d_g3 / "online_em_group_trajectory.csv").open(encoding="utf-8"))},
            "g3e": {int(r["epoch"]): r for r in g3e_traj},
            "g4": {int(r["epoch"]): {k: float(v) for k, v in r.items() if k != "epoch"} for r in csv.DictReader((d_g4 / "online_em_group_trajectory.csv").open(encoding="utf-8"))},
        }
        audit_by_tag = {
            tag: {r["epoch"]: r for r in read_json(path / "online_em_truth_audit.json")["rows"]}
            for tag, path in (("g3", d_g3), ("g3e", d_g3e), ("g4", d_g4))
        }
        test_by_tag = {
            tag: read_json(path / "final_test_metrics.json")
            for tag, path in (("g3", d_g3), ("g3e", d_g3e), ("g4", d_g4))
        }
        diag_by_tag = {
            tag: {
                (int(r["epoch"]), r["clean_source_group"]): r
                for r in csv.DictReader((path / "train_diagnostics.csv").open(encoding="utf-8"))
            }
            for tag, path in (("g3", d_g3), ("g3e", d_g3e), ("g4", d_g4))
        }

        deltas = {}
        for ev in ("student", "ema_teacher"):
            m3 = test_by_tag["g3"][ev]["metrics"]
            m3e = test_by_tag["g3e"][ev]["metrics"]
            m4 = test_by_tag["g4"][ev]["metrics"]
            deltas[ev] = {
                "delta_calibration_pp": {g: m3e[g] - m3[g] for g in ("Overall", "Many", "Medium", "Few")},
                "delta_controller_pp": {g: m4[g] - m3e[g] for g in ("Overall", "Many", "Medium", "Few")},
                "delta_total_pp": {g: m4[g] - m3[g] for g in ("Overall", "Many", "Medium", "Few")},
            }

        comp[regime] = {
            "g3e_vs_g4_parity": parity,
            "test_metrics": {tag: {ev: test_by_tag[tag][ev]["metrics"] for ev in ("student", "ema_teacher")} for tag in ("g3", "g3e", "g4")},
            "test_decomposition_pp": deltas,
            "ep195_estimator": {
                tag: {
                    "blended_eta": traj_by_tag[tag][195]["blended_noise_est"],
                    "raw_eta": traj_by_tag[tag][195]["raw_noise_est"],
                    "T_diag_mae_emp": traj_by_tag[tag][195]["blended_T_diag_mae_emp"],
                    "Row_TV_emp": traj_by_tag[tag][195]["blended_Row_TV_emp"],
                    "prior_kl": audit_by_tag[tag][195]["blended_prior_kl"],
                    "few_pi_ratio": traj_by_tag[tag][195]["blended_few_pi_ratio"],
                }
                for tag in ("g3", "g3e", "g4")
            },
            "ep180_200_train_student": {
                str(ep): {
                    tag: {
                        "clean_overall": float(diag_by_tag[tag][(ep, "Overall")]["clean_accuracy_pct"]),
                        "mem_overall": float(diag_by_tag[tag][(ep, "Overall")]["wrong_label_memorization_pct"]),
                        "mem_few": float(diag_by_tag[tag][(ep, "Few")]["wrong_label_memorization_pct"]),
                    }
                    for tag in ("g3", "g3e", "g4")
                }
                for ep in (160, 180, 200)
            },
        }

        md_lines.extend([
            f"## {regime}",
            "",
            "### Bit-Identity & Causality Verification (G3-E vs G4)",
            f"- `contract_passed`: **`{parity['contract_passed']}`**",
            f"- Ep1–175 max SGD `(LC, BCL)` diff: `{parity['ep_1_175_max_sgd_loss_diff']:.2e}` | sample_order all equal: `{parity['ep_1_175_sample_order_all_eq']}` | first SGD diff epoch: `{parity['first_sgd_loss_diff_epoch']}`",
            f"- Ep20–170 max blended `(pi, T)` diff: `({parity['ep_20_170_max_blended_pi_diff']:.2e}, {parity['ep_20_170_max_blended_T_diff']:.2e})`",
            f"- Ep175 EM `raw_(pi, T)` diff: `({parity['ep_175_raw_pi_diff']:.2e}, {parity['ep_175_raw_T_diff']:.2e})` | Ep175 `blended_T` diff: `{parity['ep_175_blended_T_diff']:.6f}` | first blended_T diff epoch: `{parity['first_em_blended_T_diff_epoch']}`",
            f"- Checkpoints exact SHA256 matches: " + ", ".join(
                f"Ep{ep}(M={v['model_sha_eq']},E={v['ema_sha_eq']})"
                for ep, v in parity["checkpoint_sha_matches"].items()
            ),
            f"- Official TEST `per_class_correct` identical: `{parity['test_per_class_exact_eq']}`",
            "",
            "### Official TEST Three-Way Comparison & Decomposition",
            "| Evaluator | Variant | Overall | Many | Medium | Few |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for ev in ("student", "ema_teacher"):
            for tag, label in (("g3", "G3 (Raw T)"), ("g3e", "G3-E (Eff T)"), ("g4", "G4 (Eff T + MG-DTDD)")):
                m = test_by_tag[tag][ev]["metrics"]
                md_lines.append(f"| {ev} | {label} | {m['Overall']:.2f}% | {m['Many']:.2f}% | {m['Medium']:.2f}% | {m['Few']:.2f}% |")
            dc = deltas[ev]["delta_calibration_pp"]
            dm = deltas[ev]["delta_controller_pp"]
            dt = deltas[ev]["delta_total_pp"]
            md_lines.append(f"| {ev} | Delta_cal (G3-E - G3) | {dc['Overall']:+.2f} | {dc['Many']:+.2f} | {dc['Medium']:+.2f} | {dc['Few']:+.2f} |")
            md_lines.append(f"| {ev} | Delta_ctrl (G4 - G3-E) | {dm['Overall']:+.2f} | {dm['Many']:+.2f} | {dm['Medium']:+.2f} | {dm['Few']:+.2f} |")
            md_lines.append(f"| {ev} | Delta_total (G4 - G3) | {dt['Overall']:+.2f} | {dt['Many']:+.2f} | {dt['Medium']:+.2f} | {dt['Few']:+.2f} |")

        md_lines.extend([
            "",
            "### Online Estimator (Ep195) & Memorization (Ep160 -> 200)",
            "| Variant | Ep195 blended_eta | Ep195 T_diag_MAE | Ep195 prior_KL | Ep195 few_pi | Ep160 Mem% | Ep180 Mem% | Ep200 Mem% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for tag, label in (("g3", "G3"), ("g3e", "G3-E"), ("g4", "G4")):
            e = comp[regime]["ep195_estimator"][tag]
            tr = comp[regime]["ep180_200_train_student"]
            md_lines.append(
                f"| {label} | {e['blended_eta']:.4f} | {e['T_diag_mae_emp']:.4f} | {e['prior_kl']:.5f} | "
                f"{e['few_pi_ratio']:.3f}x | {tr['160'][tag]['mem_overall']:.2f}% | {tr['180'][tag]['mem_overall']:.2f}% | {tr['200'][tag]['mem_overall']:.2f}% |"
            )
        md_lines.append("")

    out_json = OUT_ROOT / "g3_g3e_g4_attribution.json"
    if out_json.exists():
        out_json.unlink()
    json_dump(out_json, {"official_test_opens": test_gate.opens, "truth_opens": sum(g.opens for g in truth_gates.values()), "regimes": comp})
    out_md = OUT_ROOT / "G3_G3E_G4_ATTRIBUTION_REPORT.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"test_opens={test_gate.opens}, truth_opens={sum(g.opens for g in truth_gates.values())}")


if __name__ == "__main__":
    main()
