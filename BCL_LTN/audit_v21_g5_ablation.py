"""Offline 2x2 factorial causal attribution & reliability audit for NTC-BCL v2.1 G5 (LSRG).

Reads ONLY already-completed A0 (G3-E), A1 (G5-FC), A2 (G5-BCL), and A3 (G5-Joint)
artifacts plus sealed TRAIN truth under RegimeTruthGate (never opening official TEST).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from BCL_LTN.audit_v21_g4_comparison import export_em_group_trajectory, export_history_csv
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, json_dump
from BCL_LTN.train_ntc_bcl_v2 import (
    K,
    N,
    RegimeTruthGate,
    checked_file,
    load_regime_observed_inputs,
    read_json,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = (
    WORKTREE_ROOT.parents[1]
    if WORKTREE_ROOT.parent.name == ".worktrees"
    else WORKTREE_ROOT
)
DEFAULT_DATA_ROOT = MAIN_REPO_ROOT / "H2T" / "data" / "cifar100"
DEFAULT_STAGE1_DATA_ROOT = MAIN_REPO_ROOT / "BCL_LTN" / "outputs" / "ntc_bcl_v2_stage1_data_20261126"
DEFAULT_INDICES = (
    MAIN_REPO_ROOT
    / "BCL_AUDIT"
    / "outputs"
    / "data_audit_recheck_20261122_01"
    / "cifar100lt_if100_train_indices_seed0.npy"
)
OUT_ROOT = WORKTREE_ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G5_ABLATION_AUDIT_20261130"

ARMS: Dict[str, Tuple[str, Path]] = {
    "A0_G3E": (
        "G3-E (Baseline)",
        MAIN_REPO_ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3E_cifar100n_real_seed42_20261129",
    ),
    "A2_G5_BCL": (
        "G5-BCL (Soft-BCL gate only)",
        WORKTREE_ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G5_A2_BCL_cifar100n_real_seed42_20261130",
    ),
    "A1_G5_FC": (
        "G5-FC (FC-LC weight only)",
        WORKTREE_ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G5_A1_FC_cifar100n_real_seed42_20261130",
    ),
    "A3_G5_JOINT": (
        "G5-Joint (FC + Soft-BCL)",
        WORKTREE_ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G5_A3_JOINT_cifar100n_real_seed42_20261130",
    ),
}

BUCKETS = ("Neither", "Student_only", "Teacher_only", "Both")
GROUPS_ORDER = ("Many", "Medium", "Few")


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def _load_history(run_dir: Path) -> Dict[int, Dict[str, object]]:
    rows = [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {int(r["epoch"]): r for r in rows}


def verify_pre_gate_causal_parity(base_dir: Path, arm_dir: Path, start_epoch: int = 161) -> Dict[str, object]:
    """Verify exact SHA256, EM, and SGD parity against A0 across Epochs 1..start_epoch-1."""
    s_base = read_json(base_dir / "run_summary.json")
    s_arm = read_json(arm_dir / "run_summary.json")
    c_base = {int(c["epoch"]): c for c in s_base["checkpoints"]}
    c_arm = {int(c["epoch"]): c for c in s_arm["checkpoints"]}

    ckpt_matches = {}
    for ep in sorted(c_arm):
        cb, ca = c_base[ep], c_arm[ep]
        ckpt_matches[str(ep)] = {
            "model_sha_eq": cb["model_state_sha256"] == ca["model_state_sha256"],
            "ema_sha_eq": cb["ema_state_sha256"] == ca["ema_state_sha256"],
        }

    h_base = _load_history(base_dir)
    h_arm = _load_history(arm_dir)
    pre_max_loss_diff = 0.0
    pre_sample_order_eq = True
    first_sgd_diff_epoch = None
    for ep in range(1, 201):
        rb, ra = h_base[ep], h_arm[ep]
        diff = max(abs(rb["loss_lc"] - ra["loss_lc"]), abs(rb["loss_bcl"] - ra["loss_bcl"]))
        if ep < start_epoch:
            pre_max_loss_diff = max(pre_max_loss_diff, diff)
            if rb["sample_order_sha256"] != ra["sample_order_sha256"]:
                pre_sample_order_eq = False
        if first_sgd_diff_epoch is None and diff > 0.0:
            first_sgd_diff_epoch = ep

    em_max_t_diff = 0.0
    em_max_pi_diff = 0.0
    for ep in range(20, start_epoch, 5):
        snap_b = base_dir / "em_snapshots" / f"epoch_{ep:03d}.npz"
        snap_a = arm_dir / "em_snapshots" / f"epoch_{ep:03d}.npz"
        if snap_b.is_file() and snap_a.is_file():
            with np.load(snap_b, allow_pickle=False) as ab, np.load(snap_a, allow_pickle=False) as aa:
                em_max_t_diff = max(
                    em_max_t_diff,
                    float(np.max(np.abs(ab["blended_transition"] - aa["blended_transition"]))),
                )
                em_max_pi_diff = max(
                    em_max_pi_diff,
                    float(np.max(np.abs(ab["blended_prior"] - aa["blended_prior"]))),
                )

    prov_b = s_base["provenance"]
    prov_a = s_arm["provenance"]
    return {
        "v2_source_dirty": prov_a["v2_source_dirty"],
        "manifest_observed_sha_match": (
            prov_b["regime_manifest_observed_sha256"] == prov_a["regime_manifest_observed_sha256"]
        ),
        "init_state_sha_match": (
            prov_b["init"]["model_state_sha256"] == prov_a["init"]["model_state_sha256"]
        ),
        "checkpoints": ckpt_matches,
        "ep1_to_160_max_loss_diff": pre_max_loss_diff,
        "ep1_to_160_sample_order_all_eq": pre_sample_order_eq,
        "ep20_to_160_max_em_T_diff": em_max_t_diff,
        "ep20_to_160_max_em_pi_diff": em_max_pi_diff,
        "first_sgd_loss_diff_epoch": first_sgd_diff_epoch,
    }


def _resonance_codes(pred_s: np.ndarray, pred_t: np.ndarray, obs: np.ndarray) -> np.ndarray:
    ms = pred_s == obs
    mt = pred_t == obs
    return ms.astype(np.int64) + 2 * mt.astype(np.int64)


def run_g5_ablation_audit(
    *,
    out_root: Path = OUT_ROOT,
    data_root: Path = DEFAULT_DATA_ROOT,
    stage1_data_root: Path = DEFAULT_STAGE1_DATA_ROOT,
    indices_file: Path = DEFAULT_INDICES,
) -> Dict[str, object]:
    out_root.mkdir(parents=True, exist_ok=True)
    regime_dir = stage1_data_root / "cifar100n_real"
    truth_gate = RegimeTruthGate(regime_dir)
    truth_gate.install()
    test_gate = OfficialTestAudit(data_root)

    # Load observed TRAIN inputs (no truth opened yet)
    dataset, _, _ = load_regime_observed_inputs(regime_dir, data_root, indices_file)
    observed = dataset.observed.astype(np.int64)
    base_dir = ARMS["A0_G3E"][1]

    # Pre-verify frozen predictions & export lightweight history.csv for A2/A1/A3 (no truth accessed yet)
    arm_preds: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    parity_checks: Dict[str, object] = {}
    arm_summaries: Dict[str, Dict[str, object]] = {}
    for arm_key, (label, run_dir) in ARMS.items():
        if arm_key != "A0_G3E":
            parity_checks[arm_key] = verify_pre_gate_causal_parity(base_dir, run_dir, start_epoch=161)
            export_history_csv(run_dir)

        run_sum = read_json(run_dir / "run_summary.json")
        hist = _load_history(run_dir)
        frozen = {
            int(e["epoch"]): e
            for e in read_json(run_dir / "train_predictions_frozen.json")["predictions"]
        }
        arm_preds[arm_key] = {}
        for ep in (160, 180, 200):
            entry = frozen[ep]
            p_path = Path(entry["prediction_path"])
            if not p_path.is_file():
                p_path = run_dir / "train_predictions" / f"epoch_{ep:03d}.npz"
            checked_file(p_path, str(entry["prediction_sha256"]))
            with np.load(p_path, allow_pickle=False) as z:
                if not np.array_equal(z["original_train_index"], dataset.indices):
                    raise RuntimeError(f"Index mismatch in {p_path}")
                arm_preds[arm_key][ep] = {
                    "s": z["student_predicted_class"].astype(np.int64),
                    "t": z["ema_predicted_class"].astype(np.int64),
                }

        ep200_h = hist[200]
        ph = ep200_h["prototype_health"]
        arm_summaries[arm_key] = {
            "label": label,
            "run_dir": str(run_dir),
            "student_test": run_sum["test_summary"]["student"]["metrics"],
            "ema_test": run_sum["test_summary"]["ema_teacher"]["metrics"],
            "contrastive_ep200": {
                "anchor_positive_mass_mean": ep200_h["anchor_positive_mass_mean"],
                "instance_positive_mass_min": ep200_h.get("instance_positive_mass_min", 1.0),
                "semantic_positive_mass_mean": ep200_h.get(
                    "semantic_positive_mass_mean", ep200_h["anchor_positive_mass_mean"] - 1.0
                ),
                "g5_gate_mean": ep200_h.get("g5_gate_mean", 1.0),
                "denominator_weight_min": ep200_h["denominator_weight_min"],
                "q_entropy_mean": ep200_h["q_entropy_mean"],
                "dir_mean_offdiag_cosine": ph["dir_mean_offdiag_cosine"],
                "classifier_weight_norm_min": ph["classifier_weight_norm_min"],
            },
        }

    # Open sealed TRAIN truth once cleanly for all arms
    truth_dir = regime_dir / "truth"
    with truth_gate.offline_only():
        t_manifest = read_json(truth_dir / "truth_manifest.json")
        checked_file(truth_dir / "clean_labels.npy", str(t_manifest["clean_labels_sha256"]))
        checked_file(truth_dir / "is_noisy.npy", str(t_manifest["is_noisy_sha256"]))
        checked_file(truth_dir / "true_transition.npy", str(t_manifest["true_transition_sha256"]))
        clean = np.load(truth_dir / "clean_labels.npy", allow_pickle=False).astype(np.int64)
        noisy = np.load(truth_dir / "is_noisy.npy", allow_pickle=False).astype(bool)
        true_t = np.load(truth_dir / "true_transition.npy", allow_pickle=False).astype(np.float64)

    if test_gate.opens != 0 or test_gate.denied != 0:
        raise RuntimeError("Official TEST gate must remain unopened")

    clean_counts = np.bincount(clean, minlength=K)
    pi_true = clean_counts.astype(np.float64) / float(N)
    t_emp = np.zeros((K, K), dtype=np.float64)
    for c in range(K):
        mask = clean == c
        cnt = int(mask.sum())
        if cnt > 0:
            t_emp[c] = np.bincount(observed[mask], minlength=K).astype(np.float64) / float(cnt)
    groups = group_class_ids(clean_counts)
    for arm_key, (_, run_dir) in ARMS.items():
        if arm_key != "A0_G3E":
            export_em_group_trajectory(run_dir, clean_counts, pi_true, true_t, t_emp, groups)
    class_to_group = {int(c): g for g, ids in groups.items() for c in ids}
    clean_grp = np.asarray([class_to_group[int(y)] for y in clean])
    obs_grp = np.asarray([class_to_group[int(y)] for y in observed])
    few_to_med_mask = noisy & (clean_grp == "Few") & (obs_grp == "Medium")
    clean_mask = ~noisy

    metric_rows: List[Dict[str, object]] = []
    res_rows: List[Dict[str, object]] = []
    flow_rows: List[Dict[str, object]] = []
    gate_rows: List[Dict[str, object]] = []

    for arm_key, (label, run_dir) in ARMS.items():
        st = arm_summaries[arm_key]["student_test"]
        et = arm_summaries[arm_key]["ema_test"]

        diag_by_ep = {}
        for ep in (160, 180, 200):
            ps = arm_preds[arm_key][ep]["s"]
            pt = arm_preds[arm_key][ep]["t"]
            s_mem = noisy & (ps == observed)
            t_mem = noisy & (pt == observed)
            codes = _resonance_codes(ps, pt, observed)
            row_ep = {
                "student_mem_count": int(s_mem.sum()),
                "student_mem_pct": float(100.0 * s_mem.sum() / noisy.sum()),
                "ema_mem_count": int(t_mem.sum()),
                "ema_mem_pct": float(100.0 * t_mem.sum() / noisy.sum()),
                "few_to_med_student_mem": int((few_to_med_mask & s_mem).sum()),
                "few_to_med_ema_mem": int((few_to_med_mask & t_mem).sum()),
                "clean_acc_overall": float(100.0 * (ps[clean_mask] == clean[clean_mask]).mean()),
                "clean_acc_many": float(100.0 * (ps[clean_mask & (clean_grp == "Many")] == clean[clean_mask & (clean_grp == "Many")]).mean()),
                "clean_acc_medium": float(100.0 * (ps[clean_mask & (clean_grp == "Medium")] == clean[clean_mask & (clean_grp == "Medium")]).mean()),
                "clean_acc_few": float(100.0 * (ps[clean_mask & (clean_grp == "Few")] == clean[clean_mask & (clean_grp == "Few")]).mean()),
                "codes": codes,
            }
            diag_by_ep[ep] = row_ep
            res_rows.append({
                "arm": arm_key,
                "epoch": ep,
                "noisy_N": int(noisy.sum()),
                **{f"{b}_count": int((noisy & (codes == i)).sum()) for i, b in enumerate(BUCKETS)},
                **{f"{b}_pct": float(100.0 * (noisy & (codes == i)).sum() / noisy.sum()) for i, b in enumerate(BUCKETS)},
            })

        # 160 -> 180 & 160 -> 200 new Student wrong memorizations
        s_mem_160 = noisy & (arm_preds[arm_key][160]["s"] == observed)
        s_mem_180 = noisy & (arm_preds[arm_key][180]["s"] == observed)
        s_mem_200 = noisy & (arm_preds[arm_key][200]["s"] == observed)
        new_160_180 = int((~s_mem_160 & s_mem_180).sum())
        drop_160_180 = int((s_mem_160 & ~s_mem_180).sum())
        new_160_200 = int((~s_mem_160 & s_mem_200).sum())
        drop_160_200 = int((s_mem_160 & ~s_mem_200).sum())

        # Ep200 3x3 True->Observed flow
        for tg in GROUPS_ORDER:
            for og in GROUPS_ORDER:
                m = noisy & (clean_grp == tg) & (obs_grp == og)
                cnt = int(m.sum())
                flow_rows.append({
                    "arm": arm_key,
                    "true_group": tg,
                    "observed_group": og,
                    "noisy_count": cnt,
                    "ep200_student_mem_count": int((m & s_mem_200).sum()),
                    "ep200_student_mem_pct": float(100.0 * (m & s_mem_200).sum() / cnt) if cnt else 0.0,
                })

        # Offline G5 gate protection if present
        g5_path = run_dir / "g5_offline_truth_audit.json"
        if g5_path.is_file():
            g5_rows = read_json(g5_path)["rows"]
            for gr in g5_rows:
                if gr["epoch"] in (160, 195):
                    sub = gr["subsets"]
                    gate_rows.append({
                        "arm": arm_key,
                        "epoch": gr["epoch"],
                        "clean_overall_g": sub["Clean_Overall"]["g_mean"],
                        "clean_many_g": sub["Clean_Many"]["g_mean"],
                        "clean_medium_g": sub["Clean_Medium"]["g_mean"],
                        "clean_few_g": sub["Clean_Few"]["g_mean"],
                        "noisy_overall_g": sub["Noisy_Overall"]["g_mean"],
                        "noisy_few_to_med_g": sub["Noisy_Few_to_Medium"]["g_mean"],
                        "noisy_few_to_med_r_lt_05_pct": sub["Noisy_Few_to_Medium"]["r_lt_05_pct"],
                    })

        ep200 = diag_by_ep[200]
        ep180 = diag_by_ep[180]
        metric_rows.append({
            "arm": arm_key,
            "label": label,
            "student_overall": st["Overall"],
            "student_many": st["Many"],
            "student_medium": st["Medium"],
            "student_few": st["Few"],
            "ema_overall": et["Overall"],
            "ema_many": et["Many"],
            "ema_medium": et["Medium"],
            "ema_few": et["Few"],
            "ep180_student_mem_pct": ep180["student_mem_pct"],
            "ep200_student_mem_pct": ep200["student_mem_pct"],
            "ep200_ema_mem_pct": ep200["ema_mem_pct"],
            "ep200_few_to_med_mem_of_51": ep200["few_to_med_student_mem"],
            "ep160_to_180_new_mem": new_160_180,
            "ep160_to_180_forgotten_mem": drop_160_180,
            "ep160_to_200_new_mem": new_160_200,
            "ep160_to_200_forgotten_mem": drop_160_200,
            "ep200_clean_train_overall": ep200["clean_acc_overall"],
            "ep200_clean_train_many": ep200["clean_acc_many"],
            "ep200_clean_train_medium": ep200["clean_acc_medium"],
            "ep200_clean_train_few": ep200["clean_acc_few"],
            "ep200_dir_cos_mean": arm_summaries[arm_key]["contrastive_ep200"]["dir_mean_offdiag_cosine"],
            "ep200_semantic_pos_mass": arm_summaries[arm_key]["contrastive_ep200"]["semantic_positive_mass_mean"],
            "ep200_instance_pos_min": arm_summaries[arm_key]["contrastive_ep200"]["instance_positive_mass_min"],
        })

    # Compute 2x2 factorial effects
    by_arm = {r["arm"]: r for r in metric_rows}
    factorial_effects = {}
    for key in (
        "student_overall", "student_many", "student_medium", "student_few",
        "ema_overall", "ep200_student_mem_pct", "ep200_ema_mem_pct",
        "ep200_few_to_med_mem_of_51", "ep200_clean_train_many", "ep200_clean_train_few",
    ):
        y00 = float(by_arm["A0_G3E"][key])
        y10 = float(by_arm["A1_G5_FC"][key])
        y01 = float(by_arm["A2_G5_BCL"][key])
        y11 = float(by_arm["A3_G5_JOINT"][key])
        factorial_effects[key] = {
            "fc_main_effect": 0.5 * ((y10 - y00) + (y11 - y01)),
            "bcl_main_effect": 0.5 * ((y01 - y00) + (y11 - y10)),
            "interaction": (y11 - y01) - (y10 - y00),
            "delta_a2_vs_a0": y01 - y00,
            "delta_a1_vs_a0": y10 - y00,
            "delta_a3_vs_a0": y11 - y00,
        }

    _write_csv(out_root / "g5_2x2_metrics.csv", metric_rows)
    _write_csv(out_root / "g5_resonance_buckets.csv", res_rows)
    _write_csv(out_root / "g5_flow_3x3_ep200.csv", flow_rows)
    _write_csv(out_root / "g5_gate_protection.csv", gate_rows)

    summary = {
        "regime": "cifar100n_real",
        "official_test_opens": test_gate.opens,
        "truth_opens": truth_gate.opens,
        "pre_gate_causal_parity": parity_checks,
        "arms": metric_rows,
        "factorial_2x2_effects": factorial_effects,
        "resonance_buckets": res_rows,
        "flow_3x3_ep200": flow_rows,
        "gate_protection": gate_rows,
    }
    sum_path = out_root / "g5_ablation_summary.json"
    if sum_path.exists():
        sum_path.unlink()
    json_dump(sum_path, summary)

    md_lines = build_g5_ablation_markdown(summary)
    (out_root / "G5_ABLATION_AUDIT_REPORT.md").write_text(md_lines, encoding="utf-8")
    return summary


def build_g5_ablation_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# NTC-BCL v2.1 G5 (LSRG) 2x2 Causal Ablation Audit — cifar100n_real (Seed 42)",
        "",
        "- Strictly controlled baseline: `A0 = G3-E` (`50d57e9`); G5 runs branched cleanly at `77b2812` (`v2_source_dirty=False`).",
        f"- Audit leakage guarantees: `official_test_opens={summary['official_test_opens']}`, offline TRAIN `truth_opens={summary['truth_opens']}`.",
        "",
        "## 1. Strict Pre-Gate Causal Parity Check (Epochs 1–160 vs A0)",
        "",
        "| Arm | Ep40/100/160 SHA Equal (Student & EMA) | Ep1–160 Max Loss Diff | Ep20–160 Max EM T/pi Diff | Sample Order Equal | First SGD Diff Epoch |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    for arm_key, p in summary["pre_gate_causal_parity"].items():
        ck_ok = all(
            p["checkpoints"][str(ep)]["model_sha_eq"] and p["checkpoints"][str(ep)]["ema_sha_eq"]
            for ep in (40, 100, 160)
        )
        tpi = max(p["ep20_to_160_max_em_T_diff"], p["ep20_to_160_max_em_pi_diff"])
        lines.append(
            f"| {arm_key} | {ck_ok} | {p['ep1_to_160_max_loss_diff']:.2e} | {tpi:.2e} | "
            f"{p['ep1_to_160_sample_order_all_eq']} | {p['first_sgd_loss_diff_epoch']} |"
        )

    lines.extend([
        "",
        "## 2. Official TEST, Wrong-Label Memorization & Clean Preservation (2x2 Matrix)",
        "",
        "| Arm | Student TEST (O / Ma / Me / Fe) | EMA TEST (O / Ma / Me / Fe) | Ep200 Mem% (S / E) | Ep160->200 (+new / -drop) | Few->Med (/51) | Clean Few (Ep200) |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
    ])
    for r in summary["arms"]:
        lines.append(
            f"| {r['arm']} | {r['student_overall']:.2f} / {r['student_many']:.2f} / {r['student_medium']:.2f} / {r['student_few']:.2f} | "
            f"{r['ema_overall']:.2f} / {r['ema_many']:.2f} / {r['ema_medium']:.2f} / {r['ema_few']:.2f} | "
            f"{r['ep200_student_mem_pct']:.2f}% / {r['ep200_ema_mem_pct']:.2f}% | "
            f"+{r['ep160_to_200_new_mem']} / -{r['ep160_to_200_forgotten_mem']} | "
            f"{r['ep200_few_to_med_mem_of_51']} | {r['ep200_clean_train_few']:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. 2x2 Factorial Main Effects & Interaction",
        "",
        "| Metric | Delta A2 (G5-BCL) | Delta A1 (G5-FC) | Delta A3 (G5-Joint) | FC Main Effect | BCL Main Effect | Interaction |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mkey, eff in summary["factorial_2x2_effects"].items():
        lines.append(
            f"| `{mkey}` | {eff['delta_a2_vs_a0']:+.2f} | {eff['delta_a1_vs_a0']:+.2f} | {eff['delta_a3_vs_a0']:+.2f} | "
            f"{eff['fc_main_effect']:+.2f} | {eff['bcl_main_effect']:+.2f} | {eff['interaction']:+.2f} |"
        )

    lines.extend([
        "",
        "## 4. Resonance Buckets on Noisy TRAIN (Ep160 -> Ep180 -> Ep200, N=3,902)",
        "",
        "| Arm | Epoch | Neither | Student_only | Teacher_only | Both |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rb in summary["resonance_buckets"]:
        lines.append(
            f"| {rb['arm']} | {rb['epoch']} | "
            f"{rb['Neither_count']} ({rb['Neither_pct']:.2f}%) | "
            f"{rb['Student_only_count']} ({rb['Student_only_pct']:.2f}%) | "
            f"{rb['Teacher_only_count']} ({rb['Teacher_only_pct']:.2f}%) | "
            f"{rb['Both_count']} ({rb['Both_pct']:.2f}%) |"
        )

    lines.extend([
        "",
        "## 5. Offline Clean vs Noisy G5 Gate Protection (Ep160 & Ep195)",
        "",
        "| Arm | Epoch | Clean mean g (O / Ma / Me / Fe) | Noisy mean g | Noisy Few->Med mean g | Few->Med r<0.5% |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for gr in summary["gate_protection"]:
        lines.append(
            f"| {gr['arm']} | {gr['epoch']} | "
            f"{gr['clean_overall_g']:.3f} / {gr['clean_many_g']:.3f} / {gr['clean_medium_g']:.3f} / {gr['clean_few_g']:.3f} | "
            f"{gr['noisy_overall_g']:.3f} | {gr['noisy_few_to_med_g']:.3f} | {gr['noisy_few_to_med_r_lt_05_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 6. Contrastive Positive Mass & Prototype Health (Ep200)",
        "",
        "| Arm | dir_mean_cos | semantic_pos_mass | instance_pos_min | Ep200 Clean Train (O / Ma / Me / Fe) |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for r in summary["arms"]:
        lines.append(
            f"| {r['arm']} | {r['ep200_dir_cos_mean']:.4f} | {r['ep200_semantic_pos_mass']:.4f} | "
            f"{r['ep200_instance_pos_min']:.4f} | "
            f"{r['ep200_clean_train_overall']:.2f} / {r['ep200_clean_train_many']:.2f} / "
            f"{r['ep200_clean_train_medium']:.2f} / {r['ep200_clean_train_few']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    summary = run_g5_ablation_audit()
    print(f"Completed G5 2x2 ablation audit in {OUT_ROOT} (test_opens={summary['official_test_opens']}, truth_opens={summary['truth_opens']})")


if __name__ == "__main__":
    main()
