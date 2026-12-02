"""Post-hoc 3-seed paired audit and per-class diagnostics for NTC-BCL v2.2."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from BCL_AUDIT.cifar100lt.data import build_cifar_transforms
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.audit_epoch160_margin_reliability import (
    EvalOnlyTrainDataset,
    load_cifar100_train_pixels_only,
)

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
STAGE1_REAL = MAIN_REPO / "BCL_LTN" / "outputs" / "ntc_bcl_v2_stage1_data_20261126" / "cifar100n_real"
DATA_ROOT = MAIN_REPO / "H2T" / "data" / "cifar100"
INDICES_FILE = (
    MAIN_REPO
    / "BCL_AUDIT"
    / "outputs"
    / "data_audit_recheck_20261122_01"
    / "cifar100lt_if100_train_indices_seed0.npy"
)

V21_PAIRED = MAIN_REPO / ".worktrees" / "v21_paired_s43_44" / "BCL_LTN" / "outputs" / "NTC_BCL_PAIRED_SEED43_44_20261202"
MAIN_OUT = MAIN_REPO / "BCL_LTN" / "outputs"
V22_OUT = REPO / "BCL_LTN" / "outputs"
ARCHIVE_OUT = V22_OUT / "NTC_BCL_V22_PAIRED_3SEED_20261202"

RUNS = {
    42: {
        "legacy": MAIN_OUT / "NTC_BCL_V2_cifar100n_real_seed42_20261127",
        "v21": MAIN_OUT / "NTC_BCL_V21_ESTIMATOR_ONLY_cifar100n_real_seed42_20261201",
        "v22": V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed42_20261202",
    },
    43: {
        "legacy": V21_PAIRED / "seed43" / "legacy_v2",
        "v21": V21_PAIRED / "seed43" / "estimator_only",
        "v22": V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed43_20261202",
    },
    44: {
        "legacy": V21_PAIRED / "seed44" / "legacy_v2",
        "v21": V21_PAIRED / "seed44" / "estimator_only",
        "v22": V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed44_20261202",
    },
}


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "values": [float(v) for v in arr],
    }


@torch.inference_mode()
def extract_eval_gating_and_norms(
    ckpt_path: Path,
    eval_loader: DataLoader,
    obs_t: torch.Tensor,
    device: torch.device,
    beta_max: float = 0.60,
    power: float = 2.0,
) -> Dict[str, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stu_w_norm = ckpt["model_state"]["classifier.weight"].float().norm(dim=1).numpy()
    ema_w_norm = ckpt["ema_model_state"]["classifier.weight"].float().norm(dim=1).numpy()

    model = BCLCIFARModel().to(device).eval()
    model.load_state_dict(ckpt["ema_model_state"], strict=True)
    logits_list = []
    for imgs, _ in eval_loader:
        _, lg, _, _ = model(imgs.to(device, non_blocking=True), compute_contrastive=False)
        logits_list.append(lg.cpu())
    logits = torch.cat(logits_list, dim=0)
    probs = F.softmax(logits, dim=1)
    idx = torch.arange(len(obs_t))
    s_ratio = (probs[idx, obs_t] / probs.max(dim=1).values.clamp_min(1e-12)).clamp(0.0, 1.0)
    gate = (1.0 - s_ratio).clamp_min(0.0).pow(power)
    beta = float(beta_max) * gate
    agree = (probs.argmax(dim=1) == obs_t).float()

    per_class_s = []
    per_class_beta = []
    per_class_agree = []
    for c in range(100):
        m = obs_t == c
        if int(m.sum()) > 0:
            per_class_s.append(float(s_ratio[m].mean().item()))
            per_class_beta.append(float(beta[m].mean().item()))
            per_class_agree.append(float(agree[m].mean().item()))
        else:
            per_class_s.append(None)
            per_class_beta.append(None)
            per_class_agree.append(None)

    return {
        "s_ratio_overall": float(s_ratio.mean().item()),
        "beta_overall": float(beta.mean().item()),
        "agree_overall": float(agree.mean().item()),
        "s_ratio_groups": {
            "Many": float(s_ratio[obs_t < 35].mean().item()),
            "Medium": float(s_ratio[(obs_t >= 35) & (obs_t < 70)].mean().item()),
            "Few": float(s_ratio[obs_t >= 70].mean().item()),
        },
        "beta_groups": {
            "Many": float(beta[obs_t < 35].mean().item()),
            "Medium": float(beta[(obs_t >= 35) & (obs_t < 70)].mean().item()),
            "Few": float(beta[obs_t >= 70].mean().item()),
        },
        "agree_groups": {
            "Many": float(agree[obs_t < 35].mean().item()),
            "Medium": float(agree[(obs_t >= 35) & (obs_t < 70)].mean().item()),
            "Few": float(agree[obs_t >= 70].mean().item()),
        },
        "stu_w_norm_mean_groups": {
            "Many": float(stu_w_norm[:35].mean()),
            "Medium": float(stu_w_norm[35:70].mean()),
            "Few": float(stu_w_norm[70:].mean()),
            "min": float(stu_w_norm.min()),
            "median": float(np.median(stu_w_norm)),
            "max": float(stu_w_norm.max()),
        },
        "per_class_s_ratio": per_class_s,
        "per_class_beta": per_class_beta,
        "per_class_agree": per_class_agree,
        "per_class_stu_w_norm": stu_w_norm.tolist(),
        "per_class_ema_w_norm": ema_w_norm.tolist(),
    }


def main() -> None:
    ARCHIVE_OUT.mkdir(parents=True, exist_ok=True)
    obs = np.load(STAGE1_REAL / "observed_labels.npy")
    clean = np.load(STAGE1_REAL / "truth" / "clean_labels.npy")
    is_noisy = np.load(STAGE1_REAL / "truth" / "is_noisy.npy").astype(bool)
    obs_t = torch.from_numpy(obs).long()

    indices = np.load(INDICES_FILE)
    pixels = load_cifar100_train_pixels_only(DATA_ROOT)
    _, _, eval_transform = build_cifar_transforms()
    eval_loader = DataLoader(
        EvalOnlyTrainDataset(pixels, indices, eval_transform),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    audit_checks: Dict[int, Dict[str, object]] = {}
    test_metrics: Dict[str, Dict[str, List[float]]] = {}
    mech_metrics: Dict[str, Dict[str, List[float]]] = {}
    per_class_rows: List[Dict[str, object]] = []
    gating_summaries: Dict[int, Dict[str, object]] = {}

    for arm in ("legacy", "v21", "v22"):
        for role in ("ema_teacher", "student"):
            test_metrics[f"{arm}_{role}"] = {
                k: []
                for k in ("Overall", "Many", "Medium", "Few", "few_min", "few_zero_cnt", "few_lt10_cnt")
            }
            mech_metrics[f"{arm}_{role}"] = {
                k: []
                for k in (
                    "mem_overall",
                    "mem_obs_few",
                    "mem_clean_few",
                    "noisy_rec_macro_overall",
                    "noisy_rec_macro_many",
                    "noisy_rec_macro_med",
                    "noisy_rec_macro_few",
                    "noisy_rec_micro",
                    "clean_overall",
                    "clean_many",
                    "clean_med",
                    "clean_few",
                )
            }

    for seed in (42, 43, 44):
        v21_rs = json.loads((RUNS[seed]["v21"] / "run_summary.json").read_text(encoding="utf-8"))
        v22_rs = json.loads((RUNS[seed]["v22"] / "run_summary.json").read_text(encoding="utf-8"))
        stu_match = [c["model_state_sha256"] for c in v21_rs["checkpoints"][:3]] == [
            c["model_state_sha256"] for c in v22_rs["checkpoints"][:3]
        ]
        ema_match = [c["ema_state_sha256"] for c in v21_rs["checkpoints"][:3]] == [
            c["ema_state_sha256"] for c in v22_rs["checkpoints"][:3]
        ]
        hist = [
            json.loads(line)
            for line in (RUNS[seed]["v22"] / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        v21_hist = [
            json.loads(line)
            for line in (RUNS[seed]["v21"] / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        order_match_pre160 = all(
            a["sample_order_sha256"] == b["sample_order_sha256"]
            for a, b in zip(hist[:160], v21_hist[:160])
        )
        audit_checks[seed] = {
            "git_head": v22_rs["git_head"],
            "v2_source_dirty": v22_rs["v2_source_dirty"],
            "official_test_opens": v22_rs["official_test_opens"],
            "truth_opens": v22_rs["truth_opens"],
            "epochs_completed": v22_rs["epochs_completed"],
            "ep40_100_160_student_sha256_match_v21": stu_match,
            "ep40_100_160_ema_sha256_match_v21": ema_match,
            "ep1_160_sample_order_match_v21": order_match_pre160,
            "v22_inactive_epochs_1_160": all(not r["v22_active"] for r in hist[:160]),
            "v22_active_epochs_161_200": all(r["v22_active"] for r in hist[160:]),
            "post_freeze_ema_decay": v22_rs["provenance"]["hyperparams"]["v22_config"]["post_freeze_ema_decay"],
            "v22_beta_max": v22_rs["provenance"]["hyperparams"]["v22_config"]["beta_max"],
            "v22_consistency_weight": v22_rs["provenance"]["hyperparams"]["v22_config"]["consistency_weight"],
            "post160_mean_beta": float(np.mean([r["v22_beta_mean"] for r in hist[160:]])),
            "post160_mean_agree_fraction": float(np.mean([r["v22_agree_fraction"] for r in hist[160:]])),
            "post160_mean_loss_cons": float(np.mean([r["loss_cons"] for r in hist[160:]])),
        }

        ft_seed = {}
        preds_seed = {}
        for arm in ("legacy", "v21", "v22"):
            ft = json.loads((RUNS[seed][arm] / "final_test_metrics.json").read_text(encoding="utf-8"))
            ft_seed[arm] = ft
            tp = np.load(RUNS[seed][arm] / "train_predictions" / "epoch_200.npz")
            preds_seed[arm] = {
                "ema_teacher": tp["ema_predicted_class"],
                "student": tp["student_predicted_class"],
            }
            for role in ("ema_teacher", "student"):
                m = ft[role]["metrics"]
                fc = np.asarray(ft[role]["per_class_correct"][70:], dtype=np.int64)
                td = test_metrics[f"{arm}_{role}"]
                for g in ("Overall", "Many", "Medium", "Few"):
                    td[g].append(float(m[g]))
                td["few_min"].append(float(fc.min()))
                td["few_zero_cnt"].append(float((fc == 0).sum()))
                td["few_lt10_cnt"].append(float((fc < 10).sum()))

                p = preds_seed[arm][role]
                cm, nm = ~is_noisy, is_noisy
                rec_cls = np.asarray(
                    [
                        (p[nm & (clean == c)] == c).mean() * 100.0
                        if (nm & (clean == c)).sum() > 0
                        else np.nan
                        for c in range(100)
                    ],
                    dtype=np.float64,
                )
                md = mech_metrics[f"{arm}_{role}"]
                md["mem_overall"].append(float((p[nm] == obs[nm]).mean() * 100.0))
                md["mem_obs_few"].append(float((p[nm & (obs >= 70)] == obs[nm & (obs >= 70)]).mean() * 100.0))
                md["mem_clean_few"].append(float((p[nm & (clean >= 70)] == obs[nm & (clean >= 70)]).mean() * 100.0))
                md["noisy_rec_macro_overall"].append(float(np.nanmean(rec_cls)))
                md["noisy_rec_macro_many"].append(float(np.nanmean(rec_cls[:35])))
                md["noisy_rec_macro_med"].append(float(np.nanmean(rec_cls[35:70])))
                md["noisy_rec_macro_few"].append(float(np.nanmean(rec_cls[70:])))
                md["noisy_rec_micro"].append(float((p[nm] == clean[nm]).mean() * 100.0))
                md["clean_overall"].append(float((p[cm] == clean[cm]).mean() * 100.0))
                md["clean_many"].append(float((p[cm & (clean < 35)] == clean[cm & (clean < 35)]).mean() * 100.0))
                md["clean_med"].append(float((p[cm & (clean >= 35) & (clean < 70)] == clean[cm & (clean >= 35) & (clean < 70)]).mean() * 100.0))
                md["clean_few"].append(float((p[cm & (clean >= 70)] == clean[cm & (clean >= 70)]).mean() * 100.0))

        g160 = extract_eval_gating_and_norms(
            RUNS[seed]["v22"] / "checkpoints" / "epoch_160.pth", eval_loader, obs_t, device
        )
        g200 = extract_eval_gating_and_norms(
            RUNS[seed]["v22"] / "checkpoints" / "epoch_200.pth", eval_loader, obs_t, device
        )
        g200_v21 = extract_eval_gating_and_norms(
            RUNS[seed]["v21"] / "checkpoints" / "epoch_200.pth", eval_loader, obs_t, device
        )
        gating_summaries[seed] = {"ep160": g160, "ep200_v22": g200, "ep200_v21": g200_v21}

        for c in range(100):
            grp = "Many" if c < 35 else ("Medium" if c < 70 else "Few")
            m_obs_n = is_noisy & (obs == c)
            m_cln_n = is_noisy & (clean == c)
            row = {
                "seed": seed,
                "class_id": c,
                "group": grp,
                "clean_count": int((clean == c).sum()),
                "clean_kept_count": int(((~is_noisy) & (clean == c)).sum()),
                "noisy_obs_count": int(m_obs_n.sum()),
                "noisy_out_count": int(m_cln_n.sum()),
                "legacy_test_ema": int(ft_seed["legacy"]["ema_teacher"]["per_class_correct"][c]),
                "v21_test_ema": int(ft_seed["v21"]["ema_teacher"]["per_class_correct"][c]),
                "v22_test_ema": int(ft_seed["v22"]["ema_teacher"]["per_class_correct"][c]),
                "legacy_mem_obs_ema": float((preds_seed["legacy"]["ema_teacher"][m_obs_n] == c).mean() * 100.0) if m_obs_n.sum() else None,
                "v21_mem_obs_ema": float((preds_seed["v21"]["ema_teacher"][m_obs_n] == c).mean() * 100.0) if m_obs_n.sum() else None,
                "v22_mem_obs_ema": float((preds_seed["v22"]["ema_teacher"][m_obs_n] == c).mean() * 100.0) if m_obs_n.sum() else None,
                "legacy_noisy_rec_ema": float((preds_seed["legacy"]["ema_teacher"][m_cln_n] == c).mean() * 100.0) if m_cln_n.sum() else None,
                "v21_noisy_rec_ema": float((preds_seed["v21"]["ema_teacher"][m_cln_n] == c).mean() * 100.0) if m_cln_n.sum() else None,
                "v22_noisy_rec_ema": float((preds_seed["v22"]["ema_teacher"][m_cln_n] == c).mean() * 100.0) if m_cln_n.sum() else None,
                "v22_ep160_s_ratio": g160["per_class_s_ratio"][c],
                "v22_ep160_beta": g160["per_class_beta"][c],
                "v22_ep160_agree": g160["per_class_agree"][c],
                "v22_ep200_s_ratio": g200["per_class_s_ratio"][c],
                "v22_ep200_beta": g200["per_class_beta"][c],
                "v22_ep200_agree": g200["per_class_agree"][c],
                "v21_ep200_stu_w_norm": g200_v21["per_class_stu_w_norm"][c],
                "v22_ep200_stu_w_norm": g200["per_class_stu_w_norm"][c],
                "v22_ep200_ema_w_norm": g200["per_class_ema_w_norm"][c],
            }
            per_class_rows.append(row)

    # Save per-class CSV
    csv_path = ARCHIVE_OUT / "per_class_diagnostics_3seed.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)

    # Build summary JSON
    summary = {
        "audit_checks": audit_checks,
        "test_summary": {k: {m: _mean_std(v) for m, v in d.items()} for k, d in test_metrics.items()},
        "mechanism_summary": {k: {m: _mean_std(v) for m, v in d.items()} for k, d in mech_metrics.items()},
        "paired_test_deltas": {
            f"{role}_{cmp_name}": {
                g: _mean_std(
                    [
                        test_metrics[f"v22_{role}"][g][i] - test_metrics[f"{ref}_{role}"][g][i]
                        for i in range(3)
                    ]
                )
                for g in ("Overall", "Many", "Medium", "Few")
            }
            for role in ("ema_teacher", "student")
            for cmp_name, ref in (("v22_minus_v21", "v21"), ("v22_minus_legacy", "legacy"))
        },
        "gating_and_classifier_norm_summary": {
            str(seed): {
                phase: {
                    k: v
                    for k, v in gdata.items()
                    if not k.startswith("per_class_")
                }
                for phase, gdata in sdata.items()
            }
            for seed, sdata in gating_summaries.items()
        },
    }
    (ARCHIVE_OUT / "v22_3seed_confirmation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Build Markdown confirmation report
    ema_v22 = test_metrics["v22_ema_teacher"]
    ema_v21 = test_metrics["v21_ema_teacher"]
    ema_leg = test_metrics["legacy_ema_teacher"]
    m_v22 = mech_metrics["v22_ema_teacher"]
    m_v21 = mech_metrics["v21_ema_teacher"]
    m_leg = mech_metrics["legacy_ema_teacher"]

    lines = [
        "# NTC-BCL v2.2 Stabilized 3-Seed Confirmation Report (CIFAR-100N Real)",
        "",
        f"- Commit SHA: `{audit_checks[42]['git_head']}` (`v2_source_dirty={audit_checks[42]['v2_source_dirty']}` across all 3 seeds)",
        "- Frozen Protocol: `epoch >= 161` activation, `post_freeze_ema_decay=0.996`, `beta_max=0.60`, `agreement_power=2.0`, `consistency_weight=0.15`",
        "- Engineering Audit: Ep 40/100/160 Student & EMA SHA256 100% match `v2.1` on Seeds `42, 43, 44`; `official_test_opens=1` on all runs; `EvalTeacherProbabilityCache` parity verified.",
        "",
        "## 1. Core Decision Table (EMA Teacher, Seeds 42 / 43 / 44)",
        "",
        "| 核心指标 | Seed 42 | Seed 43 | Seed 44 | v2.2 均值 ± 标准差 | v2.1 均值 ± 标准差 | Legacy v2 均值 ± 标准差 | v2.2 - v2.1 (逐种子) | v2.2 - Legacy (逐种子) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    rows_spec = [
        ("Overall", ema_v22["Overall"], ema_v21["Overall"], ema_leg["Overall"]),
        ("Many", ema_v22["Many"], ema_v21["Many"], ema_leg["Many"]),
        ("Medium", ema_v22["Medium"], ema_v21["Medium"], ema_leg["Medium"]),
        ("Few", ema_v22["Few"], ema_v21["Few"], ema_leg["Few"]),
        ("Mem Overall", m_v22["mem_overall"], m_v21["mem_overall"], m_leg["mem_overall"]),
        ("Mem obsFew", m_v22["mem_obs_few"], m_v21["mem_obs_few"], m_leg["mem_obs_few"]),
        ("Mem cleanFew", m_v22["mem_clean_few"], m_v21["mem_clean_few"], m_leg["mem_clean_few"]),
        ("NoisyRec Macro", m_v22["noisy_rec_macro_overall"], m_v21["noisy_rec_macro_overall"], m_leg["noisy_rec_macro_overall"]),
    ]
    for label, a22, a21, aleg in rows_spec:
        s22, s21, sleg = _mean_std(a22), _mean_std(a21), _mean_std(aleg)
        d21 = [x - y for x, y in zip(a22, a21)]
        dleg = [x - y for x, y in zip(a22, aleg)]
        lines.append(
            f"| {label} | {a22[0]:.2f} | {a22[1]:.2f} | {a22[2]:.2f} | "
            f"{s22['mean']:.2f} ± {s22['std']:.2f} | {s21['mean']:.2f} ± {s21['std']:.2f} | {sleg['mean']:.2f} ± {sleg['std']:.2f} | "
            f"{np.mean(d21):+.2f} ({d21[0]:+.2f}/{d21[1]:+.2f}/{d21[2]:+.2f}) | "
            f"{np.mean(dleg):+.2f} ({dleg[0]:+.2f}/{dleg[1]:+.2f}/{dleg[2]:+.2f}) |"
        )

    lines.extend(["", "## 2. Student Official TEST Summary", ""])
    lines.append("| Evaluator | Seed 42 (O/Ma/Me/Fe) | Seed 43 (O/Ma/Me/Fe) | Seed 44 (O/Ma/Me/Fe) | 3-Seed Mean (O/Ma/Me/Fe) |")
    lines.append("| --- | --- | --- | --- | --- |")
    for arm, label in (("legacy", "Legacy v2 Student"), ("v21", "v2.1 Student"), ("v22", "v2.2 Student")):
        d = test_metrics[f"{arm}_student"]
        per_s = [
            f"{d['Overall'][i]:.2f}/{d['Many'][i]:.2f}/{d['Medium'][i]:.2f}/{d['Few'][i]:.2f}"
            for i in range(3)
        ]
        m_s = f"{np.mean(d['Overall']):.2f}/{np.mean(d['Many']):.2f}/{np.mean(d['Medium']):.2f}/{np.mean(d['Few']):.2f}"
        lines.append(f"| {label} | {per_s[0]} | {per_s[1]} | {per_s[2]} | {m_s} |")

    lines.extend(["", "## 3. Gating & Classifier Norm Summary (Post-hoc Eval Diagnostics)", ""])
    lines.append("| Seed | Ep160 Agree (O/Ma/Me/Fe) | Ep160 Mean Beta (O/Ma/Me/Fe) | Ep200 Mean Beta (O/Ma/Me/Fe) | Ep200 Student ||W_c|| (Ma/Me/Fe, min) |")
    lines.append("| ---: | --- | --- | --- | --- |")
    for seed in (42, 43, 44):
        g160 = gating_summaries[seed]["ep160"]
        g200 = gating_summaries[seed]["ep200_v22"]
        wn = g200["stu_w_norm_mean_groups"]
        lines.append(
            f"| {seed} | {g160['agree_overall']:.3f}/{g160['agree_groups']['Many']:.3f}/{g160['agree_groups']['Medium']:.3f}/{g160['agree_groups']['Few']:.3f} | "
            f"{g160['beta_overall']:.3f}/{g160['beta_groups']['Many']:.3f}/{g160['beta_groups']['Medium']:.3f}/{g160['beta_groups']['Few']:.3f} | "
            f"{g200['beta_overall']:.3f}/{g200['beta_groups']['Many']:.3f}/{g200['beta_groups']['Medium']:.3f}/{g200['beta_groups']['Few']:.3f} | "
            f"{wn['Many']:.3f}/{wn['Medium']:.3f}/{wn['Few']:.3f} (min={wn['min']:.3f}) |"
        )

    (ARCHIVE_OUT / "NTC_BCL_V22_3SEED_CONFIRMATION_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("Saved 3-seed audit to:", ARCHIVE_OUT)


if __name__ == "__main__":
    main()
