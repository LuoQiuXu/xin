"""P0 offline CPU gradient-budget audit for frozen G2 (Ep 160 / 180 / 200).

Measures base-task gradient norms vs. G2-gated KL consistency gradient norms,
0.15-weighted gradient ratios, and directional cosine similarities on fixed
CIFAR-100N-LT TRAIN batches without modifying G2, running retraining, opening
official TEST, or reading Oracle clean truth labels during gradient evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from BCL_AUDIT.cifar100lt.data import cifar100lt_class_counts
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_AUDIT.cifar100lt.train import (
    BATCH_SIZE,
    compose_group_loss,
    file_sha256,
    seed_worker,
    state_dict_sha256,
)
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.ntc_bcl_v22_anti_mem import (
    EvalTeacherProbabilityCache,
    PostMilestoneAntiMemConfig,
    compute_reconciled_forward_and_consistency,
)
from BCL_LTN.ntc_bcl_v2_losses import (
    EMATeacher,
    EstimatedTransitionForwardCorrection,
    NoiseAwareSoftBalancedContrastiveLossV2,
)
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, safe_torch_load
from BCL_LTN.train_ntc_bcl_v2 import (
    RegimeTruthGate,
    evaluate_deterministic_train_probabilities,
    load_regime_observed_inputs,
    seed_epoch,
    semantic_ramp_for_epoch,
)

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DEFAULT_DATA_ROOT = Path(r"D:\xiangmuxunlian\xin\H2T\data\cifar100")
DEFAULT_STAGE1_DATA_ROOT = Path(r"D:\xiangmuxunlian\xin\BCL_LTN\outputs\ntc_bcl_v2_stage1_data_20261126")
DEFAULT_INDICES_FILE = Path(
    r"D:\xiangmuxunlian\xin\BCL_AUDIT\outputs\data_audit_recheck_20261122_01\cifar100lt_if100_train_indices_seed0.npy"
)
DEFAULT_OUT_DIR = Path("BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204/p0_g2_gradient_audit")

CONSISTENCY_WEIGHT_FROZEN = 0.15
AUDIT_EPOCHS = (160, 180, 200)
EM_SNAPSHOT_EPOCH_FOR_CKPT = {160: 160, 180: 175, 200: 195}

DEFAULT_G2_RUN_DIRS: Dict[int, Path] = {
    42: Path(
        r"D:\xiangmuxunlian\xin\.worktrees\v23_multiseed\BCL_LTN\outputs\V23_G1_G2_MULTISEED_CONFIRMATION_20261203\G2_R2_SEED42"
    ),
    43: Path(
        r"D:\xiangmuxunlian\xin\.worktrees\v23_multiseed\BCL_LTN\outputs\V23_G1_G2_MULTISEED_CONFIRMATION_20261203\G2_R2_SEED43"
    ),
    44: Path(
        r"D:\xiangmuxunlian\xin\.worktrees\v23_phase2\BCL_LTN\outputs\V23_PHASE2_SEED44_20261202\G2_v23_r2_cifar100n_real_seed44"
    ),
}


def compute_grad_pair_metrics(
    grad_base: torch.Tensor,
    grad_cons_gated: torch.Tensor,
    *,
    grad_cons_raw: Optional[torch.Tensor] = None,
    consistency_weight: float = CONSISTENCY_WEIGHT_FROZEN,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute norms, weighted ratio, and cosine similarity for aligned 1-D grad vectors."""
    gb = grad_base.detach().to(torch.float64).reshape(-1)
    gc = grad_cons_gated.detach().to(torch.float64).reshape(-1)
    if gb.shape != gc.shape:
        raise ValueError(f"Gradient shape mismatch: {tuple(gb.shape)} vs {tuple(gc.shape)}")
    base_norm = float(torch.linalg.vector_norm(gb, ord=2).item())
    cons_norm = float(torch.linalg.vector_norm(gc, ord=2).item())
    weighted_cons_norm = float(abs(consistency_weight) * cons_norm)
    ratio = weighted_cons_norm / max(base_norm, eps)
    denom = max(base_norm * cons_norm, eps)
    cosine = float(torch.dot(gb, gc).item() / denom) if (base_norm > 0.0 and cons_norm > 0.0) else 0.0
    cosine = max(-1.0, min(1.0, cosine))
    out: Dict[str, float] = {
        "base_grad_norm": base_norm,
        "cons_gated_grad_norm": cons_norm,
        "cons_weighted_grad_norm": weighted_cons_norm,
        "cons_weighted_to_base_ratio": ratio,
        "grad_cosine_base_vs_cons_gated": cosine,
    }
    if grad_cons_raw is not None:
        gr = grad_cons_raw.detach().to(torch.float64).reshape(-1)
        if gr.shape != gb.shape:
            raise ValueError(f"Raw gradient shape mismatch: {tuple(gr.shape)} vs {tuple(gb.shape)}")
        raw_norm = float(torch.linalg.vector_norm(gr, ord=2).item())
        weighted_raw_norm = float(abs(consistency_weight) * raw_norm)
        raw_denom = max(base_norm * raw_norm, eps)
        raw_cos = float(torch.dot(gb, gr).item() / raw_denom) if (base_norm > 0.0 and raw_norm > 0.0) else 0.0
        out.update({
            "cons_raw_grad_norm": raw_norm,
            "cons_raw_weighted_grad_norm": weighted_raw_norm,
            "cons_raw_weighted_to_base_ratio": weighted_raw_norm / max(base_norm, eps),
            "grad_cosine_base_vs_cons_raw": max(-1.0, min(1.0, raw_cos)),
        })
    return out


def _flatten_grads(
    grads: Sequence[Optional[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    parts = [
        (torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
        for g, p in zip(grads, params)
    ]
    return torch.cat(parts, dim=0)


def _slice_classifier_group_grads(
    classifier_grad: torch.Tensor,
    class_groups: Mapping[str, Sequence[int]],
) -> Dict[str, torch.Tensor]:
    if classifier_grad.ndim != 2:
        raise ValueError(f"Expected 2-D classifier grad, got {tuple(classifier_grad.shape)}")
    return {
        f"classifier_W_{grp}": classifier_grad[list(cids), :].reshape(-1)
        for grp, cids in class_groups.items()
    }


def _scope_vectors(
    model: BCLCIFARModel,
    grads: Sequence[Optional[torch.Tensor]],
    params: Sequence[torch.nn.Parameter],
    class_groups: Mapping[str, Sequence[int]],
) -> Dict[str, torch.Tensor]:
    param_to_grad = {
        id(p): (torch.zeros_like(p) if g is None else g.detach())
        for g, p in zip(grads, params)
    }
    backbone_parts = [param_to_grad[id(p)].reshape(-1) for p in model.backbone.parameters()]
    w_grad = param_to_grad[id(model.classifier.weight)]
    out: Dict[str, torch.Tensor] = {
        "all_params": _flatten_grads(grads, params),
        "backbone": torch.cat(backbone_parts, dim=0),
        "classifier_W": w_grad.reshape(-1),
    }
    out.update(_slice_classifier_group_grads(w_grad, class_groups))
    return out


def _load_checkpoint_anchor_support(run_dir: Path, epoch: int) -> Tuple[int, torch.Tensor]:
    snap_ep = EM_SNAPSHOT_EPOCH_FOR_CKPT[int(epoch)]
    snap_path = run_dir / "em_snapshots" / f"epoch_{snap_ep:03d}.npz"
    if not snap_path.is_file():
        raise FileNotFoundError(f"Missing EM snapshot for epoch {epoch}: {snap_path}")
    with np.load(snap_path, allow_pickle=False) as snap:
        anc = torch.from_numpy(np.array(snap["anchor_support"], dtype=np.float32))
    return snap_ep, anc


def _read_logged_history_row(run_dir: Path, epoch: int) -> Optional[Dict[str, object]]:
    hist_path = run_dir / "history.jsonl"
    if not hist_path.is_file():
        return None
    target = 161 if int(epoch) == 160 else int(epoch)
    for line in hist_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("epoch", -1)) == target:
            return row
    return None


def audit_single_checkpoint_cpu(
    *,
    seed: int,
    epoch: int,
    run_dir: Path,
    dataset,
    class_groups: Mapping[str, Sequence[int]],
    prev_eval_probs: Optional[torch.Tensor],
    prev_eval_epoch: Optional[int],
    max_batches: Optional[int] = None,
) -> Tuple[Dict[str, object], torch.Tensor]:
    """Run CPU gradient-budget audit for one frozen G2 checkpoint."""
    device = torch.device("cpu")
    ckpt_path = run_dir / "checkpoints" / f"epoch_{int(epoch):03d}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing G2 checkpoint: {ckpt_path}")
    ckpt = safe_torch_load(ckpt_path, device)
    ckpt_sha = file_sha256(ckpt_path)

    model = BCLCIFARModel().to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    if state_dict_sha256(model.state_dict()) != ckpt["model_state_sha256"]:
        raise RuntimeError(f"Loaded model state SHA mismatch at {ckpt_path}")

    ema_teacher = EMATeacher(model, decay=0.996)
    ema_teacher.model.load_state_dict(ckpt["ema_model_state"], strict=True)
    if state_dict_sha256(ema_teacher.model.state_dict()) != ckpt["ema_state_sha256"]:
        raise RuntimeError(f"Loaded EMA state SHA mismatch at {ckpt_path}")

    cur_prior = torch.as_tensor(ckpt["estimated_clean_prior"], device=device, dtype=torch.float64).detach().clone()
    cur_trans = torch.as_tensor(ckpt["estimated_transition"], device=device, dtype=torch.float64).detach().clone()
    correction = EstimatedTransitionForwardCorrection(cur_prior, cur_trans).to(device)
    contrastive = NoiseAwareSoftBalancedContrastiveLossV2(
        num_classes=100, temperature=0.1, support_floor_ratio=0.5, denominator_epsilon=1e-6
    ).to(device)
    v22_cfg = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        start_epoch=161,
        post_freeze_ema_decay=0.996,
        beta_max=0.60,
        agreement_power=2.0,
        consistency_weight=CONSISTENCY_WEIGHT_FROZEN,
        consistency_temperature=1.0,
        gate_reliability_mode="r2",
        conf_threshold=0.50,
        unstable_multiplier=0.25,
        support_tau=4.0,
        support_floor=0.25,
        support_scope="both",
    )

    cur_eval_probs, _ = evaluate_deterministic_train_probabilities(ema_teacher.model, dataset, device)
    snap_ep, anchor_support = _load_checkpoint_anchor_support(run_dir, epoch)

    cache = EvalTeacherProbabilityCache(dataset.indices, torch.as_tensor(dataset.observed, dtype=torch.long))
    if prev_eval_probs is not None and prev_eval_epoch is not None:
        cache.update(epoch=int(prev_eval_epoch), teacher_probs=prev_eval_probs, anchor_support=anchor_support)
    cache.update(epoch=int(epoch), teacher_probs=cur_eval_probs, anchor_support=anchor_support)

    # For Ep 160 entry into Ep 161 (before Ep 155 ckpt exists on disk), stability falls back to True.
    query_epoch = 161 if int(epoch) == 160 else int(epoch) + 1
    has_prev_ckpt = prev_eval_probs is not None and prev_eval_epoch is not None

    generator = torch.Generator()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
        generator=generator,
        worker_init_fn=seed_worker,
    )
    dummy_opt = torch.optim.SGD(model.parameters(), lr=0.0015)
    seed_epoch(query_epoch - 1, generator, dummy_opt, seed=int(seed))

    model.train()
    ema_teacher.model.eval()
    params = [p for p in model.parameters() if p.requires_grad]

    scope_names = (
        "all_params",
        "backbone",
        "classifier_W",
        "classifier_W_Many",
        "classifier_W_Medium",
        "classifier_W_Few",
    )
    batch_metrics: Dict[str, List[Dict[str, float]]] = {s: [] for s in scope_names}
    accum_base: Dict[str, Optional[torch.Tensor]] = {s: None for s in scope_names}
    accum_cons: Dict[str, Optional[torch.Tensor]] = {s: None for s in scope_names}
    accum_raw: Dict[str, Optional[torch.Tensor]] = {s: None for s in scope_names}

    total_samples = 0
    loss_weighted_sums = {"lc": 0.0, "bcl": 0.0, "base": 0.0, "cons_gated": 0.0, "cons_raw": 0.0}
    gate_weighted_sums = {"beta_mean": 0.0, "rel_conf": 0.0, "rel_stable": 0.0, "rel_support": 0.0, "stable_frac": 0.0}
    semantic_ramp = semantic_ramp_for_epoch(query_epoch - 1, warmup_epochs=20, semantic_ramp_epochs=20)

    for b_idx, (views, observed, source_indices) in enumerate(loader):
        if max_batches is not None and b_idx >= int(max_batches):
            break
        bs = int(observed.shape[0])
        total_samples += bs

        v22_probs, v22_stab, v22_anc = cache.lookup_batch_with_reliability(
            source_indices,
            observed,
            current_epoch=query_epoch,
            require_causal_history=False,
        )
        if v22_stab is None:
            v22_stab = torch.ones((bs,), dtype=torch.bool)

        model.zero_grad(set_to_none=True)
        all_views = torch.cat(views, dim=0)
        features, raw_logits, _, _ = model(all_views, compute_contrastive=False)
        sample_embeddings = model.sample_mlp(features)
        v1_logits = raw_logits[:bs]
        _, view2_emb, view3_emb = sample_embeddings.split(bs, dim=0)
        two_views = torch.stack((view2_emb, view3_emb), dim=1)

        proto_input = F.normalize(model.classifier.weight, dim=1)
        prototypes = model.prototype_mlp(proto_input)
        with torch.no_grad():
            _, teacher_raw, _, _ = ema_teacher.model(all_views, compute_contrastive=False)
            teacher_three = teacher_raw.detach().reshape(3, bs, 100).mean(dim=0)
            q = F.softmax(teacher_three, dim=1)

        bcl_loss = contrastive(prototypes, two_views, q, semantic_ramp=semantic_ramp, return_diagnostics=False)
        lc_loss, cons_loss, v22_diag = compute_reconciled_forward_and_consistency(
            v1_logits,
            v22_probs,
            observed,
            correction,
            v22_cfg,
            sample_stable_mask=v22_stab,
            class_anchor_support=v22_anc,
        )
        base_loss = compose_group_loss("BCL", lc_loss, bcl_loss)
        teacher_bal = v22_probs / v22_probs.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cons_raw_loss = F.kl_div(F.log_softmax(v1_logits, dim=1), teacher_bal, reduction="none").sum(dim=1).mean()

        g_base = torch.autograd.grad(base_loss, params, retain_graph=True, allow_unused=True)
        g_cons = torch.autograd.grad(cons_loss, params, retain_graph=True, allow_unused=True)
        g_raw = torch.autograd.grad(cons_raw_loss, params, retain_graph=False, allow_unused=True)

        sb = _scope_vectors(model, g_base, params, class_groups)
        sc = _scope_vectors(model, g_cons, params, class_groups)
        sr = _scope_vectors(model, g_raw, params, class_groups)

        for sname in scope_names:
            batch_metrics[sname].append(
                compute_grad_pair_metrics(
                    sb[sname],
                    sc[sname],
                    grad_cons_raw=sr[sname],
                    consistency_weight=CONSISTENCY_WEIGHT_FROZEN,
                )
            )
            vb = sb[sname].to(torch.float64) * bs
            vc = sc[sname].to(torch.float64) * bs
            vr = sr[sname].to(torch.float64) * bs
            accum_base[sname] = vb if accum_base[sname] is None else (accum_base[sname] + vb)
            accum_cons[sname] = vc if accum_cons[sname] is None else (accum_cons[sname] + vc)
            accum_raw[sname] = vr if accum_raw[sname] is None else (accum_raw[sname] + vr)

        loss_weighted_sums["lc"] += float(lc_loss.detach().item()) * bs
        loss_weighted_sums["bcl"] += float(bcl_loss.detach().item()) * bs
        loss_weighted_sums["base"] += float(base_loss.detach().item()) * bs
        loss_weighted_sums["cons_gated"] += float(cons_loss.detach().item()) * bs
        loss_weighted_sums["cons_raw"] += float(cons_raw_loss.detach().item()) * bs

        gate_weighted_sums["beta_mean"] += float(v22_diag["v22_beta_mean"]) * bs
        gate_weighted_sums["rel_conf"] += float(v22_diag["v22_rel_conf_mean"]) * bs
        gate_weighted_sums["rel_stable"] += float(v22_diag["v22_rel_stable_mean"]) * bs
        gate_weighted_sums["rel_support"] += float(v22_diag["v22_rel_support_mean"]) * bs
        gate_weighted_sums["stable_frac"] += float(v22_diag["v22_stable_fraction"]) * bs

    def _agg_batch(rows: List[Dict[str, float]]) -> Dict[str, float]:
        keys = list(rows[0].keys())
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    per_batch_mean = {s: _agg_batch(batch_metrics[s]) for s in scope_names}
    per_epoch_accum = {
        s: compute_grad_pair_metrics(
            accum_base[s] / total_samples,
            accum_cons[s] / total_samples,
            grad_cons_raw=accum_raw[s] / total_samples,
            consistency_weight=CONSISTENCY_WEIGHT_FROZEN,
        )
        for s in scope_names
    }

    logged_ref = _read_logged_history_row(run_dir, epoch)
    losses_avg = {k: v / total_samples for k, v in loss_weighted_sums.items()}
    losses_avg["cons_weighted_015"] = CONSISTENCY_WEIGHT_FROZEN * losses_avg["cons_gated"]
    losses_avg["total_015"] = losses_avg["base"] + losses_avg["cons_weighted_015"]
    losses_avg["cons_weighted_loss_share_pct"] = 100.0 * losses_avg["cons_weighted_015"] / max(losses_avg["total_015"], 1e-12)

    record = {
        "seed": int(seed),
        "checkpoint_epoch": int(epoch),
        "gate_eval_query_epoch": int(query_epoch),
        "checkpoint_sha256": ckpt_sha,
        "em_snapshot_epoch_for_anchor_support": int(snap_ep),
        "prev_eval_ckpt_epoch": int(prev_eval_epoch) if has_prev_ckpt else None,
        "stability_mask_mode": f"prev_ckpt_ep{prev_eval_epoch}" if has_prev_ckpt else "fallback_all_stable_true",
        "num_batches": len(batch_metrics["all_params"]),
        "num_samples": int(total_samples),
        "losses": losses_avg,
        "gate_telemetry": {k: v / total_samples for k, v in gate_weighted_sums.items()},
        "logged_history_reference": {
            k: logged_ref.get(k)
            for k in (
                "epoch",
                "loss_lc",
                "loss_bcl",
                "loss_cons",
                "loss_total",
                "v22_beta_mean",
                "v22_rel_conf_mean",
                "v22_rel_stable_mean",
                "v22_rel_support_mean",
                "v22_stable_fraction",
            )
        }
        if logged_ref is not None
        else None,
        "per_batch_mean": per_batch_mean,
        "full_epoch_accumulated": per_epoch_accum,
    }
    return record, cur_eval_probs


def run_gradient_budget_audit(
    *,
    run_dirs: Mapping[int, Path] = DEFAULT_G2_RUN_DIRS,
    data_root: Path = DEFAULT_DATA_ROOT,
    stage1_data_root: Path = DEFAULT_STAGE1_DATA_ROOT,
    indices_file: Path = DEFAULT_INDICES_FILE,
    out_dir: Path = DEFAULT_OUT_DIR,
    seeds: Sequence[int] = (42, 43, 44),
    epochs: Sequence[int] = AUDIT_EPOCHS,
    max_batches: Optional[int] = None,
) -> Dict[str, object]:
    """Run strict TRAIN-only CPU gradient audit across G2 seeds and epochs."""
    test_audit = OfficialTestAudit(data_root)
    regime_dir = stage1_data_root / "cifar100n_real"
    truth_audit = RegimeTruthGate(regime_dir)
    truth_audit.install()

    dataset, obs_counts, _ = load_regime_observed_inputs(regime_dir, data_root, indices_file)
    # Predeclared IF=100 class-group structure purely from analytical formula for reporting.
    class_groups = group_class_ids(cifar100lt_class_counts())

    results: List[Dict[str, object]] = []
    for seed in seeds:
        run_dir = Path(run_dirs[int(seed)])
        prev_probs: Optional[torch.Tensor] = None
        prev_epoch: Optional[int] = None
        for ep in sorted(int(e) for e in epochs):
            rec, cur_probs = audit_single_checkpoint_cpu(
                seed=int(seed),
                epoch=ep,
                run_dir=run_dir,
                dataset=dataset,
                class_groups=class_groups,
                prev_eval_probs=prev_probs,
                prev_eval_epoch=prev_epoch,
                max_batches=max_batches,
            )
            results.append(rec)
            prev_probs = cur_probs
            prev_epoch = ep

    if test_audit.opens != 0 or test_audit.denied != 0 or truth_audit.opens != 0 or truth_audit.denied != 0:
        raise RuntimeError(
            f"Leakage audit failed: test=({test_audit.opens},{test_audit.denied}), "
            f"truth=({truth_audit.opens},{truth_audit.denied})"
        )

    # Aggregate 3-seed summary per epoch and scope
    scopes = (
        "all_params",
        "backbone",
        "classifier_W",
        "classifier_W_Many",
        "classifier_W_Medium",
        "classifier_W_Few",
    )
    summary_by_epoch: Dict[str, Dict[str, object]] = {}
    for ep in sorted(int(e) for e in epochs):
        ep_rows = [r for r in results if int(r["checkpoint_epoch"]) == ep]
        ep_summary: Dict[str, object] = {}
        for mode_key in ("per_batch_mean", "full_epoch_accumulated"):
            mode_agg: Dict[str, Dict[str, float]] = {}
            for sc in scopes:
                metric_keys = list(ep_rows[0][mode_key][sc].keys())
                sc_stats: Dict[str, float] = {}
                for mk in metric_keys:
                    vals = np.asarray([float(r[mode_key][sc][mk]) for r in ep_rows], dtype=np.float64)
                    sc_stats[f"{mk}_mean"] = float(vals.mean())
                    sc_stats[f"{mk}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
                mode_agg[sc] = sc_stats
            ep_summary[mode_key] = mode_agg
        summary_by_epoch[str(ep)] = ep_summary

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "audit": "P0_G2_GRADIENT_BUDGET_AUDIT_CPU",
        "consistency_weight_frozen": CONSISTENCY_WEIGHT_FROZEN,
        "observed_class_counts_sum": int(obs_counts.sum()),
        "official_test_opens": int(test_audit.opens),
        "official_test_denied": int(test_audit.denied),
        "truth_opens": int(truth_audit.opens),
        "truth_denied": int(truth_audit.denied),
        "runs": results,
        "summary_by_epoch": summary_by_epoch,
    }
    (out_dir / "g2_gradient_budget_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    csv_path = out_dir / "g2_gradient_budget_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "seed",
            "epoch",
            "eval_mode",
            "scope",
            "base_grad_norm",
            "cons_gated_grad_norm",
            "cons_weighted_grad_norm_015",
            "cons_weighted_to_base_ratio",
            "grad_cosine_base_vs_cons_gated",
            "cons_raw_grad_norm",
            "cons_raw_weighted_to_base_ratio",
            "grad_cosine_base_vs_cons_raw",
        ])
        for r in results:
            for mode_key in ("per_batch_mean", "full_epoch_accumulated"):
                for sc in scopes:
                    m = r[mode_key][sc]
                    w.writerow([
                        r["seed"],
                        r["checkpoint_epoch"],
                        mode_key,
                        sc,
                        f"{m['base_grad_norm']:.6f}",
                        f"{m['cons_gated_grad_norm']:.6f}",
                        f"{m['cons_weighted_grad_norm']:.6f}",
                        f"{m['cons_weighted_to_base_ratio']:.6f}",
                        f"{m['grad_cosine_base_vs_cons_gated']:.6f}",
                        f"{m['cons_raw_grad_norm']:.6f}",
                        f"{m['cons_raw_weighted_to_base_ratio']:.6f}",
                        f"{m['grad_cosine_base_vs_cons_raw']:.6f}",
                    ])

    rep = [
        "# P0: G2 固定权重 `0.15` 离线梯度占比审计报告（CPU，Seeds 42 / 43 / 44）",
        "",
        "- **执行口径**：仅加载冻结的 `G2` `epoch_160.pth` / `epoch_180.pth` / `epoch_200.pth` 检查点与 TRAIN 观测标签；**未修改算法、`0.15` 严格冻结、未重训、未打开官方 TEST（`official_test_opens=0`）、未使用 Oracle 真标签（`truth_opens=0`）**。",
        "- **稳定性掩码说明**：Ep 180 使用 `Ep160 -> Ep180` 预测一致掩码，Ep 200 使用 `Ep180 -> Ep200` 预测一致掩码，Ep 160 因未保留 Ep155 权重而使用全稳定基线；同时报告未经 G2 门控的原始 KL (`raw`) 参照。",
        "",
        "## 一、三种子汇总（Per-Batch Mean ± Std, `ddof=1`）",
        "",
        "| Epoch | Scope | `||∇L_base||_2` | `||∇L_cons^G2||_2` | `||0.15∇L_cons^G2||_2` | **实际梯度占比 (0.15*cons / base)** | **余弦相似度 cos(base, cons)** | `raw 0.15` 占比参考 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ep in sorted(summary_by_epoch.keys(), key=int):
        agg = summary_by_epoch[ep]["per_batch_mean"]
        for sc in ("all_params", "backbone", "classifier_W", "classifier_W_Many", "classifier_W_Medium", "classifier_W_Few"):
            st = agg[sc]
            rep.append(
                f"| {ep} | `{sc}` | "
                f"{st['base_grad_norm_mean']:.4f} ± {st['base_grad_norm_std']:.4f} | "
                f"{st['cons_gated_grad_norm_mean']:.4f} ± {st['cons_gated_grad_norm_std']:.4f} | "
                f"{st['cons_weighted_grad_norm_mean']:.4f} ± {st['cons_weighted_grad_norm_std']:.4f} | "
                f"**{100.0 * st['cons_weighted_to_base_ratio_mean']:.2f}% ± {100.0 * st['cons_weighted_to_base_ratio_std']:.2f}%** | "
                f"{st['grad_cosine_base_vs_cons_gated_mean']:+.4f} ± {st['grad_cosine_base_vs_cons_gated_std']:.4f} | "
                f"{100.0 * st['cons_raw_weighted_to_base_ratio_mean']:.2f}% |"
            )

    rep.extend([
        "",
        "## 二、全 Epoch 累计净梯度汇总（Full-Epoch Accumulated Net Gradient Mean ± Std）",
        "",
        "| Epoch | Scope | `||∇L_base||_2` | `||0.15∇L_cons^G2||_2` | **净梯度占比** | **净余弦相似度** |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ])
    for ep in sorted(summary_by_epoch.keys(), key=int):
        agg = summary_by_epoch[ep]["full_epoch_accumulated"]
        for sc in ("all_params", "backbone", "classifier_W", "classifier_W_Many", "classifier_W_Medium", "classifier_W_Few"):
            st = agg[sc]
            rep.append(
                f"| {ep} | `{sc}` | "
                f"{st['base_grad_norm_mean']:.4f} ± {st['base_grad_norm_std']:.4f} | "
                f"{st['cons_weighted_grad_norm_mean']:.4f} ± {st['cons_weighted_grad_norm_std']:.4f} | "
                f"**{100.0 * st['cons_weighted_to_base_ratio_mean']:.2f}%** | "
                f"{st['grad_cosine_base_vs_cons_gated_mean']:+.4f} ± {st['grad_cosine_base_vs_cons_gated_std']:.4f} |"
            )

    rep.extend([
        "",
        "## 三、逐种子损失尺度 vs 梯度占比对照",
        "",
        "| Seed | Ep | `L_base` | `0.15*L_cons` (总损失占比) | `all_params` batch梯度占比 | `classifier_W` batch梯度占比 | `all_params` cos | `W_Few` cos |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in results:
        ls = r["losses"]
        pb = r["per_batch_mean"]
        rep.append(
            f"| {r['seed']} | {r['checkpoint_epoch']} | {ls['base']:.4f} | "
            f"{ls['cons_weighted_015']:.4f} ({ls['cons_weighted_loss_share_pct']:.2f}%) | "
            f"{100.0 * pb['all_params']['cons_weighted_to_base_ratio']:.2f}% | "
            f"{100.0 * pb['classifier_W']['cons_weighted_to_base_ratio']:.2f}% | "
            f"{pb['all_params']['grad_cosine_base_vs_cons_gated']:+.4f} | "
            f"{pb['classifier_W_Few']['grad_cosine_base_vs_cons_gated']:+.4f} |"
        )

    (out_dir / "P0_G2_GRADIENT_BUDGET_AUDIT_REPORT.md").write_text(
        "\n".join(rep) + "\n", encoding="utf-8"
    )
    print(f"Saved P0 G2 gradient-budget audit deliverables to {out_dir}")
    print(f"official_test_opens={test_audit.opens}, truth_opens={truth_audit.opens}")
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P0 offline CPU gradient-budget audit for G2.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--stage1-data-root", type=Path, default=DEFAULT_STAGE1_DATA_ROOT)
    p.add_argument("--indices-file", type=Path, default=DEFAULT_INDICES_FILE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, nargs="+", default=list(AUDIT_EPOCHS))
    p.add_argument("--max-batches", type=int, default=None)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_gradient_budget_audit(
        data_root=args.data_root,
        stage1_data_root=args.stage1_data_root,
        indices_file=args.indices_file,
        out_dir=args.out_dir,
        seeds=args.seeds,
        epochs=args.epochs,
        max_batches=args.max_batches,
    )


if __name__ == "__main__":
    main()
