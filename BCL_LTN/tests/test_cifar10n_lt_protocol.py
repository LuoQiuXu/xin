"""Unit and isolation tests for the CIFAR-10N-LT IF=100 protocol and trainer."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.ntc_bcl_v21_calibration import calibrate_clean_prior
from BCL_LTN.ntc_bcl_v22_anti_mem import (
    EvalTeacherProbabilityCache,
    PostMilestoneAntiMemConfig,
    compute_reconciled_forward_and_consistency,
)
from BCL_LTN.ntc_bcl_v2_losses import estimate_anchored_transition_and_prior
from BCL_LTN.prepare_cifar10n_lt import (
    EXPECTED_CIFAR10_LT_COUNTS,
    EXPECTED_HUMAN_PT_SHA256,
    NUM_CLASSES_CIFAR10,
    NUM_SAMPLES_CIFAR10N_LT,
    RANK_METRIC_GROUPS_K10,
    CIFAR10TestBatchAudit,
    cifar10lt_class_counts,
    file_sha256,
    load_cifar10_train_batches,
    make_cifar10lt_indices,
)
from BCL_LTN.train_cifar10n_lt import (
    ObservedCIFAR10NLTDataset,
    RegimeTruthGate,
    generate_initial_model_state_k10,
    parse_args,
    summarize_cifar10_test_predictions,
    train_and_evaluate,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_main_data_root() -> Path:
    for candidate in (REPO_ROOT / "H2T" / "data" / "cifar10", REPO_ROOT.parent.parent / "H2T" / "data" / "cifar10"):
        if (candidate / "cifar-10-batches-py" / "data_batch_1").is_file():
            return candidate
    pytest.skip("CIFAR-10 binary data directory not present")


def _resolve_main_human_pt() -> Path:
    for candidate in (
        REPO_ROOT / "BCL_LTN" / "data" / "CIFAR-10_human.pt",
        REPO_ROOT.parent.parent / "BCL_LTN" / "data" / "CIFAR-10_human.pt",
    ):
        if candidate.is_file():
            return candidate
    pytest.skip("CIFAR-10_human.pt not present")


def _write_synthetic_cifar10(base_dir: Path) -> Path:
    """Create minimal valid CIFAR-10 Python TRAIN+TEST pickles (50k train, 10k test)."""
    py_dir = base_dir / "cifar-10-batches-py"
    py_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(123)
    for batch_idx in range(1, 6):
        start = (batch_idx - 1) * 10_000
        labels = ((np.arange(start, start + 10_000) * 7) % 10).tolist()
        # Note: ensure exact 5000 per class across all 50k by simple modulo 10.
        labels = (np.arange(start, start + 10_000) % 10).tolist()
        data = rng.randint(0, 255, size=(10_000, 3072), dtype=np.uint8)
        with (py_dir / f"data_batch_{batch_idx}").open("wb") as f:
            pickle.dump({"data": data, "labels": labels}, f)
    with (py_dir / "batches.meta").open("wb") as f:
        pickle.dump({"label_names": [f"cls_{i}" for i in range(10)]}, f)
    test_data = rng.randint(0, 255, size=(10_000, 3072), dtype=np.uint8)
    test_labels = (np.arange(10_000) % 10).tolist()
    with (py_dir / "test_batch").open("wb") as f:
        pickle.dump({"data": test_data, "labels": test_labels}, f)
    return base_dir


def _build_small_stage1_dir(data_root: Path, stage1_root: Path, n_samples: int = 512) -> Path:
    images, clean_full, class_names, source_sha = load_cifar10_train_batches(data_root)
    del images
    # Select balanced-ish LT subset of n_samples covering all 10 classes.
    rng = np.random.RandomState(0)
    per_cls = [80, 72, 64, 56, 50, 46, 42, 38, 34, 30]
    assert sum(per_cls) == n_samples
    chosen = []
    for c, cnt in enumerate(per_cls):
        pool = np.where(clean_full == c)[0]
        rng.shuffle(pool)
        chosen.extend(pool[:cnt].tolist())
    indices = np.sort(np.asarray(chosen, dtype=np.int64))
    clean_sub = clean_full[indices]
    noisy_sub = clean_sub.copy()
    flip = np.random.RandomState(99).rand(n_samples) < 0.35
    noisy_sub[flip] = (clean_sub[flip] + 1) % 10
    obs_counts = np.bincount(noisy_sub, minlength=10).astype(np.int64)

    stage1_root.mkdir(parents=True, exist_ok=True)
    idx_path = stage1_root / "cifar10n_lt_if100_train_indices_seed0.npy"
    np.save(idx_path, indices, allow_pickle=False)
    reg_dir = stage1_root / "cifar10n_worse"
    truth_dir = reg_dir / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    obs_path = reg_dir / "observed_labels.npy"
    np.save(obs_path, noisy_sub, allow_pickle=False)
    np.save(truth_dir / "clean_labels.npy", clean_sub, allow_pickle=False)
    np.save(truth_dir / "is_noisy.npy", (clean_sub != noisy_sub), allow_pickle=False)
    counts_mat = np.zeros((10, 10), dtype=np.float64)
    np.add.at(counts_mat, (clean_sub, noisy_sub), 1.0)
    np.save(truth_dir / "true_transition.npy", counts_mat / counts_mat.sum(1, keepdims=True), allow_pickle=False)
    np.save(truth_dir / "clean_counts.npy", np.bincount(clean_sub, minlength=10), allow_pickle=False)

    manifest = {
        "dataset": "cifar10n_lt",
        "regime": "cifar10n_worse",
        "num_classes": 10,
        "num_samples": n_samples,
        "split_seed": 0,
        "class_names": class_names,
        "observed_class_counts": obs_counts.tolist(),
        "metric_groups": RANK_METRIC_GROUPS_K10,
        "indices_sha256": file_sha256(idx_path),
        "observed_labels_sha256": file_sha256(obs_path),
        "train_source_sha256": source_sha,
    }
    (reg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return reg_dir


def test_cifar10lt_counts_and_sorted_index_reproducibility():
    counts = cifar10lt_class_counts(0.01)
    assert counts.tolist() == [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]
    assert int(counts.sum()) == 12_406
    assert np.array_equal(counts, EXPECTED_CIFAR10_LT_COUNTS)

    clean = np.repeat(np.arange(10, dtype=np.int64), 5000)
    c1, idx1 = make_cifar10lt_indices(clean, split_seed=0, imb_factor=0.01)
    c2, idx2 = make_cifar10lt_indices(clean, split_seed=0, imb_factor=0.01)
    assert np.array_equal(c1, counts)
    assert np.array_equal(idx1, idx2)
    assert idx1.shape == (12_406,)
    assert np.unique(idx1).size == 12_406
    assert np.all(idx1[:-1] < idx1[1:])
    assert np.array_equal(np.bincount(clean[idx1], minlength=10), counts)


def test_real_cifar10n_lt_alignment_coverage_and_gates():
    prep_root = REPO_ROOT / "BCL_LTN" / "outputs" / "cifar10n_lt_if100_worse_data_20261206"
    if not (prep_root / "cifar10n_worse" / "manifest.json").is_file():
        pytest.skip("Prepared CIFAR-10N-LT manifest not found")
    data_root = _resolve_main_data_root()
    human_pt = _resolve_main_human_pt()
    assert file_sha256(human_pt) == EXPECTED_HUMAN_PT_SHA256

    test_gate = CIFAR10TestBatchAudit(data_root)
    regime_dir = prep_root / "cifar10n_worse"
    truth_gate = RegimeTruthGate(regime_dir)
    try:
        indices_file = prep_root / "cifar10n_lt_if100_train_indices_seed0.npy"

        _, train_clean, _, _ = load_cifar10_train_batches(data_root)
        human = torch.load(human_pt, map_location="cpu", weights_only=False)
        for req_key in ("clean_label", "worse_label", "aggre_label", "random_label1", "random_label2", "random_label3"):
            assert req_key in human
        assert np.array_equal(np.asarray(human["clean_label"], dtype=np.int64), train_clean)

        dataset = ObservedCIFAR10NLTDataset(
            data_root=data_root, indices_file=indices_file, regime_dir=regime_dir, split_seed=0
        )
        assert dataset.num_classes == NUM_CLASSES_CIFAR10
        assert dataset.num_samples == NUM_SAMPLES_CIFAR10N_LT
        assert np.array_equal(
            dataset.observed, np.asarray(human["worse_label"], dtype=np.int64)[dataset.indices]
        )

        with pytest.raises(RuntimeError):
            (regime_dir / "truth" / "clean_labels.npy").open("rb").close()
        assert truth_gate.denied == 1 and truth_gate.opens == 0

        with pytest.raises(RuntimeError):
            (data_root / "cifar-10-batches-py" / "test_batch").open("rb").close()
        assert test_gate.denied == 1 and test_gate.opens == 0

        views, obs_label, src_idx = dataset[0]
        assert len(views) == 3 and all(v.shape == (3, 32, 32) and v.dtype == torch.float32 for v in views)
        assert isinstance(obs_label, int) and 0 <= obs_label < 10
        assert src_idx == int(dataset.indices[0])

        loader = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=0)
        seen = []
        for _views, _obs, b_idx in loader:
            seen.append(b_idx.numpy())
        seen_arr = np.concatenate(seen)
        assert seen_arr.size == 12_406 and np.unique(seen_arr).size == 12_406
        assert np.array_equal(np.sort(seen_arr), dataset.indices)
    finally:
        truth_gate.retire()
        test_gate.retire()


def test_k10_model_shapes_and_shared_seed_hashes():
    shas = []
    for seed in (42, 43, 44):
        s1, h1 = generate_initial_model_state_k10(seed, num_classes=10)
        s2, h2 = generate_initial_model_state_k10(seed, num_classes=10)
        assert h1 == h2
        assert s1["classifier.weight"].shape == (10, 64)
        shas.append(h1)
    assert len(set(shas)) == 3

    model = BCLCIFARModel(num_classes=10)
    feats, logits, emb, protos = model(torch.randn(8, 3, 32, 32), compute_contrastive=True)
    assert feats.shape == (8, 64)
    assert logits.shape == (8, 10)
    assert emb.shape == (8, 128)
    assert protos.shape == (10, 128)


def test_k10_estimator_prior_calibration_and_r2_gate():
    rng = torch.Generator().manual_seed(7)
    probs = torch.softmax(torch.randn(100, 10, generator=rng) * 2.0, dim=1)
    obs = torch.randint(0, 10, (100,), generator=rng)
    obs_counts = torch.bincount(obs, minlength=10).to(torch.float64).clamp_min(1.0)
    ref_prior = obs_counts / obs_counts.sum()

    est = estimate_anchored_transition_and_prior(probs, obs, reference_prior=ref_prior)
    assert est.transition.shape == (10, 10)
    assert torch.all(torch.isfinite(est.transition))
    assert torch.all(est.transition >= 0.0)
    assert torch.allclose(est.transition.sum(dim=1), torch.ones(10, dtype=torch.float64), atol=1e-6)
    assert est.clean_prior.shape == (10,)
    assert torch.isclose(est.clean_prior.sum(), torch.tensor(1.0, dtype=torch.float64), atol=1e-6)

    prior_min = 5.0 / 12_406.0
    cal_pi, diag = calibrate_clean_prior(obs_counts, est.transition, est.clean_prior, prior_min=prior_min, lambda_h=1.0)
    assert cal_pi.shape == (10,)
    assert torch.isclose(cal_pi.sum(), torch.tensor(1.0, dtype=torch.float64), atol=1e-6)
    assert bool(torch.all(cal_pi >= prior_min - 1e-10))
    assert bool(diag["converged"])

    indices = np.arange(0, 200, 2, dtype=np.int64)
    cache = EvalTeacherProbabilityCache(source_indices=indices, observed_labels=obs)
    cache.update(epoch=2, teacher_probs=probs, anchor_support=est.anchor_support)
    with pytest.raises(RuntimeError):
        cache.lookup_batch_with_reliability(torch.as_tensor(indices[:8]), obs[:8], current_epoch=3, require_causal_history=True)
    cache.update(epoch=4, teacher_probs=probs, anchor_support=est.anchor_support)
    t_probs, stable, anchor = cache.lookup_batch_with_reliability(
        torch.as_tensor(indices[:16]), obs[:16], current_epoch=5, require_causal_history=True
    )
    from BCL_LTN.ntc_bcl_v2_losses import EstimatedTransitionForwardCorrection

    corr = EstimatedTransitionForwardCorrection(cal_pi, est.transition)
    cfg = PostMilestoneAntiMemConfig(
        mode="reconciled_cons",
        gate_reliability_mode="r2",
        support_tau=4.0,
        support_floor=0.25,
        support_scope="both",
    )
    lc, cons, gate_diag = compute_reconciled_forward_and_consistency(
        torch.randn(16, 10, requires_grad=True),
        t_probs,
        obs[:16],
        corr,
        cfg,
        sample_stable_mask=stable,
        class_anchor_support=anchor,
    )
    assert torch.isfinite(lc) and torch.isfinite(cons)
    assert 0.0 <= gate_diag["v22_beta_mean"] <= cfg.beta_max + 1e-6


def test_cifar10_test_macro_percent_scaling():
    targets = np.repeat(np.arange(10, dtype=np.int64), 1000)
    pred = targets.copy()
    # Class 9: zero correct (dead class); Class 0: 500/1000 = 50%.
    pred[targets == 9] = 0
    pred[:500] = 1
    groups = {k: np.asarray(v, dtype=np.int64) for k, v in RANK_METRIC_GROUPS_K10.items()}
    res = summarize_cifar10_test_predictions(pred, targets, groups, num_classes=10)
    assert res["metrics"]["Many"] == pytest.approx((50.0 + 100.0 + 100.0) / 3.0)
    assert res["metrics"]["Medium"] == pytest.approx(100.0)
    assert res["metrics"]["Few"] == pytest.approx((100.0 + 100.0 + 0.0) / 3.0)
    assert res["dead_class_count"] == 1
    assert res["per_class_total"] == [1000] * 10


def test_end_to_end_isolated_original_bcl_and_g2(tmp_path: Path):
    data_root = _write_synthetic_cifar10(tmp_path / "cifar10")
    stage1_root = tmp_path / "stage1"
    _build_small_stage1_dir(data_root, stage1_root, n_samples=512)

    summaries = {}
    for method in ("original_bcl", "g2"):
        out_dir = tmp_path / f"run_{method}"
        args = parse_args(
            [
                "--method",
                method,
                "--seed",
                "42",
                "--output",
                str(out_dir),
                "--data-root",
                str(data_root),
                "--stage1-data-root",
                str(stage1_root),
                "--device",
                "cpu",
                "--allow-short-test",
                "--epochs",
                "6",
                "--warmup-epochs",
                "2",
                "--semantic-ramp-epochs",
                "2",
                "--estimate-interval",
                "2",
                "--a3-decay-start-epoch",
                "2",
                "--a3-decay-end-epoch",
                "4",
                "--post-milestone-start-epoch",
                "5",
            ]
        )
        summaries[method] = train_and_evaluate(args)

    assert summaries["original_bcl"]["init_state_sha256"] == summaries["g2"]["init_state_sha256"]
    for method in ("original_bcl", "g2"):
        s = summaries[method]
        assert s["official_test_opens"] == 1 and s["official_test_denied"] == 0
        assert s["truth_denied"] == 0 and s["truth_opens"] > 0
        assert s["epochs_completed"] == 6
        assert s["total_optimizer_updates"] == 12
        assert s["final_test_metrics"]["official_test_opens"] == 1

    # Verify paired epoch sample orders match bit-for-bit across Original BCL and G2.
    h_bcl = [json.loads(line) for line in (tmp_path / "run_original_bcl" / "history.jsonl").read_text().splitlines()]
    h_g2 = [json.loads(line) for line in (tmp_path / "run_g2" / "history.jsonl").read_text().splitlines()]
    assert [r["sample_order_sha256"] for r in h_bcl] == [r["sample_order_sha256"] for r in h_g2]
    assert all(r["sample_count"] == 512 and r["unique_sample_count"] == 512 for r in h_g2)
    leak = json.loads((tmp_path / "run_g2" / "v22_cache_leakage_audit.json").read_text())
    assert leak["all_lookups_strictly_causal"] is True
