from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN import audit_v21_late_stage_sample_reliability as audit_mod
from BCL_LTN.audit_epoch160_margin_reliability import EvalOnlyTrainDataset
from BCL_LTN.train_noisy_bcl import OfficialTestAudit
from BCL_LTN.train_ntc_bcl_v2 import RegimeTruthGate


def test_compute_target_probs_and_margin_exact():
    logits = np.array([
        [3.0, 1.0, 0.0],  # target=0 -> highest -> m>0
        [1.0, 4.0, 2.0],  # target=0 -> 1.0 - 4.0 = -3.0
        [0.0, 2.5, 2.5],  # tie at max for target=1 -> 0.0
    ], dtype=np.float32)
    targets = np.array([0, 0, 1], dtype=np.int64)
    p, m, pred = audit_mod.compute_target_probs_and_margin(logits, targets)

    assert pred.tolist() == [0, 1, 1]
    assert m[0] == pytest.approx(2.0, abs=1e-6)
    assert m[1] == pytest.approx(-3.0, abs=1e-6)
    assert m[2] == pytest.approx(0.0, abs=1e-6)
    exp0 = np.exp(logits[0].astype(np.float64))
    assert p[0] == pytest.approx(exp0[0] / exp0.sum(), abs=1e-9)


def test_resonance_buckets_transitions_and_class_flow():
    # 6 samples: 4 noisy across 4 classes (0,1: Many; 2: Medium; 3: Few) + 2 clean
    clean = np.array([0, 1, 2, 3, 0, 3], dtype=np.int64)
    obs = np.array([3, 2, 0, 0, 0, 3], dtype=np.int64)
    noisy = clean != obs
    groups = {
        "Many": np.array([0, 1], dtype=np.int64),
        "Medium": np.array([2], dtype=np.int64),
        "Few": np.array([3], dtype=np.int64),
    }
    clean_counts = np.array([2, 1, 1, 2], dtype=np.int64)
    obs_counts = np.array([3, 0, 1, 2], dtype=np.int64)

    # Ep A predictions on obs: [3, 2, 0, 0, ...] -> Student hits {0,1}; Teacher hits {1,2}
    # Sample 0: Student_only (1); Sample 1: Both (3); Sample 2: Teacher_only (2); Sample 3: Neither (0)
    pred_s_a = np.array([3, 2, 1, 1, 0, 3], dtype=np.int64)
    pred_t_a = np.array([0, 2, 0, 2, 0, 3], dtype=np.int64)
    p_s = np.array([0.8, 0.9, 0.2, 0.1, 0.9, 0.9], dtype=np.float64)
    p_t = np.array([0.3, 0.85, 0.7, 0.2, 0.9, 0.9], dtype=np.float64)
    m_s = np.where(pred_s_a == obs, 1.0, -1.0)
    m_t = np.where(pred_t_a == obs, 1.0, -1.0)

    res_a = audit_mod.compute_resonance_summary(
        pred_s=pred_s_a, pred_t=pred_t_a,
        p_obs_s=p_s, p_obs_t=p_t, m_obs_s=m_s, m_obs_t=m_t,
        noisy_mask=noisy, clean_labels=clean, observed_labels=obs, groups=groups,
    )
    ov = res_a["Overall"]
    assert ov["noisy_count"] == 4
    assert ov["Neither_count"] == 1
    assert ov["Student_only_count"] == 1
    assert ov["Teacher_only_count"] == 1
    assert ov["Both_count"] == 1
    assert (ov["Neither_pct"] + ov["Student_only_pct"] + ov["Teacher_only_pct"] + ov["Both_pct"]) == pytest.approx(100.0)

    # Ep B: Sample 0 moves Student_only -> Both; Sample 3 stays Neither
    pred_s_b = np.array([3, 2, 1, 1, 0, 3], dtype=np.int64)
    pred_t_b = np.array([3, 2, 0, 2, 0, 3], dtype=np.int64)
    codes_a = audit_mod.classify_resonance_buckets(pred_s_a == obs, pred_t_a == obs)
    codes_b = audit_mod.classify_resonance_buckets(pred_s_b == obs, pred_t_b == obs)
    trans = audit_mod.compute_resonance_transition_matrix(
        codes_a=codes_a, codes_b=codes_b, noisy_mask=noisy, clean_labels=clean, groups=groups
    )
    so_row = next(r for r in trans["Overall"] if r["from_state"] == "Student_only")
    assert so_row["from_count"] == 1
    assert so_row["to_Both_count"] == 1
    assert so_row["to_Both_pct_of_from"] == pytest.approx(100.0)

    c_flow = audit_mod.compute_class_and_flow_memorization(
        pred_s=pred_s_b, pred_t=pred_t_b,
        clean_labels=clean, observed_labels=obs, noisy_mask=noisy,
        clean_counts=clean_counts, observed_counts=obs_counts, groups=groups, num_classes=4,
    )
    assert sum(fr["noisy_count"] for fr in c_flow["flow_3x3"]) == 4
    many_to_few = next(fr for fr in c_flow["flow_3x3"] if fr["true_group"] == "Many" and fr["observed_group"] == "Few")
    assert many_to_few["noisy_count"] == 1
    assert many_to_few["student_mem_pct"] == pytest.approx(100.0)


def test_stage_b_rejects_unsealed_stage_a_and_truth_gate_blocks_premature_open(tmp_path):
    regime_dir = tmp_path / "cifar100n_real"
    truth_dir = regime_dir / "truth"
    truth_dir.mkdir(parents=True)
    clean_file = truth_dir / "clean_labels.npy"
    np.save(clean_file, np.zeros(4, dtype=np.int64))

    gate = RegimeTruthGate(regime_dir)
    gate.install()
    test_gate = OfficialTestAudit(tmp_path)

    with pytest.raises(RuntimeError, match="Stage B requires sealed Stage A"):
        audit_mod.run_stage_b_analysis(
            stage_a_receipt={"stage_a_sealed": False},
            out_root=tmp_path,
            stage1_data_root=tmp_path,
            truth_gates={"cifar100n_real": gate},
            test_gate=test_gate,
        )

    with pytest.raises(RuntimeError, match="accessed before prediction freeze"):
        np.load(clean_file, allow_pickle=False)
    assert gate.opens == 0
    assert gate.denied >= 1


def test_extract_state_logits_preserves_model_sha256():
    torch.manual_seed(0)
    model = BCLCIFARModel()
    state = model.state_dict()
    pixels = np.random.default_rng(1).integers(0, 255, size=(8, 32, 32, 3), dtype=np.uint8)
    from torchvision import transforms
    ds = EvalOnlyTrainDataset(pixels, np.arange(8, dtype=np.int64), transforms.ToTensor())
    logits, sha_after = audit_mod.extract_state_logits(
        state_dict=state, dataset=ds, device=torch.device("cpu"), batch_size=4
    )
    assert logits.shape == (8, 100)
    assert np.isfinite(logits).all()
    assert sha_after == audit_mod.state_dict_sha256(state)


def test_clean_vs_noisy_preaudit_and_em_posterior_exact():
    # Tie-aware AUROC check: positives at indices [1, 3] vs negatives [0, 2]
    # Pairs: (0.5 vs 0.5)->0.5, (0.5 vs 0.2)->1.0, (0.9 vs 0.5)->1.0, (0.9 vs 0.2)->1.0 => 3.5/4
    auroc = audit_mod.binary_auroc(
        np.array([0.5, 0.5, 0.2, 0.9], dtype=np.float64),
        np.array([False, True, False, True], dtype=bool),
    )
    assert auroc == pytest.approx(0.875, abs=1e-12)

    prior = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float64)
    trans = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ],
        dtype=np.float64,
    )
    em_out = audit_mod.compute_probs_entropy_and_em_clean_posterior(
        logits=np.array([[0.0, 0.0, 4.0], [4.0, 0.0, 0.0]], dtype=np.float64),
        observed_labels=np.array([0, 0], dtype=np.int64),
        prior=prior,
        transition=trans,
    )
    assert em_out["r_bayes_clean"][0] < 0.2
    assert em_out["r_bayes_clean"][1] > 0.95

    observed = np.array([0, 1, 1, 0, 0, 2], dtype=np.int64)
    clean = np.array([0, 2, 2, 1, 0, 2], dtype=np.int64)
    noisy = clean != observed
    groups = {
        "Many": np.array([0], dtype=np.int64),
        "Medium": np.array([1], dtype=np.int64),
        "Few": np.array([2], dtype=np.int64),
    }
    s_logits = np.array(
        [
            [0.0, 5.0, 0.0],  # 0: Clean Teacher_only (S->1, alt=1)
            [0.0, 0.0, 5.0],  # 1: Noisy Few->Med Teacher_only (S->2, alt=2)
            [0.0, 0.0, 5.0],  # 2: Noisy Few->Med Neither (S->2)
            [0.0, 5.0, 0.0],  # 3: Noisy Medium->Many Neither (S->1)
            [5.0, 0.0, 0.0],  # 4: Clean Both (S->0)
            [0.0, 0.0, 5.0],  # 5: Clean Both (S->2)
        ],
        dtype=np.float64,
    )
    e_logits = np.array(
        [
            [6.0, 0.0, 0.0],  # 0: Clean Teacher_only (high pt ~ 0.995)
            [0.0, 1.5, 1.0],  # 1: Noisy Teacher_only (moderate pt ~ 0.55)
            [0.0, 0.0, 5.0],  # 2: Noisy Neither (max_pt >= 0.7 on class 2 != obs=1)
            [0.0, 5.0, 0.0],  # 3: Noisy Neither
            [5.0, 0.0, 0.0],  # 4: Clean Both
            [0.0, 0.0, 5.0],  # 5: Clean Both
        ],
        dtype=np.float64,
    )
    preaudit = audit_mod.compute_clean_vs_noisy_preaudit(
        regime="synthetic",
        variant="G3-E",
        epoch=160,
        s_logits=s_logits,
        e_logits=e_logits,
        observed=observed,
        clean=clean,
        noisy=noisy,
        groups=groups,
        em_prior=prior,
        em_transition=trans,
        alt_cls_s_prev=np.array([1, 0, 2, 1, 2, 0], dtype=np.int64),
        codes_next=np.array([3, 3, 3, 0, 3, 3], dtype=np.int64),
        pred_s_next=np.array([0, 1, 1, 1, 0, 2], dtype=np.int64),
    )

    assert preaudit["base_noisy_pct"] == pytest.approx(50.0)
    buckets = {r["subset"]: r for r in preaudit["clean_vs_noisy_buckets"]}
    assert buckets["Clean"]["Teacher_only_count"] == 1
    assert buckets["Clean"]["to_alt_cls_stable_pct"] == pytest.approx(100.0)
    assert buckets["Noisy"]["Teacher_only_count"] == 1
    assert buckets["Noisy"]["to_alt_cls_stable_pct"] == pytest.approx(0.0)
    assert buckets["Noisy"]["to_next_both_count"] == 1

    fm = preaudit["few_to_medium_coverage"]
    assert fm["few_to_medium_noisy_count"] == 2
    assert fm["epoch_buckets"]["Teacher_only"] == 1
    assert fm["epoch_buckets"]["Neither"] == 1

    enrich = {r["signal_gate"]: r for r in preaudit["enrichment_rows"]}
    assert enrich["all_Teacher_only"]["total_selected"] == 2
    assert enrich["all_Teacher_only"]["noisy_selected"] == 1
    assert enrich["all_Teacher_only"]["noisy_precision_pct"] == pytest.approx(50.0)
    assert enrich["all_Teacher_only"]["next_ep_new_noisy_mem_captured"] == 1
    assert enrich["Neither (all)"]["total_selected"] == 2
    assert enrich["Neither (all)"]["noisy_precision_pct"] == pytest.approx(100.0)

    to_auc = preaudit["auroc_clean_vs_noisy_inside_teacher_only"]
    assert to_auc["1_minus_p_obs_T_inside_Teacher_only"] == pytest.approx(1.0)


def test_load_sealed_stage_a_receipt_validates_seal_leaks_and_hashes(tmp_path):
    npz_path = tmp_path / "logits.npz"
    np.savez(npz_path, student_logits=np.zeros((2, 3), dtype=np.float32))
    npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()

    base_receipt = {
        "stage_a_sealed": True,
        "truth_opens": 0,
        "truth_denied": 0,
        "official_test_opens": 0,
        "official_test_denied": 0,
        "extractions": [
            {
                "regime": "cifar100n_real",
                "variant": "G3-E",
                "epoch": 160,
                "logits_npz_path": str(npz_path),
                "logits_npz_sha256": npz_sha,
            }
        ],
    }
    receipt_path = tmp_path / "stage_a_extraction_receipt.json"
    receipt_path.write_text(json.dumps(base_receipt), encoding="utf-8")
    loaded = audit_mod.load_sealed_stage_a_receipt(tmp_path)
    assert loaded["stage_a_sealed"] is True

    for bad_patch in (
        {"stage_a_sealed": False},
        {"official_test_opens": 1},
        {"truth_opens": 1},
    ):
        bad = dict(base_receipt, **bad_patch)
        receipt_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(RuntimeError):
            audit_mod.load_sealed_stage_a_receipt(tmp_path)

    bad_sha = json.loads(json.dumps(base_receipt))
    bad_sha["extractions"][0]["logits_npz_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(RuntimeError):
        audit_mod.load_sealed_stage_a_receipt(tmp_path)
