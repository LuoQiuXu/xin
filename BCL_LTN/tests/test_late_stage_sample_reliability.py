from __future__ import annotations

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
