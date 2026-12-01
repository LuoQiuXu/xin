"""Tests for Seed 42 regression lock and paired Seed 43/44 initialization."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import BCL_LTN.train_ntc_bcl_v2 as train_v2_mod
from BCL_AUDIT.cifar100lt.train import (
    epoch_seed_for,
    load_initial_model_state,
    state_dict_sha256,
)
safe_torch_load = train_v2_mod.safe_torch_load

SEED42_FILE_SHA256 = "6a86b7fe21062c079970856f08489c844543942ae260291c87e518572a3e2421"
SEED42_MODEL_SHA256 = "11c52fe9e2b082b0c36ef025f19ae2d963dbc19c456e0d5aa17aac14fffdf440"
SEED42_OBS_LABELS_SHA256 = "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _main_repo_root() -> Path:
    if ROOT.parent.name == ".worktrees":
        return ROOT.parent.parent
    return ROOT


def test_seed42_defaults_and_epoch_seeds() -> None:
    args = train_v2_mod.parse_args(["--output", "BCL_LTN/outputs/tmp_seed_test"])
    assert args.seed == 42
    assert epoch_seed_for(42, 0) == 4200000
    assert epoch_seed_for(42, 20) == 4200020
    assert epoch_seed_for(42, 199) == 4200199
    assert epoch_seed_for(43, 0) == 4300000
    assert epoch_seed_for(44, 199) == 4400199


def test_seed42_routes_to_verified_seed42_initialization_without_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_root = tmp_path / "base_seed42"
    base_root.mkdir(parents=True, exist_ok=True)
    called = []
    orig_fn = train_v2_mod.verified_seed42_initialization

    def spy_seed42(root: Path):
        called.append(root)
        return orig_fn(root)

    monkeypatch.setattr(train_v2_mod, "verified_seed42_initialization", spy_seed42)
    state_first, meta_first = train_v2_mod.verified_paired_initialization(base_root, 42)
    assert called == [base_root]
    init42 = base_root / "init_seed42.pth"
    # verified_seed42_initialization never creates/writes init_seed42.pth when absent.
    assert not init42.exists()
    assert meta_first["model_state_sha256"] == SEED42_MODEL_SHA256
    assert state_dict_sha256(state_first) == SEED42_MODEL_SHA256
    assert meta_first["initialization_method"] == "verified_seed42_initialization"

    # When init_seed42.pth already exists, verified_paired_initialization reads it without overwriting.
    torch.save(
        {"seed": 42, "model_state": state_first, "model_state_sha256": SEED42_MODEL_SHA256},
        init42,
    )
    sha_before = _file_sha256(init42)
    mtime_before = init42.stat().st_mtime_ns
    monkeypatch.setattr(
        torch, "save", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected save"))
    )
    state_second, meta_second = train_v2_mod.verified_paired_initialization(base_root, 42)
    assert _file_sha256(init42) == sha_before
    assert init42.stat().st_mtime_ns == mtime_before
    assert meta_second["file_sha256"] == sha_before
    assert meta_second["model_state_sha256"] == SEED42_MODEL_SHA256
    assert state_dict_sha256(state_second) == SEED42_MODEL_SHA256


def test_seed42_live_artifact_locked_and_untouched() -> None:
    live_init42 = _main_repo_root() / "BCL_LTN" / "outputs" / "BCL_sym04_seed42" / "init_seed42.pth"
    if not live_init42.is_file():
        pytest.skip("Local live init_seed42.pth not present in checkout")
    assert _file_sha256(live_init42) == SEED42_FILE_SHA256
    state, meta = train_v2_mod.verified_paired_initialization(live_init42.parent, 42)
    assert meta["file_sha256"] == SEED42_FILE_SHA256
    assert meta["model_state_sha256"] == SEED42_MODEL_SHA256
    assert state_dict_sha256(state) == SEED42_MODEL_SHA256


def test_seed42_committed_smoke_receipts_match_pinned_baseline() -> None:
    legacy_path = (
        ROOT
        / "BCL_LTN"
        / "outputs"
        / "NTC_BCL_V2_cifar100n_real_seed42_smoke_20261127"
        / "smoke_receipt.json"
    )
    est_path = (
        ROOT
        / "BCL_LTN"
        / "outputs"
        / "NTC_BCL_V21_ESTIMATOR_ONLY_cifar100n_real_smoke_20261201"
        / "smoke_receipt.json"
    )
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    est = json.loads(est_path.read_text(encoding="utf-8"))

    for receipt in (legacy, est):
        assert receipt["passed"] is True
        assert receipt["regime"] == "cifar100n_real"
        assert receipt["official_test_opens"] == 0
        assert receipt["truth_opens"] == 0
        assert receipt["provenance"]["init"]["model_state_sha256"] == SEED42_MODEL_SHA256
        assert receipt["provenance"]["regime_manifest_observed_sha256"] == SEED42_OBS_LABELS_SHA256

    w_leg = legacy["phases"]["warmup_instance"]
    w_est = est["phases"]["warmup_instance"]
    assert w_leg["epoch_seed"] == w_est["epoch_seed"] == 4200000
    assert (
        w_leg["identity"]["augmented_views_sha256"]
        == w_est["identity"]["augmented_views_sha256"]
        == "68ca753a0506e00aa62b6d86ea44d906cd32c847ad3314667e35355c9c4f9133"
    )
    assert (
        w_leg["raw_three_view_logits_sha256"]
        == w_est["raw_three_view_logits_sha256"]
        == "f8074fecb6e217f62f8c9f1718180d416633726d70216c4e1cfb1a113a5ddbaa"
    )
    assert w_leg["identity"]["source_indices_sha256"] == w_est["identity"]["source_indices_sha256"]
    assert w_leg["identity"]["observed_labels_sha256"] == w_est["identity"]["observed_labels_sha256"]
    assert w_leg["loss_lc"] == pytest.approx(w_est["loss_lc"], abs=1e-12)
    assert w_leg["loss_bcl"] == pytest.approx(w_est["loss_bcl"], abs=1e-12)
    assert w_leg["actual_calls"] == w_est["actual_calls"]

    s_leg = legacy["phases"]["semantic_active"]
    s_est = est["phases"]["semantic_active"]
    assert s_leg["epoch_seed"] == s_est["epoch_seed"] == 4200020
    assert (
        s_leg["identity"]["augmented_views_sha256"]
        == s_est["identity"]["augmented_views_sha256"]
        == "4fe15cbc1ea40149b852bae4709677c471c95f79a70012aa74d97154e3feee0a"
    )
    assert (
        s_leg["raw_three_view_logits_sha256"]
        == s_est["raw_three_view_logits_sha256"]
        == "585ad97538050614d7372ff0398830936e8b14e9c609922ba57f54067bc6fa50"
    )
    assert s_leg["identity"]["source_indices_sha256"] == s_est["identity"]["source_indices_sha256"]
    assert s_leg["identity"]["observed_labels_sha256"] == s_est["identity"]["observed_labels_sha256"]
    assert s_leg["loss_lc"] == pytest.approx(s_est["loss_lc"], abs=1e-12)
    assert s_leg["loss_bcl"] == pytest.approx(s_est["loss_bcl"], abs=1e-12)
    assert s_leg["actual_calls"] == s_est["actual_calls"]


@pytest.mark.parametrize("seed", [43, 44])
def test_seed43_44_deterministic_create_read_and_fail_closed(
    seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_a = tmp_path / f"run_a_{seed}"
    root_b = tmp_path / f"run_b_{seed}"

    state_a, meta_a = train_v2_mod.verified_paired_initialization(root_a, seed)
    state_b, meta_b = train_v2_mod.verified_paired_initialization(root_b, seed)

    init_path_a = root_a / f"init_seed{seed}.pth"
    assert init_path_a.is_file()
    assert meta_a["seed"] == seed
    assert meta_a["model_state_sha256"] == meta_b["model_state_sha256"]
    assert meta_a["model_state_sha256"] != SEED42_MODEL_SHA256
    assert meta_a["initialization_method"] == f"deterministic_paired_seed{seed}_checkpoint"

    payload = safe_torch_load(init_path_a, torch.device("cpu"))
    assert payload["seed"] == seed
    assert payload["model_state_sha256"] == meta_a["model_state_sha256"]
    assert state_dict_sha256(payload["model_state"]) == meta_a["model_state_sha256"]
    reloaded = load_initial_model_state(
        init_path_a, expected_seed=seed, expected_sha256=meta_a["model_state_sha256"]
    )
    assert state_dict_sha256(reloaded) == meta_a["model_state_sha256"]

    # Existing valid file must be read without overwriting.
    file_sha_before = _file_sha256(init_path_a)
    mtime_before = init_path_a.stat().st_mtime_ns
    monkeypatch.setattr(
        torch, "save", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected save"))
    )
    state_again, meta_again = train_v2_mod.verified_paired_initialization(root_a, seed)
    monkeypatch.undo()
    assert meta_again["model_state_sha256"] == meta_a["model_state_sha256"]
    assert state_dict_sha256(state_again) == meta_a["model_state_sha256"]
    assert _file_sha256(init_path_a) == file_sha_before
    assert init_path_a.stat().st_mtime_ns == mtime_before

    # Tampered model tensor must fail closed and never repair/overwrite.
    tampered = dict(payload)
    bad_state = {k: v.clone() for k, v in payload["model_state"].items()}
    first_key = next(iter(bad_state))
    bad_state[first_key] = bad_state[first_key] + 1.0
    tampered["model_state"] = bad_state
    torch.save(tampered, init_path_a)
    tampered_sha = _file_sha256(init_path_a)
    with pytest.raises(RuntimeError):
        train_v2_mod.verified_paired_initialization(root_a, seed)
    assert _file_sha256(init_path_a) == tampered_sha

    # Wrong seed payload also fails closed.
    wrong_seed = dict(payload)
    wrong_seed["seed"] = 999
    torch.save(wrong_seed, init_path_a)
    with pytest.raises(RuntimeError):
        train_v2_mod.verified_paired_initialization(root_a, seed)


def test_seed42_43_44_initializations_are_all_distinct(tmp_path: Path) -> None:
    _, meta42 = train_v2_mod.verified_paired_initialization(tmp_path / "s42", 42)
    _, meta43 = train_v2_mod.verified_paired_initialization(tmp_path / "s43", 43)
    _, meta44 = train_v2_mod.verified_paired_initialization(tmp_path / "s44", 44)
    shas = {
        meta42["model_state_sha256"],
        meta43["model_state_sha256"],
        meta44["model_state_sha256"],
    }
    assert len(shas) == 3
    assert meta42["model_state_sha256"] == SEED42_MODEL_SHA256


def test_build_training_objects_respects_paired_seed_and_sha(tmp_path: Path) -> None:
    state43, meta43 = train_v2_mod.verified_paired_initialization(tmp_path / "s43", 43)
    args43 = train_v2_mod.parse_args(["--seed", "43", "--legacy-v2-em", "--output", str(tmp_path / "out")])
    observed_counts = np.full(train_v2_mod.K, 100, dtype=np.int64)
    model, *_rest = train_v2_mod.build_training_objects(
        state43,
        observed_counts,
        args43,
        torch.device("cpu"),
        expected_init_sha256=meta43["model_state_sha256"],
    )
    assert state_dict_sha256(model.state_dict()) == meta43["model_state_sha256"]
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        train_v2_mod.build_training_objects(
            state43,
            observed_counts,
            args43,
            torch.device("cpu"),
            expected_init_sha256=SEED42_MODEL_SHA256,
        )
    assert train_v2_mod.resolve_method_mode(args43) == "legacy_v2"
    assert train_v2_mod.resolve_paired_group_id("cifar100n_real", 43) == "cifar100n_real_seed43"
