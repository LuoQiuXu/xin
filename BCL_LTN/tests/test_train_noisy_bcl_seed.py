"""Tests for backward-compatible --seed parameterization in train_noisy_bcl.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

import BCL_LTN.train_noisy_bcl as bcl_mod
from BCL_AUDIT.cifar100lt.train import epoch_seed_for, state_dict_sha256


EXPECTED_INIT_SHAS = {
    42: "11c52fe9e2b082b0c36ef025f19ae2d963dbc19c456e0d5aa17aac14fffdf440",
    43: "e0331cf2eb7aefbe71f69258d252995f4fab6d880e63c95b841c56a6d47546c6",
    44: "5571242b5af0162a235f65e0a28bb7a415173a72ea3963cc2cd2df1c5a95164f",
}


def test_parse_args_seed_default_and_choices() -> None:
    args_default = bcl_mod.parse_args(
        ["--data-root", "data", "--indices-file", "fixed.npy", "--output-root", "fresh"]
    )
    assert args_default.seed == 42
    for seed in (42, 43, 44):
        args_s = bcl_mod.parse_args(
            [
                "--data-root",
                "data",
                "--indices-file",
                "fixed.npy",
                "--output-root",
                f"fresh_{seed}",
                "--seed",
                str(seed),
            ]
        )
        assert args_s.seed == seed
    with pytest.raises(SystemExit):
        bcl_mod.parse_args(
            ["--data-root", "data", "--indices-file", "fixed.npy", "--seed", "99"]
        )


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_generate_initial_model_state_matches_paired_g2_hashes(seed: int) -> None:
    state, actual_sha = bcl_mod.generate_initial_model_state(seed)
    assert actual_sha == EXPECTED_INIT_SHAS[seed]
    assert state_dict_sha256(state) == EXPECTED_INIT_SHAS[seed]


def test_epoch_seed_and_smoke_seed_verification(tmp_path: Path) -> None:
    assert epoch_seed_for(42, 0) == 4200000
    assert epoch_seed_for(43, 0) == 4300000
    assert epoch_seed_for(44, 199) == 4400199

    env = {
        "source_sha256": {"trainer": "s"},
        "indices_sha256": "idx",
        "noise_manifest_sha256": "nm",
        "noisy_labels_sha256": "nl",
        "gpu": "gpu",
        "torch": "torch",
        "cuda": "cuda",
        "cudnn": 1,
        "batch_size": 256,
        "precision": "fp32",
        "amp": False,
        "tf32": False,
        "seed": 43,
    }
    smoke = {
        **env,
        "seed": 42,
        "passed": True,
        "optimizer_updates": 1,
        "backbone_input_shape": [768, 3, 32, 32],
        "missing_gradients": 0,
        "nonfinite_gradients": 0,
        "changed_parameter_tensors": 107,
        "official_test_opens": 0,
        "official_test_denied": 0,
    }
    smoke_path = tmp_path / "smoke.json"
    smoke_path.write_text(json.dumps(smoke), encoding="utf-8")
    with pytest.raises(RuntimeError, match="seed"):
        bcl_mod.verify_smoke_receipt(smoke_path, env)

    smoke["seed"] = 43
    smoke_path.write_text(json.dumps(smoke), encoding="utf-8")
    assert bcl_mod.verify_smoke_receipt(smoke_path, env) == smoke
