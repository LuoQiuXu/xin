# NTC-BCL v2.1 Estimator-only Integration Report

**Statement: Full 200-epoch training was NOT started.**

## 1. Provenance & Integration Scope

- Branch: `research/ntc-bcl-v21-estimator-only-integration-20261201` | Base HEAD: `9434aab375b0230d84e92c06ad94cacc975807d2`
- Module B: `PiW-EstT` (lagged `pi_ref`, raw soft support `S_c`, no Kish ESS, `shrinkage_mass=10.0`, `confidence_power=2.0`) -> `calibrate_clean_prior()` (KL + squared Hellinger tether `lambda_h=1.0` + Safe Floor `m_min=5`, i.e. `prior_min = 5/N`, operating strictly on clean prior `pi`, commits `7d21567` & `5d07a71`; no `T_B2`, no `T_floor`).
- Module A (`a3_soft_nojs`, `BCL_LTN/ntc_bcl_v21_a3_soft.py`): `p_bar` initialized directly to `p_bal` at Epoch 20, piecewise cosine `rho_t` (`0.20 -> 0.02 -> 0.0` at Ep 100..160), independent `alpha_pi=0.35`, piecewise cosine `alpha_T(t)` (`0.35 -> 0.05 -> 0.0` at Ep 100..160, strict zero-update freeze after Epoch 160). `D_JS = OFF` (`g_i`, `lambda_JS`, `g_min` removed).
- Calibration transition source: `raw` (`T_raw.T @ pi` in `calibrate_clean_prior()` matching the approved Section 1.2 & Section 5.1 flow).
- G5 / FC-CC / CNW: **OFF** (`--g5-mode off`).
- Historical `task-886` offline probe archived verbatim in [TASK_886_OFFLINE_PROVENANCE_ARCHIVE.md](TASK_886_OFFLINE_PROVENANCE_ARCHIVE.md) & [task_886_offline_archive.json](task_886_offline_archive.json).

## 2. One-Batch FP32 GPU Smoke Summary (`cifar100n_real`)

- Command: `python -B -m BCL_LTN.train_ntc_bcl_v2 --regime cifar100n_real --estimator-only --smoke-only --device cuda:0 --data-root d:\xiangmuxunlian\xin\H2T\data\cifar100 --stage1-data-root d:\xiangmuxunlian\xin\BCL_LTN\outputs\ntc_bcl_v2_stage1_data_20261126 --indices-file d:\xiangmuxunlian\xin\BCL_AUDIT\outputs\data_audit_recheck_20261122_01\cifar100lt_if100_train_indices_seed0.npy --base-root d:\xiangmuxunlian\xin\BCL_LTN\outputs\BCL_sym04_seed42 --output BCL_LTN/outputs/NTC_BCL_V21_ESTIMATOR_ONLY_cifar100n_real_smoke_20261201`
- Passed: `True` | `truth_opens`: `0` | `official_test_opens`: `0` | `g5_mode`: `off`
- `warmup_instance` (Ep 0, ramp=0.0): `seconds=0.7596s`, `peak_gpu_memory_bytes=2025272832` (`1931.45 MiB`), `calls={'backbone': 1, 'sample_mlp': 1, 'prototype_mlp': 0, 'optimizer': 1}`, `LC=7.2489`, `BCL=6.7908`
- `semantic_active` (Ep 20, ramp=0.5): `seconds=0.3531s`, `peak_gpu_memory_bytes=2211848192` (`2109.38 MiB`), `calls={'backbone': 1, 'sample_mlp': 1, 'prototype_mlp': 1, 'optimizer': 1}`, `LC=7.3333`, `BCL=1.5606`
- Smoke EM Check (Ep 20): `raw_noise=0.9590`, `cal_noise=0.9590`, `cal_source=raw`, `alpha_pi=0.35`, `alpha_T=0.35`, `T_fro_delta=3.3843`, `pi_L1_delta=0.6393`, `KKT_res=0.00e+00`, `FW_gap=5.34e-14`, `active_floor=99`
- Checkpoint/State Round-trip: `initialized=True`, `last_epoch=20`, `p_bar_shape=[10847, 100]`, `p_bar_sha256=c867fdac282600aa556b5d8dda4063f9b3d13dc1e070d7cfc82fd2f6611c2a9f`, `state_roundtrip_passed=True`

## 3. 36-Step Schedule Simulation Summary (`Epochs 20..195`, `K=100, N=10847`, Truth-Free)

- Total EM updates: `36` (`20, 25, ..., 195`; Epoch 200 excluded)
- Max KKT residual across all 36 steps: `1.332e-12` | Max Frank-Wolfe gap: `9.758e-13`
- Post-Epoch-160 max `||T_t - T_{t-5}||_F`: `0.000000e+00` | Post-Epoch-160 max `||p_bar_t - p_bar_{t-5}||_F`: `0.000000e+00`

| Epoch | Phase | rho_t | p_bar Fro Delta | alpha_pi | alpha_T | T Fro Delta | pi L1 Delta | B2 L1 Delta | KKT Res | FW Gap | Floor Active | obs_Few/Many | obs_Few->Med |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | constant | 1.0000 | 0.000000 | 0.35 | 0.3500 | 1.580037 | 0.024467 | 0.073161 | 8.44e-15 | 9.67e-15 | 4 | 0.0376 | 0.0412 |
| 25 | constant | 0.2000 | 0.002333 | 0.35 | 0.3500 | 1.025696 | 0.017475 | 0.077455 | 1.33e-12 | 9.76e-13 | 5 | 0.0357 | 0.0685 |
| 100 | constant | 0.2000 | 0.013437 | 0.35 | 0.3500 | 0.002503 | 0.000097 | 0.088014 | 1.78e-15 | 8.82e-16 | 5 | 0.0321 | 0.1229 |
| 120 | cosine_decay | 0.1550 | 0.011617 | 0.35 | 0.2750 | 0.001023 | 0.000018 | 0.087963 | 3.11e-15 | 3.35e-15 | 5 | 0.0321 | 0.1230 |
| 140 | cosine_decay | 0.0650 | 0.006475 | 0.35 | 0.1250 | 0.000411 | 0.000014 | 0.087901 | 9.10e-15 | 7.42e-15 | 5 | 0.0321 | 0.1230 |
| 160 | cosine_decay | 0.0200 | 0.002978 | 0.35 | 0.0500 | 0.000166 | 0.000010 | 0.087866 | 2.78e-15 | 3.41e-15 | 5 | 0.0321 | 0.1230 |
| 165 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000007 | 0.087865 | 3.22e-15 | 3.57e-15 | 5 | 0.0321 | 0.1230 |
| 180 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000003 | 0.087862 | 5.22e-15 | 4.11e-15 | 5 | 0.0321 | 0.1230 |
| 195 | post_freeze | 0.0000 | 0.000000 | 0.35 | 0.0000 | 0.000000 | 0.000001 | 0.087861 | 1.08e-14 | 1.05e-14 | 5 | 0.0321 | 0.1230 |
