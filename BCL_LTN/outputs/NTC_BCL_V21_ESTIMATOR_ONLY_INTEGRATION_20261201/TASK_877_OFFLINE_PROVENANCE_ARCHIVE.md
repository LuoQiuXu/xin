# Archived Offline Screening Provenance: `task-877` (2026-11-27)

- Source task ID: `f31cfe80-5585-4e5d-853c-9fc8db341bc6/task-877` (`2026-11-27T21:26:02+08:00`)
- Raw script SHA256: `49b7b1d245a1635473e035995f17f9015ebec0ecde391e4447e57e4b308eee52`
- Raw stdout SHA256: `93bb08c406148aeb5b35c7fae6ba7a06bfc16034bed5d8aced4b56ae83e41fab`
- Parsed metric rows: `68` (verified 100% verbatim from `steps/877/output.txt`)

## Key `D_JS` Paired Ablation Evidence (`A1` vs `A2`)

- `A1`: `p_bar` temporal smoothing only (`g_w = None`).
- `A2`: identical `A1` `p_bar` smoothing **plus** `g_w = exp(-2.0 * js_div(p_now, prev_p)).clamp_min(0.2)` (`lam_js=2.0`, `g_min=0.2`), mean-normalized with `(rel**2) * g_w`.
- Across both `cifar100n_real` and `sym04` at Ep100, Ep160, Ep180, and Ep200, adding `D_JS` (`A2`) worsened `Tdiag`, `RowTV`, and `Prior KL` relative to `A1`:
  - `cifar100n_real Ep200`: `A1` `Tdiag=0.1518, RowTV=0.3434, KL=0.1286` vs `A2` `Tdiag=0.1566, RowTV=0.3481, KL=0.1310`.
  - `sym04 Ep200`: `A1` `Tdiag=0.1871, RowTV=0.4291, KL=0.0790` vs `A2` `Tdiag=0.2057, RowTV=0.4473, KL=0.0813`.
- This negative result from `task-877` is the empirical basis for setting `D_JS = OFF` in `A3_soft_noJS_continuous`.

## Verbatim Console Output (`task-877`)

```text
==================== STAGE 1 (Module B): cifar100n_real (realized=0.3597) ====================
--- Ep 160 EMA (lagged pi from Ep 155) ---
  B0: orig EstT + B0       | nErr=-0.0516 | Tdiag=0.1561 | RowTV=0.3348 | KL=0.1406 | FewM=3.610x | FewSp=0.320 | CV=0.614 | <0.5/>2= 1/23 | pmin=9.2e-05 | gAcc=68.42/44.26
  B1: PiW-EstT + B0        | nErr=-0.0544 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1285 | FewM=3.343x | FewSp=0.317 | CV=0.596 | <0.5/>2= 1/23 | pmin=9.2e-05 | gAcc=68.77/43.93
    [support check] raw_S Few min/med=0.0/10.0 -> ESS Few min/med=11.9/37.6
  B2: PiW+ESS(b=10)+B0     | nErr=-0.0286 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1526 | FewM=3.719x | FewSp=0.329 | CV=0.743 | <0.5/>2= 1/22 | pmin=9.2e-05 | gAcc=68.41/41.97
  B3: ESS+Hel(lH=0.1)      | nErr=-0.0178 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1496 | FewM=4.093x | FewSp=0.196 | CV=0.724 | <0.5/>2= 1/21 | pmin=1.1e-04 | gAcc=68.46/42.62
  B3: ESS+Hel(lH=1)        | nErr=-0.0261 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1500 | FewM=3.842x | FewSp=0.312 | CV=0.751 | <0.5/>2= 1/23 | pmin=9.6e-05 | gAcc=68.48/42.62
  B3: ESS+Hel(lH=10)       | nErr=-0.0283 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1521 | FewM=3.735x | FewSp=0.335 | CV=0.745 | <0.5/>2= 1/23 | pmin=9.3e-05 | gAcc=68.45/41.97
  B4: B3(lH=1)+m>=1        | nErr=-0.0261 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1501 | FewM=3.842x | FewSp=0.312 | CV=0.751 | <0.5/>2= 1/23 | pmin=9.2e-05 | gAcc=68.48/42.62
  B4: B3(lH=1)+m>=3        | nErr=-0.0259 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1495 | FewM=3.847x | FewSp=0.312 | CV=0.748 | <0.5/>2= 1/23 | pmin=2.8e-04 | gAcc=68.48/42.62
  B4: B3(lH=1)+m>=5        | nErr=-0.0258 | Tdiag=0.1630 | RowTV=0.3422 | KL=0.1487 | FewM=3.852x | FewSp=0.312 | CV=0.744 | <0.5/>2= 0/23 | pmin=4.6e-04 | gAcc=68.48/42.62
--- Ep 200 EMA (lagged pi from Ep 195) ---
  B0: orig EstT + B0       | nErr=-0.0955 | Tdiag=0.1736 | RowTV=0.3316 | KL=0.1289 | FewM=3.914x | FewSp=0.303 | CV=0.467 | <0.5/>2= 1/27 | pmin=9.3e-05 | gAcc=68.47/49.84
  B1: PiW-EstT + B0        | nErr=-0.0992 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1229 | FewM=3.723x | FewSp=0.303 | CV=0.485 | <0.5/>2= 1/26 | pmin=9.3e-05 | gAcc=68.77/49.51
    [support check] raw_S Few min/med=0.0/13.6 -> ESS Few min/med=15.9/37.2
  B2: PiW+ESS(b=10)+B0     | nErr=-0.0813 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1232 | FewM=3.809x | FewSp=0.293 | CV=0.476 | <0.5/>2= 1/26 | pmin=9.2e-05 | gAcc=68.82/50.49
  B3: ESS+Hel(lH=0.1)      | nErr=-0.0750 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1375 | FewM=3.792x | FewSp=0.269 | CV=0.547 | <0.5/>2= 1/25 | pmin=1.1e-04 | gAcc=68.65/49.51
  B3: ESS+Hel(lH=1)        | nErr=-0.0795 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1259 | FewM=3.809x | FewSp=0.281 | CV=0.499 | <0.5/>2= 1/26 | pmin=9.5e-05 | gAcc=68.77/50.49
  B3: ESS+Hel(lH=10)       | nErr=-0.0811 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1234 | FewM=3.809x | FewSp=0.293 | CV=0.479 | <0.5/>2= 1/26 | pmin=9.2e-05 | gAcc=68.82/50.49
  B4: B3(lH=1)+m>=1        | nErr=-0.0795 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1259 | FewM=3.809x | FewSp=0.281 | CV=0.499 | <0.5/>2= 1/26 | pmin=9.2e-05 | gAcc=68.77/50.49
  B4: B3(lH=1)+m>=3        | nErr=-0.0794 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1254 | FewM=3.814x | FewSp=0.281 | CV=0.495 | <0.5/>2= 1/26 | pmin=2.8e-04 | gAcc=68.77/50.49
  B4: B3(lH=1)+m>=5        | nErr=-0.0793 | Tdiag=0.1675 | RowTV=0.3259 | KL=0.1252 | FewM=3.820x | FewSp=0.281 | CV=0.491 | <0.5/>2= 0/26 | pmin=4.6e-04 | gAcc=68.77/50.49

==================== STAGE 2 (Module A): cifar100n_real (40->100->160->180->200) ====================
--- Ep 100 Seq ---
  A0 (lam_js=2)            | nErr=+0.0051 | Tdiag=0.1599 | RowTV=0.3670 | KL=0.1475 | FewM=2.896x | FewSp=0.420 | CV=0.481 | <0.5/>2= 0/20 | pmin=4.0e-04 | gAcc=67.70/42.62
  A1 (lam_js=2)            | nErr=+0.0078 | Tdiag=0.1621 | RowTV=0.3702 | KL=0.1468 | FewM=2.852x | FewSp=0.407 | CV=0.485 | <0.5/>2= 0/20 | pmin=4.1e-04 | gAcc=67.88/42.95
  A2 (lam_js=2)            | nErr=+0.0084 | Tdiag=0.1636 | RowTV=0.3714 | KL=0.1473 | FewM=2.860x | FewSp=0.416 | CV=0.486 | <0.5/>2= 0/20 | pmin=3.8e-04 | gAcc=67.84/42.95
  A3 (lam_js=2)            | nErr=+0.0084 | Tdiag=0.1636 | RowTV=0.3714 | KL=0.1473 | FewM=2.860x | FewSp=0.416 | CV=0.486 | <0.5/>2= 0/20 | pmin=3.8e-04 | gAcc=67.84/42.95
--- Ep 160 Seq ---
  A0 (lam_js=2)            | nErr=-0.0184 | Tdiag=0.1504 | RowTV=0.3498 | KL=0.1347 | FewM=3.084x | FewSp=0.435 | CV=0.460 | <0.5/>2= 0/21 | pmin=3.8e-04 | gAcc=68.87/44.26
  A1 (lam_js=2)            | nErr=-0.0147 | Tdiag=0.1531 | RowTV=0.3545 | KL=0.1343 | FewM=2.990x | FewSp=0.440 | CV=0.465 | <0.5/>2= 0/21 | pmin=3.9e-04 | gAcc=68.96/42.95
  A2 (lam_js=2)            | nErr=-0.0137 | Tdiag=0.1555 | RowTV=0.3561 | KL=0.1355 | FewM=3.014x | FewSp=0.440 | CV=0.468 | <0.5/>2= 0/21 | pmin=3.9e-04 | gAcc=68.96/42.95
  A3 (lam_js=2)            | nErr=-0.0014 | Tdiag=0.1594 | RowTV=0.3642 | KL=0.1411 | FewM=2.919x | FewSp=0.460 | CV=0.472 | <0.5/>2= 0/20 | pmin=4.8e-04 | gAcc=68.98/42.95
--- Ep 180 Seq ---
  A0 (lam_js=2)            | nErr=-0.0446 | Tdiag=0.1524 | RowTV=0.3395 | KL=0.1261 | FewM=3.339x | FewSp=0.395 | CV=0.449 | <0.5/>2= 1/25 | pmin=2.8e-04 | gAcc=68.93/48.85
  A1 (lam_js=2)            | nErr=-0.0281 | Tdiag=0.1513 | RowTV=0.3471 | KL=0.1299 | FewM=3.094x | FewSp=0.434 | CV=0.477 | <0.5/>2= 1/22 | pmin=2.9e-04 | gAcc=68.90/42.95
  A2 (lam_js=2)            | nErr=-0.0272 | Tdiag=0.1548 | RowTV=0.3496 | KL=0.1317 | FewM=3.134x | FewSp=0.453 | CV=0.485 | <0.5/>2= 1/22 | pmin=2.9e-04 | gAcc=68.89/42.95
  A3 (lam_js=2)            | nErr=-0.0014 | Tdiag=0.1594 | RowTV=0.3642 | KL=0.1411 | FewM=2.919x | FewSp=0.460 | CV=0.472 | <0.5/>2= 0/20 | pmin=4.8e-04 | gAcc=68.98/42.95
--- Ep 200 Seq ---
  A0 (lam_js=2)            | nErr=-0.0633 | Tdiag=0.1584 | RowTV=0.3353 | KL=0.1246 | FewM=3.505x | FewSp=0.354 | CV=0.449 | <0.5/>2= 1/26 | pmin=2.2e-04 | gAcc=68.78/49.51
  A1 (lam_js=2)            | nErr=-0.0362 | Tdiag=0.1518 | RowTV=0.3434 | KL=0.1286 | FewM=3.171x | FewSp=0.441 | CV=0.497 | <0.5/>2= 1/22 | pmin=2.3e-04 | gAcc=68.93/42.62
  A2 (lam_js=2)            | nErr=-0.0314 | Tdiag=0.1566 | RowTV=0.3481 | KL=0.1310 | FewM=3.222x | FewSp=0.436 | CV=0.509 | <0.5/>2= 1/22 | pmin=2.3e-04 | gAcc=68.83/42.62
  A3 (lam_js=2)            | nErr=-0.0014 | Tdiag=0.1594 | RowTV=0.3642 | KL=0.1411 | FewM=2.919x | FewSp=0.460 | CV=0.472 | <0.5/>2= 0/20 | pmin=4.8e-04 | gAcc=68.98/42.95

==================== STAGE 1 (Module B): sym04 (realized=0.4037) ====================
--- Ep 160 EMA (lagged pi from Ep 155) ---
  B0: orig EstT + B0       | nErr=+0.0820 | Tdiag=0.1731 | RowTV=0.4107 | KL=0.0910 | FewM=2.252x | FewSp=0.189 | CV=1.090 | <0.5/>2= 7/13 | pmin=9.3e-05 | gAcc=71.28/37.38
  B1: PiW-EstT + B0        | nErr=+0.0753 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0801 | FewM=1.936x | FewSp=0.211 | CV=0.925 | <0.5/>2= 7/11 | pmin=9.3e-05 | gAcc=71.79/38.36
    [support check] raw_S Few min/med=0.0/3.2 -> ESS Few min/med=10.7/108.9
  B2: PiW+ESS(b=10)+B0     | nErr=+0.0930 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0899 | FewM=2.191x | FewSp=0.235 | CV=1.395 | <0.5/>2= 9/ 9 | pmin=9.3e-05 | gAcc=71.32/33.44
  B3: ESS+Hel(lH=0.1)      | nErr=+0.0899 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0645 | FewM=2.373x | FewSp=0.146 | CV=1.338 | <0.5/>2= 9/13 | pmin=1.1e-04 | gAcc=72.04/35.08
  B3: ESS+Hel(lH=1)        | nErr=+0.0904 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0770 | FewM=2.201x | FewSp=0.194 | CV=1.376 | <0.5/>2= 9/10 | pmin=9.5e-05 | gAcc=71.54/33.77
  B3: ESS+Hel(lH=10)       | nErr=+0.0926 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0879 | FewM=2.192x | FewSp=0.223 | CV=1.392 | <0.5/>2= 9/ 9 | pmin=9.3e-05 | gAcc=71.33/33.44
  B4: B3(lH=1)+m>=1        | nErr=+0.0904 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0771 | FewM=2.201x | FewSp=0.225 | CV=1.377 | <0.5/>2= 9/10 | pmin=9.3e-05 | gAcc=71.54/33.77
  B4: B3(lH=1)+m>=3        | nErr=+0.0911 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0713 | FewM=2.249x | FewSp=0.189 | CV=1.329 | <0.5/>2= 7/10 | pmin=2.8e-04 | gAcc=71.54/33.77
  B4: B3(lH=1)+m>=5        | nErr=+0.0919 | Tdiag=0.2241 | RowTV=0.4587 | KL=0.0689 | FewM=2.308x | FewSp=0.186 | CV=1.275 | <0.5/>2= 3/10 | pmin=4.6e-04 | gAcc=71.53/33.77
--- Ep 200 EMA (lagged pi from Ep 195) ---
  B0: orig EstT + B0       | nErr=+0.0152 | Tdiag=0.1544 | RowTV=0.3812 | KL=0.0640 | FewM=2.821x | FewSp=0.336 | CV=0.621 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=73.87/44.26
  B1: PiW-EstT + B0        | nErr=+0.0082 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0561 | FewM=2.594x | FewSp=0.354 | CV=0.624 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=74.21/43.93
    [support check] raw_S Few min/med=0.0/6.9 -> ESS Few min/med=8.3/39.8
  B2: PiW+ESS(b=10)+B0     | nErr=+0.0218 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0608 | FewM=2.786x | FewSp=0.271 | CV=0.639 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=74.07/42.30
  B3: ESS+Hel(lH=0.1)      | nErr=+0.0222 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0608 | FewM=2.885x | FewSp=0.169 | CV=0.704 | <0.5/>2= 7/21 | pmin=9.6e-05 | gAcc=74.11/42.30
  B3: ESS+Hel(lH=1)        | nErr=+0.0216 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0599 | FewM=2.786x | FewSp=0.279 | CV=0.643 | <0.5/>2= 7/21 | pmin=9.3e-05 | gAcc=74.07/42.30
  B3: ESS+Hel(lH=10)       | nErr=+0.0217 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0606 | FewM=2.785x | FewSp=0.274 | CV=0.639 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=74.06/42.30
  B4: B3(lH=1)+m>=1        | nErr=+0.0215 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0599 | FewM=2.786x | FewSp=0.254 | CV=0.643 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=74.07/42.30
  B4: B3(lH=1)+m>=3        | nErr=+0.0222 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0546 | FewM=2.826x | FewSp=0.279 | CV=0.609 | <0.5/>2= 5/21 | pmin=2.8e-04 | gAcc=74.07/42.30
  B4: B3(lH=1)+m>=5        | nErr=+0.0229 | Tdiag=0.1757 | RowTV=0.4042 | KL=0.0527 | FewM=2.867x | FewSp=0.279 | CV=0.576 | <0.5/>2= 2/21 | pmin=4.6e-04 | gAcc=74.07/42.30

==================== STAGE 2 (Module A): sym04 (40->100->160->180->200) ====================
--- Ep 100 Seq ---
  A0 (lam_js=2)            | nErr=+0.1557 | Tdiag=0.2139 | RowTV=0.4614 | KL=0.1575 | FewM=1.900x | FewSp=0.328 | CV=1.007 | <0.5/>2= 7/13 | pmin=9.5e-05 | gAcc=67.57/30.82
  A1 (lam_js=2)            | nErr=+0.1591 | Tdiag=0.2200 | RowTV=0.4679 | KL=0.1578 | FewM=1.845x | FewSp=0.324 | CV=1.034 | <0.5/>2= 7/13 | pmin=9.6e-05 | gAcc=68.07/30.16
  A2 (lam_js=2)            | nErr=+0.1612 | Tdiag=0.2279 | RowTV=0.4769 | KL=0.1590 | FewM=1.858x | FewSp=0.315 | CV=1.028 | <0.5/>2= 7/13 | pmin=9.6e-05 | gAcc=67.82/29.84
  A3 (lam_js=2)            | nErr=+0.1612 | Tdiag=0.2279 | RowTV=0.4769 | KL=0.1590 | FewM=1.858x | FewSp=0.315 | CV=1.028 | <0.5/>2= 7/13 | pmin=9.6e-05 | gAcc=67.82/29.84
--- Ep 160 Seq ---
  A0 (lam_js=2)            | nErr=+0.1241 | Tdiag=0.1965 | RowTV=0.4391 | KL=0.1105 | FewM=1.941x | FewSp=0.273 | CV=0.807 | <0.5/>2= 7/13 | pmin=9.5e-05 | gAcc=72.03/37.70
  A1 (lam_js=2)            | nErr=+0.1304 | Tdiag=0.2030 | RowTV=0.4472 | KL=0.1092 | FewM=1.830x | FewSp=0.293 | CV=0.815 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=72.36/36.39
  A2 (lam_js=2)            | nErr=+0.1325 | Tdiag=0.2139 | RowTV=0.4589 | KL=0.1108 | FewM=1.854x | FewSp=0.289 | CV=0.813 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=72.12/36.07
  A3 (lam_js=2)            | nErr=+0.1487 | Tdiag=0.2215 | RowTV=0.4686 | KL=0.1350 | FewM=1.849x | FewSp=0.300 | CV=0.922 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=71.99/34.75
--- Ep 180 Seq ---
  A0 (lam_js=2)            | nErr=+0.0853 | Tdiag=0.1733 | RowTV=0.4126 | KL=0.0817 | FewM=2.131x | FewSp=0.350 | CV=0.717 | <0.5/>2= 7/15 | pmin=9.4e-05 | gAcc=74.38/42.62
  A1 (lam_js=2)            | nErr=+0.1128 | Tdiag=0.1931 | RowTV=0.4358 | KL=0.0886 | FewM=1.839x | FewSp=0.248 | CV=0.756 | <0.5/>2= 7/12 | pmin=9.4e-05 | gAcc=72.49/37.70
  A2 (lam_js=2)            | nErr=+0.1142 | Tdiag=0.2063 | RowTV=0.4493 | KL=0.0906 | FewM=1.877x | FewSp=0.243 | CV=0.767 | <0.5/>2= 7/13 | pmin=9.4e-05 | gAcc=72.24/37.05
  A3 (lam_js=2)            | nErr=+0.1487 | Tdiag=0.2215 | RowTV=0.4686 | KL=0.1350 | FewM=1.849x | FewSp=0.300 | CV=0.922 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=71.99/34.75
--- Ep 200 Seq ---
  A0 (lam_js=2)            | nErr=+0.0591 | Tdiag=0.1604 | RowTV=0.3973 | KL=0.0696 | FewM=2.319x | FewSp=0.344 | CV=0.656 | <0.5/>2= 7/18 | pmin=9.4e-05 | gAcc=74.15/42.62
  A1 (lam_js=2)            | nErr=+0.1019 | Tdiag=0.1871 | RowTV=0.4291 | KL=0.0790 | FewM=1.859x | FewSp=0.249 | CV=0.770 | <0.5/>2= 7/13 | pmin=9.4e-05 | gAcc=72.41/38.03
  A2 (lam_js=2)            | nErr=+0.1061 | Tdiag=0.2057 | RowTV=0.4473 | KL=0.0813 | FewM=1.906x | FewSp=0.245 | CV=0.797 | <0.5/>2= 7/13 | pmin=9.4e-05 | gAcc=72.09/37.05
  A3 (lam_js=2)            | nErr=+0.1487 | Tdiag=0.2215 | RowTV=0.4686 | KL=0.1350 | FewM=1.849x | FewSp=0.300 | CV=0.922 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=71.99/34.75
```

## Verbatim Script (`task-877`)

```python
import pathlib, numpy as np, torch, torch.nn.functional as F
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.audit_v2_exact_estimator_alignment import compute_detailed_prior_and_group_metrics, load_regime_truth_locked
from BCL_LTN.audit_v2_transition_estimator import probability_metrics
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.noise_transition_estimator import _global_template, _normalize_rows
from BCL_LTN.train_noisy_bcl import safe_torch_load
from BCL_LTN.train_ntc_bcl_v2 import DEFAULT_INDICES, RegimeTruthGate, evaluate_deterministic_train_probabilities, load_regime_observed_inputs

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
data_root = pathlib.Path("H2T/data/cifar100")
stage1_root = pathlib.Path("BCL_LTN/outputs/ntc_bcl_v2_stage1_data_20261126")

def prior_em_given_T(probs, obs_t, t_mat, pseudocount=1.0, max_iter=300, tol=1e-7):
    k = probs.shape[1]
    prior = torch.full((k,), 1.0 / k, dtype=torch.float64)
    like = t_mat[:, obs_t].T
    for _ in range(max_iter):
        prev = prior
        joint = probs * prior.unsqueeze(0) * like
        post = joint / joint.sum(dim=1, keepdim=True).clamp_min(1e-12)
        prior = (post.sum(dim=0) + pseudocount).clamp_min(1e-8)
        prior = prior / prior.sum()
        if (prior - prev).abs().max().item() <= tol:
            break
    return prior

def solve_hellinger_b2(mu_obs, t_mat, pi_em, lam_h=1.0, pi_min=0.0):
    k = mu_obs.numel()
    t_t = t_mat.T
    sqrt_em = pi_em.clamp_min(1e-12).sqrt()
    rem = 1.0 - k * float(pi_min)
    assert rem > 0
    init_excess = (pi_em - float(pi_min)).clamp_min(1e-8)
    u = torch.nn.Parameter((init_excess / init_excess.sum()).log().clone())
    opt = torch.optim.LBFGS([u], lr=0.8, max_iter=60, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        pi = float(pi_min) + rem * F.softmax(u, dim=0)
        pred = (t_t @ pi).clamp_min(1e-12)
        kl = (mu_obs * (mu_obs.clamp_min(1e-12).log() - pred.log())).sum()
        hel = lam_h * ((pi.sqrt() - sqrt_em) ** 2).sum()
        loss = kl + hel
        loss.backward()
        return loss
    for _ in range(4):
        opt.step(closure)
    with torch.no_grad():
        pi_cal = float(pi_min) + rem * F.softmax(u, dim=0)
        return (pi_cal / pi_cal.sum()).detach()

def js_divergence(p, q):
    p = p.clamp_min(1e-12); q = q.clamp_min(1e-12)
    m = 0.5 * (p + q)
    return 0.5 * ((p * (p.log() - m.log())).sum(dim=1) + (q * (q.log() - m.log())).sum(dim=1))

def step1_est_T(probs, obs_t, pi_ref=None, use_ess=False, beta=10.0, g_weight=None, power=2.0):
    probs64 = probs.to(torch.float64)
    k = probs64.shape[1]
    max_p = probs64.max(dim=1).values
    rel = ((max_p - 1.0 / k) / (1.0 - 1.0 / k)).clamp_min(0.0)
    w = rel.pow(power) if power > 0 else torch.ones_like(rel)
    if g_weight is not None:
        w = w * g_weight.to(torch.float64)
        if float(w.mean()) > 1e-12:
            w = w / w.mean()
    q_vis = (probs64 * pi_ref.unsqueeze(0)) if pi_ref is not None else probs64
    q_vis = q_vis / q_vis.sum(dim=1, keepdim=True).clamp_min(1e-12)
    wq = q_vis * w.unsqueeze(1)
    oh = F.one_hot(obs_t, k).to(torch.float64)
    c_mat = wq.T @ oh
    s_sup = wq.sum(0)
    if use_ess:
        denom = (wq ** 2).sum(0).clamp_min(1e-8)
        n_eff = (s_sup ** 2) / denom
        shrink = n_eff / (n_eff + float(beta)).clamp_min(1e-8)
    else:
        n_eff = s_sup
        shrink = s_sup / (s_sup + float(beta)).clamp_min(1e-8)
    tmpl, _, _ = _global_template(c_mat, s_sup, high_support_fraction=0.35, min_high_support_classes=5, eps=1e-8)
    emp = _normalize_rows(c_mat, eps=1e-8)
    t_hat = _normalize_rows(shrink.unsqueeze(1) * emp + (1.0 - shrink).unsqueeze(1) * tmpl, eps=1e-8)
    return t_hat, s_sup, n_eff

def eval_metrics(tag, pi_hat, t_hat, probs, obs_t, pi_true, t_ref, t_emp, clean, clean_counts, groups, realized_n):
    pi_np, t_np = pi_hat.cpu().numpy(), t_hat.cpu().numpy()
    det = compute_detailed_prior_and_group_metrics(pi_np, t_np, pi_true, t_ref, t_emp, clean_counts, groups)
    kl = float(np.sum(pi_true * np.log((pi_true + 1e-12) / (pi_np + 1e-12))))
    nest = float(1.0 - np.dot(pi_np, np.diag(t_np)))
    fg = det["groups"]["Few"]
    like = t_hat[:, obs_t].T
    joint = probs.to(torch.float64) * pi_hat.unsqueeze(0) * like
    gamma = (joint / joint.sum(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()
    gacc = probability_metrics(gamma, clean, clean_counts)
    print(
        f"  {tag:24s} | nErr={nest-realized_n:+.4f} | Tdiag={det['global_t_diag_mae_emp']:.4f} | RowTV={det['global_row_tv_mean_emp']:.4f} | "
        f"KL={kl:.4f} | FewM={fg['prior_mass_ratio']:.3f}x | FewSp={fg['spearman_prior']:.3f} | CV={fg['cv_estimated']:.3f} | "
        f"<0.5/>2={fg['classes_under_0_5x_true']:2d}/{fg['classes_over_2_0x_true']:2d} | pmin={pi_np.min():.1e} | gAcc={gacc['Overall']['accuracy_percent']:.2f}/{gacc['Few']['accuracy_percent']:.2f}"
    )

for regime, run_name in [
    ("cifar100n_real", "NTC_BCL_V2_cifar100n_real_seed42_20261127"),
    ("sym04", "NTC_BCL_V2_sym04_seed42_20261126"),
]:
    reg_dir = stage1_root / regime
    run_dir = pathlib.Path("BCL_LTN/outputs") / run_name
    ds, _, _ = load_regime_observed_inputs(reg_dir, data_root, DEFAULT_INDICES)
    obs = ds.observed; n_total = len(obs)
    gate = RegimeTruthGate(reg_dir); gate.install()
    clean, t_emp, t_ref, is_noisy, _ = load_regime_truth_locked(reg_dir, gate, obs)
    cc = np.bincount(clean, minlength=100).astype(np.int64)
    pi_true = cc.astype(np.float64) / cc.sum()
    groups = group_class_ids(cc)
    obs_t = torch.from_numpy(obs).long()
    mu_obs = F.one_hot(obs_t, 100).to(torch.float64).mean(dim=0)
    realized_n = float(is_noisy.mean())

    # Cache all 5 EMA checkpoint probs once
    ema_probs = {}
    for ep in (40, 100, 160, 180, 200):
        ckpt = safe_torch_load(run_dir / "checkpoints" / f"epoch_{ep:03d}.pth", torch.device("cpu"))
        m = BCLCIFARModel().to(device).eval(); m.load_state_dict(ckpt["ema_model_state"], strict=True)
        p, _ = evaluate_deterministic_train_probabilities(m, ds, device)
        ema_probs[ep] = p.cpu().to(torch.float64)

    print(f"\n==================== STAGE 1 (Module B): {regime} (realized={realized_n:.4f}) ====================")
    for ep, prev_snap in [(160, 155), (200, 195)]:
        probs = ema_probs[ep]
        with np.load(run_dir / "em_snapshots" / f"epoch_{prev_snap:03d}.npz", allow_pickle=False) as snap:
            pi_lag = torch.from_numpy(snap["blended_prior"].astype(np.float64))
        print(f"--- Ep {ep} EMA (lagged pi from Ep {prev_snap}) ---")
        t_b0, s0, _ = step1_est_T(probs, obs_t, pi_ref=None, use_ess=False)
        pi_b0 = prior_em_given_T(probs, obs_t, t_b0)
        eval_metrics("B0: orig EstT + B0", pi_b0, t_b0, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, realized_n)

        t_b1, s1, _ = step1_est_T(probs, obs_t, pi_ref=pi_lag, use_ess=False)
        pi_b1 = prior_em_given_T(probs, obs_t, t_b1)
        eval_metrics("B1: PiW-EstT + B0", pi_b1, t_b1, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, realized_n)

        t_b2, s2, neff2 = step1_est_T(probs, obs_t, pi_ref=pi_lag, use_ess=True, beta=10.0)
        pi_b2 = prior_em_given_T(probs, obs_t, t_b2)
        print(f"    [support check] raw_S Few min/med={float(s1[70:].min()):.1f}/{float(s1[70:].median()):.1f} -> ESS Few min/med={float(neff2[70:].min()):.1f}/{float(neff2[70:].median()):.1f}")
        eval_metrics("B2: PiW+ESS(b=10)+B0", pi_b2, t_b2, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, realized_n)

        for lh in (0.1, 1.0, 10.0):
            pi_b3 = solve_hellinger_b2(mu_obs, t_b2, pi_b2, lam_h=lh, pi_min=0.0)
            eval_metrics(f"B3: ESS+Hel(lH={lh:g})", pi_b3, t_b2, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, realized_n)
        for mmin in (1, 3, 5):
            pi_b4 = solve_hellinger_b2(mu_obs, t_b2, pi_b2, lam_h=1.0, pi_min=float(mmin) / n_total)
            eval_metrics(f"B4: B3(lH=1)+m>={mmin}", pi_b4, t_b2, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, realized_n)

    print(f"\n==================== STAGE 2 (Module A): {regime} (40->100->160->180->200) ====================")
    # Helper to run Step1/Step2 trajectory cleanly over saved checkpoints (40, 100, 160, 180, 200)
    def run_seq(mode, lam_js=2.0):
        p_bar = ema_probs[40].clone()
        t_cur, _, _ = step1_est_T(p_bar, obs_t, pi_ref=None, use_ess=False)
        pi_cur = prior_em_given_T(p_bar, obs_t, t_cur)
        prev_p = ema_probs[40]
        # effective multi-step smoothing coefficients across checkpoint gaps
        rho_map = {100: 0.90, 160: 0.65, 180: 0.0, 200: 0.0}
        a_t_map = {100: 0.35, 160: 0.15, 180: 0.0, 200: 0.0}
        out = {}
        for ep in (100, 160, 180, 200):
            p_now = ema_probs[ep]
            if mode == "A0":
                p_used = p_now; g_w = None; a_t = 0.35
            elif mode == "A1":
                rho = rho_map[ep]
                p_bar = (1.0 - rho) * p_bar + rho * p_now
                p_used = p_bar; g_w = None; a_t = 0.35
            elif mode == "A2":
                rho = rho_map[ep]
                p_bar = (1.0 - rho) * p_bar + rho * p_now
                d_js = js_divergence(p_now, prev_p)
                g_w = torch.exp(-lam_js * d_js).clamp_min(0.2)
                p_used = p_bar; a_t = 0.35
            elif mode == "A3":
                rho = rho_map[ep]
                p_bar = (1.0 - rho) * p_bar + rho * p_now
                d_js = js_divergence(p_now, prev_p)
                g_w = torch.exp(-lam_js * d_js).clamp_min(0.2)
                p_used = p_bar; a_t = a_t_map[ep]
            if a_t > 0.0:
                t_raw, _, _ = step1_est_T(p_used, obs_t, pi_ref=None, use_ess=False, g_weight=g_w)
                t_cur = _normalize_rows((1.0 - a_t) * t_cur + a_t * t_raw, eps=1e-8)
                pi_raw = prior_em_given_T(p_used, obs_t, t_cur)
                pi_cur = (1.0 - a_t) * pi_cur + a_t * pi_raw
                pi_cur = pi_cur / pi_cur.sum()
            prev_p = p_now
            out[ep] = (pi_cur.clone(), t_cur.clone(), p_used)
        return out

    res = {m: run_seq(m, lam_js=2.0) for m in ("A0", "A1", "A2", "A3")}
    for ep in (100, 160, 180, 200):
        print(f"--- Ep {ep} Seq ---")
        for m in ("A0", "A1", "A2", "A3"):
            pi_m, t_m, p_u = res[m][ep]
            eval_metrics(f"{m} (lam_js=2)", pi_m, t_m, p_u, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, realized_n)
```
