# NTC-BCL v2.1 Stage 2.5 — MG-DTDD Shadow Replay Report

- Config: `f_top20 >= 0.5`, `f_all_macro >= 0.4`, `window_steps=3`, `quantile=0.9`, `first_post_ramp_window_epoch=55`
- Isolation audit: `official_test_opens=0`, `truth_opens={'cifar100n_real': 0, 'sym04': 0}`

## Acceptance Checklist

- `cifar100n_real_ep170_pending`: `True`
- `cifar100n_real_ep175_confirmed`: `True`
- `cifar100n_real_ep110_no_intervention`: `True`
- `sym04_ep160_195_no_trigger`: `True`
- `sym04_zero_triggers_overall`: `True`
- `official_test_opens_zero`: `True`
- `truth_opens_zero`: `True`

## Key Replay Milestones (cifar100n_real)

- Ep170 (`ENTER_PENDING`): `d3_raw_T=-0.02871 < -0.01750`, `d3_blended_T=-0.01623 < -0.01150`, `f_top20=0.6179`, `f_all_macro=0.5217`
- Ep175 (`CONFIRMED`): `d_raw_eta=-0.00568`, `d_raw_T=-0.00654`, `d_blended_T=-0.00734`, `f_top20=0.6294`, `f_all_macro=0.5316`

## Sensitivity Grid: `80/80` configurations pass all acceptance gates.
