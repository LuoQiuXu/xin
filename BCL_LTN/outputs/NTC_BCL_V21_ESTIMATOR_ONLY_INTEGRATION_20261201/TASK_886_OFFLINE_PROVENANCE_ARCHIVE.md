# Archived Offline Screening Provenance: `task-886` (2026-11-27)

- Source task ID: `f31cfe80-5585-4e5d-853c-9fc8db341bc6/task-886` (`2026-11-27T21:27:28+08:00`)
- Raw script SHA256: `80f1cc7bc35d05d921f1fe9a063fa40b865876462cc98452115b5865e3b76958`
- Raw stdout SHA256: `b6c6317fc1df27071d4fcceb1b69ec701dc039c6ea5bca779d6bdf45c114b012`
- Parsed metric rows: `32` (verified 100% verbatim from `task-886.log`)

## Key Historical Findings Preserved Here

1. `A3_soft` in `task-886` ran as an inline 4-checkpoint probe (`40 -> 100 -> 160 -> 180 -> 200`) with discrete `rho = {100: 0.90, 160: 0.65, 180: 0.15, 200: 0.15}` and `at = {100: 0.35, 160: 0.15, 180: 0.10, 200: 0.10}`.
2. Row `A3_soft+PiW+Hel(3)` executed `solve_hellinger_b2(mu_obs, t_cur, pi_raw, lam_h=1.0, pi_min=3.0/n_tot)` on the clean prior `pi` (so `(3)` denoted `m_min=3`, with `lam_h=1.0`). Per the integration decision, the online NTC-BCL v2.1 Estimator-only integration uses `lambda_h=1.0, m_min=5` in `calibrate_clean_prior()` and the continuous 36-step `A3_soft_noJS` schedule.
3. In `task-886`, `A3_soft+PiW+Hel(3)` improved `cifar100n_real Ep200` (`nErr -0.0571 -> -0.0105`, `Tdiag 0.1564 -> 0.1481`, `FewM 3.425x -> 3.004x`), but degraded `sym04 Ep200` (`nErr +0.0591 -> +0.1339`, `Tdiag 0.1604 -> 0.1796`, `RowTV 0.3973 -> 0.4232`, `KL 0.0696 -> 0.1069`).

## Verbatim Console Output

```text
=== cifar100n_real: PiW-EstT(raw S_c) + Hellinger B2 + Safe Floor ===
--- Ep 160 ---
  B1: PiW(rawS) + B0       | nErr=-0.0544 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1285 | FewM=3.343x | FewSp=0.317 | CV=0.596 | <0.5/>2= 1/23 | pmin=9.2e-05 | gAcc=68.77/43.93
  B1+Hel(lH=0.1)           | nErr=-0.0562 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1125 | FewM=3.167x | FewSp=0.278 | CV=0.575 | <0.5/>2= 1/20 | pmin=1.4e-04 | gAcc=68.87/42.95
  B1+Hel(lH=1)             | nErr=-0.0552 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1214 | FewM=3.279x | FewSp=0.311 | CV=0.580 | <0.5/>2= 1/21 | pmin=9.6e-05 | gAcc=68.87/43.93
  B1+Hel(lH=10)            | nErr=-0.0545 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1274 | FewM=3.334x | FewSp=0.318 | CV=0.593 | <0.5/>2= 1/22 | pmin=9.3e-05 | gAcc=68.78/43.93
  B1+Hel(1)+m>=3           | nErr=-0.0553 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1208 | FewM=3.284x | FewSp=0.311 | CV=0.576 | <0.5/>2= 1/21 | pmin=2.8e-04 | gAcc=68.87/43.93
  B1+Hel(1)+m>=5           | nErr=-0.0553 | Tdiag=0.1563 | RowTV=0.3233 | KL=0.1207 | FewM=3.290x | FewSp=0.311 | CV=0.572 | <0.5/>2= 0/21 | pmin=4.6e-04 | gAcc=68.87/43.93
--- Ep 200 ---
  B1: PiW(rawS) + B0       | nErr=-0.0992 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1229 | FewM=3.723x | FewSp=0.303 | CV=0.485 | <0.5/>2= 1/26 | pmin=9.3e-05 | gAcc=68.77/49.51
  B1+Hel(lH=0.1)           | nErr=-0.0993 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1214 | FewM=3.511x | FewSp=0.323 | CV=0.553 | <0.5/>2= 1/24 | pmin=2.5e-04 | gAcc=68.82/49.51
  B1+Hel(lH=1)             | nErr=-0.0993 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1218 | FewM=3.636x | FewSp=0.302 | CV=0.512 | <0.5/>2= 1/26 | pmin=1.0e-04 | gAcc=68.80/49.51
  B1+Hel(lH=10)            | nErr=-0.0992 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1227 | FewM=3.710x | FewSp=0.301 | CV=0.489 | <0.5/>2= 1/26 | pmin=9.4e-05 | gAcc=68.78/49.51
  B1+Hel(1)+m>=3           | nErr=-0.0993 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1214 | FewM=3.641x | FewSp=0.302 | CV=0.509 | <0.5/>2= 1/26 | pmin=2.8e-04 | gAcc=68.80/49.51
  B1+Hel(1)+m>=5           | nErr=-0.0993 | Tdiag=0.1755 | RowTV=0.3200 | KL=0.1212 | FewM=3.647x | FewSp=0.302 | CV=0.505 | <0.5/>2= 0/26 | pmin=4.6e-04 | gAcc=68.80/49.51
--- cifar100n_real: Ep200 Module A soft-damping vs freeze + PiW ---
  A0_base(r=1,a=.35)       | nErr=-0.0571 | Tdiag=0.1564 | RowTV=0.3376 | KL=0.1251 | FewM=3.425x | FewSp=0.397 | CV=0.449 | <0.5/>2= 1/26 | pmin=2.6e-04 | gAcc=68.76/49.51
  A3_freeze(r=0,a=0)       | nErr=-0.0014 | Tdiag=0.1594 | RowTV=0.3642 | KL=0.1411 | FewM=2.919x | FewSp=0.460 | CV=0.472 | <0.5/>2= 0/20 | pmin=4.8e-04 | gAcc=68.98/42.95
  A3_soft(r=.15,a=.1)      | nErr=-0.0130 | Tdiag=0.1558 | RowTV=0.3570 | KL=0.1344 | FewM=2.995x | FewSp=0.445 | CV=0.464 | <0.5/>2= 0/20 | pmin=4.1e-04 | gAcc=69.17/46.23
  A3_soft+PiW+Hel(3)       | nErr=-0.0105 | Tdiag=0.1481 | RowTV=0.3420 | KL=0.1351 | FewM=3.004x | FewSp=0.403 | CV=0.470 | <0.5/>2= 0/20 | pmin=4.9e-04 | gAcc=69.28/46.23

=== sym04: PiW-EstT(raw S_c) + Hellinger B2 + Safe Floor ===
--- Ep 160 ---
  B1: PiW(rawS) + B0       | nErr=+0.0753 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0801 | FewM=1.936x | FewSp=0.211 | CV=0.925 | <0.5/>2= 7/11 | pmin=9.3e-05 | gAcc=71.79/38.36
  B1+Hel(lH=0.1)           | nErr=+0.0653 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0430 | FewM=1.842x | FewSp=0.140 | CV=0.690 | <0.5/>2= 6/12 | pmin=9.6e-05 | gAcc=72.52/38.69
  B1+Hel(lH=1)             | nErr=+0.0714 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0644 | FewM=1.898x | FewSp=0.186 | CV=0.857 | <0.5/>2= 7/12 | pmin=9.1e-05 | gAcc=72.07/39.02
  B1+Hel(lH=10)            | nErr=+0.0747 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0777 | FewM=1.931x | FewSp=0.190 | CV=0.917 | <0.5/>2= 7/11 | pmin=9.2e-05 | gAcc=71.81/38.69
  B1+Hel(1)+m>=3           | nErr=+0.0714 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0592 | FewM=1.940x | FewSp=0.186 | CV=0.813 | <0.5/>2= 5/12 | pmin=2.8e-04 | gAcc=72.07/39.02
  B1+Hel(1)+m>=5           | nErr=+0.0713 | Tdiag=0.1377 | RowTV=0.3721 | KL=0.0574 | FewM=1.982x | FewSp=0.183 | CV=0.770 | <0.5/>2= 2/12 | pmin=4.6e-04 | gAcc=72.07/39.02
--- Ep 200 ---
  B1: PiW(rawS) + B0       | nErr=+0.0082 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0561 | FewM=2.594x | FewSp=0.354 | CV=0.624 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=74.21/43.93
  B1+Hel(lH=0.1)           | nErr=+0.0051 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0427 | FewM=2.396x | FewSp=0.339 | CV=0.572 | <0.5/>2= 6/20 | pmin=1.1e-04 | gAcc=74.32/43.28
  B1+Hel(lH=1)             | nErr=+0.0072 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0525 | FewM=2.522x | FewSp=0.380 | CV=0.616 | <0.5/>2= 7/21 | pmin=9.3e-05 | gAcc=74.25/43.93
  B1+Hel(lH=10)            | nErr=+0.0081 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0556 | FewM=2.585x | FewSp=0.367 | CV=0.623 | <0.5/>2= 7/21 | pmin=9.2e-05 | gAcc=74.22/43.93
  B1+Hel(1)+m>=3           | nErr=+0.0072 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0478 | FewM=2.561x | FewSp=0.395 | CV=0.580 | <0.5/>2= 5/21 | pmin=2.8e-04 | gAcc=74.25/43.93
  B1+Hel(1)+m>=5           | nErr=+0.0071 | Tdiag=0.1185 | RowTV=0.3431 | KL=0.0459 | FewM=2.602x | FewSp=0.395 | CV=0.543 | <0.5/>2= 2/21 | pmin=4.6e-04 | gAcc=74.25/43.93
--- sym04: Ep200 Module A soft-damping vs freeze + PiW ---
  A0_base(r=1,a=.35)       | nErr=+0.0677 | Tdiag=0.1646 | RowTV=0.4031 | KL=0.0758 | FewM=2.265x | FewSp=0.397 | CV=0.671 | <0.5/>2= 7/17 | pmin=9.4e-05 | gAcc=74.09/42.62
  A3_freeze(r=0,a=0)       | nErr=+0.1487 | Tdiag=0.2215 | RowTV=0.4686 | KL=0.1350 | FewM=1.849x | FewSp=0.300 | CV=0.922 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=71.99/34.75
  A3_soft(r=.15,a=.1)      | nErr=+0.1329 | Tdiag=0.2141 | RowTV=0.4589 | KL=0.1121 | FewM=1.856x | FewSp=0.290 | CV=0.828 | <0.5/>2= 7/12 | pmin=9.5e-05 | gAcc=73.63/38.03
  A3_soft+PiW+Hel(3)       | nErr=+0.1339 | Tdiag=0.1796 | RowTV=0.4232 | KL=0.1069 | FewM=1.854x | FewSp=0.320 | CV=0.812 | <0.5/>2= 7/14 | pmin=2.0e-04 | gAcc=73.82/38.69
```

## Verbatim Script (`task-886`)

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

def prior_em_given_T(probs, obs_t, t_mat, pseudocount=1.0):
    k = probs.shape[1]
    prior = torch.full((k,), 1.0 / k, dtype=torch.float64)
    like = t_mat[:, obs_t].T
    for _ in range(300):
        prev = prior
        joint = probs * prior.unsqueeze(0) * like
        post = joint / joint.sum(dim=1, keepdim=True).clamp_min(1e-12)
        prior = (post.sum(dim=0) + pseudocount).clamp_min(1e-8)
        prior = prior / prior.sum()
        if (prior - prev).abs().max().item() <= 1e-7:
            break
    return prior

def solve_hellinger_b2(mu_obs, t_mat, pi_em, lam_h=1.0, pi_min=0.0):
    k = mu_obs.numel(); t_t = t_mat.T
    sqrt_em = pi_em.clamp_min(1e-12).sqrt()
    rem = 1.0 - k * float(pi_min)
    init_excess = (pi_em - float(pi_min)).clamp_min(1e-8)
    u = torch.nn.Parameter((init_excess / init_excess.sum()).log().clone())
    opt = torch.optim.LBFGS([u], lr=0.8, max_iter=60, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        pi = float(pi_min) + rem * F.softmax(u, dim=0)
        pred = (t_t @ pi).clamp_min(1e-12)
        loss = (mu_obs * (mu_obs.clamp_min(1e-12).log() - pred.log())).sum() + lam_h * ((pi.sqrt() - sqrt_em) ** 2).sum()
        loss.backward(); return loss
    for _ in range(4):
        opt.step(closure)
    with torch.no_grad():
        pi_cal = float(pi_min) + rem * F.softmax(u, dim=0)
        return (pi_cal / pi_cal.sum()).detach()

def step1_est_T(probs, obs_t, pi_ref=None, beta=10.0, g_weight=None, power=2.0):
    probs64 = probs.to(torch.float64); k = probs64.shape[1]
    max_p = probs64.max(dim=1).values
    rel = ((max_p - 1.0 / k) / (1.0 - 1.0 / k)).clamp_min(0.0)
    w = rel.pow(power) if power > 0 else torch.ones_like(rel)
    if g_weight is not None:
        w = w * g_weight.to(torch.float64)
        if float(w.mean()) > 1e-12: w = w / w.mean()
    q_vis = (probs64 * pi_ref.unsqueeze(0)) if pi_ref is not None else probs64
    q_vis = q_vis / q_vis.sum(dim=1, keepdim=True).clamp_min(1e-12)
    wq = q_vis * w.unsqueeze(1)
    oh = F.one_hot(obs_t, k).to(torch.float64)
    c_mat = wq.T @ oh; s_sup = wq.sum(0)
    shrink = s_sup / (s_sup + float(beta)).clamp_min(1e-8)
    tmpl, _, _ = _global_template(c_mat, s_sup, high_support_fraction=0.35, min_high_support_classes=5, eps=1e-8)
    emp = _normalize_rows(c_mat, eps=1e-8)
    return _normalize_rows(shrink.unsqueeze(1) * emp + (1.0 - shrink).unsqueeze(1) * tmpl, eps=1e-8)

def js_div(p, q):
    p = p.clamp_min(1e-12); q = q.clamp_min(1e-12); m = 0.5 * (p + q)
    return 0.5 * ((p * (p.log() - m.log())).sum(dim=1) + (q * (q.log() - m.log())).sum(dim=1))

def show(tag, pi_hat, t_hat, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, rn):
    pnp, tnp = pi_hat.cpu().numpy(), t_hat.cpu().numpy()
    d = compute_detailed_prior_and_group_metrics(pnp, tnp, pi_true, t_ref, t_emp, cc, groups)
    kl = float(np.sum(pi_true * np.log((pi_true + 1e-12) / (pnp + 1e-12))))
    nest = float(1.0 - np.dot(pnp, np.diag(tnp)))
    fg = d["groups"]["Few"]
    joint = probs.to(torch.float64) * pi_hat.unsqueeze(0) * t_hat[:, obs_t].T
    gacc = probability_metrics((joint / joint.sum(1, keepdim=True).clamp_min(1e-12)).cpu().numpy(), clean, cc)
    print(f"  {tag:24s} | nErr={nest-rn:+.4f} | Tdiag={d['global_t_diag_mae_emp']:.4f} | RowTV={d['global_row_tv_mean_emp']:.4f} | KL={kl:.4f} | FewM={fg['prior_mass_ratio']:.3f}x | FewSp={fg['spearman_prior']:.3f} | CV={fg['cv_estimated']:.3f} | <0.5/>2={fg['classes_under_0_5x_true']:2d}/{fg['classes_over_2_0x_true']:2d} | pmin={pnp.min():.1e} | gAcc={gacc['Overall']['accuracy_percent']:.2f}/{gacc['Few']['accuracy_percent']:.2f}")

for regime, run_name in [
    ("cifar100n_real", "NTC_BCL_V2_cifar100n_real_seed42_20261127"),
    ("sym04", "NTC_BCL_V2_sym04_seed42_20261126"),
]:
    reg_dir = stage1_root / regime; run_dir = pathlib.Path("BCL_LTN/outputs") / run_name
    ds, _, _ = load_regime_observed_inputs(reg_dir, data_root, DEFAULT_INDICES)
    obs = ds.observed; n_tot = len(obs)
    gate = RegimeTruthGate(reg_dir); gate.install()
    clean, t_emp, t_ref, is_noisy, _ = load_regime_truth_locked(reg_dir, gate, obs)
    cc = np.bincount(clean, minlength=100).astype(np.int64)
    pi_true = cc.astype(np.float64) / cc.sum(); groups = group_class_ids(cc)
    obs_t = torch.from_numpy(obs).long(); mu_obs = F.one_hot(obs_t, 100).to(torch.float64).mean(dim=0)
    rn = float(is_noisy.mean())
    ema_probs = {}
    for ep in (40, 100, 160, 180, 200):
        ck = safe_torch_load(run_dir / "checkpoints" / f"epoch_{ep:03d}.pth", torch.device("cpu"))
        m = BCLCIFARModel().to(device).eval(); m.load_state_dict(ck["ema_model_state"], strict=True)
        ema_probs[ep], _ = evaluate_deterministic_train_probabilities(m, ds, device)
        ema_probs[ep] = ema_probs[ep].cpu().to(torch.float64)

    print(f"\n=== {regime}: PiW-EstT(raw S_c) + Hellinger B2 + Safe Floor ===")
    for ep, prev_snap in [(160, 155), (200, 195)]:
        probs = ema_probs[ep]
        with np.load(run_dir / "em_snapshots" / f"epoch_{prev_snap:03d}.npz", allow_pickle=False) as snap:
            pi_lag = torch.from_numpy(snap["blended_prior"].astype(np.float64))
        t1 = step1_est_T(probs, obs_t, pi_ref=pi_lag)
        pi1 = prior_em_given_T(probs, obs_t, t1)
        print(f"--- Ep {ep} ---")
        show("B1: PiW(rawS) + B0", pi1, t1, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, rn)
        for lh in (0.1, 1.0, 10.0):
            show(f"B1+Hel(lH={lh:g})", solve_hellinger_b2(mu_obs, t1, pi1, lam_h=lh), t1, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, rn)
        for mmin in (3, 5):
            show(f"B1+Hel(1)+m>={mmin}", solve_hellinger_b2(mu_obs, t1, pi1, lam_h=1.0, pi_min=mmin/n_tot), t1, probs, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, rn)

    print(f"--- {regime}: Ep200 Module A soft-damping vs freeze + PiW ---")
    for name, rho_tail, at_tail, use_piw in [
        ("A0_base(r=1,a=.35)", 1.0, 0.35, False),
        ("A3_freeze(r=0,a=0)", 0.0, 0.0, False),
        ("A3_soft(r=.15,a=.1)", 0.15, 0.10, False),
        ("A3_soft+PiW+Hel(3)", 0.15, 0.10, True),
    ]:
        p_bar = ema_probs[40].clone(); t_cur = step1_est_T(p_bar, obs_t); pi_cur = prior_em_given_T(p_bar, obs_t, t_cur)
        prev_p = ema_probs[40]
        for ep in (100, 160, 180, 200):
            p_now = ema_probs[ep]
            rho = {100: 0.90, 160: 0.65, 180: rho_tail, 200: rho_tail}[ep]
            at = {100: 0.35, 160: 0.15, 180: at_tail, 200: at_tail}[ep]
            p_bar = (1.0 - rho) * p_bar + rho * p_now
            g_w = torch.exp(-2.0 * js_div(p_now, prev_p)).clamp_min(0.2) if (rho_tail < 1.0) else None
            if at > 0.0:
                t_raw = step1_est_T(p_bar, obs_t, pi_ref=(pi_cur if use_piw else None), g_weight=g_w)
                t_cur = _normalize_rows((1.0 - at) * t_cur + at * t_raw, eps=1e-8)
                pi_raw = prior_em_given_T(p_bar, obs_t, t_cur)
                if use_piw:
                    pi_raw = solve_hellinger_b2(mu_obs, t_cur, pi_raw, lam_h=1.0, pi_min=3.0/n_tot)
                pi_cur = (1.0 - at) * pi_cur + at * pi_raw; pi_cur = pi_cur / pi_cur.sum()
            prev_p = p_now
        show(name, pi_cur, t_cur, p_bar, obs_t, pi_true, t_ref, t_emp, clean, cc, groups, rn)
```
