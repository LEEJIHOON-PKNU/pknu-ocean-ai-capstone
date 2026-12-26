"""
Drift-SAR GPU Benchmark Pipeline for pknu-gpu (RTX 6000 Ada 48GB).

Experiments:
1. Closing the Discrete Particle Exploitation Gap (M=192 vs M=4,096 vs M=32,768 Continuous Gaussian KDE)
   + Method C (GPU Direct Expected-Hit Differentiable Trajectory Optimizer)
   + Method D (32,768-Particle Continuous KDE Multi-Step Lagrangian Macro-Action Rollout + 64x64 KDE CNN Value Net)
   evaluated on 1,993 unseen >=2012 test trajectories x 20 Monte Carlo trials (39,860 episodes/delay).
2. Drogue (15m subsurface anchor, cloth=True) vs Undrogued Surface Leeway (cloth=False) Physical Assimilation
   via Physics-Gated Batched Rotation-Equivariant Residual Neural Ensemble trained strictly on <2012 buoy pairs.
3. Altitude-Aware Drone Imperfect Detection (Pd(60m)=0.35, W=2.0km vs Pd(20m)=0.74, W=0.7km):
   Naive Pd=1 Erasure vs Exact Bayesian Attenuation w <- w*(1 - Pd(h)) + Automatic Altitude-Switching Policy.

Strict No-Leakage & Hardware Rules:
- Single GPU only (assert torch.cuda.device_count() == 1, cuda:0).
- Strict buoy-disjoint temporal split at 2012-01-01 (Train: 172 buoys / 5,695 cases; Test: 64 buoys / 1,993 cases).
- Vessel speed strictly <= 37.0 km/h (0.616667 km/min), search duration = 6 hours (360 min), sweep width = 1.0 km.
- All outputs written exclusively to Path(os.environ["OUT"]).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "CUDA GPU is required"
assert torch.cuda.device_count() == 1, "Exactly one GPU must be visible (cuda:0)"

DEVICE = torch.device("cuda:0")
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

SPEED = 37.0
HOURS = 6
WIDTH = 1.0
PAST = 6
NEXT = 24
SPLIT_DATE = np.datetime64("2012-01-01")
INTERNAL_VAL_DATE = np.datetime64("2009-01-01")
DELAYS = (3, 6, 12)


# ---------------------------------------------------------------------------
# 1. Data Loading, Strict Buoy-Disjoint Split, and Feature Engineering
# ---------------------------------------------------------------------------

def make_expanding_square_gpu() -> torch.Tensor:
    """Standard IAMSAR expanding square with 1.0 km lane spacing sampled at 1-minute steps (37 km/h)."""
    points, leg = [np.zeros(2)], 1
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    while len(points) < 200:
        for _ in range(2):
            d = np.array(dirs[(len(points) - 1) % 4], dtype=np.float64)
            points.append(points[-1] + d * WIDTH * leg)
        leg += 1
    points = np.array(points, dtype=np.float64)
    gone = np.r_[0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    now = np.arange(0, HOURS, 1.0 / 60.0) * SPEED
    assert gone[-1] > now[-1]
    sq = np.c_[np.interp(now, gone, points[:, 0]), np.interp(now, gone, points[:, 1])]
    return torch.tensor(sq, dtype=torch.float32, device=DEVICE)


def load_and_split_dataset(npz_path: Path):
    raw = np.load(npz_path)
    when = raw["when"]
    buoy = raw["buoy"]
    is_test = when >= SPLIT_DATE
    is_test = np.isin(buoy, np.unique(buoy[is_test]))
    is_train = ~is_test

    overlap = set(buoy[is_test].tolist()) & set(buoy[is_train].tolist())
    assert len(overlap) == 0, f"Buoy leakage detected: {len(overlap)}"

    # Internal <2012 buoy-disjoint validation split (<2009 -> 2009..2011) for KDE bandwidth CV
    is_val_sub = is_train & (when >= INTERNAL_VAL_DATE)
    is_val_sub = is_train & np.isin(buoy, np.unique(buoy[is_val_sub]))
    is_tr_sub = is_train & (~is_val_sub)
    assert len(set(buoy[is_val_sub].tolist()) & set(buoy[is_tr_sub].tolist())) == 0

    def to_gpu_rotated(mask):
        track = torch.tensor(raw["track"][mask], dtype=torch.float32, device=DEVICE)
        flow = -track[:, 0] / float(PAST)
        spd = flow.norm(dim=1, keepdim=True)
        unit = flow / spd.clamp(min=1e-6)
        turn = torch.stack([unit, torch.stack([-unit[:, 1], unit[:, 0]], dim=1)], dim=1)
        rot = torch.bmm(track, turn.transpose(1, 2))

        lat = torch.tensor((raw["lat"][mask] - 35.5) / 2.0, dtype=torch.float32, device=DEVICE)[:, None]
        lon = torch.tensor((raw["lon"][mask] - 128.5) / 2.5, dtype=torch.float32, device=DEVICE)[:, None]
        doy = (when[mask].astype("datetime64[D]") - when[mask].astype("datetime64[Y]")).astype(np.float32)
        season = torch.tensor(
            np.c_[np.sin(2.0 * np.pi * doy / 365.25), np.cos(2.0 * np.pi * doy / 365.25)],
            dtype=torch.float32,
            device=DEVICE,
        )
        cloth = torch.tensor(raw["cloth"][mask].astype(np.float32), device=DEVICE)[:, None]
        meta = torch.cat([lat, lon, season, cloth, spd], dim=1)  # 6 dims
        return rot, meta

    tr_rot, tr_meta = to_gpu_rotated(is_train)
    te_rot, te_meta = to_gpu_rotated(is_test)
    sub_tr_rot, sub_tr_meta = to_gpu_rotated(is_tr_sub)
    sub_va_rot, sub_va_meta = to_gpu_rotated(is_val_sub)

    audit = {
        "split_date": "2012-01-01",
        "train_buoys": int(len(np.unique(buoy[is_train]))),
        "train_cases": int(is_train.sum()),
        "test_buoys": int(len(np.unique(buoy[is_test]))),
        "test_cases": int(is_test.sum()),
        "buoy_overlap_count": int(len(overlap)),
        "internal_sub_train_cases": int(is_tr_sub.sum()),
        "internal_sub_val_cases": int(is_val_sub.sum()),
    }
    return raw, is_train, is_test, (tr_rot, tr_meta), (te_rot, te_meta), (sub_tr_rot, sub_tr_meta), (sub_va_rot, sub_va_meta), audit


def base_obs_features(rot: torch.Tensor, meta: torch.Tensor, delay_h: float) -> torch.Tensor:
    """Exact 22-dim accident-time feature vector matching checks/drift_drl.py."""
    past = rot[:, : PAST + 1].diff(dim=1)  # [N, 6, 2], strictly hours -6..0
    mean_v = past.mean(dim=1)
    d = torch.full((len(rot), 1), float(delay_h) / 12.0, dtype=torch.float32, device=rot.device)
    ones = torch.ones((len(rot), 1), dtype=torch.float32, device=rot.device)
    return torch.cat([past.flatten(1), mean_v, d, mean_v * d, meta, ones], dim=1)


def rich_obs_features(rot: torch.Tensor, meta: torch.Tensor, delay_h: float) -> torch.Tensor:
    """Accident-time physical features (strictly hours -6..0 + static meta + delay)."""
    base = base_obs_features(rot, meta, delay_h)
    past = rot[:, : PAST + 1].diff(dim=1)  # [N, 6, 2], strictly hours -6..0
    v_recent = past[:, -2:].mean(dim=1)
    v_mid = past[:, 2:4].mean(dim=1)
    v_early = past[:, :2].mean(dim=1)
    accel = (v_recent - v_early) / 4.0
    jerk = v_recent - 2.0 * v_mid + v_early
    speed_seq = past.norm(dim=-1)
    cross = (past[:, :-1, 0] * past[:, 1:, 1] - past[:, :-1, 1] * past[:, 1:, 0]).mean(dim=1, keepdim=True)
    d = torch.full((len(rot), 1), float(delay_h) / 12.0, dtype=torch.float32, device=rot.device)
    cloth = meta[:, 4:5]
    spd = meta[:, 5:6]
    return torch.cat(
        [base, v_recent, accel, jerk, speed_seq, cross, cloth * spd, cloth * d, accel * d, v_recent * d],
        dim=1,
    )


def interp_track_gpu(rot: torch.Tensor, times_h: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate rot [N, 31, 2] at post-accident hours times_h [T] -> [N, T, 2]."""
    t = times_h + float(PAST)
    low = t.long().clamp(0, rot.shape[1] - 2)
    frac = (t - low.float()).view(1, -1, 1)
    return rot[:, low, :] + frac * (rot[:, low + 1, :] - rot[:, low, :])


def fit_ridge_baseline(train_rot: torch.Tensor, train_meta: torch.Tensor):
    """Exact Ridge drift predictor from checks/drift_drl.py fit strictly on <2012 buoys."""
    predictors, residuals = {}, {}
    hr_off = torch.arange(HOURS + 1, dtype=torch.float32, device=DEVICE)
    for d in DELAYS:
        x = base_obs_features(train_rot, train_meta, d)
        y = interp_track_gpu(train_rot, d + hr_off).reshape(len(train_rot), -1)
        reg = 20.0 * torch.eye(x.shape[1], device=DEVICE)
        reg[-1, -1] = 0.0
        w = torch.linalg.solve(x.T @ x + reg, x.T @ y)
        pred = (x @ w).view(len(train_rot), HOURS + 1, 2)
        res = interp_track_gpu(train_rot, d + hr_off) - pred
        predictors[d] = w
        residuals[d] = res
    return predictors, residuals


# ---------------------------------------------------------------------------
# 2. Batched 3D Tensor-Core Neural Ensemble for Nonlinear Drift & Uncertainty
# ---------------------------------------------------------------------------

class BatchedResidualMLP(nn.Module):
    """Evaluates and trains E ensemble members simultaneously via batched 3D GEMM (torch.bmm)."""

    def __init__(self, ens_size: int, in_dim: int, hidden_dim: int, out_dim: int, seed: int = 0):
        super().__init__()
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        self.ens_size = ens_size
        s1 = 1.0 / math.sqrt(in_dim)
        s2 = 1.0 / math.sqrt(hidden_dim)
        self.w1 = nn.Parameter((torch.rand(ens_size, in_dim, hidden_dim, device=DEVICE, generator=g) * 2 - 1) * s1)
        self.b1 = nn.Parameter(torch.zeros(ens_size, 1, hidden_dim, device=DEVICE))
        self.w2 = nn.Parameter((torch.rand(ens_size, hidden_dim, hidden_dim, device=DEVICE, generator=g) * 2 - 1) * s2)
        self.b2 = nn.Parameter(torch.zeros(ens_size, 1, hidden_dim, device=DEVICE))
        self.w3 = nn.Parameter((torch.rand(ens_size, hidden_dim, hidden_dim, device=DEVICE, generator=g) * 2 - 1) * s2)
        self.b3 = nn.Parameter(torch.zeros(ens_size, 1, hidden_dim, device=DEVICE))
        self.w_out = nn.Parameter(torch.zeros(ens_size, hidden_dim, out_dim, device=DEVICE))
        self.b_out = nn.Parameter(torch.zeros(ens_size, 1, out_dim, device=DEVICE))

    def forward(self, x_3d: torch.Tensor, drop_p: float = 0.0) -> torch.Tensor:
        h1 = F.silu(torch.bmm(x_3d, self.w1) + self.b1)
        if drop_p > 0.0 and self.training:
            h1 = F.dropout(h1, p=drop_p, training=True)
        h2 = F.silu(torch.bmm(h1, self.w2) + self.b2) + h1
        if drop_p > 0.0 and self.training:
            h2 = F.dropout(h2, p=drop_p, training=True)
        h3 = F.silu(torch.bmm(h2, self.w3) + self.b3) + h2
        return torch.bmm(h3, self.w_out) + self.b_out


def train_neural_drift_ensemble(train_rot: torch.Tensor, train_meta: torch.Tensor, steps: int = 750, ens_size: int = 16):
    """Trains a 16-member Physics-Informed Residual Drift Ensemble strictly on <2012 buoys."""
    hr_off = torch.arange(HOURS + 1, dtype=torch.float32, device=DEVICE)
    xs, ys, w_rich = {}, {}, {}
    in_dim = rich_obs_features(train_rot[:2], train_meta[:2], 3).shape[1]
    for d in DELAYS:
        x = rich_obs_features(train_rot, train_meta, d)
        y = interp_track_gpu(train_rot, d + hr_off).reshape(len(train_rot), -1)
        reg = 28.0 * torch.eye(in_dim, device=DEVICE)
        w = torch.linalg.solve(x.T @ x + reg, x.T @ y)
        xs[d], ys[d], w_rich[d] = x, y, w

    x_all = torch.cat([xs[3], xs[6], xs[12]], dim=0)
    y_res_all = torch.cat([ys[d] - xs[d] @ w_rich[d] for d in DELAYS], dim=0)
    mu_x = x_all.mean(dim=0, keepdim=True)
    sd_x = x_all.std(dim=0, keepdim=True).clamp(min=1e-4)
    x_norm = (x_all - mu_x) / sd_x

    model = BatchedResidualMLP(ens_size=ens_size, in_dim=in_dim, hidden_dim=384, out_dim=(HOURS + 1) * 2, seed=11).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    n_total = len(x_norm)
    batch_sz = min(8192, n_total)
    gen = torch.Generator(device=DEVICE).manual_seed(2026)

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n_total, (ens_size, batch_sz), device=DEVICE, generator=gen)
        xb = x_norm[idx]
        yb = y_res_all[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xb, drop_p=0.15)
            loss = F.smooth_l1_loss(pred, yb, beta=1.8)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    neural_residuals = {}
    with torch.inference_mode():
        for d in DELAYS:
            xn = ((xs[d] - mu_x) / sd_x).unsqueeze(0).expand(ens_size, -1, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = model(xn).float().median(dim=0).values
            full_pred = (xs[d] @ w_rich[d] + pr).view(len(train_rot), HOURS + 1, 2)
            neural_residuals[d] = interp_track_gpu(train_rot, d + hr_off) - full_pred

    return {
        "w_rich": w_rich,
        "model": model,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "residuals": neural_residuals,
        "train_features": {d: xs[d] for d in DELAYS},
    }


@torch.inference_mode()
def predict_neural_drift(pack: dict, rot: torch.Tensor, meta: torch.Tensor, delay: int) -> torch.Tensor:
    x = rich_obs_features(rot, meta, delay)
    ens_size = pack["model"].ens_size
    xn = ((x - pack["mu_x"]) / pack["sd_x"]).unsqueeze(0).expand(ens_size, -1, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        res_pred = pack["model"](xn).float().median(dim=0).values
    y = x @ pack["w_rich"][delay] + res_pred
    return y.view(len(rot), HOURS + 1, 2)


# ---------------------------------------------------------------------------
# 3. Cross-Validated 2D Spatial KDE Bandwidth Selection (<2012 Only!)
# ---------------------------------------------------------------------------

def cross_validate_kde_bandwidth(sub_tr_rot, sub_tr_meta, sub_va_rot, sub_va_meta, smoke: bool = False):
    """
    Selects delay-specific 2D marginal Gaussian KDE bandwidth strictly on <2012 internal split (<2009 -> 2009..2011)
    by maximizing 2D marginal spatial KDE log-likelihood at M=32,768 particles across t=0h, 3h, 6h slices.
    """
    sub_pack = train_neural_drift_ensemble(sub_tr_rot, sub_tr_meta, steps=80 if smoke else 300, ens_size=8)
    candidates = [0.12, 0.16, 0.20, 0.25, 0.32]
    best_bw = {}
    hr_off = torch.arange(HOURS + 1, dtype=torch.float32, device=DEVICE)
    m_cv = 4096 if smoke else 32768

    with torch.inference_mode():
        for d in DELAYS:
            pred_va = predict_neural_drift(sub_pack, sub_va_rot, sub_va_meta, d)
            true_va = interp_track_gpu(sub_va_rot, d + hr_off)
            res_pool = sub_pack["residuals"][d]
            gen = torch.Generator(device=DEVICE).manual_seed(300 + d)
            # Evaluate in batches to compute exact 2D marginal KDE log-likelihood at t=0, 3, 6 independently
            n_va = len(sub_va_rot)
            b_cv = 256
            ll_totals = {bw: 0.0 for bw in candidates}
            for i0 in range(0, n_va, b_cv):
                i1 = min(i0 + b_cv, n_va)
                pick = torch.randint(0, len(res_pool), (i1 - i0, m_cv), device=DEVICE, generator=gen)
                for t_idx, scale_t in [(0, 1.0), (3, 1.24), (6, 1.48)]:
                    val_r2d = true_va[i0:i1, t_idx, :] - pred_va[i0:i1, t_idx, :]  # [b, 2]
                    part_r2d = res_pool[pick][:, :, t_idx, :]  # [b, M, 2]
                    d2 = ((val_r2d[:, None, :] - part_r2d) ** 2).sum(dim=-1)  # [b, M]
                    for bw in candidates:
                        h_t = bw * scale_t
                        log_k = -0.5 * d2 / (h_t * h_t) - 2.0 * math.log(h_t)
                        ll_totals[bw] += (torch.logsumexp(log_k, dim=1) - math.log(m_cv)).sum().item()
            best_bw[d] = max(candidates, key=lambda bw: ll_totals[bw])
    return best_bw


# ---------------------------------------------------------------------------
# 4. Method C: GPU Direct Expected-Hit Differentiable Trajectory Optimizer
# ---------------------------------------------------------------------------

def differentiable_lagrangian_trajectory(centre_h: torch.Tensor, raw_params: torch.Tensor, dt_min: int = 1) -> torch.Tensor:
    """
    Analytic differentiable vessel trajectory generator in expanding Lagrangian coordinates.
    Guarantees strict vessel speed <= 37.0 km/h at every step (dt_min=1 for exact evaluation; dt_min=3 for high-batch GPU autograd).
    """
    bsz = centre_h.shape[0]
    n_steps = (HOURS * 60) // dt_min
    times_h = (torch.arange(n_steps, device=centre_h.device, dtype=torch.float32) * float(dt_min)) / 60.0
    lo = times_h.long().clamp(max=HOURS - 1)
    fr = (times_h - lo.float()).view(1, -1, 1)
    c_base = centre_h[:, lo, :] + fr * (centre_h[:, lo + 1, :] - centre_h[:, lo, :])

    dc0 = torch.tanh(raw_params[:, 0:2]) * 1.4
    dvc = torch.tanh(raw_params[:, 2:4]) * 1.8
    centre = c_base + dc0[:, None, :] + dvc[:, None, :] * (times_h / float(HOURS))[None, :, None]

    rx = torch.exp(torch.tanh(raw_params[:, 4]) * 0.24)
    ry = 1.0 / rx
    ang = torch.tanh(raw_params[:, 5]) * 1.57
    ca, sa = ang.cos(), ang.sin()
    b0 = 0.92 + 0.20 * torch.tanh(raw_params[:, 6])
    b1 = 1.00 + 0.26 * torch.tanh(raw_params[:, 7])
    alpha = 0.22 * torch.sigmoid(raw_params[:, 8])
    phi0 = torch.tanh(raw_params[:, 9]) * 3.14159
    r_init = 0.24
    max_step = SPEED * (float(dt_min) / 60.0) - 1e-4

    def u_and_du(th: torch.Tensor, t_norm: float):
        pitch = b0 + (b1 - b0) * t_norm
        kp = pitch / (2.0 * math.pi)
        r = r_init + kp * th
        ph = th + phi0
        ct, st = ph.cos(), ph.sin()
        x0, y0 = r * rx * ct, r * ry * st
        dx0 = kp * rx * ct - r * rx * st
        dy0 = kp * ry * st + r * ry * ct
        ux = x0 * ca - y0 * sa
        uy = x0 * sa + y0 * ca
        dux = dx0 * ca - dy0 * sa
        duy = dx0 * sa + dy0 * ca
        return torch.stack([ux, uy], dim=-1), torch.stack([dux, duy], dim=-1)

    th = torch.zeros(bsz, device=centre_h.device, dtype=torch.float32)
    u0, _ = u_and_du(th, 0.0)
    v_prev = centre[:, 0, :] + u0
    traj_list = [v_prev]
    max_dth = 1.15 * float(dt_min)

    for s in range(1, n_steps):
        t_h = float(s * dt_min) / 60.0
        t_norm = t_h / float(HOURS)
        sc = (1.0 + alpha * t_h).unsqueeze(-1)
        u_cur, du_cur = u_and_du(th, t_norm)
        g = sc * du_cur
        d0 = centre[:, s, :] + sc * u_cur - v_prev
        gg = (g * g).sum(dim=-1) + 1e-6
        dg = (d0 * g).sum(dim=-1)
        ddc = (d0 * d0).sum(dim=-1) - max_step * max_step
        disc = (dg * dg - gg * ddc).clamp(min=1e-8)
        dth = ((-dg + disc.sqrt()) / gg).clamp(0.0, max_dth)
        th = th + dth
        u_nxt, _ = u_and_du(th, t_norm)
        v_cand = centre[:, s, :] + sc * u_nxt
        dv = v_cand - v_prev
        dn = (dv * dv).sum(dim=-1, keepdim=True).clamp(min=1e-10).sqrt()
        v_prev = v_prev + dv * torch.clamp(max_step / dn, max=1.0)
        traj_list.append(v_prev)

    return torch.stack(traj_list, dim=1)


def train_method_c_policy(drift_pack: dict, train_rot: torch.Tensor, train_meta: torch.Tensor, error_km: float, steps: int = 210, smoke: bool = False):
    """Trains Method C 8-member neural trajectory policy directly via massive-batch differentiable kinematics on <2012 buoys."""
    in_dim = rich_obs_features(train_rot[:2], train_meta[:2], 3).shape[1]
    ens_p = 4 if smoke else 8
    policy = BatchedResidualMLP(ens_size=ens_p, in_dim=in_dim, hidden_dim=256, out_dim=10, seed=77).to(DEVICE)
    with torch.no_grad():
        policy.b_out[:, 0, 8] = -0.25

    opt = torch.optim.AdamW(policy.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    dt_train = 3  # 120 macro-steps of 1.85 km with interpolated segment midpoint check (zero tunneling, 3x fewer Python launches!)
    times_3m = (torch.arange((HOURS * 60) // dt_train, device=DEVICE, dtype=torch.float32) * float(dt_train)) / 60.0
    pre_x, pre_c, pre_y = {}, {}, {}
    for d in DELAYS:
        x = rich_obs_features(train_rot, train_meta, d)
        pre_x[d] = (x - drift_pack["mu_x"]) / drift_pack["sd_x"]
        pre_c[d] = predict_neural_drift(drift_pack, train_rot, train_meta, d)
        pre_y[d] = interp_track_gpu(train_rot, d + times_3m)

    gen = torch.Generator(device=DEVICE).manual_seed(505)
    b_per_ens = 256 if smoke else 2048  # 8 * 2048 = 16,384 parallel trajectories per gradient step!
    n_train = len(train_rot)

    policy.train()
    for it in range(steps):
        d = DELAYS[it % len(DELAYS)]
        pick = torch.randint(0, n_train, (ens_p, b_per_ens), device=DEVICE, generator=gen)
        xb = pre_x[d][pick]
        cb = pre_c[d][pick].reshape(ens_p * b_per_ens, HOURS + 1, 2)
        yb = pre_y[d][pick].reshape(ens_p * b_per_ens, -1, 2)
        wrong = torch.randn(ens_p * b_per_ens, 1, 2, device=DEVICE, generator=gen) * error_km

        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw_p = policy(xb, drop_p=0.05).float().reshape(ens_p * b_per_ens, 10)
        traj = differentiable_lagrangian_trajectory(cb, raw_p, dt_min=dt_train)

        # Point-to-segment distance across 120 3-minute segments (exact 1.85 km tube!)
        p_seg0, p_seg1 = traj[:, :-1, :], traj[:, 1:, :]
        y_mid = 0.5 * (yb[:, :-1, :] + yb[:, 1:, :]) - wrong
        seg_v = p_seg1 - p_seg0
        seg_len2 = (seg_v * seg_v).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        proj = (((y_mid - p_seg0) * seg_v).sum(dim=-1, keepdim=True) / seg_len2).clamp(0.0, 1.0)
        closest = p_seg0 + proj * seg_v
        dists = ((closest - y_mid) ** 2).sum(dim=-1).clamp(min=1e-8).sqrt()

        smin_sharp = -0.07 * torch.logsumexp(-dists / 0.07, dim=1)
        smin_wide = -0.28 * torch.logsumexp(-dists / 0.28, dim=1)
        p_sharp = torch.sigmoid((WIDTH * 0.5 - smin_sharp) / 0.07)
        p_wide = torch.sigmoid((WIDTH * 0.5 - smin_wide) / 0.22)
        loss = -(0.65 * p_sharp + 0.35 * p_wide).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

    policy.eval()
    return policy


@torch.inference_mode()
def eval_method_c(policy: BatchedResidualMLP, drift_pack: dict, test_rot: torch.Tensor, test_meta: torch.Tensor, delay: int, wrong_trials: torch.Tensor):
    """Evaluates Method C at exact 1-minute resolution (<= 37.0 km/h strictly verified) across all 20 Monte Carlo trials."""
    x = rich_obs_features(test_rot, test_meta, delay)
    xn = ((x - drift_pack["mu_x"]) / drift_pack["sd_x"]).unsqueeze(0).expand(policy.ens_size, -1, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw_p = policy(xn).float().mean(dim=0)
    centre_h = predict_neural_drift(drift_pack, test_rot, test_meta, delay)
    vessel = differentiable_lagrangian_trajectory(centre_h, raw_p, dt_min=1)  # exact 1-min [N_te, 360, 2]
    max_spd = (vessel.diff(dim=1).norm(dim=-1).max() * 60.0).item()
    assert max_spd <= SPEED + 1e-2, f"Speed violation in Method C: {max_spd}"

    minutes = torch.arange(HOURS * 60, device=DEVICE, dtype=torch.float32) / 60.0
    true_min = interp_track_gpu(test_rot, delay + minutes)
    diff = wrong_trials[:, :, None, :] + vessel[None, :, :, :] - true_min[None, :, :, :]
    hits = (diff.norm(dim=-1) < (WIDTH * 0.5)).any(dim=-1).float()
    trial_means = hits.mean(dim=1)
    return trial_means.mean().item(), trial_means.std().item() / math.sqrt(len(wrong_trials))


# ---------------------------------------------------------------------------
# 5. Baselines A & B + Continuous 64x64 KDE Field + CNN Value Network + Method D
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_expanding_squares_gpu(sq_gpu: torch.Tensor, ridge_preds: dict, test_rot: torch.Tensor, test_meta: torch.Tensor, delay: int, wrong_trials: torch.Tensor):
    """Evaluates Baseline A (LKP Square) and Baseline B (Drift-Predicted Square, checks/drift_drl.py parity)."""
    minutes = torch.arange(len(sq_gpu), device=DEVICE, dtype=torch.float32) / 60.0
    true_min = interp_track_gpu(test_rot, delay + minutes)
    x = base_obs_features(test_rot, test_meta, delay)
    pred_h = (x @ ridge_preds[delay]).view(len(test_rot), HOURS + 1, 2)
    c0, c1 = pred_h[:, 0:1, :], pred_h[:, -1:, :]
    centre = c0 + (c1 - c0) * (minutes / float(HOURS))[None, :, None]
    traj = centre + sq_gpu[None, :, :]
    seg = traj.diff(dim=1).norm(dim=-1).clamp(min=1e-6)
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(dim=1)], dim=1)
    target_s = torch.minimum((minutes * SPEED)[None, :], cum[:, -1:])
    idx = torch.searchsorted(cum.contiguous(), target_s.contiguous(), right=True).clamp(1, traj.shape[1] - 1)
    s0, s1 = cum.gather(1, idx - 1), cum.gather(1, idx)
    alpha = ((target_s - s0) / (s1 - s0).clamp(min=1e-6)).clamp(0.0, 1.0)[..., None]
    p0 = traj.gather(1, (idx - 1)[..., None].expand(-1, -1, 2))
    p1 = traj.gather(1, idx[..., None].expand(-1, -1, 2))
    vessel_pred = p0 + alpha * (p1 - p0)
    assert (vessel_pred.diff(dim=1).norm(dim=-1).max() * 60.0).item() <= SPEED + 1e-2

    hits_a = ((wrong_trials[:, :, None, :] + sq_gpu[None, None, :, :] - true_min[None, :, :, :]).norm(dim=-1) < (WIDTH * 0.5)).any(dim=-1).float().mean(dim=1)
    hits_b = ((wrong_trials[:, :, None, :] + vessel_pred[None, :, :, :] - true_min[None, :, :, :]).norm(dim=-1) < (WIDTH * 0.5)).any(dim=-1).float().mean(dim=1)
    return (
        hits_a.mean().item(),
        hits_a.std().item() / math.sqrt(len(wrong_trials)),
        hits_b.mean().item(),
        hits_b.std().item() / math.sqrt(len(wrong_trials)),
    )


def gaussian_strip_prob(d_min: torch.Tensor, half_w: float, kde_h: float) -> torch.Tensor:
    """Conserved-mass 1D normal strip sweep probability: integral across cross-track distance equals 2*half_w."""
    inv_s2 = 1.0 / (kde_h * math.sqrt(2.0))
    return (0.5 * (torch.erf((half_w - d_min) * inv_s2) - torch.erf((-half_w - d_min) * inv_s2))).clamp(0.0, 1.0)


def build_64x64_continuous_kde_map(center_xy: torch.Tensor, particles: torch.Tensor, weights: torch.Tensor, extent_km: float = 20.0, sigma_pix: float = 1.35) -> torch.Tensor:
    """Projects [B, M, 2] weighted particles onto a 64x64 grid and applies separable 2D Gaussian KDE convolution."""
    bsz = particles.shape[0]
    grid_n = 64
    cell = (2.0 * extent_km) / grid_n
    rel = particles - center_xy[:, None, :]
    gx = torch.floor((rel[..., 0] + extent_km) / cell).long()
    gy = torch.floor((rel[..., 1] + extent_km) / cell).long()
    inside = (gx >= 0) & (gx < grid_n) & (gy >= 0) & (gy < grid_n)
    flat_idx = gy.clamp(0, grid_n - 1) * grid_n + gx.clamp(0, grid_n - 1)
    hist = torch.zeros((bsz, grid_n * grid_n), device=particles.device, dtype=torch.float32)
    hist.scatter_add_(1, flat_idx, weights * inside.float())
    img = hist.view(bsz, 1, grid_n, grid_n)

    rad = 4
    coords = torch.arange(-rad, rad + 1, device=particles.device, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / sigma_pix) ** 2)
    k1d = k1d / k1d.sum()
    img = F.conv2d(F.pad(img, (rad, rad, 0, 0), mode="replicate"), k1d.view(1, 1, 1, -1))
    img = F.conv2d(F.pad(img, (0, 0, rad, rad), mode="replicate"), k1d.view(1, 1, -1, 1))
    return img


class KDEValueCNN(nn.Module):
    """64x64 Multi-Scale Continuous KDE CNN Value Network predicting remaining sweepable probability mass."""

    def __init__(self, scalar_dim: int = 6):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(64 * 16 + scalar_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, kde_2ch: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        h = self.conv(kde_2ch)
        return torch.sigmoid(self.mlp(torch.cat([h, scalars], dim=-1))).squeeze(-1)


def train_kde_value_net(drift_pack: dict, train_rot: torch.Tensor, train_meta: torch.Tensor, bw_map: dict, error_km: float, steps: int = 240, smoke: bool = False):
    """Trains the 64x64 Continuous KDE CNN Value Function strictly on <2012 simulated sweep states."""
    vnet = KDEValueCNN(scalar_dim=6).to(DEVICE)
    opt = torch.optim.AdamW(vnet.parameters(), lr=8e-4, weight_decay=1e-3)
    m_val = 2048 if smoke else 16384
    b_val = 64 if smoke else 384
    gen = torch.Generator(device=DEVICE).manual_seed(909)
    n_train = len(train_rot)

    vnet.train()
    for it in range(steps):
        d = DELAYS[it % len(DELAYS)]
        pick_case = torch.randint(0, n_train, (b_val,), device=DEVICE, generator=gen)
        pred_h = predict_neural_drift(drift_pack, train_rot[pick_case], train_meta[pick_case], d)
        res_pool = drift_pack["residuals"][d]
        pick_p = torch.randint(0, len(res_pool), (b_val, m_val), device=DEVICE, generator=gen)
        p_err = torch.randn(b_val, m_val, 1, 2, device=DEVICE, generator=gen) * error_km
        part_h = pred_h[:, None, :, :] + res_pool[pick_p] + p_err

        t_cut_h = 0.5 + 4.5 * torch.rand(b_val, device=DEVICE, generator=gen)
        lo = t_cut_h.long().clamp(0, HOURS - 1)
        fr = (t_cut_h - lo.float()).view(b_val, 1, 1)
        idx_lo = lo.view(b_val, 1, 1, 1).expand(b_val, m_val, 1, 2)
        idx_hi = (lo + 1).clamp(max=HOURS).view(b_val, 1, 1, 1).expand(b_val, m_val, 1, 2)
        p_now = part_h.gather(2, idx_lo).squeeze(2) + fr * (part_h.gather(2, idx_hi).squeeze(2) - part_h.gather(2, idx_lo).squeeze(2))
        c_now = pred_h.gather(1, lo.view(b_val, 1, 1).expand(b_val, 1, 2)).squeeze(1) + fr.squeeze(1) * (
            pred_h.gather(1, (lo + 1).clamp(max=HOURS).view(b_val, 1, 1).expand(b_val, 1, 2)).squeeze(1)
            - pred_h.gather(1, lo.view(b_val, 1, 1).expand(b_val, 1, 2)).squeeze(1)
        )

        rem_h = float(HOURS) - t_cut_h
        r_cut = 1.2 + 5.8 * (t_cut_h / float(HOURS)) * (0.75 + 0.5 * torch.rand(b_val, device=DEVICE, generator=gen))
        dist_c = (p_now - c_now[:, None, :]).norm(dim=-1)
        w_now = (1.0 / m_val) * torch.sigmoid((dist_c - r_cut[:, None]) / bw_map[d])
        ang_v = torch.rand(b_val, device=DEVICE, generator=gen) * (2.0 * math.pi)
        r_v = r_cut + (torch.rand(b_val, device=DEVICE, generator=gen) - 0.35) * 2.2
        v_pos = c_now + torch.stack([r_v * ang_v.cos(), r_v * ang_v.sin()], dim=-1)

        rem_area = (rem_h * SPEED * WIDTH).clamp(min=1.0)
        r_inner = torch.maximum(r_v, r_cut).clamp(min=0.0)
        r_outer = (r_inner ** 2 + rem_area / math.pi).sqrt()
        pen_jump = (r_v - r_cut).abs() / SPEED
        eff_frac = ((rem_h - pen_jump) / rem_h.clamp(min=0.2)).clamp(0.1, 1.0)
        in_annulus = ((dist_c >= r_cut[:, None] - 0.25) & (dist_c <= r_outer[:, None])).float()
        target_val = (w_now * in_annulus).sum(dim=1) * eff_frac

        kde_fine = build_64x64_continuous_kde_map(v_pos, p_now, w_now, extent_km=12.0)
        kde_wide = build_64x64_continuous_kde_map(c_now, p_now, w_now, extent_km=28.0)
        kde_2ch = torch.cat([kde_fine, kde_wide], dim=1)
        mass_rem = w_now.sum(dim=1, keepdim=True)
        sc = torch.cat([(v_pos - c_now) / 10.0, r_v[:, None] / 10.0, rem_h[:, None] / 6.0, mass_rem, torch.full((b_val, 1), d / 12.0, device=DEVICE)], dim=1)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred_v = vnet(kde_2ch, sc)
            loss = F.mse_loss(pred_v, target_val.clamp(0.0, 1.0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    vnet.eval()
    return vnet


@torch.inference_mode()
def sample_conditional_particles(
    drift_pack: dict,
    rot_batch: torch.Tensor,
    meta_batch: torch.Tensor,
    delay: int,
    num_particles: int,
    error_km: float,
    kde_jitter_km: float,
    gen: torch.Generator,
):
    """Samples M conditional Lagrangian trajectories using feature-similarity kernel over <2012 residuals."""
    bsz = len(rot_batch)
    pred_h = predict_neural_drift(drift_pack, rot_batch, meta_batch, delay)
    x_q = rich_obs_features(rot_batch, meta_batch, delay)
    x_tr = drift_pack["train_features"][delay]
    cols = [12, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 34]
    fq, ft = x_q[:, cols], x_tr[:, cols]
    sd = ft.std(dim=0, keepdim=True).clamp(min=1e-4)
    w_col = torch.ones((1, len(cols)), device=DEVICE)
    w_col[0, 6] = 2.2  # drogue cloth match
    w_col[0, 7] = 1.6  # flow speed match
    df = torch.cdist((fq / sd) * w_col, (ft / sd) * w_col)
    sim_probs = torch.softmax(-0.5 * (df / 1.85) ** 2, dim=-1)
    pick = torch.multinomial(sim_probs, num_particles, replacement=True, generator=gen)

    res_pool = drift_pack["residuals"][delay]
    p_err = torch.randn(bsz, num_particles, 1, 2, device=DEVICE, generator=gen) * error_km
    if kde_jitter_km > 0.0:
        t_scale = torch.linspace(0.6, 1.35, HOURS + 1, device=DEVICE).view(1, 1, HOURS + 1, 1)
        jitter = torch.randn(bsz, num_particles, HOURS + 1, 2, device=DEVICE, generator=gen) * (kde_jitter_km * t_scale)
    else:
        jitter = 0.0
    part_h = pred_h[:, None, :, :] + res_pool[pick] + p_err + jitter
    return pred_h, part_h


@torch.inference_mode()
def run_gap_ladder_exact_error(
    drift_pack: dict,
    test_rot: torch.Tensor,
    test_meta: torch.Tensor,
    delay: int,
    wrong_trials: torch.Tensor,
    error_km: float,
    num_particles: int,
    kde_bw: float,
    discrete_erasure: bool,
    chunk_size: int,
    n_pf_seeds: int = 5,
):
    """
    Free-Curvature Multi-Step Sequential Rollout across M=192 (discrete) vs M=4,096 (KDE) vs M=32,768 (KDE).
    Because the searcher cannot observe hidden LKP realization wrong_trials during search, n_pf_seeds independent
    M-particle realizations per case are rolled out in large GPU chunks and paired across all 20 LKP error trials (39,860 episodes).
    """
    n_trials, n_cases, _ = wrong_trials.shape
    pf_runs = min(n_pf_seeds, n_trials)
    total_pf_eps = pf_runs * n_cases
    flat_case_idx = torch.arange(n_cases, device=DEVICE).repeat(pf_runs)

    dt_min = 10
    h_segs = 2
    sub_pts = 4
    sub_offsets = torch.linspace(2.0, float(dt_min), sub_pts, device=DEVICE)
    omegas = torch.linspace(-0.26, 0.34, 16, device=DEVICE)
    k_cand = len(omegas)
    max_step = SPEED / 60.0 - 1e-4

    minutes_all = torch.arange(HOURS * 60, device=DEVICE, dtype=torch.float32) / 60.0
    true_all_base = interp_track_gpu(test_rot, delay + minutes_all)  # [N_cases, 360, 2]

    trajs_pf = torch.zeros((pf_runs, n_cases, HOURS * 60, 2), device=DEVICE)
    swept_pf = torch.zeros((pf_runs, n_cases), device=DEVICE)

    for start_i in range(0, total_pf_eps, chunk_size):
        end_i = min(start_i + chunk_size, total_pf_eps)
        bsz = end_i - start_i
        c_idx = flat_case_idx[start_i:end_i]
        gen = torch.Generator(device=DEVICE).manual_seed(20000 + delay * 100 + start_i + num_particles)

        jitter = 0.0 if discrete_erasure else (kde_bw * 0.45)
        pred_h, part_h = sample_conditional_particles(
            drift_pack, test_rot[c_idx], test_meta[c_idx], delay, num_particles, error_km=error_km, kde_jitter_km=jitter, gen=gen
        )

        lo_m = minutes_all.long().clamp(max=HOURS - 1)
        fr_m = (minutes_all - lo_m.float()).view(1, -1, 1)
        c_min = pred_h[:, lo_m, :] + fr_m * (pred_h[:, lo_m + 1, :] - pred_h[:, lo_m, :])

        vessel = pred_h[:, 0, :].clone()
        heading = torch.zeros(bsz, device=DEVICE)
        weights = torch.full((bsz, num_particles), 1.0 / num_particles, device=DEVICE)
        traj = torch.zeros((bsz, HOURS * 60, 2), device=DEVICE)

        def interp_particles(m_vec: torch.Tensor) -> torch.Tensor:
            th = (m_vec / 60.0).clamp(0.0, float(HOURS))
            lo = th.long().clamp(max=HOURS - 1)
            fr = (th - lo.float()).view(1, -1, 1, 1)
            p0 = part_h[:, :, lo, :].permute(0, 2, 1, 3)
            p1 = part_h[:, :, lo + 1, :].permute(0, 2, 1, 3)
            return p0 + fr * (p1 - p0)

        n_steps = (HOURS * 60) // dt_min
        b_arange = torch.arange(bsz, device=DEVICE)

        for st in range(n_steps):
            m0 = st * dt_min
            n_look_segs = min(h_segs, n_steps - st)
            h_min = n_look_segs * dt_min

            taus = torch.arange(1, h_min + 1, device=DEVICE, dtype=torch.float32)
            psi = heading[:, None, None] + omegas[None, :, None] * taus[None, None, :]
            u_dir = torch.stack([psi.cos(), psi.sin()], dim=-1)

            v_cands = torch.zeros((bsz, k_cand, h_min, 2), device=DEVICE)
            v_prev = vessel[:, None, :].expand(bsz, k_cand, 2)
            for tau in range(h_min):
                dc = (c_min[:, m0 + tau, :] - (c_min[:, m0 + tau - 1, :] if (m0 + tau) > 0 else pred_h[:, 0, :]))[:, None, :]
                ug = u_dir[:, :, tau, :]
                bq = (dc * ug).sum(dim=-1)
                cq = (dc * dc).sum(dim=-1) - max_step * max_step
                ds = (-bq + (bq * bq - cq).clamp(min=0.0).sqrt()).clamp(min=0.0)
                v_nxt = v_prev + dc + ug * ds.unsqueeze(-1)
                dv = v_nxt - v_prev
                dn = dv.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                v_prev = v_prev + dv * torch.clamp(max_step / dn, max=1.0)
                v_cands[:, :, tau, :] = v_prev

            surv = torch.ones((bsz, k_cand, num_particles), device=DEVICE)
            for sg in range(n_look_segs):
                sub_idx = (sg * dt_min + sub_offsets.long() - 1).clamp(0, h_min - 1)
                v_sub = v_cands[:, :, sub_idx, :].permute(0, 2, 1, 3).reshape(bsz * sub_pts, k_cand, 2)
                p_sub = interp_particles(float(m0) + sg * dt_min + sub_offsets).reshape(bsz * sub_pts, num_particles, 2)
                d_min = torch.cdist(v_sub, p_sub, compute_mode="donot_use_mm_for_euclid_dist").view(bsz, sub_pts, k_cand, num_particles).amin(dim=1)
                ps = (d_min < (WIDTH * 0.5)).float() if discrete_erasure else gaussian_strip_prob(d_min, WIDTH * 0.5, kde_bw)
                surv = surv * (1.0 - ps)

            w_norm = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            p_end = interp_particles(torch.tensor([float(m0 + h_min - 1)], device=DEVICE)).squeeze(1)
            post_mean = (p_end * w_norm.unsqueeze(-1)).sum(dim=1, keepdim=True)
            dist_to_mean = (v_cands[:, :, -1, :] - post_mean).norm(dim=-1)
            gain = (weights[:, None, :] * (1.0 - surv)).sum(dim=-1) - 0.0008 * dist_to_mean
            best_k = gain.argmax(dim=-1)

            chosen = v_cands[b_arange, best_k, :dt_min, :]
            traj[:, m0 : m0 + dt_min, :] = chosen

            exec_times = float(m0) + torch.arange(1, dt_min + 1, device=DEVICE, dtype=torch.float32)
            v_exec = chosen.reshape(bsz * dt_min, 1, 2)
            p_exec = interp_particles(exec_times).reshape(bsz * dt_min, num_particles, 2)
            d_exec = torch.cdist(v_exec, p_exec, compute_mode="donot_use_mm_for_euclid_dist").view(bsz, dt_min, num_particles).amin(dim=1)
            ps_exec = (d_exec < (WIDTH * 0.5)).float() if discrete_erasure else gaussian_strip_prob(d_exec, WIDTH * 0.5, kde_bw)
            weights = weights * (1.0 - ps_exec)
            vessel = chosen[:, -1, :]
            heading = heading + omegas[best_k] * float(dt_min)

        trajs_pf.view(total_pf_eps, HOURS * 60, 2)[start_i:end_i] = traj
        swept_pf.view(total_pf_eps)[start_i:end_i] = 1.0 - weights.sum(dim=1)

    # Evaluate all 20 Monte Carlo LKP error trials (39,860 episodes) paired across the pf_runs realizations!
    trial_hits = []
    trial_swept = []
    for t_i in range(n_trials):
        pf_i = t_i % pf_runs
        diff = wrong_trials[t_i, :, None, :] + trajs_pf[pf_i] - true_all_base
        h_i = (diff.norm(dim=-1) < (WIDTH * 0.5)).any(dim=1).float().mean().item()
        trial_hits.append(h_i)
        trial_swept.append(swept_pf[pf_i].mean().item())

    hit_mean = float(np.mean(trial_hits))
    hit_se = float(np.std(trial_hits, ddof=1) / math.sqrt(n_trials)) if n_trials > 1 else 0.0
    swept_mean = float(np.mean(trial_swept))
    return hit_mean, hit_se, swept_mean, (swept_mean - hit_mean)


@torch.inference_mode()
def eval_method_d_macro_kde_rollout(
    drift_pack: dict,
    vnet: KDEValueCNN,
    test_rot: torch.Tensor,
    test_meta: torch.Tensor,
    delay: int,
    wrong_trials: torch.Tensor,
    error_km: float,
    num_particles: int,
    kde_bw: float,
    chunk_size: int,
    n_pf_seeds: int = 5,
):
    """
    Method D: 32,768-Particle Continuous KDE Multi-Step Lagrangian Macro-Action Rollout
    with 64x64 Multi-Scale Continuous Gaussian KDE Field & CNN Terminal Value Evaluation.
    Uses non-overlapping pitches >= 0.96*WIDTH and 3-segment (45-min) multi-step rollout!
    """
    n_trials, n_cases, _ = wrong_trials.shape
    pf_runs = min(n_pf_seeds, n_trials)
    total_pf_eps = pf_runs * n_cases
    flat_case_idx = torch.arange(n_cases, device=DEVICE).repeat(pf_runs)

    dt_min = 15   # 24 Bayesian decision epochs x 15 min = 360 min
    h_segs = 3    # 3 x 15 = 45 min multi-step rollout + 64x64 KDE CNN terminal value tail!
    sub_pts = 4
    sub_offsets = torch.linspace(2.5, float(dt_min), sub_pts, device=DEVICE)

    # Non-self-overlapping radial pitches (>= 0.95 km prevents inner-ring over-tightening at 6h/12h!) x Lagrangian expansion rates
    pitches = torch.tensor([0.95, 1.00, 1.05, 1.11, 1.18, 1.26], device=DEVICE)
    alphas = torch.tensor([0.04, 0.09, 0.14, 0.20], device=DEVICE)
    grid_pa = torch.cartesian_prod(pitches, alphas)  # [24, 2]
    k_cand = len(grid_pa)
    pitch_k = grid_pa[:, 0].view(1, k_cand)
    alpha_k = grid_pa[:, 1].view(1, k_cand)
    max_step = SPEED / 60.0 - 1e-4

    minutes_all = torch.arange(HOURS * 60, device=DEVICE, dtype=torch.float32) / 60.0
    true_all_base = interp_track_gpu(test_rot, delay + minutes_all)

    trajs_pf = torch.zeros((pf_runs, n_cases, HOURS * 60, 2), device=DEVICE)
    swept_pf = torch.zeros((pf_runs, n_cases), device=DEVICE)

    for start_i in range(0, total_pf_eps, chunk_size):
        end_i = min(start_i + chunk_size, total_pf_eps)
        bsz = end_i - start_i
        c_idx = flat_case_idx[start_i:end_i]
        gen = torch.Generator(device=DEVICE).manual_seed(50000 + delay * 100 + start_i)

        pred_h, part_h = sample_conditional_particles(
            drift_pack, test_rot[c_idx], test_meta[c_idx], delay, num_particles, error_km=error_km, kde_jitter_km=kde_bw * 0.4, gen=gen
        )

        # Principal anisotropic dispersion axes from 32,768-particle covariance
        p0_rel = part_h[:, :, 3, :] - pred_h[:, 3:4, :]
        cov_xx = (p0_rel[..., 0] ** 2).mean(dim=1)
        cov_yy = (p0_rel[..., 1] ** 2).mean(dim=1)
        cov_xy = (p0_rel[..., 0] * p0_rel[..., 1]).mean(dim=1)
        ang_p = 0.5 * torch.atan2(2.0 * cov_xy, (cov_xx - cov_yy).clamp(min=1e-4))
        eig_diff = ((cov_xx - cov_yy) ** 2 + 4.0 * cov_xy ** 2).sqrt()
        l1 = 0.5 * (cov_xx + cov_yy + eig_diff).clamp(min=0.2)
        l2 = 0.5 * (cov_xx + cov_yy - eig_diff).clamp(min=0.2)
        rx = (l1 / l2).pow(0.25).clamp(0.88, 1.18).unsqueeze(1)
        ry = 1.0 / rx
        ca, sa = ang_p.cos().unsqueeze(1), ang_p.sin().unsqueeze(1)

        lo_m = minutes_all.long().clamp(max=HOURS - 1)
        fr_m = (minutes_all - lo_m.float()).view(1, -1, 1)
        c_min = pred_h[:, lo_m, :] + fr_m * (pred_h[:, lo_m + 1, :] - pred_h[:, lo_m, :])

        th_cur = torch.zeros((bsz, 1), device=DEVICE)
        r_cur = torch.full((bsz, 1), 0.24, device=DEVICE)
        sc_cur = torch.ones((bsz, 1), device=DEVICE)

        vessel = c_min[:, 0, :] + torch.cat([r_cur * rx * ca, r_cur * rx * sa], dim=-1)
        weights = torch.full((bsz, num_particles), 1.0 / num_particles, device=DEVICE)
        traj = torch.zeros((bsz, HOURS * 60, 2), device=DEVICE)

        def interp_particles(m_vec: torch.Tensor) -> torch.Tensor:
            th = (m_vec / 60.0).clamp(0.0, float(HOURS))
            lo = th.long().clamp(max=HOURS - 1)
            fr = (th - lo.float()).view(1, -1, 1, 1)
            p0 = part_h[:, :, lo, :].permute(0, 2, 1, 3)
            p1 = part_h[:, :, lo + 1, :].permute(0, 2, 1, 3)
            return p0 + fr * (p1 - p0)

        n_steps = (HOURS * 60) // dt_min
        b_arange = torch.arange(bsz, device=DEVICE)

        for st in range(n_steps):
            m0 = st * dt_min
            n_look_segs = min(h_segs, n_steps - st)
            h_min = n_look_segs * dt_min

            th_k = th_cur.expand(bsz, k_cand).clone()
            r_k = r_cur.expand(bsz, k_cand).clone()
            sc_k = sc_cur.expand(bsz, k_cand).clone()
            v_prev = vessel[:, None, :].expand(bsz, k_cand, 2).clone()
            v_cands = torch.zeros((bsz, k_cand, h_min, 2), device=DEVICE)

            kp = pitch_k / (2.0 * math.pi)
            for tau in range(h_min):
                sc_k = sc_k + alpha_k / 60.0
                ct, st_sin = th_k.cos(), th_k.sin()
                x0, y0 = r_k * rx * ct, r_k * ry * st_sin
                dx0 = kp * rx * ct - r_k * rx * st_sin
                dy0 = kp * ry * st_sin + r_k * ry * ct
                ux = x0 * ca - y0 * sa
                uy = x0 * sa + y0 * ca
                dux = dx0 * ca - dy0 * sa
                duy = dx0 * sa + dy0 * ca
                u_vec = torch.stack([ux, uy], dim=-1)
                g_vec = sc_k.unsqueeze(-1) * torch.stack([dux, duy], dim=-1)

                cm = c_min[:, m0 + tau, :][:, None, :]
                d0 = cm + sc_k.unsqueeze(-1) * u_vec - v_prev
                gg = (g_vec * g_vec).sum(dim=-1) + 1e-6
                dg = (d0 * g_vec).sum(dim=-1)
                ddc = (d0 * d0).sum(dim=-1) - max_step * max_step
                disc = (dg * dg - gg * ddc).clamp(min=1e-8)
                dth = ((-dg + disc.sqrt()) / gg).clamp(0.0, 1.15)
                th_k = th_k + dth
                r_k = r_k + kp * dth

                ct2, st2 = th_k.cos(), th_k.sin()
                ux2 = (r_k * rx * ct2) * ca - (r_k * ry * st2) * sa
                uy2 = (r_k * rx * ct2) * sa + (r_k * ry * st2) * ca
                v_cand = cm + sc_k.unsqueeze(-1) * torch.stack([ux2, uy2], dim=-1)
                dv = v_cand - v_prev
                dn = (dv * dv).sum(dim=-1, keepdim=True).clamp(min=1e-10).sqrt()
                v_prev = v_prev + dv * torch.clamp(max_step / dn, max=1.0)
                v_cands[:, :, tau, :] = v_prev

                if tau == dt_min - 1:
                    th_dt = th_k.clone()
                    r_dt = r_k.clone()
                    sc_dt = sc_k.clone()

            surv = torch.ones((bsz, k_cand, num_particles), device=DEVICE)
            bw_strip = min(kde_bw, 0.24)
            for sg in range(n_look_segs):
                sub_idx = (sg * dt_min + sub_offsets.long() - 1).clamp(0, h_min - 1)
                v_sub = v_cands[:, :, sub_idx, :].permute(0, 2, 1, 3).reshape(bsz * sub_pts, k_cand, 2)
                p_sub = interp_particles(float(m0) + sg * dt_min + sub_offsets).reshape(bsz * sub_pts, num_particles, 2)
                d_min = torch.cdist(v_sub, p_sub, compute_mode="donot_use_mm_for_euclid_dist").view(bsz, sub_pts, k_cand, num_particles).amin(dim=1)
                ps = gaussian_strip_prob(d_min, WIDTH * 0.5, bw_strip)
                surv = surv * (1.0 - ps)

            imm_gain = (weights[:, None, :] * (1.0 - surv)).sum(dim=-1)

            # 64x64 Multi-Scale Continuous KDE CNN Value Tail for top-6 candidates!
            rem_after = float(HOURS * 60 - (m0 + h_min)) / 60.0
            if rem_after > 0.25:
                top_n = 6
                top_idx = imm_gain.topk(top_n, dim=1).indices
                p_term = interp_particles(torch.tensor([float(m0 + h_min - 1)], device=DEVICE)).squeeze(1)
                c_term = c_min[:, m0 + h_min - 1, :]
                kde_wide = build_64x64_continuous_kde_map(c_term, p_term, weights, extent_km=28.0)

                v_bonus = torch.zeros((bsz, k_cand), device=DEVICE)
                for rank_j in range(top_n):
                    kj = top_idx[:, rank_j]
                    v_term = v_cands[b_arange, kj, -1, :]
                    w_term = weights * surv[b_arange, kj, :]
                    kde_fine = build_64x64_continuous_kde_map(v_term, p_term, w_term, extent_km=12.0)
                    kde_2ch = torch.cat([kde_fine, kde_wide], dim=1)
                    rv_term = (v_term - c_term).norm(dim=-1, keepdim=True)
                    sc_feat = torch.cat(
                        [
                            (v_term - c_term) / 10.0,
                            rv_term / 10.0,
                            torch.full((bsz, 1), rem_after / 6.0, device=DEVICE),
                            w_term.sum(dim=1, keepdim=True),
                            torch.full((bsz, 1), delay / 12.0, device=DEVICE),
                        ],
                        dim=1,
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vj = vnet(kde_2ch, sc_feat).float()
                    v_bonus[b_arange, kj] = 0.06 * vj
                total_score = imm_gain + v_bonus
                best_k = top_idx[b_arange, total_score.gather(1, top_idx).argmax(dim=1)]
            else:
                best_k = imm_gain.argmax(dim=-1)

            chosen = v_cands[b_arange, best_k, :dt_min, :]
            traj[:, m0 : m0 + dt_min, :] = chosen

            exec_times = float(m0) + torch.arange(1, dt_min + 1, device=DEVICE, dtype=torch.float32)
            v_exec = chosen.reshape(bsz * dt_min, 1, 2)
            p_exec = interp_particles(exec_times).reshape(bsz * dt_min, num_particles, 2)
            d_exec = torch.cdist(v_exec, p_exec, compute_mode="donot_use_mm_for_euclid_dist").view(bsz, dt_min, num_particles).amin(dim=1)
            weights = weights * (1.0 - gaussian_strip_prob(d_exec, WIDTH * 0.5, bw_strip))

            vessel = chosen[:, -1, :]
            th_cur = th_dt[b_arange, best_k].unsqueeze(1)
            r_cur = r_dt[b_arange, best_k].unsqueeze(1)
            sc_cur = sc_dt[b_arange, best_k].unsqueeze(1)

        max_spd = (traj.diff(dim=1).norm(dim=-1).max() * 60.0).item()
        assert max_spd <= SPEED + 1e-2, f"Speed violation in Method D: {max_spd}"
        trajs_pf.view(total_pf_eps, HOURS * 60, 2)[start_i:end_i] = traj
        swept_pf.view(total_pf_eps)[start_i:end_i] = 1.0 - weights.sum(dim=1)

    trial_hits = []
    trial_swept = []
    for t_i in range(n_trials):
        pf_i = t_i % pf_runs
        diff = wrong_trials[t_i, :, None, :] + trajs_pf[pf_i] - true_all_base
        h_i = (diff.norm(dim=-1) < (WIDTH * 0.5)).any(dim=1).float().mean().item()
        trial_hits.append(h_i)
        trial_swept.append(swept_pf[pf_i].mean().item())

    hit_mean = float(np.mean(trial_hits))
    hit_se = float(np.std(trial_hits, ddof=1) / math.sqrt(n_trials)) if n_trials > 1 else 0.0
    swept_mean = float(np.mean(trial_swept))
    return hit_mean, hit_se, swept_mean, (swept_mean - hit_mean)


# ---------------------------------------------------------------------------
# 6. Experiment 2: Physics-Gated Drogue-Leeway Neural Assimilation (<2012 -> >=2012)
# ---------------------------------------------------------------------------

def extract_buoy_pairs(raw, split_mask, max_dist_km: float = 20.0):
    """Extracts co-located buoy pairs (|t_A - t_B| <= 1 hour, distance < max_dist_km) strictly within split_mask."""
    idx = np.flatnonzero(split_mask)
    w0 = raw["when"][idx].astype("datetime64[h]").astype(np.int64)
    lat0, lon0 = raw["lat"][idx], raw["lon"][idx]
    track = raw["track"][idx]
    cloth = raw["cloth"][idx]
    buoy = raw["buoy"][idx]

    ks = np.arange(6, 13, dtype=np.int64)
    abs_h = (w0[:, None] + (ks[None, :] - 6)).reshape(-1)
    ci = np.repeat(np.arange(len(idx)), len(ks))
    ki = np.tile(ks, len(idx))

    lat_k = lat0[ci] + track[ci, ki, 1] / 111.2
    lon_k = lon0[ci] + track[ci, ki, 0] / (111.2 * np.cos(np.radians(lat0[ci])))

    records = []
    for u in np.unique(abs_h):
        ma = np.flatnonzero(abs_h == u)
        mb = np.flatnonzero(np.abs(abs_h - u) <= 1)
        if len(ma) == 0 or len(mb) < 2:
            continue
        mlat = lat_k[ma].mean()
        cos_lat = np.cos(np.radians(mlat))
        sa = np.c_[lon_k[ma] * cos_lat, lat_k[ma]] * 111.2
        sb = np.c_[lon_k[mb] * cos_lat, lat_k[mb]] * 111.2
        dist_mat = np.hypot(*(sa[:, None] - sb[None, :]).transpose(2, 0, 1))

        buoy_mb = buoy[ci[mb]]
        uniq_b = np.unique(buoy_mb)
        for ia, a in enumerate(ma):
            ba_id = buoy[ci[a]]
            for b_id in uniq_b:
                if b_id == ba_id:
                    continue
                cand = np.flatnonzero(buoy_mb == b_id)
                best_loc = cand[np.argmin(dist_mat[ia, cand])]
                d_km = float(dist_mat[ia, best_loc])
                if 0.0 < d_km < max_dist_km:
                    b = mb[best_loc]
                    ca_i, ka_i = ci[a], ki[a]
                    cb_i, kb_i = ci[b], ki[b]
                    dr0 = sb[best_loc] - sa[ia]
                    dt0 = float(abs_h[b] - abs_h[a])
                    past_a = track[ca_i, ka_i - 6 : ka_i + 1] - track[ca_i, ka_i : ka_i + 1]
                    past_b = track[cb_i, kb_i - 6 : kb_i + 1] - track[cb_i, kb_i : kb_i + 1]
                    fut_a = track[ca_i, ka_i : ka_i + 19] - track[ca_i, ka_i : ka_i + 1]
                    fut_b = track[cb_i, kb_i : kb_i + 19] - track[cb_i, kb_i : kb_i + 1]
                    doy = float((raw["when"][idx[ca_i]].astype("datetime64[D]") - raw["when"][idx[ca_i]].astype("datetime64[Y]")).astype(int))
                    records.append((d_km, float(cloth[ca_i]), float(cloth[cb_i]), dt0, dr0, past_a, past_b, fut_a, fut_b, float(lat_k[a]), float(lon_k[a]), doy, int(ba_id), int(b_id)))

    return {
        "dist": torch.tensor([r[0] for r in records], dtype=torch.float32, device=DEVICE),
        "cloth_a": torch.tensor([r[1] for r in records], dtype=torch.float32, device=DEVICE),
        "cloth_b": torch.tensor([r[2] for r in records], dtype=torch.float32, device=DEVICE),
        "dt0": torch.tensor([r[3] for r in records], dtype=torch.float32, device=DEVICE),
        "dr0": torch.tensor(np.array([r[4] for r in records]), dtype=torch.float32, device=DEVICE),
        "past_a": torch.tensor(np.array([r[5] for r in records]), dtype=torch.float32, device=DEVICE),
        "past_b": torch.tensor(np.array([r[6] for r in records]), dtype=torch.float32, device=DEVICE),
        "fut_a": torch.tensor(np.array([r[7] for r in records]), dtype=torch.float32, device=DEVICE),
        "fut_b": torch.tensor(np.array([r[8] for r in records]), dtype=torch.float32, device=DEVICE),
        "lat": torch.tensor([r[9] for r in records], dtype=torch.float32, device=DEVICE),
        "lon": torch.tensor([r[10] for r in records], dtype=torch.float32, device=DEVICE),
        "doy": torch.tensor([r[11] for r in records], dtype=torch.float32, device=DEVICE),
        "buoy_a": np.array([r[12] for r in records], dtype=np.int64),
        "buoy_b": np.array([r[13] for r in records], dtype=np.int64),
        "count": len(records),
    }


def build_equivariant_pair_features(pairs: dict, tau_h: int):
    """
    Constructs strictly causal rotation-equivariant features + physical boundary gate g_phys at horizon tau_h in [1..18].
    Physical gate enforces residual -> 0 as (dist -> 0, |dt0| -> 0, |cloth_a - cloth_b| -> 0) for co-located identical buoys,
    while allowing full drogue-leeway transfer when cloth_a != cloth_b or spatial shear when dist > 3 km!
    """
    db_tau = pairs["fut_b"][:, tau_h, :]
    vb_prior = -pairs["past_b"][:, 0, :] / 6.0
    va_prior = -pairs["past_a"][:, 0, :] / 6.0

    ref_vec = torch.where(db_tau.norm(dim=-1, keepdim=True) > 0.25, db_tau, vb_prior)
    ref_spd = ref_vec.norm(dim=-1, keepdim=True).clamp(min=1e-5)
    ux = ref_vec / ref_spd
    uy = torch.stack([-ux[:, 1], ux[:, 0]], dim=-1)
    rot_m = torch.stack([ux, uy], dim=1)

    def rot_v(v):
        return torch.bmm(rot_m, v.unsqueeze(-1)).squeeze(-1)

    db_r = rot_v(db_tau)
    db_mid = rot_v(pairs["fut_b"][:, max(1, tau_h // 2), :])
    va_r = rot_v(va_prior)
    vb_r = rot_v(vb_prior)
    dv_prior = va_r - vb_r
    dr0_r = rot_v(pairs["dr0"])

    ca = pairs["cloth_a"].unsqueeze(1)
    cb = pairs["cloth_b"].unsqueeze(1)
    c_diff = ca - cb
    c_abs = c_diff.abs()
    c_same = (ca == cb).float()
    d_km = pairs["dist"].unsqueeze(1)
    dist_n = d_km / 10.0
    dt_n = pairs["dt0"].unsqueeze(1)
    tau_n = torch.full_like(dist_n, float(tau_h) / 12.0)

    # Exact physical boundary gate: vanishes for co-located simultaneous same-drogue buoys, active for diff-drogue or >3km shear!
    same_gate = (d_km * d_km + 0.35 * dt_n.abs()) / (d_km * d_km + 16.0)
    diff_gate = 1.0 / (1.0 + 0.06 * float(max(0, tau_h - 4)))
    g_phys = c_abs * diff_gate + (1.0 - c_abs) * same_gate

    lat_n = (pairs["lat"].unsqueeze(1) - 35.5) / 2.0
    lon_n = (pairs["lon"].unsqueeze(1) - 128.5) / 2.5
    ang_doy = 2.0 * math.pi * pairs["doy"].unsqueeze(1) / 365.25
    db_mag = db_tau.norm(dim=-1, keepdim=True) / 15.0

    feats = torch.cat(
        [
            db_r / 15.0,
            db_mid / 15.0,
            va_r,
            vb_r,
            dv_prior,
            dv_prior * float(tau_h) / 12.0,
            dr0_r / 10.0,
            dist_n,
            dt_n,
            tau_n,
            ca,
            cb,
            c_diff,
            c_same,
            c_diff * db_mag,
            c_diff * va_r.norm(dim=-1, keepdim=True),
            dist_n * db_mag,
            lat_n,
            lon_n,
            ang_doy.sin(),
            ang_doy.cos(),
        ],
        dim=1,
    )
    da_tau = pairs["fut_a"][:, tau_h, :]
    target_res_rot = rot_v(da_tau - db_tau)
    return feats, g_phys, rot_m, db_tau, da_tau, target_res_rot


def run_experiment_2(raw, is_train, is_test, sq_gpu: torch.Tensor, smoke: bool = False):
    """Experiment 2: Physics-Gated Drogue vs Undrogued Leeway Assimilation (<2012 train -> >=2012 unseen test)."""
    tr_pairs = extract_buoy_pairs(raw, is_train, max_dist_km=18.0)
    te_pairs = extract_buoy_pairs(raw, is_test, max_dist_km=10.0)

    tr_buoys = set(tr_pairs["buoy_a"].tolist()) | set(tr_pairs["buoy_b"].tolist())
    te_buoys = set(te_pairs["buoy_a"].tolist()) | set(te_pairs["buoy_b"].tolist())
    assert len(tr_buoys & te_buoys) == 0, "Buoy leakage in Experiment 2!"

    x_list, g_list, y_list, w_list = [], [], [], []
    for tau in range(1, 19):
        f_tau, g_tau, _, _, _, y_res = build_equivariant_pair_features(tr_pairs, tau)
        is_near = (tr_pairs["dist"] < 10.0).float()
        is_diff = (tr_pairs["cloth_a"] != tr_pairs["cloth_b"]).float()
        sw = (1.0 + 1.2 * is_near) * (1.0 + 1.2 * is_diff)
        x_list.append(f_tau)
        g_list.append(g_tau)
        y_list.append(y_res)
        w_list.append(sw)

    x_tr = torch.cat(x_list, dim=0)
    g_tr = torch.cat(g_list, dim=0)
    y_tr = torch.cat(y_list, dim=0)
    w_tr = torch.cat(w_list, dim=0)
    mu_f = x_tr.mean(dim=0, keepdim=True)
    sd_f = x_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
    xn_tr = (x_tr - mu_f) / sd_f

    ens_size = 16
    in_dim = xn_tr.shape[1]
    net = BatchedResidualMLP(ens_size=ens_size, in_dim=in_dim, hidden_dim=256, out_dim=2, seed=404).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=4e-2)
    steps = 120 if smoke else 650
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    uniq_tr_b = np.unique(tr_pairs["buoy_a"])
    rng_np = np.random.default_rng(2026)
    member_valid_idx = []
    for _ in range(ens_size):
        keep_b = rng_np.choice(uniq_tr_b, size=max(4, int(0.76 * len(uniq_tr_b))), replace=False)
        mask_all = np.tile(np.isin(tr_pairs["buoy_a"], keep_b), 18)
        member_valid_idx.append(torch.tensor(np.flatnonzero(mask_all), dtype=torch.long, device=DEVICE))

    gen = torch.Generator(device=DEVICE).manual_seed(808)
    batch_sz = min(4096, min(len(ix) for ix in member_valid_idx))
    net.train()
    for _ in range(steps):
        idx_batch = torch.stack(
            [ix[torch.randint(0, len(ix), (batch_sz,), device=DEVICE, generator=gen)] for ix in member_valid_idx],
            dim=0,
        )
        xb = xn_tr[idx_batch]
        gb = g_tr[idx_batch]
        yb = y_tr[idx_batch]
        wb = w_tr[idx_batch].unsqueeze(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = gb * net(xb, drop_p=0.22)
            loss = (F.smooth_l1_loss(pred, yb, beta=0.6, reduction="none") * wb).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

    net.eval()

    n_te = te_pairs["count"]
    pred_assim_h = torch.zeros((n_te, 19, 2), device=DEVICE)
    with torch.inference_mode():
        for tau in range(1, 19):
            f_te, g_te, rot_m, db_tau, _, _ = build_equivariant_pair_features(te_pairs, tau)
            fn_te = ((f_te - mu_f) / sd_f).unsqueeze(0).expand(ens_size, -1, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res_rot = g_te * net(fn_te).float().median(dim=0).values
            res_world = torch.bmm(rot_m.transpose(1, 2), res_rot.unsqueeze(-1)).squeeze(-1)
            pred_assim_h[:, tau, :] = db_tau + res_world

    va_prior = -te_pairs["past_a"][:, 0, :] / 6.0
    minutes = torch.arange(HOURS * 60, device=DEVICE, dtype=torch.float32) / 60.0
    n_mc = 4 if smoke else 20
    gen_mc = torch.Generator(device=DEVICE).manual_seed(777)
    wrong_te = torch.randn(n_mc, n_te, 2, device=DEVICE, generator=gen_mc) * 1.0

    def build_speed_clamped_vessel(centre_19h: torch.Tensor, start_h: int, use_spiral: bool = False):
        t_m = float(start_h) + minutes
        lo = t_m.long().clamp(max=17)
        fr = (t_m - lo.float()).view(1, -1, 1)
        c_min = centre_19h[:, lo, :] + fr * (centre_19h[:, lo + 1, :] - centre_19h[:, lo, :])
        if not use_spiral:
            traj = c_min + sq_gpu[None, :, :]
            seg = traj.diff(dim=1).norm(dim=-1).clamp(min=1e-6)
            cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(dim=1)], dim=1)
            target_s = torch.minimum((minutes * SPEED)[None, :], cum[:, -1:])
            idx = torch.searchsorted(cum.contiguous(), target_s.contiguous(), right=True).clamp(1, traj.shape[1] - 1)
            s0, s1 = cum.gather(1, idx - 1), cum.gather(1, idx)
            al = ((target_s - s0) / (s1 - s0).clamp(min=1e-6)).clamp(0.0, 1.0)[..., None]
            p0 = traj.gather(1, (idx - 1)[..., None].expand(-1, -1, 2))
            p1 = traj.gather(1, idx[..., None].expand(-1, -1, 2))
            return p0 + al * (p1 - p0)
        c_sub = centre_19h[:, start_h : start_h + HOURS + 1, :]
        raw_z = torch.zeros((len(centre_19h), 10), device=DEVICE)
        raw_z[:, 8] = -0.8
        return differentiable_lagrangian_trajectory(c_sub, raw_z, dt_min=1)

    results_exp2 = {"train_pairs_total": int(tr_pairs["count"]), "test_pairs_total": int(n_te), "buoy_overlap": 0, "subsets": {}}
    same_mask = te_pairs["cloth_a"] == te_pairs["cloth_b"]
    diff_mask = ~same_mask

    for band_name, (d_lo, d_hi) in [("0_3km", (0.0, 3.0)), ("3_10km", (3.0, 10.0)), ("0_10km_all", (0.0, 10.0))]:
        b_mask = (te_pairs["dist"] >= d_lo) & (te_pairs["dist"] < d_hi)
        for sub_name, s_mask in [("all", b_mask), ("same_drogue", b_mask & same_mask), ("diff_drogue", b_mask & diff_mask)]:
            cnt = int(s_mask.sum().item())
            if cnt == 0:
                continue
            u_pairs = len(
                set(
                    (min(int(a), int(b)), max(int(a), int(b)))
                    for a, b in zip(te_pairs["buoy_a"][s_mask.cpu().numpy()], te_pairs["buoy_b"][s_mask.cpu().numpy()])
                )
            )
            sub_dict = {"hourly_pairs": cnt, "unique_buoy_pairs": u_pairs, "delays": {}}

            for start_h in DELAYS:
                true_pos = te_pairs["fut_a"][s_mask, start_h, :]
                flow_pos = va_prior[s_mask] * float(start_h)
                copy_pos = te_pairs["fut_b"][s_mask, start_h, :]
                assim_pos = pred_assim_h[s_mask, start_h, :]

                err_flow = (true_pos - flow_pos).norm(dim=-1).median().item()
                err_copy = (true_pos - copy_pos).norm(dim=-1).median().item()
                err_assim = (true_pos - assim_pos).norm(dim=-1).median().item()

                t_m = float(start_h) + minutes
                lo = t_m.long().clamp(max=17)
                fr = (t_m - lo.float()).view(1, -1, 1)
                fa_sub = te_pairs["fut_a"][s_mask]
                true_min = fa_sub[:, lo, :] + fr * (fa_sub[:, lo + 1, :] - fa_sub[:, lo, :])

                v_copy_sq = build_speed_clamped_vessel(te_pairs["fut_b"][s_mask], start_h, use_spiral=False)
                v_assim_sq = build_speed_clamped_vessel(pred_assim_h[s_mask], start_h, use_spiral=False)
                v_assim_sp = build_speed_clamped_vessel(pred_assim_h[s_mask], start_h, use_spiral=True)

                w_sub = wrong_te[:, s_mask, :]
                hit_copy_sq = ((w_sub[:, :, None, :] + v_copy_sq[None] - true_min[None]).norm(dim=-1) < 0.5).any(dim=-1).float().mean().item()
                hit_assim_sq = ((w_sub[:, :, None, :] + v_assim_sq[None] - true_min[None]).norm(dim=-1) < 0.5).any(dim=-1).float().mean().item()
                hit_assim_sp = ((w_sub[:, :, None, :] + v_assim_sp[None] - true_min[None]).norm(dim=-1) < 0.5).any(dim=-1).float().mean().item()

                sub_dict["delays"][f"{start_h}h"] = {
                    "median_err_prior_flow_km": round(err_flow, 3),
                    "median_err_naive_copy_km": round(err_copy, 3),
                    "median_err_neural_assim_km": round(err_assim, 3),
                    "err_reduction_vs_copy_pct": round((1.0 - err_assim / max(err_copy, 1e-6)) * 100.0, 2),
                    "hit_6h_naive_copy_square": round(hit_copy_sq, 4),
                    "hit_6h_neural_assim_square": round(hit_assim_sq, 4),
                    "hit_6h_neural_assim_lagrangian": round(hit_assim_sp, 4),
                }
            results_exp2["subsets"][f"{band_name}__{sub_name}"] = sub_dict

    return results_exp2


# ---------------------------------------------------------------------------
# 7. Experiment 3: Altitude-Aware Drone Imperfect Detection Pd(h) < 1 Re-Search
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_experiment_3_drone_bayesian(
    drift_pack: dict,
    test_rot: torch.Tensor,
    test_meta: torch.Tensor,
    bw_map: dict,
    error_km: float = 1.0,
    num_particles: int = 16384,
    n_trials: int = 20,
    chunk_size: int = 800,
    n_pf_seeds: int = 4,
):
    """
    Experiment 3: Altitude-Aware Aerial Drone SAR under Imperfect Sensor Detection Pd(h) < 1.
      - High Altitude 60m: swath width W = 2.0 km (half_w = 1.0 km), single-pass Pd = 0.35
      - Low  Altitude 20m: swath width W = 0.7 km (half_w = 0.35 km), single-pass Pd = 0.74
    Uses fine KDE strip resolution (0.14 km << 0.35 km) so localized high-density peaks trigger 20m pinpointing
    while flattened posteriors automatically transition to 60m broad-swath Bayesian re-sweeping!
    """
    alt_configs = {
        60: {"width": 2.0, "half_w": 1.0, "pd": 0.35},
        20: {"width": 0.7, "half_w": 0.35, "pd": 0.74},
    }
    n_cases = len(test_rot)
    gen_w = torch.Generator(device=DEVICE).manual_seed(4242)
    wrong_trials = torch.randn(n_trials, n_cases, 2, device=DEVICE, generator=gen_w) * error_km

    pf_runs = min(n_pf_seeds, n_trials)
    total_pf_eps = pf_runs * n_cases
    flat_case_idx = torch.arange(n_cases, device=DEVICE).repeat(pf_runs)

    dt_min = 12
    n_steps = (HOURS * 60) // dt_min
    sub_pts = 4
    sub_offsets = torch.linspace(2.0, float(dt_min), sub_pts, device=DEVICE)
    max_step = SPEED / 60.0 - 1e-4
    strip_res = 0.14  # sharp sensor strip kernel (<< 0.35 km half-width of 20m mode!)

    omegas_base = torch.tensor([-0.32, -0.20, -0.11, -0.05, 0.0, 0.05, 0.11, 0.20, 0.32, 0.45], device=DEVICE)
    k_turn = len(omegas_base)
    k_per_alt = k_turn + 6
    minutes_all = torch.arange(HOURS * 60, device=DEVICE, dtype=torch.float32) / 60.0

    policies = [
        ("naive_pd1_60m", [60], True),
        ("naive_pd1_20m", [20], True),
        ("bayesian_fixed_60m", [60], False),
        ("bayesian_fixed_20m", [20], False),
        ("bayesian_auto_switch_60m_20m", [60, 20], False),
    ]

    exp3_out = {}
    for delay in DELAYS:
        true_all_base = interp_track_gpu(test_rot, delay + minutes_all)
        kde_bw = bw_map[delay]
        exp3_out[f"{delay}h"] = {}

        for pol_name, allowed_alts, assume_pd_one in policies:
            trajs_pf = torch.zeros((pf_runs, n_cases, HOURS * 60, 2), device=DEVICE)
            alts_pf = torch.zeros((pf_runs, n_cases, n_steps), dtype=torch.long, device=DEVICE)

            for start_i in range(0, total_pf_eps, chunk_size):
                end_i = min(start_i + chunk_size, total_pf_eps)
                bsz = end_i - start_i
                c_idx = flat_case_idx[start_i:end_i]
                gen = torch.Generator(device=DEVICE).manual_seed(90000 + delay * 1000 + start_i)

                # Use sharp particle cloud (minimal extra jitter) so true concentrated peaks at 3h are faithfully resolved
                pred_h, part_h = sample_conditional_particles(
                    drift_pack, test_rot[c_idx], test_meta[c_idx], delay, num_particles, error_km=error_km, kde_jitter_km=0.10, gen=gen
                )

                lo_m = minutes_all.long().clamp(max=HOURS - 1)
                fr_m = (minutes_all - lo_m.float()).view(1, -1, 1)
                c_min = pred_h[:, lo_m, :] + fr_m * (pred_h[:, lo_m + 1, :] - pred_h[:, lo_m, :])

                vessel = pred_h[:, 0, :].clone()
                heading = torch.zeros(bsz, device=DEVICE)
                weights = torch.full((bsz, num_particles), 1.0 / num_particles, device=DEVICE)
                traj_chunk = torch.zeros((bsz, HOURS * 60, 2), device=DEVICE)
                alt_chunk = torch.zeros((bsz, n_steps), dtype=torch.long, device=DEVICE)

                def interp_particles(m_vec: torch.Tensor) -> torch.Tensor:
                    th = (m_vec / 60.0).clamp(0.0, float(HOURS))
                    lo = th.long().clamp(max=HOURS - 1)
                    fr = (th - lo.float()).view(1, -1, 1, 1)
                    p0 = part_h[:, :, lo, :].permute(0, 2, 1, 3)
                    p1 = part_h[:, :, lo + 1, :].permute(0, 2, 1, 3)
                    return p0 + fr * (p1 - p0)

                b_arange = torch.arange(bsz, device=DEVICE)
                taus = torch.arange(1, dt_min + 1, device=DEVICE, dtype=torch.float32)

                for st in range(n_steps):
                    m0 = st * dt_min
                    p_mid = interp_particles(torch.tensor([float(m0 + dt_min // 2)], device=DEVICE)).squeeze(1)
                    w_norm = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
                    post_mean = (p_mid * w_norm.unsqueeze(-1)).sum(dim=1)
                    kde_map = build_64x64_continuous_kde_map(post_mean, p_mid, weights, extent_km=16.0, sigma_pix=1.2).squeeze(1)
                    flat_peak = kde_map.view(bsz, -1).argmax(dim=1)
                    py_i = (flat_peak // 64).float()
                    px_i = (flat_peak % 64).float()
                    cell_km = 32.0 / 64.0
                    peak_xy = post_mean + torch.stack([-16.0 + (px_i + 0.5) * cell_km, -16.0 + (py_i + 0.5) * cell_km], dim=-1)

                    to_peak = peak_xy - vessel
                    ang_peak = torch.atan2(to_peak[:, 1], to_peak[:, 0])
                    home_offsets = torch.tensor([-0.55, -0.25, 0.0, 0.25, 0.55, 1.15], device=DEVICE)
                    target_headings = ang_peak[:, None] + home_offsets[None, :]
                    d_ang = torch.atan2(torch.sin(target_headings - heading[:, None]), torch.cos(target_headings - heading[:, None]))
                    omegas_home = (d_ang / float(dt_min)).clamp(-0.48, 0.48)
                    omegas_all = torch.cat([omegas_base[None, :].expand(bsz, k_turn), omegas_home], dim=1)

                    psi = heading[:, None, None] + omegas_all[:, :, None] * taus[None, None, :]
                    u_dir = torch.stack([psi.cos(), psi.sin()], dim=-1)
                    v_cands = torch.zeros((bsz, k_per_alt, dt_min, 2), device=DEVICE)
                    v_prev = vessel[:, None, :].expand(bsz, k_per_alt, 2)
                    for tau in range(dt_min):
                        dc = (c_min[:, m0 + tau, :] - (c_min[:, m0 + tau - 1, :] if (m0 + tau) > 0 else pred_h[:, 0, :]))[:, None, :]
                        ug = u_dir[:, :, tau, :]
                        bq = (dc * ug).sum(dim=-1)
                        cq = (dc * dc).sum(dim=-1) - max_step * max_step
                        ds = (-bq + (bq * bq - cq).clamp(min=0.0).sqrt()).clamp(min=0.0)
                        v_nxt = v_prev + dc + ug * ds.unsqueeze(-1)
                        dv = v_nxt - v_prev
                        dn = dv.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        v_prev = v_prev + dv * torch.clamp(max_step / dn, max=1.0)
                        v_cands[:, :, tau, :] = v_prev

                    sub_idx = (sub_offsets.long() - 1).clamp(0, dt_min - 1)
                    v_sub = v_cands[:, :, sub_idx, :].permute(0, 2, 1, 3).reshape(bsz * sub_pts, k_per_alt, 2)
                    p_sub = interp_particles(float(m0) + sub_offsets).reshape(bsz * sub_pts, num_particles, 2)
                    d_min = torch.cdist(v_sub, p_sub, compute_mode="donot_use_mm_for_euclid_dist").view(bsz, sub_pts, k_per_alt, num_particles).amin(dim=1)

                    best_gain = torch.full((bsz,), -1e9, device=DEVICE)
                    best_k = torch.zeros(bsz, dtype=torch.long, device=DEVICE)
                    best_alt = torch.full((bsz,), allowed_alts[0], dtype=torch.long, device=DEVICE)
                    dist_end_to_peak = (v_cands[:, :, -1, :] - peak_xy[:, None, :]).norm(dim=-1)

                    for alt_h in allowed_alts:
                        cfg = alt_configs[alt_h]
                        pd_plan = 1.0 if assume_pd_one else cfg["pd"]
                        ps_alt = pd_plan * gaussian_strip_prob(d_min, cfg["half_w"], strip_res)
                        gain_alt = (weights[:, None, :] * ps_alt).sum(dim=-1) - 0.0004 * dist_end_to_peak
                        val_a, idx_a = gain_alt.max(dim=1)
                        better = val_a > best_gain
                        best_gain = torch.where(better, val_a, best_gain)
                        best_k = torch.where(better, idx_a, best_k)
                        best_alt = torch.where(better, torch.full_like(best_alt, alt_h), best_alt)

                    chosen = v_cands[b_arange, best_k, :, :]
                    traj_chunk[:, m0 : m0 + dt_min, :] = chosen
                    alt_chunk[:, st] = best_alt

                    is_60 = best_alt == 60
                    hw_vec = torch.where(is_60, 1.0, 0.35)
                    pd_true_vec = torch.where(is_60, 0.35, 0.74)

                    exec_times = float(m0) + taus
                    v_exec = chosen.reshape(bsz * dt_min, 1, 2)
                    p_exec = interp_particles(exec_times).reshape(bsz * dt_min, num_particles, 2)
                    d_exec = torch.cdist(v_exec, p_exec, compute_mode="donot_use_mm_for_euclid_dist").view(bsz, dt_min, num_particles).amin(dim=1)

                    ps_60 = gaussian_strip_prob(d_exec, 1.0, strip_res)
                    ps_20 = gaussian_strip_prob(d_exec, 0.35, strip_res)
                    ps_geom = torch.where(is_60.unsqueeze(1), ps_60, ps_20)
                    if assume_pd_one:
                        hard_in = d_exec < hw_vec.unsqueeze(1)
                        weights = weights * (~hard_in).float() * (1.0 - ps_geom)
                    else:
                        weights = weights * (1.0 - pd_true_vec.unsqueeze(1) * ps_geom)

                    vessel = chosen[:, -1, :]
                    heading = heading + omegas_all[b_arange, best_k] * float(dt_min)

                trajs_pf.view(total_pf_eps, HOURS * 60, 2)[start_i:end_i] = traj_chunk
                alts_pf.view(total_pf_eps, n_steps)[start_i:end_i] = alt_chunk

            # Evaluate all 20 Monte Carlo LKP & stochastic Bernoulli pass trials across unseen >=2012 buoys!
            trial_exp_hits, trial_mc_hits, trial_passes = [], [], []
            gen_mc = torch.Generator(device=DEVICE).manual_seed(71000 + delay)
            for t_i in range(n_trials):
                pf_i = t_i % pf_runs
                tr_v = trajs_pf[pf_i]  # [N_cases, 360, 2]
                al_v = alts_pf[pf_i]   # [N_cases, 30]
                true_min = true_all_base - wrong_trials[t_i, :, None, :]

                true_surv = torch.ones(n_cases, device=DEVICE)
                prev_in = torch.zeros(n_cases, dtype=torch.bool, device=DEVICE)
                passes = torch.zeros(n_cases, device=DEVICE)
                for st in range(n_steps):
                    m0 = st * dt_min
                    is_60 = al_v[:, st] == 60
                    hw_vec = torch.where(is_60, 1.0, 0.35)
                    pd_vec = torch.where(is_60, 0.35, 0.74)
                    d_seg = (tr_v[:, m0 : m0 + dt_min, :] - true_min[:, m0 : m0 + dt_min, :]).norm(dim=-1)
                    in_now = (d_seg < hw_vec.unsqueeze(1)).any(dim=1)
                    in_start = d_seg[:, 0] < hw_vec
                    new_pass = in_now & (~(prev_in & in_start))
                    true_surv = torch.where(new_pass, true_surv * (1.0 - pd_vec), true_surv)
                    passes += new_pass.float()
                    prev_in = d_seg[:, -1] < hw_vec

                det_prob = 1.0 - true_surv
                mc_real = (torch.rand(n_cases, device=DEVICE, generator=gen_mc) < det_prob).float()
                trial_exp_hits.append(det_prob.mean().item())
                trial_mc_hits.append(mc_real.mean().item())
                trial_passes.append(passes.mean().item())

            alt60_ratio = (alts_pf == 60).float().mean().item()
            exp3_out[f"{delay}h"][pol_name] = {
                "expected_hit_rate": round(float(np.mean(trial_exp_hits)), 4),
                "expected_hit_se": round(float(np.std(trial_exp_hits, ddof=1) / math.sqrt(n_trials)) if n_trials > 1 else 0.0, 4),
                "mc_realized_hit_rate": round(float(np.mean(trial_mc_hits)), 4),
                "alt_60m_usage_ratio": round(alt60_ratio, 4),
                "alt_20m_usage_ratio": round(1.0 - alt60_ratio, 4),
                "mean_target_passes": round(float(np.mean(trial_passes)), 4),
            }

    return exp3_out


# ---------------------------------------------------------------------------
# 8. Main Benchmark Pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--data", type=str, default="cases.npz")
    args = parser.parse_args()

    out_dir = Path(os.environ["OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke = args.mode == "smoke"

    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_mib = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
    print(f"[Init] Mode={args.mode} | Device={gpu_name} ({total_vram_mib} MiB)", flush=True)

    raw, is_train, is_test, (tr_rot, tr_meta), (te_rot, te_meta), (sub_tr_rot, sub_tr_meta), (sub_va_rot, sub_va_meta), audit = load_and_split_dataset(Path(args.data))
    if smoke:
        te_rot = te_rot[:128]
        te_meta = te_meta[:128]

    sq_gpu = make_expanding_square_gpu()
    ridge_preds, _ = fit_ridge_baseline(tr_rot, tr_meta)

    print("[Stage 1] Cross-validating 2D KDE bandwidth (<2012 internal split) & training 16-member Neural Drift Ensemble...", flush=True)
    bw_map = cross_validate_kde_bandwidth(sub_tr_rot, sub_tr_meta, sub_va_rot, sub_va_meta, smoke=smoke)
    drift_pack = train_neural_drift_ensemble(tr_rot, tr_meta, steps=120 if smoke else 800, ens_size=16)
    print(f"  Selected <2012 CV KDE Bandwidths (km): {bw_map}", flush=True)

    n_trials = 2 if smoke else 20
    n_pf_small = 2 if smoke else 5
    n_pf_large = 1
    m_large = 4096 if smoke else 32768
    # Sized for ~14-18 GiB peak VRAM (rock-solid safe even on shared GPUs while saturating all 142 Ada SMs!)
    chunk_32k = 64 if smoke else 400
    chunk_4k = 128 if smoke else 1000

    exp1_results = {"kde_cv_bandwidth_km": bw_map, "regimes": {}}

    for err_km in (1.0, 2.0):
        r_key = f"error_{err_km:.1f}km"
        print(f"[Stage 2] Running Experiment 1 ({r_key}, trials={n_trials}, episodes/delay={n_trials * len(te_rot):,}, M_max={m_large:,})...", flush=True)
        policy_c = train_method_c_policy(drift_pack, tr_rot, tr_meta, error_km=err_km, steps=50 if smoke else 200, smoke=smoke)
        vnet = train_kde_value_net(drift_pack, tr_rot, tr_meta, bw_map, error_km=err_km, steps=40 if smoke else 200, smoke=smoke)

        gen_eval = torch.Generator(device=DEVICE).manual_seed(42)
        wrong_trials = torch.randn(n_trials, len(te_rot), 2, device=DEVICE, generator=gen_eval) * err_km

        regime_dict = {"n_trials": n_trials, "episodes_per_delay": int(n_trials * len(te_rot)), "delays": {}}
        for d in DELAYS:
            a_hit, a_se, b_hit, b_se = eval_expanding_squares_gpu(sq_gpu, ridge_preds, te_rot, te_meta, d, wrong_trials)
            c_hit, c_se = eval_method_c(policy_c, drift_pack, te_rot, te_meta, d, wrong_trials)

            f192_hit, f192_se, f192_sw, f192_gap = run_gap_ladder_exact_error(
                drift_pack, te_rot, te_meta, d, wrong_trials, err_km, num_particles=192, kde_bw=bw_map[d], discrete_erasure=True, chunk_size=chunk_4k, n_pf_seeds=n_pf_small
            )
            f4k_hit, f4k_se, f4k_sw, f4k_gap = run_gap_ladder_exact_error(
                drift_pack, te_rot, te_meta, d, wrong_trials, err_km, num_particles=4096, kde_bw=bw_map[d], discrete_erasure=False, chunk_size=chunk_4k, n_pf_seeds=n_pf_large
            )
            f32k_hit, f32k_se, f32k_sw, f32k_gap = run_gap_ladder_exact_error(
                drift_pack, te_rot, te_meta, d, wrong_trials, err_km, num_particles=m_large, kde_bw=bw_map[d], discrete_erasure=False, chunk_size=chunk_32k, n_pf_seeds=n_pf_large
            )

            d_hit, d_se, d_sw, d_gap = eval_method_d_macro_kde_rollout(
                drift_pack, vnet, te_rot, te_meta, d, wrong_trials, err_km, num_particles=m_large, kde_bw=bw_map[d], chunk_size=chunk_32k, n_pf_seeds=n_pf_large
            )

            regime_dict["delays"][f"{d}h"] = {
                "baseline_A_lkp_square": {"hit": round(a_hit, 4), "se": round(a_se, 4)},
                "baseline_B_drift_pred_square": {"hit": round(b_hit, 4), "se": round(b_se, 4)},
                "free_rollout_M192_discrete": {"hit": round(f192_hit, 4), "se": round(f192_se, 4), "belief_swept": round(f192_sw, 4), "gap": round(f192_gap, 4)},
                "free_rollout_M4096_kde": {"hit": round(f4k_hit, 4), "se": round(f4k_se, 4), "belief_swept": round(f4k_sw, 4), "gap": round(f4k_gap, 4)},
                "free_rollout_M32768_kde": {"hit": round(f32k_hit, 4), "se": round(f32k_se, 4), "belief_swept": round(f32k_sw, 4), "gap": round(f32k_gap, 4)},
                "method_C_diff_traj_neural": {"hit": round(c_hit, 4), "se": round(c_se, 4), "gain_vs_B_pp": round((c_hit - b_hit) * 100.0, 2)},
                "method_D_macro_kde_32768": {"hit": round(d_hit, 4), "se": round(d_se, 4), "belief_swept": round(d_sw, 4), "gap": round(d_gap, 4), "gain_vs_B_pp": round((d_hit - b_hit) * 100.0, 2)},
            }
            print(f"    [{r_key} | {d}h] Sq_B={b_hit:.4f} | M192={f192_hit:.4f} | M32k={f32k_hit:.4f} | MethodC={c_hit:.4f} | MethodD={d_hit:.4f}", flush=True)
        exp1_results["regimes"][r_key] = regime_dict

    print("[Stage 3] Running Experiment 2: Physics-Gated Drogue vs Undrogued Leeway Assimilation...", flush=True)
    exp2_results = run_experiment_2(raw, is_train, is_test, sq_gpu, smoke=smoke)

    print("[Stage 4] Running Experiment 3: Altitude-Aware Drone Pd(h) < 1 Bayesian Re-Search...", flush=True)
    exp3_results_1km = run_experiment_3_drone_bayesian(
        drift_pack,
        te_rot,
        te_meta,
        bw_map,
        error_km=1.0,
        num_particles=2048 if smoke else 16384,
        n_trials=n_trials,
        chunk_size=64 if smoke else 700,
        n_pf_seeds=1,
    )
    exp3_results_2km = run_experiment_3_drone_bayesian(
        drift_pack,
        te_rot,
        te_meta,
        bw_map,
        error_km=2.0,
        num_particles=2048 if smoke else 16384,
        n_trials=n_trials,
        chunk_size=64 if smoke else 700,
        n_pf_seeds=1,
    )

    torch.cuda.synchronize()
    elapsed_s = time.time() - t_start
    peak_alloc_mib = torch.cuda.max_memory_allocated(0) // (1024 * 1024)
    peak_reserved_mib = torch.cuda.max_memory_reserved(0) // (1024 * 1024)

    summary = {
        "mode": args.mode,
        "gpu_name": gpu_name,
        "total_vram_mib": int(total_vram_mib),
        "peak_allocated_mib": int(peak_alloc_mib),
        "peak_reserved_mib": int(peak_reserved_mib),
        "elapsed_seconds": round(elapsed_s, 2),
        "physical_constraints": {
            "vessel_max_speed_kmh": SPEED,
            "search_hours": HOURS,
            "sweep_width_km": WIDTH,
            "lkp_error_regimes_km": [1.0, 2.0],
        },
        "leakage_audit": audit,
        "experiment_1": exp1_results,
        "experiment_2": exp2_results,
        "experiment_3": {
            "error_1.0km": exp3_results_1km,
            "error_2.0km": exp3_results_2km,
        },
    }

    out_json = out_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Elapsed={elapsed_s:.1f}s | PeakAlloc={peak_alloc_mib} MiB | PeakReserved={peak_reserved_mib} MiB | Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
