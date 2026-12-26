"""Parallel Spatiotemporal Hurdle Deep Ensemble with Propensity IPW on Single GPU.

Implements:
  - Step A: 64-member Propensity Score Deep Ensemble (32 Multi-Scale ConvNeXt-2D +
            32 Dilated-ResUNet-2D) with Out-Of-Bag Stabilized IPW estimation.
  - Step B: Four 64-member Spatiotemporal Hurdle Deep Ensembles (256 models total):
            (1) no_ipw             : LogNormal + Heteroscedastic CPUE Hurdle (w = 1)
            (2) ipw_lognormal      : LogNormal + Heteroscedastic CPUE Hurdle (Stabilized IPW)
            (3) ipw_tweedie        : Tweedie (p=1.5) Compound Poisson-Gamma Hurdle (Stabilized IPW)
            (4) ipw_poisson_offset : Effort-Offset Poisson Log-Link Hurdle (Stabilized IPW)
  - Strict Temporal Isolation (Zero Leakage):
      Proper Train : 1990-01 .. 2017-12 (t = 60..395, using 1985..1989 as causal lookback)
      Validation   : 2018-01 .. 2021-12 (t = 396..443, 48 months, untouched during SGD)
      Held-out Test: 2022-01 .. 2025-12 (t = 444..491, 48 months, unseen future)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


assert torch.cuda.device_count() == 1, "Single isolated GPU required (device_count must be 1)"


def make_gaussian_kernel2d(sigma: float, radius: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kern = torch.exp(-(yy * yy + xx * xx) / (2.0 * sigma * sigma))
    kern = kern / kern.sum()
    return kern.view(1, 1, 2 * radius + 1, 2 * radius + 1)


def smooth2d(x: torch.Tensor, kern: torch.Tensor) -> torch.Tensor:
    """Depthwise 2D Gaussian smoothing with replicate boundary padding.
    x: (T, C, H, W) or (T, H, W).
    """
    squeeze_c = False
    if x.ndim == 3:
        x = x.unsqueeze(1)
        squeeze_c = True
    c = x.shape[1]
    rad = kern.shape[-1] // 2
    x_pad = F.pad(x, (rad, rad, rad, rad), mode="replicate")
    w = kern.expand(c, 1, kern.shape[-2], kern.shape[-1])
    out = F.conv2d(x_pad, w, groups=c)
    return out.squeeze(1) if squeeze_c else out


def build_causal_features(grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct causal spatiotemporal features for t = 60..491 (432 months) on GPU.

    grid: (492, 4, 60, 80) float32 on cuda:0
      ch0: Effort (FHOURS)
      ch1: Free-School (FS) Catch (MT)
      ch2: FAD/Log (LS) Catch (MT)
      ch3: KOR Catch (MT)
    Returns:
      X_raw: (432, C_in, 60, 80) float32
      prior_raw: (432, C_prior, 60, 80) float32 physical multi-scale skip features
    """
    device = grid.device
    total_T, _, H, W = grid.shape
    assert total_T == 492 and H == 60 and W == 80

    eff = grid[:, 0]  # (492, 60, 80)
    fs = grid[:, 1]
    ls = grid[:, 2]
    kor = grid[:, 3]
    tot = fs + ls

    eff_k = eff / 1000.0
    i_eff = (eff > 0).float()
    i_fs = (fs > 0).float()
    i_tot = (tot > 0).float()

    log_eff = torch.log1p(eff / 100.0)
    log_fs = torch.log1p(fs)
    log_ls = torch.log1p(ls)
    log_tot = torch.log1p(tot)
    log_kor = torch.log1p(kor)
    fs_cpue = fs / (eff_k + 0.05)
    log_cpue = torch.log1p(fs_cpue)

    k_s1 = make_gaussian_kernel2d(1.0, 1, device)   # 3x3
    k_s2 = make_gaussian_kernel2d(2.0, 3, device)   # 7x7
    k_s4 = make_gaussian_kernel2d(4.0, 6, device)   # 13x13

    log_fs_s1 = smooth2d(log_fs, k_s1)
    log_fs_s2 = smooth2d(log_fs, k_s2)
    log_fs_s4 = smooth2d(log_fs, k_s4)
    log_tot_s1 = smooth2d(log_tot, k_s1)
    log_tot_s2 = smooth2d(log_tot, k_s2)
    log_eff_s2 = smooth2d(log_eff, k_s2)
    log_cpue_s1 = smooth2d(log_cpue, k_s1)
    log_cpue_s2 = smooth2d(log_cpue, k_s2)
    i_fs_s1 = smooth2d(i_fs, k_s1)
    i_fs_s2 = smooth2d(i_fs, k_s2)
    i_eff_s2 = smooth2d(i_eff, k_s2)

    t_idx = torch.arange(60, 492, device=device)  # (432,), strictly >= 60

    feats = []
    priors = []

    # 1. Direct causal lags (all lag >= 1, so t_idx - lag < t_idx)
    for lag in (1, 2, 3, 6, 12, 24):
        feats.append(log_fs[t_idx - lag])
    for lag in (1, 2, 3, 12):
        feats.append(log_ls[t_idx - lag])
        feats.append(log_eff[t_idx - lag])
        feats.append(log_cpue[t_idx - lag])
    for lag in (1, 2, 12):
        feats.append(log_tot[t_idx - lag])
        feats.append(i_eff[t_idx - lag])
    for lag in (1, 2, 3, 12):
        feats.append(i_fs[t_idx - lag])
    for lag in (1, 12):
        feats.append(log_kor[t_idx - lag])

    # 2. Multi-scale smoothed recent lags (t-1, t-2)
    feats.extend([
        log_fs_s1[t_idx - 1], log_fs_s2[t_idx - 1], log_fs_s4[t_idx - 1],
        log_fs_s1[t_idx - 2], log_fs_s2[t_idx - 2],
        log_tot_s1[t_idx - 1], log_tot_s2[t_idx - 1],
        log_eff_s2[t_idx - 1], log_cpue_s1[t_idx - 1], log_cpue_s2[t_idx - 1],
        i_fs_s2[t_idx - 1], i_eff_s2[t_idx - 1],
    ])
    priors.extend([
        log_fs[t_idx - 1], log_fs_s1[t_idx - 1], log_fs_s2[t_idx - 1],
        log_tot[t_idx - 1], log_tot_s1[t_idx - 1],
        log_cpue_s1[t_idx - 1], i_eff_s2[t_idx - 1],
    ])

    # 3. 5-year same-month seasonal climatology (lags 12, 24, 36, 48, 60)
    same_m_lags = torch.stack([t_idx - 12 * k for k in range(1, 6)], dim=1)  # (432, 5)
    assert int(same_m_lags.min()) >= 0 and int((same_m_lags < t_idx.unsqueeze(1)).all()) == 1

    fs_5yr = log_fs[same_m_lags]          # (432, 5, 60, 80)
    fs_5yr_mean = fs_5yr.mean(dim=1)
    fs_5yr_std = fs_5yr.std(dim=1)
    fs_s1_5yr_mean = log_fs_s1[same_m_lags].mean(dim=1)
    fs_s2_5yr_mean = log_fs_s2[same_m_lags].mean(dim=1)

    tot_5yr_mean = log_tot[same_m_lags].mean(dim=1)
    tot_s1_5yr_mean = log_tot_s1[same_m_lags].mean(dim=1)
    tot_s2_5yr_mean = log_tot_s2[same_m_lags].mean(dim=1)

    ls_5yr_mean = log_ls[same_m_lags].mean(dim=1)
    eff_5yr_mean = log_eff[same_m_lags].mean(dim=1)
    eff_s2_5yr_mean = log_eff_s2[same_m_lags].mean(dim=1)
    cpue_5yr_mean = log_cpue[same_m_lags].mean(dim=1)
    cpue_s2_5yr_mean = log_cpue_s2[same_m_lags].mean(dim=1)

    ieff_5yr_sum = i_eff[same_m_lags].sum(dim=1)
    ifs_5yr_sum = i_fs[same_m_lags].sum(dim=1)
    itot_5yr_sum = i_tot[same_m_lags].sum(dim=1)
    p_eff_5yr = ieff_5yr_sum / 5.0
    # Empirical Bayes seasonal P(FS > 0 | Effort > 0)
    eb_p_fs_5yr = (ifs_5yr_sum + 0.15) / (ieff_5yr_sum + 1.0)
    eb_p_fs_s2_5yr = (i_fs_s2[same_m_lags].sum(dim=1) + 0.15) / (i_eff_s2[same_m_lags].sum(dim=1) + 1.0)
    eb_p_tot_5yr = (itot_5yr_sum + 0.30) / (ieff_5yr_sum + 1.0)

    feats.extend([
        fs_5yr_mean, fs_5yr_std, fs_s1_5yr_mean, fs_s2_5yr_mean,
        tot_5yr_mean, tot_s1_5yr_mean, tot_s2_5yr_mean,
        ls_5yr_mean, eff_5yr_mean, eff_s2_5yr_mean,
        cpue_5yr_mean, cpue_s2_5yr_mean,
        p_eff_5yr, eb_p_fs_5yr, eb_p_fs_s2_5yr, eb_p_tot_5yr,
    ])
    priors.extend([
        fs_5yr_mean, fs_s1_5yr_mean, fs_s2_5yr_mean,
        tot_5yr_mean, tot_s1_5yr_mean,
        cpue_5yr_mean, p_eff_5yr, eb_p_fs_5yr, eb_p_fs_s2_5yr, eb_p_tot_5yr,
    ])

    # 4. Monsoon onset jitter climatology: next calendar month in past 5 yrs (lags 11, 23, 35, 47, 59)
    #    and previous calendar month in past 4 yrs (lags 13, 25, 37, 49) - all strictly < t_idx and >= 0
    next_m_lags = torch.stack([t_idx - (12 * k - 1) for k in range(1, 6)], dim=1)
    prev_m_lags = torch.stack([t_idx - (12 * k + 1) for k in range(1, 5)], dim=1)
    assert int(next_m_lags.min()) >= 0 and int((next_m_lags < t_idx.unsqueeze(1)).all()) == 1
    assert int(prev_m_lags.min()) >= 0 and int((prev_m_lags < t_idx.unsqueeze(1)).all()) == 1

    feats.extend([
        log_fs_s1[next_m_lags].mean(dim=1),
        i_fs_s1[next_m_lags].mean(dim=1),
        log_fs_s1[prev_m_lags].mean(dim=1),
        i_fs_s1[prev_m_lags].mean(dim=1),
    ])

    # 5. Rolling multi-month & multi-year local regime windows (strictly < t_idx)
    # Cumulative sums along time axis for O(1) causal window averages:
    # For window [t-W .. t-1], sum = csum[t] - csum[t-W] where csum[0]=0, csum[k]=sum_{s<k} x[s]
    def causal_window_mean(arr: torch.Tensor, win: int) -> torch.Tensor:
        csum = torch.zeros((arr.shape[0] + 1, H, W), device=device, dtype=torch.float32)
        csum[1:] = torch.cumsum(arr, dim=0)
        return (csum[t_idx] - csum[t_idx - win]) / float(win)

    fs_3m = causal_window_mean(log_fs_s1, 3)
    fs_12m = causal_window_mean(log_fs_s1, 12)
    fs_36m = causal_window_mean(log_fs_s2, 36)
    eff_3m = causal_window_mean(log_eff, 3)
    eff_12m = causal_window_mean(log_eff, 12)
    ieff_12m = causal_window_mean(i_eff, 12)
    ieff_36m = causal_window_mean(i_eff, 36)
    ifs_12m = causal_window_mean(i_fs, 12)
    ifs_36m = causal_window_mean(i_fs, 36)
    eb_p_fs_12m = (ifs_12m * 12.0 + 0.15) / (ieff_12m * 12.0 + 1.0)
    eb_p_fs_36m = (ifs_36m * 36.0 + 0.30) / (ieff_36m * 36.0 + 2.0)
    cpue_12m = causal_window_mean(log_cpue_s1, 12)

    # FAD contamination ratio: LS / (FS + LS + 1.0) over trailing 3m and 5yr same-month
    fs_raw_3m = causal_window_mean(fs, 3)
    ls_raw_3m = causal_window_mean(ls, 3)
    fad_ratio_3m = ls_raw_3m / (fs_raw_3m + ls_raw_3m + 1.0)
    fad_ratio_5yr = ls[same_m_lags].mean(dim=1) / (fs[same_m_lags].mean(dim=1) + ls[same_m_lags].mean(dim=1) + 1.0)

    feats.extend([
        fs_3m, fs_12m, fs_36m, eff_3m, eff_12m,
        ieff_12m, ieff_36m, eb_p_fs_12m, eb_p_fs_36m, cpue_12m,
        fad_ratio_3m, fad_ratio_5yr,
    ])
    priors.extend([fs_3m, eb_p_fs_36m, fad_ratio_5yr])

    # 6. Basin-level trailing 24-month modern FAD-regime scalar conditioning (strictly < t)
    basin_fs_24 = causal_window_mean(fs, 24).sum(dim=(1, 2))      # (432,)
    basin_ls_24 = causal_window_mean(ls, 24).sum(dim=(1, 2))
    basin_ieff_24 = causal_window_mean(i_eff, 24).sum(dim=(1, 2))
    basin_ifs_24 = causal_window_mean(i_fs, 24).sum(dim=(1, 2))

    basin_fad_share = (basin_ls_24 / (basin_fs_24 + basin_ls_24 + 1.0)).view(432, 1, 1).expand(432, H, W)
    basin_p_fs = ((basin_ifs_24 + 1.0) / (basin_ieff_24 + 10.0)).view(432, 1, 1).expand(432, H, W)
    basin_eff_lvl = torch.log1p(basin_ieff_24 / 100.0).view(432, 1, 1).expand(432, H, W)
    feats.extend([basin_fad_share, basin_p_fs, basin_eff_lvl])

    # 7. Basin-wide Free-School migration centroid & northward/southward momentum (< t)
    yy = torch.linspace(0.0, float(H - 1), H, device=device).view(1, H, 1).expand(total_T, H, W)
    xx = torch.linspace(0.0, float(W - 1), W, device=device).view(1, 1, W).expand(total_T, H, W)
    w_fs = fs + 0.05 * tot + 1e-4  # stable positive mass for centroid
    mass = w_fs.sum(dim=(1, 2))
    cy = (w_fs * yy).sum(dim=(1, 2)) / mass  # (492,)
    cx = (w_fs * xx).sum(dim=(1, 2)) / mass

    dy = torch.clamp(cy[t_idx - 1] - cy[t_idx - 2], -8.0, 8.0)
    dx = torch.clamp(cx[t_idx - 1] - cx[t_idx - 2], -8.0, 8.0)
    proj_y = torch.clamp(cy[t_idx - 1] + 0.5 * dy, 0.0, float(H - 1)).view(432, 1, 1)
    proj_x = torch.clamp(cx[t_idx - 1] + 0.5 * dx, 0.0, float(W - 1)).view(432, 1, 1)

    grid_y = torch.linspace(0.0, float(H - 1), H, device=device).view(1, H, 1)
    grid_x = torch.linspace(0.0, float(W - 1), W, device=device).view(1, 1, W)
    dist2_proj = (grid_y - proj_y) ** 2 + (grid_x - proj_x) ** 2
    cent_near = torch.exp(-dist2_proj / (2.0 * 7.0 * 7.0))
    cent_wide = torch.exp(-dist2_proj / (2.0 * 16.0 * 16.0))

    # Seasonal 5-yr centroid proximity
    cy_5yr = cy[same_m_lags].mean(dim=1).view(432, 1, 1)
    cx_5yr = cx[same_m_lags].mean(dim=1).view(432, 1, 1)
    dist2_5yr = (grid_y - cy_5yr) ** 2 + (grid_x - cx_5yr) ** 2
    cent_5yr = torch.exp(-dist2_5yr / (2.0 * 12.0 * 12.0))
    dy_map = (dy / 8.0).view(432, 1, 1).expand(432, H, W)
    feats.extend([cent_near, cent_wide, cent_5yr, dy_map])

    # 8. Static ocean coordinates, thermocline ridge & coastal geometry (strictly from t < 396)
    lat_deg = torch.linspace(-35.0, 24.0, H, device=device).view(1, H, 1).expand(432, H, W)
    lon_deg = torch.linspace(25.0, 104.0, W, device=device).view(1, 1, W).expand(432, H, W)
    lat_norm = lat_deg / 35.0
    lon_norm = (lon_deg - 64.5) / 40.0
    thermocline_ridge = torch.exp(-((lat_deg + 7.5) ** 2) / (2.0 * 5.5 * 5.5))
    equator_band = torch.exp(-(lat_deg ** 2) / (2.0 * 6.0 * 6.0))

    ocean_train_only = ((eff[:396] + tot[:396]).sum(dim=0) > 0).float()  # strictly t < 396!
    coastal_density = smooth2d(ocean_train_only.unsqueeze(0), k_s2).squeeze(0)
    feats.extend([
        lat_norm, lon_norm,
        torch.sin(math.pi * lat_norm), torch.cos(math.pi * lat_norm),
        torch.sin(math.pi * lon_norm), torch.cos(math.pi * lon_norm),
        thermocline_ridge, equator_band,
        ocean_train_only.unsqueeze(0).expand(432, H, W),
        coastal_density.unsqueeze(0).expand(432, H, W),
    ])

    # 9. Calendar month harmonics
    cal_m = (t_idx % 12).float()
    for harm in (1.0, 2.0):
        ang = 2.0 * math.pi * harm * cal_m / 12.0
        feats.append(torch.sin(ang).view(432, 1, 1).expand(432, H, W))
        feats.append(torch.cos(ang).view(432, 1, 1).expand(432, H, W))

    X_raw = torch.stack(feats, dim=1).contiguous()       # (432, C_in, 60, 80)
    prior_raw = torch.stack(priors, dim=1).contiguous()  # (432, C_prior, 60, 80)
    return X_raw, prior_raw


def verify_zero_leakage_causality(grid: torch.Tensor, X_ref: torch.Tensor, P_ref: torch.Tensor) -> None:
    """Runtime mathematical proof that corrupting t >= t_cut leaves features at t_cut unchanged."""
    for t_cut in (396, 444, 491):
        g_corrupt = grid.clone()
        g_corrupt[t_cut:] = 1.0e6
        X_c, P_c = build_causal_features(g_corrupt)
        idx_cut = t_cut - 60  # feature index corresponding to month t_cut
        assert torch.equal(X_ref[: idx_cut + 1], X_c[: idx_cut + 1]), f"Leakage detected at t={t_cut}!"
        assert torch.equal(P_ref[: idx_cut + 1], P_c[: idx_cut + 1]), f"Prior leakage at t={t_cut}!"


class GroupedConvNeXtBlock(nn.Module):
    """G completely independent Multi-Scale ConvNeXt-2D blocks executed on Tensor Cores."""

    def __init__(self, g: int, c_hid: int, drop_p: float = 0.10):
        super().__init__()
        tot_c = g * c_hid
        # groups=g*3 (16 channels/subgroup when c_hid=48, or g*4 when c_hid=64) keeps Tensor Core MMA active
        sub_g = g * (3 if (c_hid >= 48 and c_hid % 48 == 0) else 2)
        self.dw5 = nn.Conv2d(tot_c, tot_c, kernel_size=5, padding=2, groups=sub_g, bias=False)
        self.dw_dil = nn.Conv2d(tot_c, tot_c, kernel_size=3, padding=2, dilation=2, groups=sub_g, bias=False)
        self.norm = nn.GroupNorm(num_groups=g * 4, num_channels=tot_c)
        self.pw1 = nn.Conv2d(tot_c, tot_c * 2, kernel_size=1, groups=g)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=drop_p)
        self.pw2 = nn.Conv2d(tot_c * 2, tot_c, kernel_size=1, groups=g)
        self.gamma = nn.Parameter(0.15 * torch.ones(1, tot_c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw5(x) + 0.5 * self.dw_dil(x)
        h = self.norm(h)
        h = self.pw1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.pw2(h)
        return x + self.gamma * h


class GroupedSpatiotemporalConvNeXt2D(nn.Module):
    """G=32 independent Multi-Scale ConvNeXt-2D networks with Physical Prior Skip."""

    def __init__(self, g: int, c_in: int, c_prior: int, c_hid: int, c_out: int, n_blocks: int = 4):
        super().__init__()
        self.g = g
        self.c_out = c_out
        tot_c = g * c_hid
        # Groups=1 from shared input (B, C_in, H, W) -> G disjoint slices of C_hid channels
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, tot_c, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=g * 4, num_channels=tot_c),
            nn.GELU(),
            nn.Dropout2d(p=0.12),
        )
        self.blocks = nn.Sequential(*[GroupedConvNeXtBlock(g, c_hid, drop_p=0.10) for _ in range(n_blocks)])
        self.out_norm = nn.GroupNorm(num_groups=g * 4, num_channels=tot_c)
        self.head = nn.Conv2d(tot_c, g * c_out, kernel_size=1, groups=g)
        # Per-member learnable physical linear+1x1 prior shortcut (shared input -> G independent heads)
        self.prior_head = nn.Conv2d(c_prior, g * c_out, kernel_size=1)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.out_norm(h)
        out = self.head(h) + self.prior_head(prior)
        b, _, height, width = out.shape
        return out.view(b, self.g, self.c_out, height, width)


class GroupedResBlock(nn.Module):
    """G independent Dilated Residual + Squeeze-and-Excitation blocks."""

    def __init__(self, g: int, c_hid: int, dilation: int = 1, drop_p: float = 0.10):
        super().__init__()
        tot_c = g * c_hid
        se_c = g * max(8, c_hid // 4)
        self.conv1 = nn.Conv2d(tot_c, tot_c, kernel_size=3, padding=dilation, dilation=dilation, groups=g, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=g * 4, num_channels=tot_c)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p=drop_p)
        self.conv2 = nn.Conv2d(tot_c, tot_c, kernel_size=3, padding=1, groups=g, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=g * 4, num_channels=tot_c)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(tot_c, se_c, kernel_size=1, groups=g),
            nn.GELU(),
            nn.Conv2d(se_c, tot_c, kernel_size=1, groups=g),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(0.20 * torch.ones(1, tot_c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = h * self.se(h)
        return x + self.gamma * h


class GroupedDilatedResUNet2D(nn.Module):
    """G=32 independent Multi-Scale Dilated-ResUNet-2D networks (60x80 -> 30x40 -> 15x20)."""

    def __init__(self, g: int, c_in: int, c_prior: int, c_hid: int, c_out: int):
        super().__init__()
        self.g = g
        self.c_out = c_out
        tot_c = g * c_hid
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, tot_c, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=g * 4, num_channels=tot_c),
            nn.GELU(),
            nn.Dropout2d(p=0.12),
        )
        self.enc1 = GroupedResBlock(g, c_hid, dilation=1)
        self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)  # 30x40
        self.enc2 = nn.Sequential(
            GroupedResBlock(g, c_hid, dilation=1),
            GroupedResBlock(g, c_hid, dilation=2),
        )
        self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)  # 15x20
        self.bottleneck = nn.Sequential(
            GroupedResBlock(g, c_hid, dilation=2),
            GroupedResBlock(g, c_hid, dilation=4),
        )
        self.fuse2 = nn.Conv2d(tot_c * 2, tot_c, kernel_size=1, groups=g)
        self.dec2 = GroupedResBlock(g, c_hid, dilation=1)
        self.fuse1 = nn.Conv2d(tot_c * 2, tot_c, kernel_size=1, groups=g)
        self.dec1 = GroupedResBlock(g, c_hid, dilation=1)
        self.out_norm = nn.GroupNorm(num_groups=g * 4, num_channels=tot_c)
        self.head = nn.Conv2d(tot_c, g * c_out, kernel_size=1, groups=g)
        self.prior_head = nn.Conv2d(c_prior, g * c_out, kernel_size=1)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.stem(x))               # (B, G*C, 60, 80)
        e2 = self.enc2(self.down1(e1))             # (B, G*C, 30, 40)
        b_feat = self.bottleneck(self.down2(e2))   # (B, G*C, 15, 20)

        u2 = F.interpolate(b_feat, size=(30, 40), mode="bilinear", align_corners=False)
        # Interleave skip channels per group so fuse2 (groups=G) mixes only within member m!
        bsz, tot_c, _, _ = u2.shape
        c_per_g = tot_c // self.g
        cat2 = torch.stack([u2.view(bsz, self.g, c_per_g, 30, 40),
                            e2.view(bsz, self.g, c_per_g, 30, 40)], dim=2).view(bsz, tot_c * 2, 30, 40)
        d2 = self.dec2(F.gelu(self.fuse2(cat2)))

        u1 = F.interpolate(d2, size=(60, 80), mode="bilinear", align_corners=False)
        cat1 = torch.stack([u1.view(bsz, self.g, c_per_g, 60, 80),
                            e1.view(bsz, self.g, c_per_g, 60, 80)], dim=2).view(bsz, tot_c * 2, 60, 80)
        d1 = self.dec1(F.gelu(self.fuse1(cat1)))

        out = self.head(self.out_norm(d1)) + self.prior_head(prior)
        return out.view(bsz, self.g, self.c_out, 60, 80)


@torch.no_grad()
def batched_infer(model: nn.Module, X: torch.Tensor, P: torch.Tensor, bs: int = 64) -> torch.Tensor:
    outs = []
    for i in range(0, X.shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(model(X[i : i + bs], P[i : i + bs]).float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.98) -> None:
    ema_params = [p for p in ema_model.parameters()]
    src_params = [p for p in model.parameters()]
    torch._foreach_lerp_(ema_params, src_params, 1.0 - decay)


def make_member_bootstrap_weights(
    n_members: int,
    n_train: int,
    block_len: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate stationary block-bootstrap x recency weights for each ensemble member.

    Returns:
      weights: (M, T_train) float32 normalized to mean 1.0 per member
      oob_mask: (M, T_train) float32, 1.0 if month t was NOT sampled by member m
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    n_blocks = n_train // block_len
    counts = torch.zeros((n_members, n_train), dtype=torch.float32)
    for m in range(n_members):
        starts = torch.randint(0, n_train - block_len + 1, (n_blocks,), generator=gen)
        for s in starts.tolist():
            counts[m, s : s + block_len] += 1.0

    oob_mask = (counts == 0).float().to(device)
    counts = counts.to(device)

    # Diverse exponential recency half-lives from 4 years (48m) to 18 years (216m)
    t_age = torch.arange(n_train - 1, -1, -1, device=device, dtype=torch.float32).unsqueeze(0)  # (1, T)
    half_lives = torch.linspace(48.0, 216.0, n_members, device=device).unsqueeze(1)             # (M, 1)
    decay = torch.exp(-math.log(2.0) * t_age / half_lives)

    w = counts * decay
    w = w / (w.mean(dim=1, keepdim=True) + 1e-8)
    return w, oob_mask


def train_propensity_subensemble(
    model: nn.Module,
    X_tr: torch.Tensor,
    P_tr: torch.Tensor,
    a_tr: torch.Tensor,
    log_eff_tr: torch.Tensor,
    ocean_mask: torch.Tensor,
    member_w: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
) -> tuple[nn.Module, torch.Tensor]:
    """Train G=32 propensity models in parallel with bfloat16 Tensor Cores."""
    device = X_tr.device
    ema_model = deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    n_train = X_tr.shape[0]
    steps_per_ep = (n_train + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    loss_log = torch.zeros(total_steps, device=device, dtype=torch.float32)
    om = ocean_mask.view(1, 1, 60, 80)
    om_denom = om.sum() * float(model.g)

    step = 0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_train, device=device)
        for b0 in range(0, n_train, batch_size):
            idx = perm[b0 : b0 + batch_size]
            xb = X_tr[idx]
            pb = P_tr[idx]
            ab = a_tr[idx].unsqueeze(1)          # (B, 1, 60, 80)
            eb = log_eff_tr[idx].unsqueeze(1)    # (B, 1, 60, 80)
            wb = member_w[:, idx].t().unsqueeze(-1).unsqueeze(-1)  # (B, G, 1, 1)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb, pb)  # (B, G, 2, 60, 80)

            out_f = out.float()
            logit_pi = out_f[:, :, 0]
            pred_eff = F.relu(out_f[:, :, 1])

            bce = F.binary_cross_entropy_with_logits(logit_pi, ab.expand_as(logit_pi), reduction="none")
            reg = F.smooth_l1_loss(pred_eff, eb.expand_as(pred_eff), reduction="none", beta=0.5) * ab
            loss = ((bce + 0.25 * reg) * wb * om).sum() / (om_denom * float( idx.shape[0] ))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep >= epochs // 4:
                update_ema(ema_model, model, decay=0.975)
            else:
                update_ema(ema_model, model, decay=0.90)
            loss_log[step] = loss.detach()
            step += 1

    return ema_model, loss_log


def compute_hurdle_loss(
    out_f: torch.Tensor,
    a_b: torch.Tensor,
    z_fs_b: torch.Tensor,
    y_fs_b: torch.Tensor,
    u_catch_b: torch.Tensor,
    r_cpue_b: torch.Tensor,
    u_cpue_b: torch.Tensor,
    eff_k_b: torch.Tensor,
    z_tot_b: torch.Tensor,
    u_tot_b: torch.Tensor,
    ipw_b: torch.Tensor,
    member_wb: torch.Tensor,
    loss_family: str,
) -> torch.Tensor:
    """Compute vectorized Hurdle + Auxiliary Multi-Task loss across G=32 models in float32.

    out_f: (B, G, 6, 60, 80) float32
      ch0: logit_p_fs    P(FS > 0 | Effort > 0)
      ch1: eta_catch     conditional FS catch predictor given FS > 0
      ch2: eta_cpue      conditional FS CPUE predictor given FS > 0
      ch3: log_var       learned heteroscedastic log-variance
      ch4: logit_p_tot   auxiliary P(FS+LS > 0 | Effort > 0)
      ch5: eta_tot       auxiliary log(1 + FS + LS) given FS+LS > 0
    """
    logit_p_fs = out_f[:, :, 0]
    eta_catch = out_f[:, :, 1]
    eta_cpue = out_f[:, :, 2]
    log_var = torch.clamp(out_f[:, :, 3], -2.5, 2.0)
    logit_p_tot = out_f[:, :, 4]
    eta_tot = F.relu(out_f[:, :, 5])

    # Effective sample weight on visited cells (Effort > 0): B x G x 60 x 80
    w_vis = a_b * ipw_b * member_wb
    vis_denom = w_vis.sum() + 1.0

    # Head 1: Zero-Inflated Hurdle Occurrence BCE on Effort > 0 (pos_weight balances ~15% rarity slightly)
    bce_fs = F.binary_cross_entropy_with_logits(logit_p_fs, z_fs_b.expand_as(logit_p_fs), reduction="none")
    loss_h1 = (bce_fs * w_vis).sum() / vis_denom

    # Positive Free-School mask (Effort > 0 and FS > 0)
    w_pos = w_vis * z_fs_b
    pos_denom = w_pos.sum() + 1.0

    if loss_family == "lognormal":
        pred_u_catch = F.relu(eta_catch)
        pred_u_cpue = F.relu(eta_cpue)
        inv_var = torch.exp(-log_var)
        nll_cpue = 0.5 * (inv_var * (u_cpue_b - pred_u_cpue) ** 2 + log_var)
        reg_catch = F.smooth_l1_loss(pred_u_catch, u_catch_b.expand_as(pred_u_catch), reduction="none", beta=0.5)
        loss_h2 = ((nll_cpue + reg_catch) * w_pos).sum() / pos_denom

    elif loss_family == "tweedie":
        # Exact non-negative Tweedie deviance (p = 1.5) with log-link on scaled catch & CPUE:
        # d(y, m) = 2 * (sqrt(m) - sqrt(y))^2 / sqrt(m) >= 0, unique minimum 0 at m = y
        y_scaled = y_fs_b / 100.0
        r_scaled = r_cpue_b / 100.0
        eta_c_clamp = torch.clamp(eta_catch, -4.5, 6.0)
        eta_r_clamp = torch.clamp(eta_cpue, -4.5, 6.5)
        m_catch_half = torch.exp(0.5 * eta_c_clamp)
        m_cpue_half = torch.exp(0.5 * eta_r_clamp)
        dev_catch = 2.0 * ((m_catch_half - torch.sqrt(y_scaled + 1e-8)) ** 2) / (m_catch_half + 1e-6)
        dev_cpue = 2.0 * ((m_cpue_half - torch.sqrt(r_scaled + 1e-8)) ** 2) / (m_cpue_half + 1e-6)
        # Heteroscedastic uncertainty calibration head on log-CPUE residual
        pred_u_cpue = torch.log1p(100.0 * (m_cpue_half ** 2))
        nll_var = 0.25 * (torch.exp(-log_var) * (u_cpue_b - pred_u_cpue.detach()) ** 2 + log_var)
        loss_h2 = ((0.5 * dev_catch + 0.5 * dev_cpue + nll_var) * w_pos).sum() / pos_denom

    elif loss_family == "poisson_offset":
        # Classical Fisheries Effort-Offset Poisson Deviance:
        # log E[FS / 100 | FS > 0] = log(Effort_k + 0.02) + eta_cpue
        # => 100 * exp(eta_cpue) = E[FS / (Effort_k + 0.02)] = Conditional FS CPUE
        y_scaled = y_fs_b / 100.0
        log_offset = torch.log(eff_k_b + 0.02)
        eta_r_clamp = torch.clamp(eta_cpue, -4.5, 6.0)
        log_lam = torch.clamp(log_offset + eta_r_clamp, -6.0, 8.0)
        lam = torch.exp(log_lam)
        pois_dev = 2.0 * (lam - y_scaled - y_scaled * (log_lam - torch.log(y_scaled + 1e-8)))
        # Companion catch intensity head + aleatoric log_var calibration
        pred_u_catch = F.relu(eta_catch)
        reg_catch = F.smooth_l1_loss(pred_u_catch, u_catch_b.expand_as(pred_u_catch), reduction="none", beta=0.5)
        pred_u_cpue = torch.log1p(100.0 * torch.exp(eta_r_clamp.detach()))
        nll_var = 0.25 * (torch.exp(-log_var) * (u_cpue_b - pred_u_cpue) ** 2 + log_var)
        loss_h2 = ((0.35 * pois_dev + reg_catch + nll_var) * w_pos).sum() / pos_denom
    else:
        raise ValueError(f"Unknown loss_family: {loss_family}")

    # Auxiliary Total-Catch (FS + LS) multi-task representation & joint-dispatch head
    bce_tot = F.binary_cross_entropy_with_logits(logit_p_tot, z_tot_b.expand_as(logit_p_tot), reduction="none")
    w_tot_pos = w_vis * z_tot_b
    reg_tot = F.smooth_l1_loss(eta_tot, u_tot_b.expand_as(eta_tot), reduction="none", beta=0.5)
    loss_aux = 0.60 * ((bce_tot * w_vis).sum() / vis_denom + (reg_tot * w_tot_pos).sum() / (w_tot_pos.sum() + 1.0))

    return loss_h1 + loss_h2 + loss_aux


@torch.no_grad()
def decode_hurdle_outputs(out_f: torch.Tensor, loss_family: str) -> tuple[torch.Tensor, ...]:
    """Decode raw network outputs (T, G, 6, 60, 80) to unified scale predictions."""
    p_fs = torch.sigmoid(out_f[:, :, 0])
    if loss_family == "lognormal":
        u_catch = F.relu(out_f[:, :, 1])
        u_cpue = F.relu(out_f[:, :, 2])
    elif loss_family == "tweedie":
        m_catch = 100.0 * torch.exp(torch.clamp(out_f[:, :, 1], -4.5, 6.0))
        m_cpue = 100.0 * torch.exp(torch.clamp(out_f[:, :, 2], -4.5, 6.5))
        u_catch = torch.log1p(m_catch)
        u_cpue = torch.log1p(m_cpue)
    elif loss_family == "poisson_offset":
        u_catch = F.relu(out_f[:, :, 1])
        m_cpue = 100.0 * torch.exp(torch.clamp(out_f[:, :, 2], -4.5, 6.0))
        u_cpue = torch.log1p(m_cpue)
    else:
        raise ValueError(loss_family)

    aleatoric_std = torch.exp(0.5 * torch.clamp(out_f[:, :, 3], -2.5, 2.0))
    p_tot = torch.sigmoid(out_f[:, :, 4])
    u_tot = F.relu(out_f[:, :, 5])
    return p_fs, u_catch, u_cpue, aleatoric_std, p_tot, u_tot


def train_hurdle_subensemble(
    model: nn.Module,
    X_tr: torch.Tensor,
    P_tr: torch.Tensor,
    targets_tr: dict[str, torch.Tensor],
    ipw_tr: torch.Tensor,
    member_w: torch.Tensor,
    loss_family: str,
    epochs: int,
    batch_size: int,
    lr: float,
) -> tuple[nn.Module, torch.Tensor]:
    """Train G=32 Hurdle models in parallel with bfloat16 Tensor Cores."""
    device = X_tr.device
    ema_model = deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3.0e-2)
    n_train = X_tr.shape[0]
    steps_per_ep = (n_train + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.04)

    loss_log = torch.zeros(total_steps, device=device, dtype=torch.float32)
    step = 0
    model.train()

    for ep in range(epochs):
        perm = torch.randperm(n_train, device=device)
        for b0 in range(0, n_train, batch_size):
            idx = perm[b0 : b0 + batch_size]
            xb = X_tr[idx]
            pb = P_tr[idx]
            wb = member_w[:, idx].t().unsqueeze(-1).unsqueeze(-1)  # (B, G, 1, 1)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb, pb)  # (B, G, 6, 60, 80)

            loss = compute_hurdle_loss(
                out_f=out.float(),
                a_b=targets_tr["a"][idx].unsqueeze(1),
                z_fs_b=targets_tr["z_fs"][idx].unsqueeze(1),
                y_fs_b=targets_tr["y_fs"][idx].unsqueeze(1),
                u_catch_b=targets_tr["u_catch"][idx].unsqueeze(1),
                r_cpue_b=targets_tr["r_cpue"][idx].unsqueeze(1),
                u_cpue_b=targets_tr["u_cpue"][idx].unsqueeze(1),
                eff_k_b=targets_tr["eff_k"][idx].unsqueeze(1),
                z_tot_b=targets_tr["z_tot"][idx].unsqueeze(1),
                u_tot_b=targets_tr["u_tot"][idx].unsqueeze(1),
                ipw_b=ipw_tr[idx].unsqueeze(1),
                member_wb=wb,
                loss_family=loss_family,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ep >= epochs // 4:
                update_ema(ema_model, model, decay=0.98)
            else:
                update_ema(ema_model, model, decay=0.90)
            loss_log[step] = loss.detach()
            step += 1

    return ema_model, loss_log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="iotc_grid.npz")
    parser.add_argument("--g-per-arch", type=int, default=32, help="Models per architecture (total ensemble = 2*G)")
    parser.add_argument("--c-hid", type=int, default=64, help="Hidden channels per ensemble member")
    parser.add_argument("--batch-size", type=int, default=112)
    parser.add_argument("--prop-epochs", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=130)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(os.environ["OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")

    # 1. Preload entire dataset onto GPU VRAM immediately
    grid_np = np.load(args.data)["grid"].astype(np.float32)
    grid = torch.from_numpy(grid_np).to(device)  # (492, 4, 60, 80)

    # 2. Construct causal spatiotemporal tensors on GPU + runtime zero-leakage proof
    X_raw, P_raw = build_causal_features(grid)
    verify_zero_leakage_causality(grid, X_raw, P_raw)

    # Splits over X_raw (index 0 -> t=60 [1990-01], 336 -> t=396 [2018-01], 384 -> t=444 [2022-01])
    # Proper Train : idx 0..335   (t = 60..395, 336 months)
    # Validation   : idx 336..383 (t = 396..443, 48 months)
    # Held-Out Test: idx 384..431 (t = 444..491, 48 months)
    n_train = 336

    # Active ocean mask for normalization & propensity training: strictly from t < 396 (5x5 dilated)
    ocean_396 = ((grid[:396, 0] + grid[:396, 1] + grid[:396, 2]).sum(dim=0) > 0).float()
    ocean_dilated = (F.max_pool2d(ocean_396.view(1, 1, 60, 80), kernel_size=5, stride=1, padding=2).view(60, 80) > 0).float()
    ocean_bool = ocean_dilated > 0.5

    # Channel normalization strictly on Proper Train (0..335) active ocean pixels
    X_tr_ocean = X_raw[:n_train][:, :, ocean_bool]  # (336, C_in, N_ocean)
    x_mean = X_tr_ocean.mean(dim=(0, 2)).view(1, -1, 1, 1)
    x_std = X_tr_ocean.std(dim=(0, 2)).view(1, -1, 1, 1) + 1e-5
    X_norm = (X_raw - x_mean) / x_std

    P_tr_ocean = P_raw[:n_train][:, :, ocean_bool]
    p_mean = P_tr_ocean.mean(dim=(0, 2)).view(1, -1, 1, 1)
    p_std = P_tr_ocean.std(dim=(0, 2)).view(1, -1, 1, 1) + 1e-5
    P_norm = (P_raw - p_mean) / p_std

    c_in = X_norm.shape[1]
    c_prior = P_norm.shape[1]
    g = args.g_per_arch
    m_total = 2 * g

    # Targets aligned with t = 60..491
    eff_all = grid[60:, 0]
    fs_all = grid[60:, 1]
    ls_all = grid[60:, 2]
    tot_all = fs_all + ls_all
    eff_k_all = eff_all / 1000.0

    a_all = (eff_all > 0).float()
    log_eff_k_all = torch.log1p(eff_k_all)
    z_fs_all = (fs_all > 0).float()
    u_catch_all = torch.log1p(fs_all)
    r_cpue_all = fs_all / (eff_k_all + 0.02)
    u_cpue_all = torch.log1p(r_cpue_all)
    z_tot_all = (tot_all > 0).float()
    u_tot_all = torch.log1p(tot_all)

    X_tr, P_tr = X_norm[:n_train], P_norm[:n_train]
    X_eval, P_eval = X_norm[n_train:], P_norm[n_train:]  # 96 months: 48 Val + 48 Test

    targets_tr = {
        "a": a_all[:n_train],
        "z_fs": z_fs_all[:n_train],
        "y_fs": fs_all[:n_train],
        "u_catch": u_catch_all[:n_train],
        "r_cpue": r_cpue_all[:n_train],
        "u_cpue": u_cpue_all[:n_train],
        "eff_k": eff_k_all[:n_train],
        "z_tot": z_tot_all[:n_train],
        "u_tot": u_tot_all[:n_train],
    }

    # Candidate sea mask (2015-01..2021-12, t=360..443) for compact per-member prediction export
    sea_mask = ((grid[360:444, 0] + grid[360:444, 1] + grid[360:444, 2]).sum(dim=0) > 0)
    sea_y, sea_x = torch.where(sea_mask)

    # 3. Step A: 64-Member Propensity Score Deep Ensemble (32 ConvNeXt + 32 Dilated-ResUNet)
    prop_w, prop_oob = make_member_bootstrap_weights(m_total, n_train, block_len=6, seed=args.seed + 11, device=device)

    prop_cn = GroupedSpatiotemporalConvNeXt2D(g, c_in, c_prior, args.c_hid, c_out=2, n_blocks=4).to(device)
    ema_prop_cn, log_prop_cn = train_propensity_subensemble(
        prop_cn, X_tr, P_tr, a_all[:n_train], log_eff_k_all[:n_train],
        ocean_dilated, prop_w[:g], args.prop_epochs, args.batch_size, args.lr,
    )
    del prop_cn
    torch.cuda.empty_cache()

    prop_un = GroupedDilatedResUNet2D(g, c_in, c_prior, args.c_hid, c_out=2).to(device)
    ema_prop_un, log_prop_un = train_propensity_subensemble(
        prop_un, X_tr, P_tr, a_all[:n_train], log_eff_k_all[:n_train],
        ocean_dilated, prop_w[g:], args.prop_epochs, args.batch_size, args.lr,
    )
    del prop_un
    torch.cuda.empty_cache()

    with torch.inference_mode():
        # Out-Of-Bag propensity on Proper Train (0..335) for Debiased Stabilized IPW
        tr_out_cn = batched_infer(ema_prop_cn, X_tr, P_tr, args.batch_size)
        tr_out_un = batched_infer(ema_prop_un, X_tr, P_tr, args.batch_size)
        tr_pi_all = torch.sigmoid(torch.cat([tr_out_cn[:, :, 0], tr_out_un[:, :, 0]], dim=1))  # (336, 64, 60, 80)

        oob_w = prop_oob.t().unsqueeze(-1).unsqueeze(-1)  # (336, 64, 1, 1)
        oob_cnt = oob_w.sum(dim=1, keepdim=False)         # (336, 1, 1)
        pi_tr_oob = torch.where(
            oob_cnt > 0,
            (tr_pi_all * oob_w).sum(dim=1) / torch.clamp(oob_cnt, min=1.0),
            tr_pi_all.mean(dim=1),
        )  # (336, 60, 80)

        # Stabilized IPW on visited cells: clip(pi_bar_t / pi_oob, 0.25, 4.0), normalized to mean 1.0 per month
        a_tr = a_all[:n_train]
        pi_bar_t = (a_tr * ocean_dilated).sum(dim=(1, 2), keepdim=True) / ocean_dilated.sum()
        raw_sipw = torch.clamp((pi_bar_t + 0.01) / (pi_tr_oob + 0.01), 0.25, 4.0)
        vis_cnt_t = torch.clamp(a_tr.sum(dim=(1, 2), keepdim=True), min=1.0)
        vis_sum_t = torch.clamp((raw_sipw * a_tr).sum(dim=(1, 2), keepdim=True), min=1e-6)
        sipw_tr = raw_sipw * (vis_cnt_t / vis_sum_t)
        ones_ipw_tr = torch.ones_like(sipw_tr)

        # Val + Test (96 months) Propensity predictions
        ev_out_cn = batched_infer(ema_prop_cn, X_eval, P_eval, args.batch_size)
        ev_out_un = batched_infer(ema_prop_un, X_eval, P_eval, args.batch_size)
        ev_pi_members = torch.sigmoid(torch.cat([ev_out_cn[:, :, 0], ev_out_un[:, :, 0]], dim=1))   # (96, 64, 60, 80)
        ev_eff_members = F.relu(torch.cat([ev_out_cn[:, :, 1], ev_out_un[:, :, 1]], dim=1))         # (96, 64, 60, 80)

        pi_eval_mean = ev_pi_members.mean(dim=1)
        pi_eval_std = ev_pi_members.std(dim=1)
        eff_eval_mean = ev_eff_members.mean(dim=1)

    del ema_prop_cn, ema_prop_un, tr_pi_all
    torch.cuda.empty_cache()

    # 4. Step B: Four 64-Member Parallel Spatiotemporal Hurdle Deep Ensembles (256 models)
    variants = [
        ("no_ipw", "lognormal", ones_ipw_tr, 101),
        ("ipw_lognormal", "lognormal", sipw_tr, 202),
        ("ipw_tweedie", "tweedie", sipw_tr, 303),
        ("ipw_poisson_offset", "poisson_offset", sipw_tr, 404),
    ]

    export_arrays: dict[str, np.ndarray] = {
        "sea_y": sea_y.cpu().numpy().astype(np.int32),
        "sea_x": sea_x.cpu().numpy().astype(np.int32),
        "pi_eval_mean": pi_eval_mean.cpu().numpy().astype(np.float32),
        "pi_eval_std": pi_eval_std.cpu().numpy().astype(np.float32),
        "eff_eval_mean": eff_eval_mean.cpu().numpy().astype(np.float32),
        "pi_eval_members_sea": ev_pi_members[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16),
        "sipw_train_visited": sipw_tr[a_tr > 0.5].cpu().numpy().astype(np.float32),
    }
    loss_summary: dict[str, dict[str, float]] = {
        "propensity": {
            "convnext_start": float(log_prop_cn[0].cpu()),
            "convnext_end": float(log_prop_cn[-1].cpu()),
            "resunet_start": float(log_prop_un[0].cpu()),
            "resunet_end": float(log_prop_un[-1].cpu()),
        }
    }

    for v_name, loss_fam, ipw_tensor, seed_off in variants:
        torch.manual_seed(args.seed + seed_off)
        hw, _ = make_member_bootstrap_weights(m_total, n_train, block_len=6, seed=args.seed + seed_off, device=device)

        h_cn = GroupedSpatiotemporalConvNeXt2D(g, c_in, c_prior, args.c_hid, c_out=6, n_blocks=4).to(device)
        ema_cn, l_cn = train_hurdle_subensemble(
            h_cn, X_tr, P_tr, targets_tr, ipw_tensor, hw[:g],
            loss_family=loss_fam, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        )
        del h_cn
        torch.cuda.empty_cache()

        h_un = GroupedDilatedResUNet2D(g, c_in, c_prior, args.c_hid, c_out=6).to(device)
        ema_un, l_un = train_hurdle_subensemble(
            h_un, X_tr, P_tr, targets_tr, ipw_tensor, hw[g:],
            loss_family=loss_fam, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        )
        del h_un
        torch.cuda.empty_cache()

        with torch.inference_mode():
            out_cn = batched_infer(ema_cn, X_eval, P_eval, args.batch_size)
            out_un = batched_infer(ema_un, X_eval, P_eval, args.batch_size)
            out_all = torch.cat([out_cn, out_un], dim=1)  # (96, 64, 6, 60, 80)
            p_fs, u_catch, u_cpue, alea_std, p_tot, u_tot = decode_hurdle_outputs(out_all, loss_fam)

            # Save per-member predictions on candidate sea cells (96, 64, N_sea) in compact float16
            export_arrays[f"{v_name}_p_fs_sea"] = p_fs[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16)
            export_arrays[f"{v_name}_u_catch_sea"] = u_catch[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16)
            export_arrays[f"{v_name}_u_cpue_sea"] = u_cpue[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16)
            export_arrays[f"{v_name}_alea_sea"] = alea_std[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16)
            export_arrays[f"{v_name}_p_tot_sea"] = p_tot[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16)
            export_arrays[f"{v_name}_u_tot_sea"] = u_tot[:, :, sea_y, sea_x].cpu().numpy().astype(np.float16)

            # Full 60x80 ensemble mean maps for spatial diagnostics
            export_arrays[f"{v_name}_p_fs_map"] = p_fs.mean(dim=1).cpu().numpy().astype(np.float16)
            export_arrays[f"{v_name}_u_cpue_map"] = u_cpue.mean(dim=1).cpu().numpy().astype(np.float16)

        loss_summary[v_name] = {
            "convnext_start": float(l_cn[0].cpu()),
            "convnext_end": float(l_cn[-1].cpu()),
            "resunet_start": float(l_un[0].cpu()),
            "resunet_end": float(l_un[-1].cpu()),
        }

        if v_name == "ipw_lognormal":
            torch.save(
                {
                    "convnext_state": {k: v.half().cpu() for k, v in ema_cn.state_dict().items()},
                    "resunet_state": {k: v.half().cpu() for k, v in ema_un.state_dict().items()},
                },
                out_dir / "checkpoint_ipw_lognormal.pt",
            )

        del ema_cn, ema_un, out_cn, out_un, out_all
        torch.cuda.empty_cache()

    torch.cuda.synchronize()
    elapsed = time.time() - t_start
    peak_mem_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    np.savez_compressed(out_dir / "predictions_val_test.npz", **export_arrays)

    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "elapsed_sec": round(elapsed, 2),
        "peak_allocated_mib": round(peak_mem_mib, 1),
        "n_features": int(c_in),
        "n_priors": int(c_prior),
        "ensemble_members_per_variant": int(m_total),
        "total_deep_models_trained": int(m_total * (1 + len(variants))),
        "args": vars(args),
        "loss_summary": loss_summary,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE in {elapsed:.2f}s | Peak VRAM: {peak_mem_mib:.1f} MiB | Models trained: {meta['total_deep_models_trained']}")


if __name__ == "__main__":
    main()
