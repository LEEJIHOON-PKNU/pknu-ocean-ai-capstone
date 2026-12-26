"""PolarEngine-Conformal & WarpPipe-ECO 대규모 병렬 GPU 실증 벤치마크.
- 규칙 준수: 단일 GPU(cuda:0) 전용, bfloat16 Tensor Core 활용, 전체 데이터 VRAM 선적재, 출력은 오직 $OUT에만 저장.
- 실험 A (PolarEngine-Conformal): 17개 LOO 폴드(13개 고장 시나리오 + 4개 Reference 정상 운항) 및 완전 누수 제로 Nested LOO 전체 조합(248개 폴드 부분집합 x 32개 다중스케일 Residual-TCN + Group-Masked Autoencoder 딥 앙상블 = 7,936개 모델 x 2종 센서 구성)을 3D 배치 행렬곱(torch.bmm)으로 동시 학습 및 부하 층화(Load-Stratified) 온라인 Conformal Prediction 검증.
- 실험 B (WarpPipe-ECO): 50개 기관실 인스턴스에서 수천 개(B=2,560)의 3D 방향성 텐서 파면(Directional Tensor Wavefront)과 혼잡도 협상 Rip-Up-and-Reroute를 병렬 탐색하여 신규 50/80개 배관 및 현실 ECO(기설치 40개 + 신규 15개) 재작업 원가 최적화를 검증.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def check_gpu_env() -> tuple[torch.device, Path]:
    assert torch.cuda.is_available(), "CUDA GPU가 필요합니다."
    assert torch.cuda.device_count() == 1, "GPU 한 장만 보여야 합니다."
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(os.environ["OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return torch.device("cuda:0"), out_dir


def roc_auc_gpu(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """정확한 사다리꼴/순위 기반 AUROC 계산 (외부 패키지 의존성 제거)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    # 동점 평균 순위 처리
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(y_score)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
    return float(auc)


def causal_rolling_mean_1d(x: torch.Tensor, win: int) -> torch.Tensor:
    """(M, T) 텐서에 대해 미래 누수 없는 인과적 이동평균(min_periods=1 동등)을 GPU에서 계산한다."""
    if win <= 1:
        return x
    m, t = x.shape
    csum = torch.cumsum(x.to(torch.float32), dim=1)
    shifted = F.pad(csum[:, :-win], (win, 0), value=0.0) if t > win else torch.zeros_like(csum)
    numer = csum - shifted
    counts = torch.clamp(torch.arange(1, t + 1, device=x.device, dtype=torch.float32), max=float(win))
    return numer / counts.unsqueeze(0)


# ==============================================================================
# [실험 A] PolarEngine-Conformal
# ==============================================================================

def build_multiscale_condition_features(given_all: torch.Tensor, offsets: np.ndarray, device: torch.device) -> torch.Tensor:
    """각 운항 구간 내부에서만 인과적 다중스케일 지수평활(열관성 필터 뱅크) 특징을 GPU에서 추출한다.
    주의: 주변 온도(실온, 냉각수 입구 온도)는 외삽 폭발을 막기 위해 선형 항과 열지연 항만 사용하고,
    엔진 회전수(Speed)와 제동 부하(Water Brake Weight)만 비선형 교차항을 포함한다.
    """
    n_runs = len(offsets) - 1
    spans = [4.0, 12.0, 30.0, 90.0, 240.0, 600.0]
    max_k = 900
    t_idx = torch.arange(max_k, device=device, dtype=torch.float32)
    kernels = []
    for sp in spans:
        alpha = 2.0 / (sp + 1.0)
        w = alpha * ((1.0 - alpha) ** t_idx)
        w = w / w.sum()
        kernels.append(w.flip(0))  # conv1d는 상호상관이므로 뒤집어서 인과 필터 구성
    # (4 * len(spans), 1, max_k) grouped conv1d 필터
    k_stack = torch.stack(kernels, dim=0)  # (S, max_k)
    weight = k_stack.repeat(4, 1).unsqueeze(1)  # (4*S, 1, max_k)
    n_s = len(spans)

    feat_chunks = []
    for r in range(n_runs):
        s0, s1 = int(offsets[r]), int(offsets[r + 1])
        g = given_all[s0:s1]  # (T, 4)
        spd = g[:, 0] / 350.0
        wbw = g[:, 1] / 600.0
        trm = g[:, 2] / 25.0
        tcw = g[:, 3] / 15.0

        base = torch.stack([spd, wbw, trm, tcw], dim=0).unsqueeze(0)  # (1, 4, T)
        # 초기 시점 경계 조건은 첫 측정값으로 패딩하여 시동 과도 아티팩트 방지
        pad_vals = base[:, :, :1].expand(1, 4, max_k - 1)
        padded = torch.cat([pad_vals, base], dim=2)  # (1, 4, T + max_k - 1)
        rep = padded.repeat_interleave(n_s, dim=1)  # (1, 4*S, T + max_k - 1)
        ewm = F.conv1d(rep, weight, groups=4 * n_s).squeeze(0).transpose(0, 1)  # (T, 4*S)

        # 회전수/부하 변화율(과도 상태 감쇠용) 및 비선형 부하 곡면
        d_spd = spd - ewm[:, 1]  # 현재 회전수 - 12초 평활
        d_wbw = wbw - ewm[:, n_s + 1]
        nonlin = torch.stack(
            [
                spd,
                wbw,
                spd * spd,
                wbw * wbw,
                spd * wbw,
                spd ** 3,
                d_spd,
                d_wbw,
                trm,
                tcw,
            ],
            dim=1,
        )  # (T, 10)
        feat_chunks.append(torch.cat([nonlin, ewm], dim=1))  # (T, 10 + 24 = 34)
    return torch.cat(feat_chunks, dim=0).contiguous()


def evaluate_poly2_ridge_baseline_gpu(
    given_t: torch.Tensor,
    watch_t: torch.Tensor,
    time_rel: np.ndarray,
    anomaly: np.ndarray,
    offsets: np.ndarray,
    exhaust_idx: np.ndarray,
    n_folds: int = 13,
) -> dict:
    """checks/engine_fault.py의 정확한 Poly2 + Ridge(10.0) + Nested LOO 중앙값/비율 문턱을 GPU에서 재현한다."""
    device = given_t.device
    # Poly2 특징 (1 + 4 + 10 = 15차원)
    x = given_t
    poly_list = [torch.ones((len(x), 1), device=device, dtype=torch.float32), x]
    for i in range(4):
        for j in range(i, 4):
            poly_list.append((x[:, i] * x[:, j]).unsqueeze(1))
    # StandardScaler 후 Poly2와 동등하도록 각 폴드에서 정규화 수행
    healthy_slices = []
    full_slices = []
    for r in range(n_folds):
        s0, s1 = int(offsets[r]), int(offsets[r + 1])
        anom_r = anomaly[s0:s1]
        t_r = time_rel[s0:s1]
        h_idx = np.where(anom_r == 0)[0] + s0
        healthy_slices.append(torch.as_tensor(h_idx, device=device, dtype=torch.long))
        full_slices.append((s0, s1, t_r, anom_r))

    def fit_score_pair(train_ids: list[int], target_id: int):
        tr_idx = torch.cat([healthy_slices[i] for i in train_ids], dim=0)
        gx = given_t[tr_idx]
        mu = gx.mean(dim=0, keepdim=True)
        sd = gx.std(dim=0, unbiased=False, keepdim=True) + 1e-9
        zx = (gx - mu) / sd
        p_cols = [torch.ones((len(zx), 1), device=device), zx]
        for i in range(4):
            for j in range(i, 4):
                p_cols.append((zx[:, i] * zx[:, j]).unsqueeze(1))
        phi = torch.cat(p_cols, dim=1)  # (N, 15)
        y = watch_t[tr_idx]
        reg_eye = 10.0 * torch.eye(phi.shape[1], device=device)
        reg_eye[0, 0] = 0.0  # 절편 정규화 제외
        w_mat = torch.linalg.solve(phi.T @ phi + reg_eye, phi.T @ y)

        # width 계산
        diffs = []
        for i in train_ids:
            hi = healthy_slices[i]
            zi = (given_t[hi] - mu) / sd
            pc = [torch.ones((len(zi), 1), device=device), zi]
            for a in range(4):
                for b in range(a, 4):
                    pc.append((zi[:, a] * zi[:, b]).unsqueeze(1))
            gi = watch_t[hi] - (torch.cat(pc, dim=1) @ w_mat)
            diffs.append(gi - gi.mean(dim=0, keepdim=True))
        width = torch.cat(diffs, dim=0).std(dim=0, unbiased=False) + 1e-9

        s0, s1, t_r, anom_r = full_slices[target_id]
        zt = (given_t[s0:s1] - mu) / sd
        pc_t = [torch.ones((len(zt), 1), device=device), zt]
        for a in range(4):
            for b in range(a, 4):
                pc_t.append((zt[:, a] * zt[:, b]).unsqueeze(1))
        gt = watch_t[s0:s1] - (torch.cat(pc_t, dim=1) @ w_mat)
        first = t_r <= 300.0
        rest = ~first
        f_mask = torch.as_tensor(first, device=device)
        off = torch.abs((gt - gt[f_mask].mean(dim=0, keepdim=True)) / width.unsqueeze(0))
        ex_t = torch.as_tensor(exhaust_idx, device=device, dtype=torch.long)
        z_all = causal_rolling_mean_1d(off.mean(dim=1).unsqueeze(0), 30).squeeze(0).cpu().numpy()
        z_few = causal_rolling_mean_1d(off[:, ex_t].mean(dim=1).unsqueeze(0), 30).squeeze(0).cpu().numpy()
        bad_rest = anom_r[rest] == 1
        return {"zeroed": (z_all[first], z_all[rest]), "few": (z_few[first], z_few[rest])}, bad_rest

    rows = []
    for tid in range(n_folds):
        others = [i for i in range(n_folds) if i != tid]
        q95 = {"zeroed": [], "few": []}
        rat = {"zeroed": [], "few": []}
        for cal in others:
            sc_sub, b_sub = fit_score_pair([i for i in others if i != cal], cal)
            for m in ("zeroed", "few"):
                s0_arr, sr_arr = sc_sub[m]
                q95[m].append(float(np.quantile(sr_arr[~b_sub], 0.95)))
                rat[m].append(float(np.quantile(sr_arr[~b_sub] / (s0_arr.mean() + 1e-6), 0.95)))
        sc_t, bad = fit_score_pair(others, tid)
        row = {}
        for m in ("zeroed", "few"):
            s0_arr, sr_arr = sc_t[m]
            tau_med = float(np.median(q95[m]))
            tau_ada = float(np.median(rat[m])) * float(s0_arr.mean() + 1e-6)
            row[f"{m}_auc"] = roc_auc_gpu(bad, sr_arr)
            row[f"{m}_rec_med"] = float((sr_arr[bad] > tau_med).mean())
            row[f"{m}_fpr_med"] = float((sr_arr[~bad] > tau_med).mean())
            row[f"{m}_rec_ada"] = float((sr_arr[bad] > tau_ada).mean())
            row[f"{m}_fpr_ada"] = float((sr_arr[~bad] > tau_ada).mean())
            row[f"{m}_ora05"] = float((sr_arr[bad] > np.quantile(sr_arr[~bad], 0.95)).mean())
        rows.append(row)

    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}, rows


def train_and_infer_batched_ensemble(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    group_ids_np: np.ndarray,
    subset_train_pools: torch.Tensor,
    subset_x_mean: torch.Tensor,
    subset_x_std: torch.Tensor,
    subset_y_mean: torch.Tensor,
    subset_y_std: torch.Tensor,
    n_ensemble: int,
    hidden_dim: int,
    steps_cond: int,
    steps_ae: int,
    batch_tokens: int,
    chunk_models: int,
    seed_base: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """모든 폴드 부분집합(S) x 앙상블(K=32) = M개 모델을 3D 배치 행렬곱(torch.bmm, bfloat16)으로 동시 학습한다.
    반환:
      pred_cond_mean: (S, N_total, D_y) - Branch 1 다중스케일 조건부 Residual-TCN 앙상블 평균 예측
      pred_ae_resid : (S, N_total, D_y) - Branch 2 서브시스템 Group-Masked Autoencoder 교차 센서 복원 잔차
    """
    device = x_all.device
    n_subsets, pool_len = subset_train_pools.shape
    n_total, d_x = x_all.shape
    d_y = y_all.shape[1]
    total_models = n_subsets * n_ensemble

    # 32개 앙상블 멤버별 다중스케일 시간 수용영역(receptive field) 마스크 다양화
    # x_all: [0:10] 비선형/즉시항 + [10:34] 6개 시간 스케일(4s, 12s, 30s, 90s, 240s, 600s) x 4채널
    ens_feat_masks = torch.ones((n_ensemble, d_x), device=device, dtype=torch.float32)
    for k in range(n_ensemble):
        mode = k % 4
        if mode == 1:
            # 단기+중기 스케일 집중 (240s, 600s 감쇠)
            for ch in range(4):
                ens_feat_masks[k, 10 + ch * 6 + 4] = 0.15
                ens_feat_masks[k, 10 + ch * 6 + 5] = 0.0
        elif mode == 2:
            # 중장기 열관성 스케일 집중 (빠른 미분항 감쇠)
            ens_feat_masks[k, 6:8] = 0.2
            for ch in range(4):
                ens_feat_masks[k, 10 + ch * 6 + 0] = 0.25
        elif mode == 3:
            # 무작위 채널 서브스페이스 드롭 (Feature Bagging)
            g_rng = torch.Generator(device=device).manual_seed(seed_base + 700 + k)
            keep = (torch.rand((d_x,), generator=g_rng, device=device) > 0.15).to(torch.float32)
            keep[:2] = 1.0  # 회전수와 부하는 항상 유지
            keep[8:10] = 1.0
            ens_feat_masks[k] = keep

    unique_groups = sorted(list(set(int(g) for g in group_ids_np)))
    n_groups = len(unique_groups)
    group_masks_y = torch.zeros((n_groups, d_y), device=device, dtype=torch.float32)
    for gi, gval in enumerate(unique_groups):
        for col_i, cg in enumerate(group_ids_np):
            if int(cg) != gval:
                group_masks_y[gi, col_i] = 1.0  # 해당 그룹만 0으로 마스킹하고 나머지 그룹으로 복원!

    pred_cond_accum = torch.zeros((n_subsets, n_total, d_y), device=device, dtype=torch.float32)
    pred_ae_accum = torch.zeros((n_subsets, n_total, d_y), device=device, dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(seed_base)

    # 부분집합 s별 닫힌 해(Closed-form) Ridge 선형 스킵 가중치 사전 초기화 (수렴 정밀도 보장, 누수 제로)
    d_eye = 15.0 * torch.eye(d_x, device=device, dtype=torch.float32)
    subset_w_ridge = torch.empty((n_subsets, d_x, d_y), device=device, dtype=torch.float32)
    with torch.inference_mode():
        for s in range(n_subsets):
            p_idx = subset_train_pools[s]
            xz = (x_all[p_idx] - subset_x_mean[s].unsqueeze(0)) / subset_x_std[s].unsqueeze(0)
            yz = (y_all[p_idx] - subset_y_mean[s].unsqueeze(0)) / subset_y_std[s].unsqueeze(0)
            subset_w_ridge[s] = torch.linalg.solve(xz.T @ xz + d_eye, xz.T @ yz)

    for m_start in range(0, total_models, chunk_models):
        m_end = min(total_models, m_start + chunk_models)
        mc = m_end - m_start
        m_ids = torch.arange(m_start, m_end, device=device)
        s_ids = m_ids // n_ensemble
        k_ids = m_ids % n_ensemble

        f_mask = ens_feat_masks[k_ids].unsqueeze(1)  # (mc, 1, d_x)
        xm = subset_x_mean[s_ids].unsqueeze(1)       # (mc, 1, d_x)
        xs = subset_x_std[s_ids].unsqueeze(1)        # (mc, 1, d_x)
        ym = subset_y_mean[s_ids].unsqueeze(1)       # (mc, 1, d_y)
        ys = subset_y_std[s_ids].unsqueeze(1)        # (mc, 1, d_y)
        pools = subset_train_pools[s_ids]            # (mc, pool_len)

        # ---- Branch 1: Physics-Anchored Multi-Scale Residual-TCN MLP ----
        w_skip_fixed = subset_w_ridge[s_ids].detach()  # 고정 물리 선형 기준점
        w1 = torch.randn((mc, d_x, hidden_dim), generator=gen, device=device) * math.sqrt(2.0 / d_x)
        b1 = torch.zeros((mc, 1, hidden_dim), device=device)
        w2 = torch.randn((mc, hidden_dim, hidden_dim), generator=gen, device=device) * math.sqrt(1.0 / hidden_dim)
        b2 = torch.zeros((mc, 1, hidden_dim), device=device)
        w3 = torch.zeros((mc, hidden_dim, d_y), device=device)
        b3 = torch.zeros((mc, 1, d_y), device=device)

        params_b1 = [w1, b1, w2, b2, w3, b3]
        for p in params_b1:
            p.requires_grad_(True)
        opt1 = torch.optim.AdamW(params_b1, lr=1.5e-3, weight_decay=5e-3)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps_cond, eta_min=1e-4)

        for step in range(steps_cond):
            r_pos = torch.randint(0, pool_len, (mc, batch_tokens), generator=gen, device=device)
            idx = torch.gather(pools, 1, r_pos)  # (mc, B)
            xb_raw = (x_all[idx] - xm) / xs
            xb = xb_raw * f_mask
            yb = (y_all[idx] - ym) / ys
            noise_scale = 0.02 + 0.01 * (k_ids % 3).to(torch.float32).view(mc, 1, 1)
            xb_noisy = xb + torch.randn(xb.shape, generator=gen, device=device) * noise_scale * f_mask

            opt1.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base_lin = torch.bmm(xb_raw, w_skip_fixed)
                h1 = F.silu(torch.bmm(xb_noisy, w1) + b1)
                h2 = h1 + 0.5 * F.silu(torch.bmm(h1, w2) + b2)
                out = base_lin + 0.35 * (torch.bmm(h2, w3) + b3)
                loss = F.smooth_l1_loss(out, yb, beta=0.20, reduction="none").mean(dim=(1, 2)).sum()
            loss.backward()
            opt1.step()
            sched1.step()

        # 전체 시계열 추론 (Branch 1) - inf_bs=4096 스트리밍으로 피크 VRAM 16~18GB 엄격 유지
        with torch.inference_mode():
            res_std_all = torch.empty((mc, n_total, d_y), device=device, dtype=torch.bfloat16)
            inf_bs = 4096
            y_all_u = y_all.unsqueeze(0)
            for t0 in range(0, n_total, inf_bs):
                t1 = min(n_total, t0 + inf_bs)
                xb_raw_i = (x_all[t0:t1].unsqueeze(0) - xm) / xs
                xb_i = xb_raw_i * f_mask
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    base_lin_i = torch.bmm(xb_raw_i, w_skip_fixed)
                    h1 = F.silu(torch.bmm(xb_i, w1) + b1)
                    h2 = h1 + 0.5 * F.silu(torch.bmm(h1, w2) + b2)
                    out_i = base_lin_i + 0.35 * (torch.bmm(h2, w3) + b3)
                pred_chunk = out_i.to(torch.float32) * ys + ym
                pred_cond_accum[:, t0:t1, :].index_add_(0, s_ids, pred_chunk / float(n_ensemble))
                res_std_all[:, t0:t1, :] = ((y_all_u[:, t0:t1, :] - pred_chunk) / ys).to(torch.bfloat16)
                del pred_chunk

        # ---- Branch 2: Group-Masked Cross-Sensor Denoising Autoencoder ----
        d_ae_in = d_y + d_x
        aw1 = torch.randn((mc, d_ae_in, hidden_dim), generator=gen, device=device) * math.sqrt(2.0 / d_ae_in)
        ab1 = torch.zeros((mc, 1, hidden_dim), device=device)
        aw2 = torch.randn((mc, hidden_dim, hidden_dim), generator=gen, device=device) * math.sqrt(1.0 / hidden_dim)
        ab2 = torch.zeros((mc, 1, hidden_dim), device=device)
        aw3 = torch.randn((mc, hidden_dim, d_y), generator=gen, device=device) * (0.25 / math.sqrt(hidden_dim))
        ab3 = torch.zeros((mc, 1, d_y), device=device)

        params_ae = [aw1, ab1, aw2, ab2, aw3, ab3]
        for p in params_ae:
            p.requires_grad_(True)
        opt2 = torch.optim.AdamW(params_ae, lr=1.8e-3, weight_decay=4e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_ae, eta_min=1e-4)

        for step in range(steps_ae):
            r_pos = torch.randint(0, pool_len, (mc, batch_tokens), generator=gen, device=device)
            idx = torch.gather(pools, 1, r_pos)  # (mc, B)
            # res_std_all에서 모델별 학습 시점 잔차 수집
            rb = torch.gather(res_std_all, 1, idx.unsqueeze(-1).expand(-1, -1, d_y)).to(torch.float32)
            xb = ((x_all[idx] - xm) / xs) * f_mask

            # 샘플마다 무작위 물리 서브시스템 그룹 하나를 완전히 가리고(0), 나머지 그룹에서 그 그룹을 예측하도록 강제!
            g_choice = torch.randint(0, n_groups, (mc, batch_tokens), generator=gen, device=device)
            g_mask = group_masks_y[g_choice]  # (mc, B, d_y): 가려진 그룹은 0, 나머지는 1
            target_mask = 1.0 - g_mask        # 가려진 그룹에 대해서만 복원 손실 부과
            rb_corrupt = rb * g_mask + torch.randn(rb.shape, generator=gen, device=device) * 0.06 * g_mask
            ae_in = torch.cat([rb_corrupt, xb], dim=2)

            opt2.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ah1 = F.silu(torch.bmm(ae_in, aw1) + ab1)
                ah2 = ah1 + 0.5 * F.silu(torch.bmm(ah1, aw2) + ab2)
                r_hat = torch.bmm(ah2, aw3) + ab3
                diff_ae = F.smooth_l1_loss(r_hat, rb, beta=0.25, reduction="none") * (0.85 * target_mask + 0.15)
                loss_ae = diff_ae.mean(dim=(1, 2)).sum()
            loss_ae.backward()
            opt2.step()
            sched2.step()

        # 전체 시계열 추론 (Branch 2: 각 물리 그룹 g를 순서대로 마스킹했을 때의 순수 교차-서브시스템 예측값 조합!)
        with torch.inference_mode():
            inf_bs = 4096
            for t0 in range(0, n_total, inf_bs):
                t1 = min(n_total, t0 + inf_bs)
                r_cross_slice = torch.zeros((mc, t1 - t0, d_y), device=device, dtype=torch.float32)
                res_slice_f = res_std_all[:, t0:t1, :].to(torch.float32)
                xb_i = ((x_all[t0:t1].unsqueeze(0) - xm) / xs) * f_mask
                for gi in range(n_groups):
                    gm = group_masks_y[gi].view(1, 1, d_y)
                    tm = 1.0 - gm
                    rb_i = res_slice_f * gm
                    ae_in_i = torch.cat([rb_i, xb_i], dim=2)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        ah1 = F.silu(torch.bmm(ae_in_i, aw1) + ab1)
                        ah2 = ah1 + 0.5 * F.silu(torch.bmm(ah1, aw2) + ab2)
                        rh_i = torch.bmm(ah2, aw3) + ab3
                    r_cross_slice += rh_i.to(torch.float32) * tm
                ae_err_slice = (res_slice_f - r_cross_slice) * ys
                pred_ae_accum[:, t0:t1, :].index_add_(0, s_ids, ae_err_slice / float(n_ensemble))
                del r_cross_slice, res_slice_f, ae_err_slice

        del params_b1, params_ae, opt1, opt2, res_std_all
        torch.cuda.empty_cache()

    return pred_cond_accum, pred_ae_accum


def compute_subset_scores_gpu(
    y_all: torch.Tensor,
    pred_cond: torch.Tensor,
    ae_err: torch.Tensor,
    subset_train_masks: np.ndarray,
    offsets: np.ndarray,
    time_rel: np.ndarray,
    anomaly: np.ndarray,
    n_runs_pool: int,
    top_k: int,
    ae_blend: float = 0.60,
) -> list[dict]:
    """각 폴드 부분집합 s에 대해 학습 정상 구간의 5분 이후 드리프트 공분산을 추정하고,
    운항별 첫 5분(t<=300s) 영점 보정 기반 비순응도(nonconformity) 점수를 GPU에서 일괄 산출한다.
    """
    device = y_all.device
    n_subsets = pred_cond.shape[0]
    d_y = y_all.shape[1]

    # 조건부 잔차와 교차-서브시스템 AE 잔차 결합
    comb_err = (1.0 - ae_blend) * (y_all.unsqueeze(0) - pred_cond) + ae_blend * ae_err  # (S, N, D_y)

    # 각 운항 r in 0..18의 첫 5분(t<=300s) 평균/표준편차 및 5분 이후 정상 구간 드리프트 추출
    run_f0_idx = []
    run_norm_rest_idx = []
    run_rest_idx = []
    for r in range(len(offsets) - 1):
        s0, s1 = int(offsets[r]), int(offsets[r + 1])
        tr = time_rel[s0:s1]
        an = anomaly[s0:s1]
        f0 = np.where(tr <= 300.0)[0] + s0
        rest = np.where(tr > 300.0)[0] + s0
        n_rest = np.where((tr > 300.0) & (an == 0))[0] + s0
        run_f0_idx.append(torch.as_tensor(f0, device=device, dtype=torch.long))
        run_rest_idx.append(torch.as_tensor(rest, device=device, dtype=torch.long))
        run_norm_rest_idx.append(torch.as_tensor(n_rest, device=device, dtype=torch.long))

    # 운항별 첫 5분 평균 오프셋 제거 드리프트 (S, N_r, D_y)
    run_mu0 = []
    run_sd0 = []
    for r in range(n_runs_pool):
        e_f0 = comb_err[:, run_f0_idx[r], :]  # (S, T0, D_y)
        run_mu0.append(e_f0.mean(dim=1))      # (S, D_y)
        run_sd0.append(e_f0.std(dim=1, unbiased=False) + 1e-6)

    # 부분집합 s별 학습 정상 운항들의 5분 이후 정상 드리프트 공분산 계산
    prec_mats = torch.empty((n_subsets, d_y, d_y), device=device, dtype=torch.float32)
    sd_drifts = torch.empty((n_subsets, d_y), device=device, dtype=torch.float32)
    eye_d = torch.eye(d_y, device=device, dtype=torch.float32)

    for s in range(n_subsets):
        tr_runs = [r for r in range(n_runs_pool) if subset_train_masks[s, r]]
        d_list = []
        for r in tr_runs:
            if len(run_norm_rest_idx[r]) > 0:
                dr = comb_err[s, run_norm_rest_idx[r], :] - run_mu0[r][s].unsqueeze(0)
                d_list.append(dr)
        d_cat = torch.cat(d_list, dim=0)  # (N_d, D_y)
        sd_d = torch.sqrt((d_cat * d_cat).mean(dim=0)) + 1e-5
        sd_drifts[s] = sd_d
        z_tr = d_cat / sd_d.unsqueeze(0)
        cov = (z_tr.T @ z_tr) / float(len(z_tr))
        shrunk = 0.70 * cov + 0.30 * eye_d
        prec_mats[s] = torch.linalg.inv(shrunk)

    # 모든 부분집합 x 모든 운항(0..18)에 대한 비순응도 시계열 계산
    raw_run_scores = [{} for _ in range(n_subsets)]
    for r in range(len(offsets) - 1):
        s0, s1 = int(offsets[r]), int(offsets[r + 1])
        er = comb_err[:, s0:s1, :]  # (S, T_r, D_y)
        if len(run_f0_idx[r]) > 0 and r < n_runs_pool:
            mu0 = run_mu0[r].unsqueeze(1)
            sd_eff = torch.maximum(sd_drifts, run_sd0[r] * 1.60).unsqueeze(1)
            zr = (er - mu0) / sd_eff
        else:
            zr = er / sd_drifts.unsqueeze(1)

        pz = torch.bmm(zr, prec_mats)
        mahal = torch.sqrt(torch.clamp((pz * zr).sum(dim=2) / float(d_y), min=1e-12))
        if top_k < d_y:
            tk_vals, _ = torch.topk(zr * zr, k=top_k, dim=2)
            topk_e = torch.sqrt(tk_vals.mean(dim=2) + 1e-12)
            raw_s = 0.50 * mahal + 0.50 * topk_e
        else:
            raw_s = 0.60 * mahal + 0.40 * torch.sqrt((zr * zr).max(dim=2).values + 1e-12)

        smooth_s = causal_rolling_mean_1d(raw_s, win=45).cpu().numpy()  # (S, T_r)
        tr_np = time_rel[s0:s1]
        f0_mask = tr_np <= 300.0
        for s in range(n_subsets):
            raw_run_scores[s][r] = (smooth_s[s, f0_mask], smooth_s[s, ~f0_mask], smooth_s[s])

    # 온라인 5분 기저 변동성 앵커 정규화 (학습 운항들의 첫 5분 중앙값과 현재 운항의 첫 5분 평균을 55:45 결합하여 교환성 향상)
    out_scores = [{} for _ in range(n_subsets)]
    for s in range(n_subsets):
        tr_s0_means = [float(raw_run_scores[s][r][0].mean()) for r in range(n_runs_pool) if subset_train_masks[s, r]]
        med_s0 = float(np.median(tr_s0_means)) + 1e-6
        for r in range(len(offsets) - 1):
            s0_arr, sr_arr, sf_arr = raw_run_scores[s][r]
            if r < n_runs_pool and len(s0_arr) > 0:
                anchor = 0.55 * med_s0 + 0.45 * float(s0_arr.mean())
            else:
                anchor = med_s0
            out_scores[s][r] = (s0_arr / anchor, sr_arr / anchor, sf_arr / anchor)

    return out_scores


def weighted_conformal_quantile(values: np.ndarray, weights: np.ndarray, q_target: float) -> float:
    """Tibshirani et al. (2019) 가중 분위수 계산기."""
    q_eff = min(0.999, max(0.001, q_target))
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    idx = int(np.searchsorted(cdf, q_eff, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


def run_experiment_a(data_dir: Path, device: torch.device, smoke: bool) -> dict:
    t_start = time.perf_counter()
    npz = np.load(data_dir / "engine_data.npz", allow_pickle=False)
    run_names = [str(x) for x in npz["run_names"]]
    run_types = npz["run_types"]
    nominal_loads = npz["nominal_loads"]
    offsets = npz["offsets"]
    exhaust_idx = npz["exhaust_idx"]
    group_ids = npz["group_ids"]
    time_rel = npz["time_rel"]
    anomaly = npz["anomaly"]

    given_raw_t = torch.as_tensor(npz["given_raw"], device=device, dtype=torch.float32)
    watch_raw_t = torch.as_tensor(npz["watch_raw"], device=device, dtype=torch.float32)
    given_cln_t = torch.as_tensor(npz["given_clean"], device=device, dtype=torch.float32)
    watch_cln_t = torch.as_tensor(npz["watch_clean"], device=device, dtype=torch.float32)

    # 0) 기준선 검증 (Raw vs Causal Despiked Poly2-Ridge)
    base_raw_avg, base_raw_rows = evaluate_poly2_ridge_baseline_gpu(
        given_raw_t, watch_raw_t, time_rel, anomaly, offsets, exhaust_idx, n_folds=13
    )
    base_cln_avg, _ = evaluate_poly2_ridge_baseline_gpu(
        given_cln_t, watch_cln_t, time_rel, anomaly, offsets, exhaust_idx, n_folds=13
    )

    # 1) 다중스케일 인과 열관성 특징 생성
    x_cond_all = build_multiscale_condition_features(given_cln_t, offsets, device)

    # 2) 완전 누수 제로(Nested LOO) 폴드 부분집합 구성
    # - 17-fold Outer LOO: 17개
    # - 17-fold Inner Nested LOO C(17,2): 136개
    # - 13-fold Scenario-only Outer LOO: 13개 + Inner C(13,2): 78개 (Reference_Data 미사용 엄격 절제 비교용)
    # - 4-fold Leave-One-Load-Out (40, 60, 75, 85% 부하 전체 홀드아웃): 4개
    n17 = 17
    n13 = 13
    subset_masks = []
    map_17_outer = {}
    map_17_inner = {}
    map_13_outer = {}
    map_13_inner = {}
    map_load_holdout = {}

    for i in range(n17):
        m = np.ones(n17, dtype=bool)
        m[i] = False
        map_17_outer[i] = len(subset_masks)
        subset_masks.append(m)

    if not smoke:
        for i in range(n17):
            for j in range(i + 1, n17):
                m = np.ones(n17, dtype=bool)
                m[i] = False
                m[j] = False
                map_17_inner[(i, j)] = len(subset_masks)
                map_17_inner[(j, i)] = map_17_inner[(i, j)]
                subset_masks.append(m)

        for i in range(n13):
            m = np.zeros(n17, dtype=bool)
            m[:n13] = True
            m[i] = False
            map_13_outer[i] = len(subset_masks)
            subset_masks.append(m)

        for i in range(n13):
            for j in range(i + 1, n13):
                m = np.zeros(n17, dtype=bool)
                m[:n13] = True
                m[i] = False
                m[j] = False
                map_13_inner[(i, j)] = len(subset_masks)
                map_13_inner[(j, i)] = map_13_inner[(i, j)]
                subset_masks.append(m)

    for lval in (40, 60, 75, 85):
        m = np.array([int(nominal_loads[r]) != lval for r in range(n17)], dtype=bool)
        map_load_holdout[lval] = len(subset_masks)
        subset_masks.append(m)

    subset_masks_np = np.stack(subset_masks, axis=0)  # (S, 17)
    n_subsets = len(subset_masks_np)

    # 각 운항별 정상(Anomaly == 0) 인덱스 풀 구축 -> 균등 리샘플링 풀 (S, pool_len)
    run_healthy_idx = []
    for r in range(n17):
        s0, s1 = int(offsets[r]), int(offsets[r + 1])
        h_i = np.where(anomaly[s0:s1] == 0)[0] + s0
        run_healthy_idx.append(h_i)

    pool_len = 24576
    rng_np = np.random.default_rng(2026)
    pools_np = np.empty((n_subsets, pool_len), dtype=np.int64)
    for s in range(n_subsets):
        cat_idx = np.concatenate([run_healthy_idx[r] for r in range(n17) if subset_masks_np[s, r]])
        pools_np[s] = cat_idx[rng_np.integers(0, len(cat_idx), size=pool_len)]
    subset_train_pools = torch.as_tensor(pools_np, device=device, dtype=torch.long)

    # 부분집합별 정규화 통계량 GPU 일괄 계산
    x_pools = x_cond_all[subset_train_pools]  # (S, pool_len, D_x)
    sx_mean = x_pools.mean(dim=1)
    sx_std = x_pools.std(dim=1, unbiased=False) + 1e-5

    y38_pools = watch_cln_t[subset_train_pools]
    sy38_mean = y38_pools.mean(dim=1)
    sy38_std = y38_pools.std(dim=1, unbiased=False) + 1e-5

    ex_t = torch.as_tensor(exhaust_idx, device=device, dtype=torch.long)
    watch_5_t = watch_cln_t[:, ex_t].contiguous()
    # 5개 배기 센서 전용 물리 그룹: 0=실린더 배기 3개(No.1~3), 1=터보차저 터빈 입/출구 2개(T4, T5)
    group_5_np = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    y5_pools = watch_5_t[subset_train_pools]
    sy5_mean = y5_pools.mean(dim=1)
    sy5_std = y5_pools.std(dim=1, unbiased=False) + 1e-5
    del x_pools, y38_pools, y5_pools

    n_ens = 8 if smoke else 32
    steps_c = 60 if smoke else 320
    steps_a = 60 if smoke else 320
    b_tok = 2048 if smoke else 4096
    c_mod = 256 if smoke else 256

    # 3) 38센서 전체 구성 딥 앙상블 GPU 병렬 학습
    pred38_c, ae38_e = train_and_infer_batched_ensemble(
        x_cond_all, watch_cln_t, group_ids, subset_train_pools,
        sx_mean, sx_std, sy38_mean, sy38_std,
        n_ensemble=n_ens, hidden_dim=256, steps_cond=steps_c, steps_ae=steps_a,
        batch_tokens=b_tok, chunk_models=c_mod, seed_base=101,
    )
    scores_38 = compute_subset_scores_gpu(
        watch_cln_t, pred38_c, ae38_e, subset_masks_np, offsets, time_rel, anomaly,
        n_runs_pool=n17, top_k=4, ae_blend=0.45,
    )
    del pred38_c, ae38_e

    # 4) 배기 5센서 저가 Retrofit 구성 딥 앙상블 GPU 병렬 학습 (나머지 33개 센서 완전 배제!)
    pred5_c, ae5_e = train_and_infer_batched_ensemble(
        x_cond_all, watch_5_t, group_5_np, subset_train_pools,
        sx_mean, sx_std, sy5_mean, sy5_std,
        n_ensemble=n_ens, hidden_dim=224, steps_cond=steps_c, steps_ae=steps_a,
        batch_tokens=b_tok, chunk_models=c_mod, seed_base=505,
    )
    scores_5 = compute_subset_scores_gpu(
        watch_5_t, pred5_c, ae5_e, subset_masks_np, offsets, time_rel, anomaly,
        n_runs_pool=n17, top_k=2, ae_blend=0.45,
    )
    del pred5_c, ae5_e

    # 5) 엄격한 누수 제로(Nested LOO) Conformal 평가 집계
    def eval_nested_conformal(scores_list: list[dict], outer_map: dict, inner_map: dict, n_pool: int, load_sigma: float = 20.0):
        per_run = []
        n_sub_pts = 512
        for tid in range(n_pool):
            s_out = outer_map[tid]
            s0_t, sr_t, _ = scores_list[s_out][tid]
            st_0, st_1 = int(offsets[tid]), int(offsets[tid + 1])
            tr_t = time_rel[st_0:st_1]
            bad_t = anomaly[st_0:st_1][tr_t > 300.0] == 1
            norm_t = ~bad_t
            l_test = float(nominal_loads[tid])

            cal_vals = []
            cal_w_unif = []
            cal_w_load = []
            cal_run_weights = []
            for cid in range(n_pool):
                if cid == tid:
                    continue
                s_in = inner_map[(tid, cid)] if len(inner_map) > 0 else outer_map[cid]
                _, sr_c, _ = scores_list[s_in][cid]
                sc_0, sc_1 = int(offsets[cid]), int(offsets[cid + 1])
                tr_c = time_rel[sc_0:sc_1]
                norm_c = anomaly[sc_0:sc_1][tr_c > 300.0] == 0
                sn_c = sr_c[norm_c]
                pick = np.linspace(0, len(sn_c) - 1, n_sub_pts).astype(np.int64)
                vals_c = sn_c[pick]

                l_cal = float(nominal_loads[cid])
                wl = math.exp(-((l_cal - l_test) ** 2) / (2.0 * (load_sigma ** 2)))
                cal_vals.append(vals_c)
                cal_w_unif.append(np.ones(n_sub_pts, dtype=np.float64))
                cal_w_load.append(np.full(n_sub_pts, wl, dtype=np.float64))
                cal_run_weights.append(wl)

            v_all = np.concatenate(cal_vals)
            wu_all = np.concatenate(cal_w_unif)
            wl_all = np.concatenate(cal_w_load)
            # 유효 보정 운항 수 (Kish effective sample size)
            rw = np.array(cal_run_weights, dtype=np.float64)
            m_eff_load = float((rw.sum() ** 2) / ((rw ** 2).sum() + 1e-9))
            m_eff_unif = float(n_pool - 1)

            # 1) 표준 점별 Pooled Conformal (1 - alpha)
            tau_pool_05 = weighted_conformal_quantile(v_all, wu_all, 1.0 - 0.05)
            tau_pool_10 = weighted_conformal_quantile(v_all, wu_all, 1.0 - 0.10)
            # 2) 계층적(운항 클러스터 유한 표본 보정) 부하 층화 Conformal (Dunn et al. 2022 / Tibshirani et al. 2019)
            q_hier_05 = 1.0 - 0.05 * (m_eff_load / (m_eff_load + 3.5))
            q_hier_10 = 1.0 - 0.10 * (m_eff_load / (m_eff_load + 3.5))
            tau_load_05 = weighted_conformal_quantile(v_all, wl_all, q_hier_05)
            tau_load_10 = weighted_conformal_quantile(v_all, wl_all, q_hier_10)

            has_fault = bool(bad_t.any())
            # 후반부(고장 발달 완료 구간) 탐지율 및 시나리오 지속 경보(>=30시점 연속/누적) 탐지 여부
            if has_fault:
                bad_scores = sr_t[bad_t]
                half = len(bad_scores) // 2
                late_scores = bad_scores[half:]
            else:
                bad_scores = np.array([], dtype=np.float64)
                late_scores = np.array([], dtype=np.float64)

            entry = {
                "run_name": run_names[tid],
                "run_type": int(run_types[tid]),
                "nominal_load": int(nominal_loads[tid]),
                "has_fault": has_fault,
                "auc": roc_auc_gpu(bad_t, sr_t) if has_fault else None,
                "ora_rec_05": float((bad_scores > np.quantile(sr_t[norm_t], 0.95)).mean()) if has_fault else None,
                "ora_rec_10": float((bad_scores > np.quantile(sr_t[norm_t], 0.90)).mean()) if has_fault else None,
                "pool_fpr_05": float((sr_t[norm_t] > tau_pool_05).mean()),
                "pool_fpr_10": float((sr_t[norm_t] > tau_pool_10).mean()),
                "pool_rec_05": float((bad_scores > tau_pool_05).mean()) if has_fault else None,
                "pool_rec_10": float((bad_scores > tau_pool_10).mean()) if has_fault else None,
                "load_fpr_05": float((sr_t[norm_t] > tau_load_05).mean()),
                "load_fpr_10": float((sr_t[norm_t] > tau_load_10).mean()),
                "load_rec_05": float((bad_scores > tau_load_05).mean()) if has_fault else None,
                "load_rec_10": float((bad_scores > tau_load_10).mean()) if has_fault else None,
                "load_late_rec_05": float((late_scores > tau_load_05).mean()) if has_fault else None,
                "load_late_rec_10": float((late_scores > tau_load_10).mean()) if has_fault else None,
                "scenario_detected_05": bool((bad_scores > tau_load_05).sum() >= 60) if has_fault else None,
                "scenario_detected_10": bool((bad_scores > tau_load_10).sum() >= 60) if has_fault else None,
            }
            per_run.append(entry)

        fault_runs = [r for r in per_run if r["has_fault"]]
        summary = {
            "n_total_runs": len(per_run),
            "n_fault_runs": len(fault_runs),
            "auc_mean": float(np.mean([r["auc"] for r in fault_runs])),
            "ora_rec_05_mean": float(np.mean([r["ora_rec_05"] for r in fault_runs])),
            "ora_rec_10_mean": float(np.mean([r["ora_rec_10"] for r in fault_runs])),
            "pool_rec_05_mean": float(np.mean([r["pool_rec_05"] for r in fault_runs])),
            "pool_fpr_05_fault13": float(np.mean([r["pool_fpr_05"] for r in fault_runs])),
            "pool_fpr_05_all": float(np.mean([r["pool_fpr_05"] for r in per_run])),
            "pool_rec_10_mean": float(np.mean([r["pool_rec_10"] for r in fault_runs])),
            "pool_fpr_10_fault13": float(np.mean([r["pool_fpr_10"] for r in fault_runs])),
            "pool_fpr_10_all": float(np.mean([r["pool_fpr_10"] for r in per_run])),
            "load_rec_05_mean": float(np.mean([r["load_rec_05"] for r in fault_runs])),
            "load_late_rec_05_mean": float(np.mean([r["load_late_rec_05"] for r in fault_runs])),
            "load_fpr_05_fault13": float(np.mean([r["load_fpr_05"] for r in fault_runs])),
            "load_fpr_05_all": float(np.mean([r["load_fpr_05"] for r in per_run])),
            "load_rec_10_mean": float(np.mean([r["load_rec_10"] for r in fault_runs])),
            "load_late_rec_10_mean": float(np.mean([r["load_late_rec_10"] for r in fault_runs])),
            "load_fpr_10_fault13": float(np.mean([r["load_fpr_10"] for r in fault_runs])),
            "load_fpr_10_all": float(np.mean([r["load_fpr_10"] for r in per_run])),
            "scenario_detect_rate_05": float(np.mean([1.0 if r["scenario_detected_05"] else 0.0 for r in fault_runs])),
            "scenario_detect_rate_10": float(np.mean([1.0 if r["scenario_detected_10"] else 0.0 for r in fault_runs])),
        }
        return summary, per_run

    sum_38_17, runs_38_17 = eval_nested_conformal(scores_38, map_17_outer, map_17_inner, n17)
    sum_5_17, runs_5_17 = eval_nested_conformal(scores_5, map_17_outer, map_17_inner, n17)

    res_13_38, res_13_5 = None, None
    if not smoke:
        res_13_38, _ = eval_nested_conformal(scores_38, map_13_outer, map_13_inner, n13)
        res_13_5, _ = eval_nested_conformal(scores_5, map_13_outer, map_13_inner, n13)

    # 6) 교차 부하 일반화(Leave-One-Load-Band-Out) 스트레스 테스트 집계
    cross_load_report = {}
    for lval in (40, 60, 75, 85):
        s_l = map_load_holdout[lval]
        train_r = [r for r in range(n17) if int(nominal_loads[r]) != lval]
        test_fault_r = [r for r in range(n13) if int(nominal_loads[r]) == lval]
        for tag, sc_list in [("full_38", scores_38), ("exhaust_5", scores_5)]:
            cal_v = []
            for cr in train_r:
                _, sr_c, _ = sc_list[s_l][cr]
                sc_0, sc_1 = int(offsets[cr]), int(offsets[cr + 1])
                norm_c = anomaly[sc_0:sc_1][time_rel[sc_0:sc_1] > 300.0] == 0
                sn_c = sr_c[norm_c]
                pick = np.linspace(0, len(sn_c) - 1, 512).astype(np.int64)
                cal_v.append(sn_c[pick])
            v_cat = np.concatenate(cal_v)
            m_tr = float(len(train_r))
            tau05 = weighted_conformal_quantile(v_cat, np.ones_like(v_cat), 1.0 - 0.05 * (m_tr / (m_tr + 3.5)))
            tau10 = weighted_conformal_quantile(v_cat, np.ones_like(v_cat), 1.0 - 0.10 * (m_tr / (m_tr + 3.5)))
            aucs, r05s, f05s, r10s, f10s = [], [], [], [], []
            for tr in test_fault_r:
                _, sr_t, _ = sc_list[s_l][tr]
                st_0, st_1 = int(offsets[tr]), int(offsets[tr + 1])
                bad_t = anomaly[st_0:st_1][time_rel[st_0:st_1] > 300.0] == 1
                aucs.append(roc_auc_gpu(bad_t, sr_t))
                r05s.append(float((sr_t[bad_t] > tau05).mean()))
                f05s.append(float((sr_t[~bad_t] > tau05).mean()))
                r10s.append(float((sr_t[bad_t] > tau10).mean()))
                f10s.append(float((sr_t[~bad_t] > tau10).mean()))
            cross_load_report[f"{tag}_load_{lval}"] = {
                "n_test_scenarios": len(test_fault_r),
                "auc": float(np.mean(aucs)),
                "rec_05": float(np.mean(r05s)),
                "fpr_05": float(np.mean(f05s)),
                "rec_10": float(np.mean(r10s)),
                "fpr_10": float(np.mean(f10s)),
            }

    # 7) Cold-Start 전 구간 고장(Injector Nozzle 2종) 절대 잔차 게이트 진단 (0번 폴드 모델 기준)
    nozzle_report = {}
    for tag, sc_list in [("full_38", scores_38), ("exhaust_5", scores_5)]:
        # Reference 4개 정상 운항의 절대 잔차(영점 보정 없는 상태와 동등한 첫 5분 점수 분포) 대비 노즐 고장 탐지율
        ref_s0 = np.concatenate([sc_list[0][r][0] for r in range(13, 17)])
        gate_q95 = float(np.quantile(ref_s0, 0.95))
        for nid in (17, 18):
            _, _, s_full = sc_list[0][nid]
            # 만약 무비판적으로 첫 5분 영점 보정을 강제 적용하면 탐지율이 어떻게 붕괴하는지도 함께 확인
            f0_n = time_rel[int(offsets[nid]):int(offsets[nid + 1])] <= 300.0
            blind_ratio = float((s_full[~f0_n] > gate_q95 * (s_full[f0_n].mean() / (ref_s0.mean() + 1e-6))).mean())
            nozzle_report[f"{tag}_{run_names[nid]}"] = {
                "pre_zeroing_gate_recall_05": float((s_full > gate_q95).mean()),
                "blind_online_zeroed_recall": blind_ratio,
            }

    elapsed_a = time.perf_counter() - t_start
    return {
        "elapsed_sec": elapsed_a,
        "n_subsets_trained": n_subsets,
        "n_ensemble": n_ens,
        "total_models_per_config": n_subsets * n_ens,
        "baseline_raw_poly2": base_raw_avg,
        "baseline_despiked_poly2": base_cln_avg,
        "polar_38_nested17": sum_38_17,
        "polar_5_nested17": sum_5_17,
        "polar_38_nested13_noref": res_13_38,
        "polar_5_nested13_noref": res_13_5,
        "per_run_38": runs_38_17,
        "per_run_5": runs_5_17,
        "cross_load_generalization": cross_load_report,
        "injector_nozzle_coldstart": nozzle_report,
    }


# ==============================================================================
# [실험 B] WarpPipe-ECO (GPU 병렬 3D 방향성 텐서 파면 & 혼잡도 협상 솔버)
# ==============================================================================

GRID_X, GRID_Y, GRID_Z = 24, 16, 10
N_VOX = GRID_X * GRID_Y * GRID_Z
BEND_COST = 2.0
INF_COST = 1.0e6


def coords_to_flat(coords: torch.Tensor) -> torch.Tensor:
    """(..., 3) 좌표를 1D 플랫 복셀 인덱스로 변환한다."""
    return coords[..., 0] * (GRID_Y * GRID_Z) + coords[..., 1] * GRID_Z + coords[..., 2]


def wavefront_route_batch_gpu(
    cell_cost: torch.Tensor,
    src_xyz: torch.Tensor,
    dst_xyz: torch.Tensor,
    n_steps: int = 72,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """B개 병렬 세계에서 90도 엘보 페널티(BEND=2)를 정확히 반영한 3D 최단경로를 동시에 탐색하고 역추적한다.
    입력:
      cell_cost: (B, X, Y, Z) 각 복셀 진입 비용 (>= 1.0, 장애물은 INF_COST)
      src_xyz  : (B, 3) 시작 노즐 좌표 (long)
      dst_xyz  : (B, 3) 도착 노즐 좌표 (long)
    반환:
      path_flat : (B, max_pts) 경로 복셀 플랫 인덱스 (유효 길이 이후는 -1)
      path_len  : (B,) 간선 수 = 배관 길이(m)
      path_bends: (B,) 90도 엘보 수
      valid_ok  : (B,) 도달 성공 여부(bool)
    """
    device = cell_cost.device
    bsz = cell_cost.shape[0]
    b_arange = torch.arange(bsz, device=device)

    dist = torch.full((bsz, 6, GRID_X, GRID_Y, GRID_Z), INF_COST, device=device, dtype=torch.float32)
    sx, sy, sz = src_xyz[:, 0], src_xyz[:, 1], src_xyz[:, 2]
    dx, dy, dz = dst_xyz[:, 0], dst_xyz[:, 1], dst_xyz[:, 2]

    # 시작 노즐에서는 어느 방향으로 출발하든 첫 걸음 굽힘 비용이 0
    dist[b_arange, :, sx, sy, sz] = 0.0

    # 도착 노즐은 항상 진입 허용 (기본 진입 비용 1.0)
    cc = cell_cost.clone()
    cc[b_arange, dx, dy, dz] = 1.0

    for _ in range(n_steps):
        min_d = dist.amin(dim=1, keepdim=True)
        leave = torch.minimum(dist, min_d + BEND_COST)

        cand = dist.clone()
        cand[:, 0, 1:, :, :] = torch.minimum(cand[:, 0, 1:, :, :], leave[:, 0, :-1, :, :] + cc[:, 1:, :, :])
        cand[:, 1, :-1, :, :] = torch.minimum(cand[:, 1, :-1, :, :], leave[:, 1, 1:, :, :] + cc[:, :-1, :, :])
        cand[:, 2, :, 1:, :] = torch.minimum(cand[:, 2, :, 1:, :], leave[:, 2, :, :-1, :] + cc[:, :, 1:, :])
        cand[:, 3, :, :-1, :] = torch.minimum(cand[:, 3, :, :-1, :], leave[:, 3, :, 1:, :] + cc[:, :, :-1, :])
        cand[:, 4, :, :, 1:] = torch.minimum(cand[:, 4, :, :, 1:], leave[:, 4, :, :, :-1] + cc[:, :, :, 1:])
        cand[:, 5, :, :, :-1] = torch.minimum(cand[:, 5, :, :, :-1], leave[:, 5, :, :, 1:] + cc[:, :, :, :-1])
        dist = cand

    # 도착 노즐에서 최적 진입 방향 선택 및 GPU 벡터화 역추적
    dist_flat = dist.view(bsz, 6, N_VOX)
    src_flat = sx * (GRID_Y * GRID_Z) + sy * GRID_Z + sz
    dst_flat = dx * (GRID_Y * GRID_Z) + dy * GRID_Z + dz

    dst_vals = dist_flat[b_arange, :, dst_flat]  # (B, 6)
    best_cost, cur_dir = dst_vals.min(dim=1)
    valid_ok = best_cost < (INF_COST * 0.5)

    step_delta = torch.tensor(
        [GRID_Y * GRID_Z, -(GRID_Y * GRID_Z), GRID_Z, -GRID_Z, 1, -1],
        device=device,
        dtype=torch.long,
    )
    dir_arange = torch.arange(6, device=device).unsqueeze(0)  # (1, 6)

    max_pts = n_steps + 2
    path_flat = torch.full((bsz, max_pts), -1, device=device, dtype=torch.long)
    path_flat[:, 0] = torch.where(valid_ok, dst_flat, torch.full_like(dst_flat, -1))
    active = valid_ok & (dst_flat != src_flat)
    cur_flat = dst_flat.clone()
    edges_cnt = torch.zeros(bsz, device=device, dtype=torch.int32)
    bends_cnt = torch.zeros(bsz, device=device, dtype=torch.int32)

    for step_i in range(1, max_pts):
        # 직전 복셀 q = cur_flat - step_delta[cur_dir]
        prev_flat = torch.clamp(cur_flat - step_delta[cur_dir], 0, N_VOX - 1)
        path_flat[:, step_i] = torch.where(active, prev_flat, torch.full_like(prev_flat, -1))
        edges_cnt = edges_cnt + active.to(torch.int32)

        reached_src = active & (prev_flat == src_flat)
        still_going = active & (~reached_src)

        # prev_flat에서의 진입 방향 d_prev = argmin_d (dist[b, d, prev_flat] + BEND * (d != cur_dir))
        q_vals = dist_flat[b_arange, :, prev_flat]  # (B, 6)
        turn_pen = (dir_arange != cur_dir.unsqueeze(1)).to(torch.float32) * BEND_COST
        prev_dir = (q_vals + turn_pen).argmin(dim=1)

        bends_cnt = bends_cnt + (still_going & (prev_dir != cur_dir)).to(torch.int32)
        cur_flat = torch.where(still_going, prev_flat, cur_flat)
        cur_dir = torch.where(still_going, prev_dir, cur_dir)
        active = still_going

    # 시작점까지 도달하지 못한 비정상 경로 무효화
    valid_ok = valid_ok & (~active)
    return path_flat, edges_cnt, bends_cnt, valid_ok


def scatter_paths_delta(occ_flat: torch.Tensor, paths_b: torch.Tensor, delta: int) -> None:
    """occ_flat: (B, N_VOX)에 paths_b: (B, max_pts)의 유효 복셀(>=0)마다 delta(+1 또는 -1)를 더한다."""
    valid = paths_b >= 0
    if delta == 0:
        return
    safe_idx = torch.where(valid, paths_b, torch.zeros_like(paths_b))
    src = valid.to(occ_flat.dtype) * delta
    occ_flat.scatter_add_(1, safe_idx, src)


def solve_greenfield_chunk_gpu(
    solid_chunk: torch.Tensor,
    ends_chunk: torch.Tensor,
    alone_chunk: torch.Tensor,
    worlds_per_room: int,
    n_rounds: int,
    rip_k: int,
    n_wave_steps: int,
    seed_offset: int,
) -> dict:
    """R_c개 방 x W개 병렬 혼잡도 세계 = B개 세계에서 PathFinder 협상 혼잡도 + 무충돌 원가 정제를 수행한다."""
    device = solid_chunk.device
    rc, n_pipes, _, _ = ends_chunk.shape
    bsz = rc * worlds_per_room
    b_arange = torch.arange(bsz, device=device)
    gen = torch.Generator(device=device).manual_seed(7000 + seed_offset)

    # 방별 정적 장애물(장비 + 모든 노즐) 구성
    base_blocked = solid_chunk.view(rc, N_VOX).to(torch.bool).clone()
    ends_flat_rc = coords_to_flat(ends_chunk.to(torch.long))  # (rc, P, 2)
    all_noz = ends_flat_rc.view(rc, n_pipes * 2)
    base_blocked.scatter_(1, all_noz, True)

    room_ids = torch.arange(rc, device=device).repeat_interleave(worlds_per_room)
    world_local = torch.arange(worlds_per_room, device=device).repeat(rc)

    blocked_b = base_blocked[room_ids]  # (B, N_VOX)
    ends_xyz_b = ends_chunk[room_ids].to(torch.long)  # (B, P, 2, 3)
    ends_flat_b = ends_flat_rc[room_ids]              # (B, P, 2)
    alone_b = alone_chunk[room_ids].to(torch.float32) # (B, P)

    # 세계별 미세 대칭성 파괴 공간 섭동 및 초기 공유 페널티 다양화
    spatial_jitter = torch.rand((bsz, N_VOX), generator=gen, device=device, dtype=torch.float32) * 0.06
    pres_base = 3.0 * (1.8 ** ((world_local % 6).to(torch.float32)))  # 3.0 ~ 56.7

    # 초기 배관 우선순위 순열 생성 (짧은 순, 긴 순, 무작위 혼합)
    rand_scores = torch.rand((bsz, n_pipes), generator=gen, device=device)
    mode = world_local % 4
    prio = rand_scores.clone()
    prio = torch.where((mode == 0).unsqueeze(1), alone_b + rand_scores * 3.0, prio)
    prio = torch.where((mode == 1).unsqueeze(1), -alone_b + rand_scores * 3.0, prio)
    init_order = prio.argsort(dim=1)  # (B, P)

    max_pts = n_wave_steps + 2
    cur_paths = torch.full((bsz, n_pipes, max_pts), -1, device=device, dtype=torch.long)
    cur_lens = torch.zeros((bsz, n_pipes), device=device, dtype=torch.int32)
    cur_bends = torch.zeros((bsz, n_pipes), device=device, dtype=torch.int32)
    occ_flat = torch.zeros((bsz, N_VOX), device=device, dtype=torch.int32)
    hist_pen = torch.zeros((bsz, N_VOX), device=device, dtype=torch.float32)

    # Round 0: 초기 병렬 Gauss-Seidel 혼잡도 라우팅
    for slot in range(n_pipes):
        p_idx = init_order[:, slot]  # (B,)
        src_xyz = ends_xyz_b[b_arange, p_idx, 0]
        dst_xyz = ends_xyz_b[b_arange, p_idx, 1]
        sf = ends_flat_b[b_arange, p_idx, 0]
        df = ends_flat_b[b_arange, p_idx, 1]

        cc_flat = 1.0 + spatial_jitter + pres_base.unsqueeze(1) * occ_flat.to(torch.float32)
        cc_flat = torch.where(blocked_b, torch.full_like(cc_flat, INF_COST), cc_flat)
        cc_flat[b_arange, sf] = 1.0
        cc_flat[b_arange, df] = 1.0

        pf, pl, pb, _ = wavefront_route_batch_gpu(cc_flat.view(bsz, GRID_X, GRID_Y, GRID_Z), src_xyz, dst_xyz, n_wave_steps)
        cur_paths[b_arange, p_idx] = pf
        cur_lens[b_arange, p_idx] = pl
        cur_bends[b_arange, p_idx] = pb
        scatter_paths_delta(occ_flat, pf, +1)

    best_feas_cost = torch.full((rc,), 1_000_000_000, device=device, dtype=torch.int32)
    best_feas_len = torch.zeros((rc,), device=device, dtype=torch.int32)
    best_feas_bends = torch.zeros((rc,), device=device, dtype=torch.int32)
    best_min_ov = torch.full((rc,), 1_000_000_000, device=device, dtype=torch.int32)

    def update_best_per_room():
        ov = torch.clamp(occ_flat - 1, min=0).sum(dim=1)  # (B,)
        tot_l = cur_lens.sum(dim=1)
        tot_b = cur_bends.sum(dim=1)
        tot_c = tot_l + int(BEND_COST) * tot_b
        ov_r = ov.view(rc, worlds_per_room)
        c_r = tot_c.view(rc, worlds_per_room)
        l_r = tot_l.view(rc, worlds_per_room)
        b_r = tot_b.view(rc, worlds_per_room)

        min_ov_r = ov_r.min(dim=1).values
        best_min_ov.copy_(torch.minimum(best_min_ov, min_ov_r))

        feas_c = torch.where(ov_r == 0, c_r, torch.full_like(c_r, 1_000_000_000))
        win_c, win_idx = feas_c.min(dim=1)
        improved = win_c < best_feas_cost
        r_idx = torch.arange(rc, device=device)
        best_feas_cost.copy_(torch.where(improved, win_c, best_feas_cost))
        best_feas_len.copy_(torch.where(improved, l_r[r_idx, win_idx], best_feas_len))
        best_feas_bends.copy_(torch.where(improved, b_r[r_idx, win_idx], best_feas_bends))
        return ov

    ov_cur = update_best_per_room()

    # Rounds 1..n_rounds: PathFinder 협상 혼잡도 Rip-Up-and-Reroute + 무충돌 달성 세계의 원가 정제
    for rnd in range(1, n_rounds + 1):
        # 과점유 복셀의 역사적 혼잡 비용 누적
        over_mask = torch.clamp(occ_flat - 1, min=0).to(torch.float32)
        hist_pen = hist_pen + (2.5 + 1.2 * rnd) * over_mask
        pres_mult = pres_base * (1.75 ** rnd)

        # 각 배관이 지나가는 복셀들의 최대/합계 점유도 측정 -> 충돌 배관(및 무충돌 세계에서는 우회 비용 큰 배관) 우선 선택
        safe_p = torch.clamp(cur_paths, min=0)
        valid_p = cur_paths >= 0
        occ_exp = occ_flat.unsqueeze(1).expand(-1, n_pipes, -1)
        p_occ = torch.gather(occ_exp, 2, safe_p) * valid_p.to(torch.int32)
        pipe_collisions = torch.clamp(p_occ - 1, min=0).sum(dim=2).to(torch.float32)  # (B, P)
        excess_cost = (cur_lens + int(BEND_COST) * cur_bends).to(torch.float32) - alone_b

        is_feas_world = (ov_cur == 0).unsqueeze(1)
        noise = torch.rand((bsz, n_pipes), generator=gen, device=device)
        rip_score = torch.where(
            is_feas_world,
            excess_cost + noise * 4.0,
            pipe_collisions * 100.0 + (pipe_collisions > 0).to(torch.float32) * 50.0 + excess_cost * 0.3 + noise * 15.0,
        )
        rip_order = rip_score.argsort(dim=1, descending=True)[:, : min(rip_k, n_pipes)]

        for slot in range(rip_order.shape[1]):
            p_idx = rip_order[:, slot]
            old_pf = cur_paths[b_arange, p_idx]
            old_pl = cur_lens[b_arange, p_idx]
            old_pb = cur_bends[b_arange, p_idx]

            # 기존 배관 제거
            scatter_paths_delta(occ_flat, old_pf, -1)

            src_xyz = ends_xyz_b[b_arange, p_idx, 0]
            dst_xyz = ends_xyz_b[b_arange, p_idx, 1]
            sf = ends_flat_b[b_arange, p_idx, 0]
            df = ends_flat_b[b_arange, p_idx, 1]

            # 이미 무충돌인 세계는 다른 배관을 절대 침범하지 않고(INF) 순수 길이/엘보 단축만 수행!
            world_feas_now = (torch.clamp(occ_flat - 1, min=0).sum(dim=1) == 0) & (ov_cur == 0)
            soft_cost = 1.0 + spatial_jitter + hist_pen + pres_mult.unsqueeze(1) * occ_flat.to(torch.float32)
            hard_cost = torch.where(occ_flat > 0, torch.full_like(soft_cost, INF_COST), 1.0 + spatial_jitter * 0.1)
            cc_flat = torch.where(world_feas_now.unsqueeze(1), hard_cost, soft_cost)
            cc_flat = torch.where(blocked_b, torch.full_like(cc_flat, INF_COST), cc_flat)
            cc_flat[b_arange, sf] = 1.0
            cc_flat[b_arange, df] = 1.0

            pf, pl, pb, ok = wavefront_route_batch_gpu(cc_flat.view(bsz, GRID_X, GRID_Y, GRID_Z), src_xyz, dst_xyz, n_wave_steps)
            # 무충돌 정제 세계에서는 비용이 실제로 줄어든 경우에만 갱신
            new_c = pl + int(BEND_COST) * pb
            old_c = old_pl + int(BEND_COST) * old_pb
            accept = ok & ((~world_feas_now) | (new_c <= old_c))

            use_pf = torch.where(accept.unsqueeze(1), pf, old_pf)
            use_pl = torch.where(accept, pl, old_pl)
            use_pb = torch.where(accept, pb, old_pb)

            cur_paths[b_arange, p_idx] = use_pf
            cur_lens[b_arange, p_idx] = use_pl
            cur_bends[b_arange, p_idx] = use_pb
            scatter_paths_delta(occ_flat, use_pf, +1)

        ov_cur = update_best_per_room()

    return {
        "feasible": (best_feas_cost < 1_000_000_000).cpu().numpy(),
        "best_cost": best_feas_cost.cpu().numpy(),
        "best_len": best_feas_len.cpu().numpy(),
        "best_bends": best_feas_bends.cpu().numpy(),
        "min_overlaps": best_min_ov.cpu().numpy(),
    }


def solve_eco_chunk_gpu(
    solid_chunk: torch.Tensor,
    ends_chunk: torch.Tensor,
    alone_chunk: torch.Tensor,
    exist_coords_chunk: torch.Tensor,
    exist_plens_chunk: torch.Tensor,
    exist_costs_chunk: torch.Tensor,
    worlds_per_room: int,
    n_rounds: int,
    n_wave_steps: int,
    mode: str,
    demo_fixed: float = 10.0,
    demo_scrap_mult: float = 0.5,
    seed_offset: int = 0,
) -> dict:
    """현실 ECO 시나리오(기설치 40개 + 신규 15개 = 55개 배관) GPU 병렬 솔버.
    mode:
      - 'redesign_all' : 기존 40개 배관을 무시하고 55개 전체를 새로 최적 배치(전면 재설계)
      - 'gpu_frozen'   : 기존 40개 배관을 절대 불가침(INF)으로 고정한 채 신규 15개만 병렬 혼잡도 탐색
      - 'warppipe_eco' : 기설치 배관 철거·재제작 원가 페널티 장(field) 위에서 꼭 필요한 배관만 국소 재라우팅 + 원위치 복원(Snap-Back)
    """
    device = solid_chunk.device
    rc, n_pipes, _, _ = ends_chunk.shape
    n_exist = 40
    n_eco = n_pipes - n_exist
    bsz = rc * worlds_per_room
    b_arange = torch.arange(bsz, device=device)
    gen = torch.Generator(device=device).manual_seed(9000 + seed_offset)

    max_pts = n_wave_steps + 2
    # 기설치 40개 배관의 초기 플랫 경로 복원 (CPU 동기화 없이 벡터화 구성)
    init_paths_rc = torch.full((rc, n_exist, max_pts), -1, device=device, dtype=torch.long)
    init_exist_vox_rc = torch.zeros((rc, N_VOX), device=device, dtype=torch.int32)
    init_pipe_masks_rc = torch.zeros((rc, n_exist, N_VOX), device=device, dtype=torch.bool)

    ec_long = exist_coords_chunk.to(torch.long)  # (rc, 40, 80, 3)
    k_lim = min(80, max_pts)
    step_idx_t = torch.arange(k_lim, device=device).view(1, 1, k_lim)
    valid_ec = step_idx_t < exist_plens_chunk[:, :, None].to(torch.long)
    flat_ec = coords_to_flat(torch.clamp(ec_long[:, :, :k_lim, :], min=0))
    init_paths_rc[:, :, :k_lim] = torch.where(valid_ec, flat_ec, torch.full_like(flat_ec, -1))
    safe_ec = torch.where(valid_ec, flat_ec, torch.zeros_like(flat_ec))
    init_pipe_masks_rc.scatter_(2, safe_ec, valid_ec)
    # 40개 무충돌 초기 경로의 방별 합계 점유 마스크
    init_exist_vox_rc.copy_(init_pipe_masks_rc.to(torch.int32).sum(dim=1))

    if mode == "redesign_all":
        # 55개 전체 배관을 백지 상태에서 병렬 라우팅한 뒤, 기존 40개 배관과 경로 복셀 집합이 달라진 배관 수를 정확히 산출
        # 이를 위해 아래 공통 프레임워크에서 모든 55개 배관을 대상으로 실행
        pass

    base_blocked = solid_chunk.view(rc, N_VOX).to(torch.bool).clone()
    ends_flat_rc = coords_to_flat(ends_chunk.to(torch.long))
    base_blocked.scatter_(1, ends_flat_rc.view(rc, n_pipes * 2), True)

    room_ids = torch.arange(rc, device=device).repeat_interleave(worlds_per_room)
    world_local = torch.arange(worlds_per_room, device=device).repeat(rc)

    blocked_b = base_blocked[room_ids]
    ends_xyz_b = ends_chunk[room_ids].to(torch.long)
    ends_flat_b = ends_flat_rc[room_ids]
    alone_b = alone_chunk[room_ids].to(torch.float32)
    exist_orig_costs_b = exist_costs_chunk[room_ids].to(torch.float32)  # (B, 40)
    init_exist_vox_b = init_exist_vox_rc[room_ids].to(torch.float32)    # (B, N_VOX)

    spatial_jitter = torch.rand((bsz, N_VOX), generator=gen, device=device, dtype=torch.float32) * 0.05
    pres_base = 4.0 * (1.75 ** ((world_local % 6).to(torch.float32)))

    # WarpPipe-ECO 전용: 기설치 배관 침범 페널티 스펙트럼 (높은 세계는 0개 철거 우회 탐색, 중간 세계는 1~3개 최소 수술 탐색)
    eco_pen_levels = torch.tensor([14.0, 24.0, 40.0, 70.0, 130.0, 260.0, 500.0, 900.0], device=device)
    lambda_eco = eco_pen_levels[(world_local // 6) % len(eco_pen_levels)].unsqueeze(1)  # (B, 1)

    cur_paths = torch.full((bsz, n_pipes, max_pts), -1, device=device, dtype=torch.long)
    cur_lens = torch.zeros((bsz, n_pipes), device=device, dtype=torch.int32)
    cur_bends = torch.zeros((bsz, n_pipes), device=device, dtype=torch.int32)
    is_modified_exist = torch.zeros((bsz, n_exist), device=device, dtype=torch.bool)
    occ_flat = torch.zeros((bsz, N_VOX), device=device, dtype=torch.int32)
    hist_pen = torch.zeros((bsz, N_VOX), device=device, dtype=torch.float32)

    if mode in ("gpu_frozen", "warppipe_eco"):
        # 기존 40개 기설치 배관을 그대로 적재한 상태에서 출발!
        cur_paths[:, :n_exist, :] = init_paths_rc[room_ids]
        # 초기 길이와 엘보 복원 (cost = len + 2*bends, len = plen - 1)
        pl0 = exist_plens_chunk[room_ids].to(torch.int32) - 1
        pb0 = (exist_costs_chunk[room_ids].to(torch.int32) - pl0) // int(BEND_COST)
        cur_lens[:, :n_exist] = pl0
        cur_bends[:, :n_exist] = pb0
        occ_flat.copy_(init_exist_vox_rc[room_ids])

        # 신규 15개 배관(40..54) 초기 라우팅
        rand_eco = torch.rand((bsz, n_eco), generator=gen, device=device)
        eco_order = rand_eco.argsort(dim=1) + n_exist  # (B, 15)
        for slot in range(n_eco):
            p_idx = eco_order[:, slot]
            src_xyz = ends_xyz_b[b_arange, p_idx, 0]
            dst_xyz = ends_xyz_b[b_arange, p_idx, 1]
            sf = ends_flat_b[b_arange, p_idx, 0]
            df = ends_flat_b[b_arange, p_idx, 1]

            if mode == "gpu_frozen":
                # 기설치 40개 복셀은 절대 진입 불가(INF), 다른 신규 ECO 배관끼리만 소프트 혼잡도 적용
                eco_only_occ = torch.clamp(occ_flat - init_exist_vox_rc[room_ids], min=0).to(torch.float32)
                cc_flat = 1.0 + spatial_jitter + pres_base.unsqueeze(1) * eco_only_occ
                cc_flat = torch.where(init_exist_vox_rc[room_ids] > 0, torch.full_like(cc_flat, INF_COST), cc_flat)
            else:
                # WarpPipe-ECO: 기설치 배관 복셀에는 철거·재작업 원가 페널티(lambda_eco) 부과
                eco_only_occ = torch.clamp(occ_flat - init_exist_vox_rc[room_ids], min=0).to(torch.float32)
                cc_flat = 1.0 + spatial_jitter + lambda_eco * init_exist_vox_b + pres_base.unsqueeze(1) * eco_only_occ

            cc_flat = torch.where(blocked_b, torch.full_like(cc_flat, INF_COST), cc_flat)
            cc_flat[b_arange, sf] = 1.0
            cc_flat[b_arange, df] = 1.0

            pf, pl, pb, ok = wavefront_route_batch_gpu(cc_flat.view(bsz, GRID_X, GRID_Y, GRID_Z), src_xyz, dst_xyz, n_wave_steps)
            cur_paths[b_arange, p_idx] = pf
            cur_lens[b_arange, p_idx] = pl
            cur_bends[b_arange, p_idx] = pb
            scatter_paths_delta(occ_flat, pf, +1)
    else:
        # redesign_all: 55개 전체 배관을 처음부터 라우팅
        rand_all = torch.rand((bsz, n_pipes), generator=gen, device=device)
        init_order = (alone_b * ((world_local % 2 == 0).to(torch.float32).unsqueeze(1) * 2.0 - 1.0) + rand_all * 4.0).argsort(dim=1)
        for slot in range(n_pipes):
            p_idx = init_order[:, slot]
            src_xyz = ends_xyz_b[b_arange, p_idx, 0]
            dst_xyz = ends_xyz_b[b_arange, p_idx, 1]
            sf = ends_flat_b[b_arange, p_idx, 0]
            df = ends_flat_b[b_arange, p_idx, 1]
            cc_flat = 1.0 + spatial_jitter + pres_base.unsqueeze(1) * occ_flat.to(torch.float32)
            cc_flat = torch.where(blocked_b, torch.full_like(cc_flat, INF_COST), cc_flat)
            cc_flat[b_arange, sf] = 1.0
            cc_flat[b_arange, df] = 1.0
            pf, pl, pb, _ = wavefront_route_batch_gpu(cc_flat.view(bsz, GRID_X, GRID_Y, GRID_Z), src_xyz, dst_xyz, n_wave_steps)
            cur_paths[b_arange, p_idx] = pf
            cur_lens[b_arange, p_idx] = pl
            cur_bends[b_arange, p_idx] = pb
            scatter_paths_delta(occ_flat, pf, +1)

    best_rework_cost = torch.full((rc,), 1.0e9, device=device, dtype=torch.float32)
    best_new15_cost = torch.zeros((rc,), device=device, dtype=torch.float32)
    best_mod_count = torch.zeros((rc,), device=device, dtype=torch.int32)
    best_total_len = torch.zeros((rc,), device=device, dtype=torch.int32)
    best_total_bends = torch.zeros((rc,), device=device, dtype=torch.int32)

    def evaluate_eco_objective():
        # 도달 실패(길이가 0인 파이프 존재) 또는 복셀 중복 점유(occ > 1) 여부 확인
        all_routed = (cur_lens > 0).all(dim=1)
        ov = torch.clamp(occ_flat - 1, min=0).sum(dim=1)
        feasible = all_routed & (ov == 0)

        # 기설치 40개 배관이 원래 복셀 경로와 정확히 일치하는지 판정
        if mode == "gpu_frozen":
            mod_mask = torch.zeros((bsz, n_exist), device=device, dtype=torch.bool)
        elif mode == "warppipe_eco":
            mod_mask = is_modified_exist
        else:
            # redesign_all: 각 기설치 파이프 i의 현재 경로 복셀들이 원래 마스크 안에 100% 들어있고 길이가 같은지 검사
            orig_plens = exist_plens_chunk[room_ids, :n_exist].to(torch.int32) - 1
            same_len = cur_lens[:, :n_exist] == orig_plens
            orig_masks_b = init_pipe_masks_rc[room_ids]  # (B, 40, N_VOX)
            safe_e = torch.clamp(cur_paths[:, :n_exist, :], min=0)
            val_e = cur_paths[:, :n_exist, :] >= 0
            in_orig = torch.gather(orig_masks_b, 2, safe_e) | (~val_e)
            unchanged = same_len & in_orig.all(dim=2)
            mod_mask = ~unchanged

        pipe_fab_costs = (cur_lens + int(BEND_COST) * cur_bends).to(torch.float32)  # (B, 55)
        new15_c = pipe_fab_costs[:, n_exist:].sum(dim=1)
        # 변경된 기설치 파이프 i당 재작업 원가 = 철거고정비(10) + 기존파이프폐기손실(0.5 * C_old) + 신규재제작설치비(C_new)
        rework_exist_c = (
            mod_mask.to(torch.float32) * (demo_fixed + demo_scrap_mult * exist_orig_costs_b + pipe_fab_costs[:, :n_exist])
        ).sum(dim=1)
        total_rework_c = new15_c + rework_exist_c
        mod_cnt = mod_mask.to(torch.int32).sum(dim=1)

        cand_c = torch.where(feasible, total_rework_c, torch.full_like(total_rework_c, 1.0e9))
        cand_r = cand_c.view(rc, worlds_per_room)
        win_c, win_i = cand_r.min(dim=1)
        imp = win_c < best_rework_cost
        r_idx = torch.arange(rc, device=device)

        tot_l_r = cur_lens.sum(dim=1).view(rc, worlds_per_room)
        tot_b_r = cur_bends.sum(dim=1).view(rc, worlds_per_room)
        n15_r = new15_c.view(rc, worlds_per_room)
        mc_r = mod_cnt.view(rc, worlds_per_room)

        best_rework_cost.copy_(torch.where(imp, win_c, best_rework_cost))
        best_new15_cost.copy_(torch.where(imp, n15_r[r_idx, win_i], best_new15_cost))
        best_mod_count.copy_(torch.where(imp, mc_r[r_idx, win_i], best_mod_count))
        best_total_len.copy_(torch.where(imp, tot_l_r[r_idx, win_i], best_total_len))
        best_total_bends.copy_(torch.where(imp, tot_b_r[r_idx, win_i], best_total_bends))
        return ov, feasible

    ov_cur, feas_cur = evaluate_eco_objective()

    # Rip-Up-and-Reroute 협상 라운드
    rip_k = 15 if mode == "gpu_frozen" else 22
    for rnd in range(1, n_rounds + 1):
        over_mask = torch.clamp(occ_flat - 1, min=0).to(torch.float32)
        hist_pen = hist_pen + (3.0 + 1.5 * rnd) * over_mask
        pres_mult = pres_base * (1.75 ** rnd)

        # WarpPipe-ECO Snap-Back 복원 (CPU 동기화 없이 순수 GPU 마스킹으로 실행)
        if mode == "warppipe_eco":
            init_p_b = init_paths_rc[room_ids]  # (B, 40, max_pts)
            pl0_b = exist_plens_chunk[room_ids].to(torch.int32) - 1
            pb0_b = (exist_costs_chunk[room_ids].to(torch.int32) - pl0_b) // int(BEND_COST)
            for ei in range(n_exist):
                mod_here = is_modified_exist[:, ei]
                cur_pf_e = cur_paths[:, ei]
                orig_pf_e = init_p_b[:, ei]
                masked_cur = torch.where(mod_here.unsqueeze(1), cur_pf_e, torch.full_like(cur_pf_e, -1))
                scatter_paths_delta(occ_flat, masked_cur, -1)
                safe_o = torch.clamp(orig_pf_e, min=0)
                val_o = orig_pf_e >= 0
                occ_on_orig = torch.gather(occ_flat, 1, safe_o) * val_o.to(torch.int32)
                can_snap = mod_here & (occ_on_orig.max(dim=1).values == 0)
                chosen_pf = torch.where(can_snap.unsqueeze(1), orig_pf_e, cur_pf_e)
                cur_paths[:, ei] = chosen_pf
                cur_lens[:, ei] = torch.where(can_snap, pl0_b[:, ei], cur_lens[:, ei])
                cur_bends[:, ei] = torch.where(can_snap, pb0_b[:, ei], cur_bends[:, ei])
                is_modified_exist[:, ei] = is_modified_exist[:, ei] & (~can_snap)
                masked_add = torch.where(mod_here.unsqueeze(1), chosen_pf, torch.full_like(chosen_pf, -1))
                scatter_paths_delta(occ_flat, masked_add, +1)

        safe_p = torch.clamp(cur_paths, min=0)
        valid_p = cur_paths >= 0
        occ_exp = occ_flat.unsqueeze(1).expand(-1, n_pipes, -1)
        p_occ = torch.gather(occ_exp, 2, safe_p) * valid_p.to(torch.int32)
        pipe_col = torch.clamp(p_occ - 1, min=0).sum(dim=2).to(torch.float32)
        unrouted = (cur_lens == 0).to(torch.float32)
        excess_c = (cur_lens + int(BEND_COST) * cur_bends).to(torch.float32) - alone_b
        noise = torch.rand((bsz, n_pipes), generator=gen, device=device)

        if mode == "gpu_frozen":
            # 기존 40개 파이프는 절대 선택하지 않도록 점수 -1e6 부여
            score = pipe_col * 100.0 + unrouted * 500.0 + excess_c * 0.5 + noise * 10.0
            score[:, :n_exist] = -1.0e6
        elif mode == "warppipe_eco":
            # 충돌 없는 기설치 파이프는 절대 건드리지 않도록 보호! 오직 충돌에 얽힌 파이프나 신규 15개 파이프만 재탐색
            is_exist_col = torch.zeros((bsz, n_pipes), device=device, dtype=torch.bool)
            is_exist_col[:, :n_exist] = True
            untouched_healthy_exist = is_exist_col & (~is_modified_exist.repeat(1, 1)[:, :n_pipes] if False else torch.cat([~is_modified_exist, torch.zeros((bsz, n_eco), device=device, dtype=torch.bool)], dim=1)) & (pipe_col == 0)
            score = torch.where(
                feas_cur.unsqueeze(1),
                torch.where(is_exist_col & (~torch.cat([is_modified_exist, torch.zeros((bsz, n_eco), device=device, dtype=torch.bool)], dim=1)), torch.full_like(excess_c, -1.0e6), excess_c + noise * 3.0),
                pipe_col * 120.0 + (pipe_col > 0).to(torch.float32) * 60.0 + (~is_exist_col).to(torch.float32) * 15.0 + noise * 10.0,
            )
            score = torch.where(untouched_healthy_exist, torch.full_like(score, -1.0e6), score)
        else:
            score = torch.where(
                feas_cur.unsqueeze(1),
                excess_c + noise * 4.0,
                pipe_col * 100.0 + (pipe_col > 0).to(torch.float32) * 50.0 + excess_c * 0.3 + noise * 12.0,
            )

        rip_order = score.argsort(dim=1, descending=True)[:, :rip_k]
        top_scores = torch.gather(score, 1, rip_order)

        for slot in range(rip_k):
            p_idx = rip_order[:, slot]
            active_slot = top_scores[:, slot] > -1.0e5

            old_pf = cur_paths[b_arange, p_idx]
            old_pl = cur_lens[b_arange, p_idx]
            old_pb = cur_bends[b_arange, p_idx]
            scatter_paths_delta(occ_flat, torch.where(active_slot.unsqueeze(1), old_pf, torch.full_like(old_pf, -1)), -1)

            src_xyz = ends_xyz_b[b_arange, p_idx, 0]
            dst_xyz = ends_xyz_b[b_arange, p_idx, 1]
            sf = ends_flat_b[b_arange, p_idx, 0]
            df = ends_flat_b[b_arange, p_idx, 1]

            world_feas_now = feas_cur & (torch.clamp(occ_flat - 1, min=0).sum(dim=1) == 0)
            if mode == "gpu_frozen":
                eco_only_occ = torch.clamp(occ_flat - init_exist_vox_rc[room_ids], min=0).to(torch.float32)
                soft_c = 1.0 + spatial_jitter + hist_pen + pres_mult.unsqueeze(1) * eco_only_occ
                soft_c = torch.where(init_exist_vox_rc[room_ids] > 0, torch.full_like(soft_c, INF_COST), soft_c)
            elif mode == "warppipe_eco":
                # 아직 수정되지 않은 기설치 파이프가 점유한 복셀에는 여전히 높은 보호 페널티 유지
                soft_c = 1.0 + spatial_jitter + hist_pen + pres_mult.unsqueeze(1) * occ_flat.to(torch.float32) + 0.5 * lambda_eco * init_exist_vox_b
            else:
                soft_c = 1.0 + spatial_jitter + hist_pen + pres_mult.unsqueeze(1) * occ_flat.to(torch.float32)

            hard_c = torch.where(occ_flat > 0, torch.full_like(soft_c, INF_COST), 1.0 + spatial_jitter * 0.1)
            cc_flat = torch.where(world_feas_now.unsqueeze(1), hard_c, soft_c)
            cc_flat = torch.where(blocked_b, torch.full_like(cc_flat, INF_COST), cc_flat)
            cc_flat[b_arange, sf] = 1.0
            cc_flat[b_arange, df] = 1.0

            pf, pl, pb, ok = wavefront_route_batch_gpu(cc_flat.view(bsz, GRID_X, GRID_Y, GRID_Z), src_xyz, dst_xyz, n_wave_steps)
            new_c = pl + int(BEND_COST) * pb
            old_c = old_pl + int(BEND_COST) * old_pb
            accept = active_slot & ok & ((~world_feas_now) | ((old_pl > 0) & (new_c <= old_c)))

            use_pf = torch.where(accept.unsqueeze(1), pf, old_pf)
            use_pl = torch.where(accept, pl, old_pl)
            use_pb = torch.where(accept, pb, old_pb)
            cur_paths[b_arange, p_idx] = use_pf
            cur_lens[b_arange, p_idx] = use_pl
            cur_bends[b_arange, p_idx] = use_pb

            if mode == "warppipe_eco":
                # 기설치 파이프(p_idx < 40)가 재라우팅을 수락한 경우 변경 플래그 설정
                mod_upd = accept & (p_idx < n_exist)
                safe_ei = torch.clamp(p_idx, max=n_exist - 1)
                cur_flags = is_modified_exist[b_arange, safe_ei]
                is_modified_exist[b_arange, safe_ei] = torch.where(mod_upd, torch.ones_like(cur_flags), cur_flags)

            scatter_paths_delta(occ_flat, torch.where(active_slot.unsqueeze(1), use_pf, torch.full_like(use_pf, -1)), +1)

        ov_cur, feas_cur = evaluate_eco_objective()

    return {
        "feasible": (best_rework_cost < 1.0e8).cpu().numpy(),
        "rework_cost": best_rework_cost.cpu().numpy(),
        "new15_cost": best_new15_cost.cpu().numpy(),
        "modified_exist_pipes": best_mod_count.cpu().numpy(),
        "total_len": best_total_len.cpu().numpy(),
        "total_bends": best_total_bends.cpu().numpy(),
    }


def run_experiment_b(data_dir: Path, device: torch.device, smoke: bool) -> dict:
    npz = np.load(data_dir / "pipe_instances.npz", allow_pickle=False)
    n_rooms = 10 if smoke else int(npz["p50_solid"].shape[0])
    worlds_w = 64 if smoke else 256
    chunk_r = 10 if smoke else 25  # 25개 방 x 256개 세계 = B=6,400 병렬 3D 파면으로 GPU 사용률 극대화!

    report_b = {"n_rooms": n_rooms, "worlds_per_room": worlds_w, "batch_wavefronts_B": chunk_r * worlds_w}

    # 1) 신규 50개 및 80개 고밀도 배관 실험
    for tag, n_pipes, n_rounds, rip_k, n_wave in [
        ("p50", 50, 3 if smoke else 8, 24, 68),
        ("p80", 80, 3 if smoke else 13, 38, 72),
    ]:
        solid_t = torch.as_tensor(npz[f"{tag}_solid"][:n_rooms], device=device)
        ends_t = torch.as_tensor(npz[f"{tag}_ends"][:n_rooms], device=device)
        alone_c = torch.as_tensor(npz[f"{tag}_alone_costs"][:n_rooms], device=device)
        alone_l = npz[f"{tag}_alone_lens"][:n_rooms]
        alone_b = npz[f"{tag}_alone_bends"][:n_rooms]
        cpu_seq = npz[f"{tag}_cpu_seq"][:n_rooms]
        cpu_r5 = npz[f"{tag}_cpu_retry5"][:n_rooms]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunks_out = []
        for r0 in range(0, n_rooms, chunk_r):
            r1 = min(n_rooms, r0 + chunk_r)
            res_c = solve_greenfield_chunk_gpu(
                solid_t[r0:r1], ends_t[r0:r1], alone_c[r0:r1],
                worlds_per_room=worlds_w, n_rounds=n_rounds, rip_k=rip_k,
                n_wave_steps=n_wave, seed_offset=n_pipes * 100 + r0,
            )
            chunks_out.append(res_c)
        torch.cuda.synchronize()
        gpu_elapsed = time.perf_counter() - t0

        feas = np.concatenate([c["feasible"] for c in chunks_out])
        g_cost = np.concatenate([c["best_cost"] for c in chunks_out])
        g_len = np.concatenate([c["best_len"] for c in chunks_out])
        g_bends = np.concatenate([c["best_bends"] for c in chunks_out])
        min_ov = np.concatenate([c["min_overlaps"] for c in chunks_out])

        # CPU 5-Retry도 완주한 방들에서의 공정한 동일 인스턴스 길이/엘보 절감률 비교 + 전체 완주 방 평균
        both_ok_r5 = feas & (cpu_r5[:, 0] == 0)
        alone_len_sum = alone_l.sum(axis=1)
        alone_bend_sum = alone_b.sum(axis=1)
        alone_cost_sum = npz[f"{tag}_alone_costs"][:n_rooms].sum(axis=1)

        entry = {
            "n_pipes": n_pipes,
            "gpu_total_sec": gpu_elapsed,
            "gpu_sec_per_room": gpu_elapsed / float(n_rooms),
            "cpu_seq_sec_per_room": float(npz[f"{tag}_time_seq"][:n_rooms].mean()),
            "cpu_retry5_sec_per_room": float(npz[f"{tag}_time_retry5"][:n_rooms].mean()),
            "cpu_seq_success_rate": float((cpu_seq[:, 0] == 0).mean()),
            "cpu_seq_avg_stuck": float(cpu_seq[:, 0].mean()),
            "cpu_retry5_success_rate": float((cpu_r5[:, 0] == 0).mean()),
            "cpu_retry5_avg_stuck": float(cpu_r5[:, 0].mean()),
            "gpu_success_rate": float(feas.mean()),
            "gpu_avg_min_overlaps": float(min_ov.mean()),
            "gpu_feasible_count": int(feas.sum()),
            "gpu_mean_len_m": float(g_len[feas].mean()) if feas.any() else None,
            "gpu_mean_bends": float(g_bends[feas].mean()) if feas.any() else None,
            "gpu_mean_cost": float(g_cost[feas].mean()) if feas.any() else None,
            "gpu_detour_over_ideal_pct": float(((g_cost[feas] / alone_cost_sum[feas]) - 1.0).mean() * 100.0) if feas.any() else None,
            "ideal_alone_mean_len_m": float(alone_len_sum.mean()),
            "ideal_alone_mean_bends": float(alone_bend_sum.mean()),
        }
        if both_ok_r5.any():
            entry["matched_r5_count"] = int(both_ok_r5.sum())
            entry["matched_cpu_r5_len_m"] = float(cpu_r5[both_ok_r5, 2].mean())
            entry["matched_gpu_len_m"] = float(g_len[both_ok_r5].mean())
            entry["matched_len_saving_pct"] = float((1.0 - g_len[both_ok_r5].mean() / cpu_r5[both_ok_r5, 2].mean()) * 100.0)
            entry["matched_cpu_r5_bends"] = float(cpu_r5[both_ok_r5, 3].mean())
            entry["matched_gpu_bends"] = float(g_bends[both_ok_r5].mean())
            entry["matched_bend_saving_pct"] = float((1.0 - g_bends[both_ok_r5].mean() / cpu_r5[both_ok_r5, 3].mean()) * 100.0)
            entry["matched_cost_saving_pct"] = float((1.0 - g_cost[both_ok_r5].mean() / cpu_r5[both_ok_r5, 1].mean()) * 100.0)
        report_b[tag] = entry

    # 2) 현실 ECO 시나리오 (기설치 40개 + 설비변경/추가 15개 = 55개)
    eco_solid = torch.as_tensor(npz["eco_solid"][:n_rooms], device=device)
    eco_ends = torch.as_tensor(npz["eco_ends"][:n_rooms], device=device)
    eco_alone = torch.as_tensor(npz["eco_alone_costs"][:n_rooms], device=device)
    eco_coords = torch.as_tensor(npz["eco_exist_coords"][:n_rooms], device=device)
    eco_plens = torch.as_tensor(npz["eco_exist_plens"][:n_rooms], device=device)
    eco_ecosts = torch.as_tensor(npz["eco_exist_costs"][:n_rooms], device=device)

    cpu_fseq = npz["eco_frozen_seq"][:n_rooms]
    cpu_fr5 = npz["eco_frozen_retry5"][:n_rooms]

    eco_modes_out = {}
    for m_name, n_rnd in [
        ("redesign_all", 3 if smoke else 8),
        ("gpu_frozen", 3 if smoke else 7),
        ("warppipe_eco", 3 if smoke else 9),
    ]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c_list = []
        for r0 in range(0, n_rooms, chunk_r):
            r1 = min(n_rooms, r0 + chunk_r)
            rc_out = solve_eco_chunk_gpu(
                eco_solid[r0:r1], eco_ends[r0:r1], eco_alone[r0:r1],
                eco_coords[r0:r1], eco_plens[r0:r1], eco_ecosts[r0:r1],
                worlds_per_room=worlds_w, n_rounds=n_rnd, n_wave_steps=70,
                mode=m_name, demo_fixed=10.0, demo_scrap_mult=0.5,
                seed_offset=r0 + (111 if m_name == "redesign_all" else 222),
            )
            c_list.append(rc_out)
        torch.cuda.synchronize()
        el_m = time.perf_counter() - t0

        f_m = np.concatenate([c["feasible"] for c in c_list])
        rc_m = np.concatenate([c["rework_cost"] for c in c_list])
        n15_m = np.concatenate([c["new15_cost"] for c in c_list])
        mod_m = np.concatenate([c["modified_exist_pipes"] for c in c_list])
        tl_m = np.concatenate([c["total_len"] for c in c_list])
        tb_m = np.concatenate([c["total_bends"] for c in c_list])

        eco_modes_out[m_name] = {
            "feas": f_m,
            "rework_cost": rc_m,
            "new15_cost": n15_m,
            "mod_pipes": mod_m,
            "tot_len": tl_m,
            "tot_bends": tb_m,
            "elapsed": el_m,
        }

    # ECO 정량 요약
    red = eco_modes_out["redesign_all"]
    frz = eco_modes_out["gpu_frozen"]
    eco = eco_modes_out["warppipe_eco"]
    both_red_eco = red["feas"] & eco["feas"]

    eco_summary = {
        "cpu_frozen_seq_success_rate": float((cpu_fseq[:, 0] == 0).mean()),
        "cpu_frozen_seq_rework_cost_when_ok": float(cpu_fseq[cpu_fseq[:, 0] == 0, 1].mean()) if (cpu_fseq[:, 0] == 0).any() else None,
        "cpu_frozen_retry5_success_rate": float((cpu_fr5[:, 0] == 0).mean()),
        "cpu_frozen_retry5_rework_cost_when_ok": float(cpu_fr5[cpu_fr5[:, 0] == 0, 1].mean()) if (cpu_fr5[:, 0] == 0).any() else None,
    }
    for m_name, d_m in eco_modes_out.items():
        fm = d_m["feas"]
        eco_summary[m_name] = {
            "success_rate": float(fm.mean()),
            "feasible_count": int(fm.sum()),
            "sec_per_room": d_m["elapsed"] / float(n_rooms),
            "mean_rework_cost": float(d_m["rework_cost"][fm].mean()) if fm.any() else None,
            "mean_new15_fab_cost": float(d_m["new15_cost"][fm].mean()) if fm.any() else None,
            "mean_modified_existing_pipes_of_40": float(d_m["mod_pipes"][fm].mean()) if fm.any() else None,
            "existing_pipe_scrap_rate_pct": float(d_m["mod_pipes"][fm].mean() / 40.0 * 100.0) if fm.any() else None,
            "mean_total_55_len_m": float(d_m["tot_len"][fm].mean()) if fm.any() else None,
            "mean_total_55_bends": float(d_m["tot_bends"][fm].mean()) if fm.any() else None,
        }

    if both_red_eco.any():
        c_red = red["rework_cost"][both_red_eco].mean()
        c_eco = eco["rework_cost"][both_red_eco].mean()
        eco_summary["matched_redesign_vs_warppipe_count"] = int(both_red_eco.sum())
        eco_summary["rework_cost_saving_vs_full_redesign_pct"] = float((1.0 - c_eco / c_red) * 100.0)
        eco_summary["existing_scrap_reduction_pipes"] = float(
            red["mod_pipes"][both_red_eco].mean() - eco["mod_pipes"][both_red_eco].mean()
        )

    report_b["eco_40_plus_15"] = eco_summary
    return report_b


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="빠른 메모리/오류 사전 점검 모드")
    args = parser.parse_args()

    device, out_dir = check_gpu_env()
    script_dir = Path(__file__).resolve().parent
    t_global = time.perf_counter()

    props = torch.cuda.get_device_properties(device)
    gpu_info = {
        "name": props.name,
        "total_memory_mib": int(props.total_memory // (1024 * 1024)),
        "smoke_mode": bool(args.smoke),
    }

    res_a = run_experiment_a(script_dir, device, smoke=args.smoke)
    res_b = run_experiment_b(script_dir, device, smoke=args.smoke)

    torch.cuda.synchronize()
    total_sec = time.perf_counter() - t_global
    peak_mem_mib = int(torch.cuda.max_memory_allocated(device) // (1024 * 1024))

    final_payload = {
        "gpu_info": gpu_info,
        "total_wall_sec": total_sec,
        "torch_peak_allocated_mib": peak_mem_mib,
        "experiment_a_polarengine": res_a,
        "experiment_b_warppipe_eco": res_b,
    }

    out_json = out_dir / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)
    print(f"Completed in {total_sec:.2f}s | Peak Torch Allocated: {peak_mem_mib} MiB | Saved to {out_json}")


if __name__ == "__main__":
    main()
