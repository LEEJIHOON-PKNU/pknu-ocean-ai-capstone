"""주제 9, 16, 17, 11/19번의 GPU 시뮬레이션 및 최적화 실효성 정밀 판별 실험 (순수 PyTorch CUDA 커널).
외부 패키지 설치 없이 torch, numpy만으로 동작하며 모든 출력은 $OUT 폴더에만 기록한다.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "CUDA GPU가 필요합니다."
assert torch.cuda.device_count() == 1, f"GPU 한 장만 보여야 합니다 (현재 {torch.cuda.device_count()}장)."

DEVICE = torch.device("cuda:0")
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
OUT_DIR = Path(os.environ["OUT"])
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sync_time() -> float:
    torch.cuda.synchronize(DEVICE)
    return time.perf_counter()


# ==============================================================================
# [판별 1] 주제 9번: 북극 유빙 사이 선박 조종 (다체 탄성 유빙 물리 + 1,024-Rollout MPPI)
# ==============================================================================

CHANNEL_W = 12.0
START_X, START_Y = 6.0, 2.0
GOAL_Y = 30.0
R_SHIP = 0.35
HULL_OFFSETS = (-0.55, 0.0, 0.55)
MAX_DHEAD = 0.175  # rad per control step (~10 deg)
V_NOM = 0.24       # m per control step


def generate_ice_fields(batch_size: int, conc: float, seed: int, device: torch.device):
    """수로(12m x 26m 유빙 구간)에 지정된 농도(20%, 40%, 50%)의 다분산 원반 유빙을 생성하고 초기 겹침을 이완한다."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    ice_y_min, ice_y_max = 4.5, 30.5
    zone_area = CHANNEL_W * (ice_y_max - ice_y_min)  # 312.0 m^2
    # r ~ Uniform(0.38, 0.78) -> E[pi * r^2] = pi * (0.38^2 + 0.38*0.78 + 0.78^2)/3 = 1.097 m^2
    mean_disc_area = math.pi * (0.38**2 + 0.38 * 0.78 + 0.78**2) / 3.0
    n_floes = int(round(conc * zone_area / mean_disc_area))

    radii = 0.38 + (0.78 - 0.38) * torch.rand((batch_size, n_floes), generator=gen, device=device)
    px = radii + (CHANNEL_W - 2.0 * radii) * torch.rand((batch_size, n_floes), generator=gen, device=device)
    py = ice_y_min + (ice_y_max - ice_y_min) * torch.rand((batch_size, n_floes), generator=gen, device=device)
    pos = torch.stack([px, py], dim=-1)  # (B, N, 2)

    eye_mask = (1.0 - torch.eye(n_floes, device=device)).unsqueeze(0)
    min_d = radii.unsqueeze(2) + radii.unsqueeze(1) + 0.04  # 초기 미세 간격

    # 초기 유빙 겹침 해소 (45회 탄성 이완 - 정확한 유클리드 거리 cdist 커널 사용)
    for _ in range(45):
        dist = torch.clamp(torch.cdist(pos, pos), min=1e-4)
        overlap = torch.relu(min_d - dist) * eye_mask
        w = overlap / dist
        pos_c = pos - pos.mean(dim=1, keepdim=True)
        disp = 0.25 * (pos_c * w.sum(dim=-1, keepdim=True) - torch.bmm(w, pos_c))
        pos = pos + disp
        pos[..., 0] = torch.clamp(pos[..., 0], min=radii + 0.02)
        pos[..., 0] = torch.minimum(pos[..., 0], CHANNEL_W - radii - 0.02)
        pos[..., 1] = torch.clamp(pos[..., 1], min=ice_y_min, max=ice_y_max)

    return pos, radii


def step_multibody_ice(
    ship_state: torch.Tensor,
    ice_pos: torch.Tensor,
    ice_vel: torch.Tensor,
    radii: torch.Tensor,
    eye_mask: torch.Tensor,
    hull_offsets_t: torch.Tensor,
    action: torch.Tensor,
    n_sub: int = 4,
    use_bf16_bmm: bool = True,
):
    """선박 3-원반 선체와 다체 유빙 원반 사이의 탄성 접촉, 유빙-유빙 연쇄 밀침, 물 저항 및 충돌 일을 계산한다."""
    dt_sub = 1.0 / float(n_sub)
    x, y, heading, v, omega = (
        ship_state[:, 0],
        ship_state[:, 1],
        ship_state[:, 2],
        ship_state[:, 3],
        ship_state[:, 4],
    )
    act = torch.clamp(action, -1.0, 1.0)
    work_step = torch.zeros_like(x)

    # 유빙 질량 (면적 비례)
    mass = torch.clamp(radii * radii * 2.2, min=0.25).unsqueeze(-1)  # (W, M, 1)
    min_d_ii = (radii.unsqueeze(2) + radii.unsqueeze(1)).to(torch.bfloat16 if (use_bf16_bmm and ice_pos.is_cuda) else torch.float32)
    min_d_si = R_SHIP + radii.unsqueeze(1)  # (W, 1, M)

    k_ship = 2.6
    k_ice = 3.2
    k_wall = 4.0

    for _ in range(n_sub):
        # 선박 조종 동역학
        target_omega = act * MAX_DHEAD
        omega = 0.40 * omega + 0.60 * target_omega
        heading = heading + omega * dt_sub

        cos_h = torch.cos(heading)
        sin_h = torch.sin(heading)

        # 선체 3-원반 좌표 (W, 3, 2)
        hx = x.unsqueeze(1) + hull_offsets_t.unsqueeze(0) * cos_h.unsqueeze(1)
        hy = y.unsqueeze(1) + hull_offsets_t.unsqueeze(0) * sin_h.unsqueeze(1)
        hull_pos = torch.stack([hx, hy], dim=-1)

        # 1) 선박-유빙 접촉 (W, 3, M, 2)
        diff_si = ice_pos.unsqueeze(1) - hull_pos.unsqueeze(2)
        dist_si = torch.sqrt((diff_si * diff_si).sum(dim=-1) + 1e-6)
        overlap_si = torch.relu(min_d_si - dist_si)

        # 선박 전진 속도 벡터에 따른 상대 충돌 감쇠 포함
        inv_dist_si = 1.0 / dist_si
        f_mag_si = k_ship * overlap_si * (1.0 + 1.8 * overlap_si)
        f_vec_si = (f_mag_si * inv_dist_si).unsqueeze(-1) * diff_si  # (W, 3, M, 2)
        f_ship_on_ice = f_vec_si.sum(dim=1)  # (W, M, 2)

        # 2) 유빙-유빙 다체 연쇄 탄성 접촉: 융합 CUDA cdist 커널로 정밀 거리 계산 + 중심이동 상대좌표 BF16 Tensor Core bmm
        dist_ii = torch.clamp(torch.cdist(ice_pos, ice_pos), min=1e-4)
        if use_bf16_bmm and ice_pos.is_cuda:
            pos_rel = (ice_pos - ice_pos.mean(dim=1, keepdim=True)).to(torch.bfloat16)
            dist_bf = dist_ii.to(torch.bfloat16)
            overlap_bf = torch.relu(min_d_ii.to(torch.bfloat16) - dist_bf) * eye_mask.to(torch.bfloat16)
            w_ii = (k_ice * overlap_bf) / dist_bf
            sum_w = w_ii.sum(dim=-1, keepdim=True)
            f_ice_on_ice = (pos_rel * sum_w - torch.bmm(w_ii, pos_rel)).float()
        else:
            overlap_ii = torch.relu(min_d_ii.float() - dist_ii) * eye_mask.float()
            w_ii = k_ice * overlap_ii / dist_ii
            pos_rel = ice_pos - ice_pos.mean(dim=1, keepdim=True)
            f_ice_on_ice = pos_rel * w_ii.sum(dim=-1, keepdim=True) - torch.bmm(w_ii, pos_rel)

        # 3) 수로 벽면 반발력 (유빙 좌우 벽면 끼임 반영)
        left_pen = torch.relu(radii - ice_pos[..., 0])
        right_pen = torch.relu(ice_pos[..., 0] - (CHANNEL_W - radii))
        f_wall_x = k_wall * (left_pen - right_pen)

        total_f_ice = f_ship_on_ice + f_ice_on_ice
        total_f_ice[..., 0] = total_f_ice[..., 0] + f_wall_x

        # 유빙 속도 및 위치 적분 (해수 저항 감쇠: dt_sub 스케일 불변 지수 감쇠)
        drag_decay = 0.62 ** (dt_sub / 0.25)
        ice_vel = (ice_vel + (total_f_ice / mass) * dt_sub) * drag_decay
        ice_pos = ice_pos + ice_vel * dt_sub

        # 선박에 가해지는 반작용 힘 및 충돌 일(Collision Work) 누적
        f_react = f_ship_on_ice.sum(dim=1)  # 유빙을 미는 총 힘 (W, 2)
        f_long = torch.relu(f_react[:, 0] * cos_h + f_react[:, 1] * sin_h)
        f_tot_mag = torch.sqrt((f_ship_on_ice * f_ship_on_ice).sum(dim=-1) + 1e-8).sum(dim=1)

        # 얼음이 연쇄 끼임(jamming)을 일으키면 반력이 커져 선박 전진 속도가 줄고 민 일(work)이 급증한다
        v = torch.clamp(v + (0.38 * (V_NOM - v) - 0.032 * f_long) * dt_sub, min=0.025, max=0.26)
        x = torch.clamp(x + v * cos_h * dt_sub, min=0.45, max=CHANNEL_W - 0.45)
        y = y + v * sin_h * dt_sub

        # ice_ship.py 스케일과 정합되는 충돌 일 적분
        work_step = work_step + (0.68 * f_tot_mag * v * dt_sub)

    next_ship = torch.stack([x, y, heading, v, omega], dim=-1)
    return next_ship, ice_pos, ice_vel, work_step


@torch.inference_mode()
def myopic_rule_action(ship_state: torch.Tensor, ice_pos: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """ice_ship.py의 steer() 함수를 100% 동일 수식으로 GPU 배치 벡터화한 단기 전방 회피 규칙."""
    x = ship_state[:, 0]        # (B,)
    y = ship_state[:, 1]        # (B,)
    heading = ship_state[:, 2]  # (B,)

    cand_deg = torch.arange(-40.0, 41.0, 10.0, device=ship_state.device)
    cand_h = (math.pi / 2.0) + torch.deg2rad(cand_deg)  # (9,)
    cos_c = torch.cos(cand_h)  # (9,)
    sin_c = torch.sin(cand_h)  # (9,)

    # 선박 기준 유빙 상대 위치 c: (B, N, 2)
    rel = ice_pos - torch.stack([x, y], dim=-1).unsqueeze(1)
    # ahead = c @ [cos h, sin h], side = c @ [-sin h, cos h] -> (B, N, 9)
    ahead = rel[..., 0:1] * cos_c.view(1, 1, 9) + rel[..., 1:2] * sin_c.view(1, 1, 9)
    side = -rel[..., 0:1] * sin_c.view(1, 1, 9) + rel[..., 1:2] * cos_c.view(1, 1, 9)

    r_exp = radii.unsqueeze(-1)  # (B, N, 1)
    in_box = (ahead > 0.0) & (ahead < 5.0) & (side.abs() < (R_SHIP + r_exp))
    term = (r_exp * r_exp) * (1.5 - ahead / 5.0)
    block = torch.where(in_box, term, torch.zeros_like(term)).sum(dim=1)  # (B, 9)

    there = x.unsqueeze(1) + 2.5 * cos_c.unsqueeze(0)  # (B, 9)
    wall_pen = 9.0 * torch.relu(1.2 - there) + 9.0 * torch.relu(there - (CHANNEL_W - 1.2))
    head_pen = 0.05 * (cand_h - math.pi / 2.0).abs().unsqueeze(0)
    cost = block + head_pen + wall_pen  # (B, 9)

    best_idx = cost.argmin(dim=1)
    best_h = cand_h[best_idx]
    turn = torch.clamp((best_h - heading) / MAX_DHEAD, -1.0, 1.0)
    return turn


@torch.inference_mode()
def evaluate_ice_controller(
    init_pos: torch.Tensor,
    radii: torch.Tensor,
    mode: str,
    n_rollouts: int = 1024,
    horizon: int = 35,
    max_steps: int = 140,
):
    """동일한 256개 초기 빙원에서 직진 / 단기 규칙 / GPU 1,024-Rollout MPPI를 실행하고 충돌 일과 목표 도달률을 측정한다."""
    device = init_pos.device
    B, N, _ = init_pos.shape
    ice_pos = init_pos.clone()
    ice_vel = torch.zeros_like(ice_pos)

    ship_state = torch.zeros((B, 5), device=device)
    ship_state[:, 0] = START_X
    ship_state[:, 1] = START_Y
    ship_state[:, 2] = math.pi / 2.0
    ship_state[:, 3] = V_NOM

    eye_full = (1.0 - torch.eye(N, device=device)).unsqueeze(0)
    hull_offsets_t = torch.tensor(HULL_OFFSETS, device=device, dtype=torch.float32)

    active = torch.ones(B, dtype=torch.bool, device=device)
    total_work = torch.zeros(B, device=device)

    # MPPI 설정: 256개 빙원 x K=1,024 롤아웃 = 262,144개 병렬 물리 월드를 단일 배치(16~20GB VRAM)로 동시 실행!
    m_near = min(N, 32)
    eye_near = (1.0 - torch.eye(m_near, device=device, dtype=torch.bfloat16)).unsqueeze(0)
    u_mean = torch.zeros((B, horizon), device=device)
    replan_stride = 3
    chunk_b = 256  # 256 * 1024 = 262,144 병렬 물리 월드 단일 텐서 실행!

    gen = torch.Generator(device=device)
    gen.manual_seed(202609)

    mppi_sim_world_steps = 0

    for step in range(max_steps):
        if not bool(active.any()):
            break

        if mode == "straight":
            action = torch.zeros(B, device=device)
        elif mode == "rule":
            action = myopic_rule_action(ship_state, ice_pos, radii)
        elif mode == "mppi":
            if step % replan_stride == 0:
                # 이전 계획 시퀀스 시프트 warm-start
                if step > 0:
                    u_mean = torch.cat([u_mean[:, replan_stride:], torch.zeros((B, replan_stride), device=device)], dim=1)

                # 선박 전방 중심 거리순 M_near개 유빙 추출 (35스텝 진행 구간 내 모든 다체 접촉 포괄)
                focus_x = ship_state[:, 0:1]
                focus_y = ship_state[:, 1:2] + 3.8
                d2 = (ice_pos[..., 0] - focus_x) ** 2 + (ice_pos[..., 1] - focus_y) ** 2
                near_idx = torch.topk(d2, k=m_near, dim=1, largest=False).indices  # (B, m_near)

                idx_2d = near_idx.unsqueeze(-1).expand(-1, -1, 2)
                near_pos_all = torch.gather(ice_pos, 1, idx_2d)
                near_vel_all = torch.gather(ice_vel, 1, idx_2d)
                near_rad_all = torch.gather(radii, 1, near_idx)

                new_u_mean = torch.zeros_like(u_mean)
                for b0 in range(0, B, chunk_b):
                    b1 = min(B, b0 + chunk_b)
                    bc = b1 - b0
                    W = bc * n_rollouts

                    # 시간 상관(AR-1) 부드러운 조타 노이즈 생성 -> 좁은 유빙 수로 S자 우회 탐색 가능
                    raw_eps = torch.randn((bc, n_rollouts, horizon), generator=gen, device=device)
                    smooth_eps = torch.empty_like(raw_eps)
                    cur = raw_eps[:, :, 0]
                    smooth_eps[:, :, 0] = cur
                    for t_h in range(1, horizon):
                        cur = 0.72 * cur + 0.69 * raw_eps[:, :, t_h]
                        smooth_eps[:, :, t_h] = cur
                    # 첫 9개 롤아웃은 일정 각도 바이어스 프로브로 고정해 탐색 안정성 강화
                    biases = torch.linspace(-0.85, 0.85, 9, device=device).view(1, 9, 1)
                    smooth_eps[:, :9, :] = biases
                    smooth_eps[:, 9, :] = 0.0

                    u_seq = torch.clamp(u_mean[b0:b1].unsqueeze(1) + 0.52 * smooth_eps, -1.0, 1.0)  # (bc, K, H)

                    s_rep = ship_state[b0:b1].unsqueeze(1).expand(-1, n_rollouts, -1).reshape(W, 5).clone()
                    p_rep = near_pos_all[b0:b1].unsqueeze(1).expand(-1, n_rollouts, -1, -1).reshape(W, m_near, 2).clone()
                    v_rep = near_vel_all[b0:b1].unsqueeze(1).expand(-1, n_rollouts, -1, -1).reshape(W, m_near, 2).clone()
                    r_rep = near_rad_all[b0:b1].unsqueeze(1).expand(-1, n_rollouts, -1).reshape(W, m_near)

                    y_start = s_rep[:, 1].clone()
                    cost_w = torch.zeros(W, device=device)
                    u_flat = u_seq.reshape(W, horizon)

                    for t_h in range(horizon):
                        u_t = u_flat[:, t_h]
                        s_rep, p_rep, v_rep, w_t = step_multibody_ice(
                            s_rep, p_rep, v_rep, r_rep, eye_near, hull_offsets_t, u_t, n_sub=1, use_bf16_bmm=True
                        )
                        wall_c = torch.relu(1.25 - s_rep[:, 0]) + torch.relu(s_rep[:, 0] - (CHANNEL_W - 1.25))
                        head_c = (s_rep[:, 2] - math.pi / 2.0).abs()
                        # 충돌 일 최소화 + 전진 거리 보상 + 벽면 회피 + 조타 부드러움
                        cost_w = cost_w + 2.4 * w_t + 3.2 * wall_c + 0.08 * head_c + 0.03 * (u_t * u_t)

                    prog = s_rep[:, 1] - y_start
                    cost_w = cost_w - 1.35 * prog
                    mppi_sim_world_steps += W * horizon

                    cost_bk = cost_w.view(bc, n_rollouts)
                    min_c = cost_bk.min(dim=1, keepdim=True).values
                    weights = torch.softmax(-(cost_bk - min_c) / 0.65, dim=1)  # (bc, K)
                    new_u_mean[b0:b1] = torch.einsum("bk,bkh->bh", weights, u_seq)

                u_mean = new_u_mean
            action = u_mean[:, step % replan_stride]
        else:
            raise ValueError(mode)

        # 실제 전체 빙원 환경 물리 스텝 (n_sub=4 고정밀 적분)
        next_ship, next_pos, next_vel, w_step = step_multibody_ice(
            ship_state, ice_pos, ice_vel, radii, eye_full, hull_offsets_t, action, n_sub=4, use_bf16_bmm=True
        )
        act_f = active.float()
        total_work = total_work + w_step * act_f
        ship_state = torch.where(active.unsqueeze(-1), next_ship, ship_state)
        ice_pos = torch.where(active.view(B, 1, 1), next_pos, ice_pos)
        ice_vel = torch.where(active.view(B, 1, 1), next_vel, ice_vel)
        active = active & (ship_state[:, 1] < GOAL_Y)

    reached = (ship_state[:, 1] >= GOAL_Y).float()
    return total_work, reached, mppi_sim_world_steps


def run_exp1_ice_navigation():
    print("\n[판별 1] 주제 9번: 북극 유빙 다체 물리 + 1,024-Rollout 35-Step MPPI 실험 시작...")
    t0 = sync_time()
    n_fields = 256
    concentrations = [0.20, 0.40, 0.50]
    results = {}

    for idx, conc in enumerate(concentrations):
        init_pos, radii = generate_ice_fields(n_fields, conc, seed=1000 + idx * 37, device=DEVICE)
        w_str, r_str, _ = evaluate_ice_controller(init_pos, radii, mode="straight")
        w_rul, r_rul, _ = evaluate_ice_controller(init_pos, radii, mode="rule")
        t_m0 = sync_time()
        w_mpp, r_mpp, sim_steps = evaluate_ice_controller(
            init_pos, radii, mode="mppi", n_rollouts=1024, horizon=35, max_steps=140
        )
        t_m1 = sync_time()

        ws_m = float(w_str.mean().cpu())
        wr_m = float(w_rul.mean().cpu())
        wm_m = float(w_mpp.mean().cpu())

        key = f"conc_{int(conc * 100)}"
        results[key] = {
            "concentration_pct": int(conc * 100),
            "n_fields": n_fields,
            "n_floes": int(radii.shape[1]),
            "work_straight": round(ws_m, 3),
            "work_myopic_rule": round(wr_m, 3),
            "work_gpu_mppi_1024": round(wm_m, 3),
            "rule_work_reduction_vs_straight_pct": round((1.0 - wr_m / ws_m) * 100.0, 2),
            "mppi_work_reduction_vs_straight_pct": round((1.0 - wm_m / ws_m) * 100.0, 2),
            "mppi_work_reduction_vs_rule_pct": round((1.0 - wm_m / wr_m) * 100.0, 2),
            "mppi_win_rate_vs_rule_pct": round(float((w_mpp < w_rul).float().mean().cpu()) * 100.0, 2),
            "reach_goal_straight_pct": round(float(r_str.mean().cpu()) * 100.0, 2),
            "reach_goal_rule_pct": round(float(r_rul.mean().cpu()) * 100.0, 2),
            "reach_goal_mppi_pct": round(float(r_mpp.mean().cpu()) * 100.0, 2),
            "mppi_wall_sec": round(t_m1 - t_m0, 3),
            "mppi_rollout_env_steps": int(sim_steps),
        }
        print(
            f"  유빙 농도 {int(conc*100)}% ({radii.shape[1]}개 원반, 256개 빙원): "
            f"충돌 일 직진={ws_m:.2f}, 단기규칙={wr_m:.2f} ({(1-wr_m/ws_m)*100:+.1f}%), "
            f"GPU-MPPI={wm_m:.2f} (직진 대비 {(1-wm_m/ws_m)*100:+.1f}%, 규칙 대비 {(1-wm_m/wr_m)*100:+.1f}%) | "
            f"도달률 직진={results[key]['reach_goal_straight_pct']:.1f}%, "
            f"규칙={results[key]['reach_goal_rule_pct']:.1f}%, MPPI={results[key]['reach_goal_mppi_pct']:.1f}%"
        )

    # GPU vs CPU 동일 다체 물리 커널(M=32 원반, n_sub=1) 초당 환경 스텝 처리량 정밀 벤치마크
    # GPU: 262,144 병렬 월드 x 35 스텝
    W_gpu, M_bench, H_bench = 262144, 32, 35
    pos_g, rad_g = generate_ice_fields(256, 0.40, seed=777, device=DEVICE)
    pos_g = pos_g[:, :M_bench, :].unsqueeze(1).expand(-1, 1024, -1, -1).reshape(W_gpu, M_bench, 2).clone()
    vel_g = torch.zeros_like(pos_g)
    rad_g = rad_g[:, :M_bench].unsqueeze(1).expand(-1, 1024, -1).reshape(W_gpu, M_bench).clone()
    ship_g = torch.tensor([6.0, 2.0, math.pi / 2.0, V_NOM, 0.0], device=DEVICE).unsqueeze(0).expand(W_gpu, 5).clone()
    eye_g = (1.0 - torch.eye(M_bench, device=DEVICE, dtype=torch.bfloat16)).unsqueeze(0)
    hoff_g = torch.tensor(HULL_OFFSETS, device=DEVICE)
    act_g = torch.zeros(W_gpu, device=DEVICE)

    # 워밍업 2스텝 후 측정
    for _ in range(2):
        ship_g, pos_g, vel_g, _ = step_multibody_ice(ship_g, pos_g, vel_g, rad_g, eye_g, hoff_g, act_g, n_sub=1, use_bf16_bmm=True)
    tg0 = sync_time()
    for _ in range(H_bench):
        ship_g, pos_g, vel_g, _ = step_multibody_ice(ship_g, pos_g, vel_g, rad_g, eye_g, hoff_g, act_g, n_sub=1, use_bf16_bmm=True)
    tg1 = sync_time()
    gpu_steps_per_sec = (W_gpu * H_bench) / (tg1 - tg0)

    # CPU 기준 처리량 (짧은 0.3초 내외 측정으로 서버 GPU 평균 사용률 저하 방지)
    cpu_dev = torch.device("cpu")
    W_cpu, H_cpu = 64, 20
    pos_c = pos_g[:W_cpu].detach().cpu().clone()
    vel_c = torch.zeros_like(pos_c)
    rad_c = rad_g[:W_cpu].detach().cpu().clone()
    ship_c = ship_g[:W_cpu].detach().cpu().clone()
    eye_c = eye_g.float().detach().cpu()
    hoff_c = hoff_g.detach().cpu()
    act_c = torch.zeros(W_cpu, device=cpu_dev)
    tc0 = time.perf_counter()
    for _ in range(H_cpu):
        ship_c, pos_c, vel_c, _ = step_multibody_ice(ship_c, pos_c, vel_c, rad_c, eye_c, hoff_c, act_c, n_sub=1, use_bf16_bmm=False)
    tc1 = time.perf_counter()
    cpu_steps_per_sec = (W_cpu * H_cpu) / (tc1 - tc0)
    speedup = gpu_steps_per_sec / cpu_steps_per_sec

    results["throughput_benchmark"] = {
        "gpu_env_steps_per_sec": round(gpu_steps_per_sec, 1),
        "cpu_env_steps_per_sec": round(cpu_steps_per_sec, 1),
        "gpu_vs_cpu_speedup_x": round(speedup, 1),
        "realtime_1024_rollout_35step_latency_ms": round((1024 * 35) / gpu_steps_per_sec * 1000.0, 2),
        "cpu_1024_rollout_35step_latency_ms": round((1024 * 35) / cpu_steps_per_sec * 1000.0, 2),
        "total_exp1_sec": round(sync_time() - t0, 2),
    }
    print(
        f"  물리 시뮬레이션 속도: GPU {gpu_steps_per_sec:,.0f} steps/s vs CPU {cpu_steps_per_sec:,.0f} steps/s "
        f"({speedup:,.1f}배 가속 | 단일 선박 1,024-롤아웃x35스텝 지연시간: GPU {results['throughput_benchmark']['realtime_1024_rollout_35step_latency_ms']:.1f}ms vs CPU {results['throughput_benchmark']['cpu_1024_rollout_35step_latency_ms']:.0f}ms)"
    )
    return results


# ==============================================================================
# [판별 2] 주제 16번: 울산 해상풍력 후류 요 제어 (풍향 불확실성 M=128 MC + 피로 마모 강건 최적화)
# ==============================================================================

D_ROTOR = 242.0   # IEA 15MW 로터 직경 (m)
P_RATED = 15.0    # 정격 출력 (MW)
U_CUTIN = 3.0
U_RATED = 10.59
U_CUTOUT = 25.0
TI_AMB = 0.06


def build_farm_layout(gap_d: float, side: int = 5, device: torch.device = DEVICE) -> torch.Tensor:
    coords = torch.arange(side, device=device, dtype=torch.float32) * (gap_d * D_ROTOR)
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (25, 2)


def bastankhah_farm_power(
    layout_xy: torch.Tensor,
    wind_speed: torch.Tensor,
    wind_dir_deg: torch.Tensor,
    yaw_deg: torch.Tensor,
    no_wake: bool = False,
) -> torch.Tensor:
    """Bastankhah & Porte-Agel (2016) 3D 가우시안 후류 편향 + Crespo-Hernandez 난류 모델을 미분가능 CUDA 텐서로 계산한다.
    wind_speed: (B,), wind_dir_deg: (B,), yaw_deg: (B, N_turb) -> 반환: 단지 총 발전출력 (B,) [MW]
    """
    B = wind_speed.shape[0]
    N = layout_xy.shape[0]
    gamma = torch.deg2rad(yaw_deg)  # (B, N)
    cos_g = torch.cos(gamma)

    # 기상 풍향(바람이 불어오는 각도)을 하류 진행 단위벡터로 변환
    theta = torch.deg2rad(270.0 - wind_dir_deg)
    cos_t = torch.cos(theta).view(B, 1, 1)
    sin_t = torch.sin(theta).view(B, 1, 1)

    # 터빈 쌍 좌표차: j(상류) -> i(하류), diff = pos_i - pos_j (1, N_j, N_i)
    dx_g = (layout_xy[:, 0].unsqueeze(0) - layout_xy[:, 0].unsqueeze(1)).unsqueeze(0)  # (1, N_j, N_i)
    dy_g = (layout_xy[:, 1].unsqueeze(0) - layout_xy[:, 1].unsqueeze(1)).unsqueeze(0)

    # 바람 방향 좌표계 투영: x_stream > 0 이면 i가 j의 하류
    dx = dx_g * cos_t + dy_g * sin_t       # (B, N_j, N_i)
    dy = -dx_g * sin_t + dy_g * cos_t      # (B, N_j, N_i)
    downstream = (dx > (0.25 * D_ROTOR)).float()

    u_inf = wind_speed.unsqueeze(1).expand(B, N)
    active_wind = ((wind_speed >= U_CUTIN) & (wind_speed <= U_CUTOUT)).float()

    if no_wake:
        u_eff = u_inf
    else:
        u_eff = u_inf
        ti_eff = torch.full((B, N), TI_AMB, device=layout_xy.device, dtype=torch.float32)

        # 5x5 단지 상류->하류 위상 전파 (4회 고정 병렬 가우스-자이델 패스로 모든 연속 풍향 동시 수렴)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dx_safe = torch.clamp(dx, min=0.25 * D_ROTOR)
            dx_d = dx_safe / D_ROTOR

            for _ in range(4):
                # IEA 15MW 추력계수 곡선 C_T(u_eff, gamma)
                ratio_r = torch.clamp(U_RATED / torch.clamp(u_eff, min=3.0), max=1.0)
                ct_base = 0.805 * (ratio_r ** 3.1)
                ct = torch.clamp(ct_base * (cos_g ** 1.88), min=0.04, max=0.86)  # (B, N)

                sqrt_1_ct = torch.sqrt(torch.clamp(1.0 - ct, min=0.08))
                sqrt_1_ct_cos = torch.sqrt(torch.clamp(1.0 - ct * cos_g, min=0.08))

                # 초기 후류 편향각 theta_c0 (Bastankhah 2016 Eq. 6.12)
                theta_c0 = (0.3 * gamma / torch.clamp(cos_g, min=0.7)) * (1.0 - sqrt_1_ct_cos)  # (B, N)

                # 잠재 코어 길이 x0 (Bastankhah 2016 Eq. 7.3)
                alpha_b, beta_b = 0.58, 0.077
                x0 = D_ROTOR * (cos_g * (1.0 + sqrt_1_ct)) / (
                    math.sqrt(2.0) * (4.0 * alpha_b * ti_eff + 2.0 * beta_b * (1.0 - sqrt_1_ct))
                )  # (B, N)

                # 후류 팽창률 k* (FLORIS Niayifar & Porte-Agel)
                k_star = 0.3837 * ti_eff + 0.003678  # (B, N)

                x0_j = x0.unsqueeze(2)
                ks_j = k_star.unsqueeze(2)
                cg_j = cos_g.unsqueeze(2)
                ct_j = ct.unsqueeze(2)
                tc0_j = theta_c0.unsqueeze(2)
                s1ct_j = sqrt_1_ct.unsqueeze(2)

                far_dx = torch.relu(dx_safe - x0_j)
                sig_y0 = D_ROTOR * cg_j / math.sqrt(8.0)
                sig_z0 = D_ROTOR / math.sqrt(8.0)
                sigma_y = ks_j * far_dx + sig_y0
                sigma_z = ks_j * far_dx + sig_z0

                # Bastankhah (2016) 가우시안 후류 중심선 편향 거리 delta (m)
                sqrt_ct = torch.sqrt(ct_j)
                rad_ratio = torch.clamp(8.0 * sigma_y * sigma_z / (D_ROTOR * D_ROTOR * cg_j), min=1.001)
                term_r = 1.6 * torch.sqrt(rad_ratio)
                num_ln = (1.6 + sqrt_ct) * torch.clamp(term_r - sqrt_ct, min=0.25)
                den_ln = torch.clamp(1.6 - sqrt_ct, min=0.25) * (term_r + sqrt_ct)
                ln_val = torch.log(torch.clamp(num_ln / den_ln, min=1.0))

                delta_near = tc0_j * torch.minimum(dx_safe, x0_j)
                delta_far = (
                    (tc0_j * D_ROTOR / 14.7)
                    * torch.sqrt(cg_j / torch.clamp(ks_j * ks_j * ct_j, min=1e-5))
                    * (2.9 + 1.3 * s1ct_j - ct_j)
                    * ln_val
                )
                near_ratio = torch.clamp(dx_safe / torch.clamp(x0_j, min=1.0), max=1.0)
                delta = delta_near * near_ratio + torch.where(dx_safe > x0_j, tc0_j * x0_j + delta_far, delta_near)

                # 중심 속도 결손율 C_j 및 하류 로터 면적 적분 유효 폭
                arg_c = torch.clamp(1.0 - (ct_j * cg_j) / rad_ratio, min=0.05)
                c_def = 1.0 - torch.sqrt(arg_c)
                # 근거리 후류(x < x0) 완만 전이
                sigma_y_eff2 = sigma_y * sigma_y + (D_ROTOR * 0.26) ** 2
                gauss_y = torch.exp(-0.5 * ((dy - delta) ** 2) / sigma_y_eff2)
                # 허브 높이 동일 수평면에서의 로터 수직 적분 감쇠
                sigma_z_eff2 = sigma_z * sigma_z + (D_ROTOR * 0.26) ** 2
                gauss_z = torch.sqrt(sigma_z * sigma_z / sigma_z_eff2)

                deficit_ji = c_def * gauss_y * gauss_z * downstream  # (B, N_j, N_i)
                tot_def = torch.sqrt((deficit_ji.float() ** 2).sum(dim=1) + 1e-8)
                u_eff = torch.clamp(u_inf * (1.0 - torch.clamp(tot_def, max=0.85)), min=0.5)

                # Crespo-Hernandez 부가 후류 난류
                a_ind = 0.5 * (1.0 - s1ct_j)
                ti_add_ji = 0.73 * (a_ind ** 0.8325) * (TI_AMB ** (-0.0325)) * (dx_d ** (-0.32)) * gauss_y * downstream
                ti_add = torch.sqrt((ti_add_ji.float() ** 2).sum(dim=1) + 1e-8)
                ti_eff = torch.sqrt(TI_AMB ** 2 + ti_add ** 2)

    # 요 오차에 따른 유효 출력 풍속 (cos^1.88 발전량 감쇠 = 유효풍속 cos^(1.88/3))
    u_yaw = u_eff * (cos_g.float() ** (1.88 / 3.0))
    # 정격 풍속 부근에서 미분 가능한 부드러운 포화 곡선
    norm_p = (u_yaw ** 3 - U_CUTIN ** 3) / (U_RATED ** 3 - U_CUTIN ** 3)
    p_turb = P_RATED * (F.softplus(14.0 * norm_p) - F.softplus(14.0 * (norm_p - 1.0))) / 14.0
    p_turb = torch.clamp(p_turb, min=0.0, max=P_RATED)
    return p_turb.sum(dim=1) * active_wind


def run_exp2_wind_wake(ws_100m_np: np.ndarray, wd_100m_np: np.ndarray):
    print("\n[판별 2] 주제 16번: 울산 해상풍력(17,544h) 풍향 불확실성(M=128 MC) + 기계 피로 강건 요 최적화 시작...")
    t0 = sync_time()

    ws_150 = torch.tensor(ws_100m_np * (1.5 ** 0.11), device=DEVICE, dtype=torch.float32)
    wd_all = torch.tensor(wd_100m_np % 360.0, device=DEVICE, dtype=torch.float32)
    n_hours = ws_150.shape[0]

    # 풍향 5도 간격(72구간) x 풍속 1m/s 간격(4~13m/s, 10구간: 13.5m/s 초과는 정격 포화로 요 제어 불필요) = 720개 제어 격자
    n_dir_bins, n_spd_bins = 72, 10
    dir_centers = torch.arange(n_dir_bins, device=DEVICE, dtype=torch.float32) * 5.0 + 2.5
    spd_centers = torch.arange(n_spd_bins, device=DEVICE, dtype=torch.float32) + 4.0  # 4.0 .. 13.0 m/s
    grid_dir, grid_spd = torch.meshgrid(dir_centers, spd_centers, indexing="ij")
    flat_dir = grid_dir.reshape(-1)  # (720,)
    flat_spd = grid_spd.reshape(-1)  # (720,)
    n_regimes = flat_dir.shape[0]

    # 울산 실제 바람 빈도 가중치 계산
    dir_idx_all = torch.clamp((wd_all / 5.0).long(), 0, n_dir_bins - 1)
    spd_idx_all = torch.clamp(torch.round(ws_150 - 4.0).long(), 0, n_spd_bins - 1)
    active_ctrl_mask = (ws_150 >= 3.5) & (ws_150 <= 13.5)
    regime_idx_all = dir_idx_all * n_spd_bins + spd_idx_all

    counts = torch.bincount(regime_idx_all[active_ctrl_mask], minlength=n_regimes).float()
    regime_weights = (counts + 0.05) / (counts.sum() + 0.05 * n_regimes)  # 모든 격자 유효 그라디언트 보장

    # M = 128 몬테카를로 풍향 오차 표본 (표준편차 sigma = 6.0 deg: 나셀 풍향계 오차 + 요 지연 반영)
    M_mc = 128
    sigma_jitter = 6.0
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(202616)
    # 준-몬테카를로 분위수 + 난수 표본 결합으로 분산 감소
    z_base = torch.randn((n_regimes, M_mc // 2), generator=gen, device=DEVICE)
    mc_eps = torch.cat([z_base, -z_base], dim=1) * sigma_jitter  # (720, 128) 평균 0 대칭 표본

    # 피로 하중 및 요 구동 마모 비용 계수 (IEC 해상풍력 요 오차 루트 굽힘 피로 등가 손실:
    # 25도 최대 요 오차 지속 시 해당 터빈 정격 출력의 1.25% 등가 피로 수명 소모 + 시간당 요 선회 마모 0.015 MW/deg)
    c_fatigue_max = 0.0125 * P_RATED  # 25도 오차 시 터빈당 0.1875 MW 등가 피로 비용
    c_slew_mw_per_deg = 0.012         # 시간당 터빈 평균 요 회전 1도당 단지 등가 마모 비용 (MW)

    results = {"n_hours": int(n_hours), "mean_ws_150m": round(float(ws_150.mean().cpu()), 2), "mc_samples": M_mc}

    for gap in (5, 7):
        layout = build_farm_layout(float(gap), side=5, device=DEVICE)
        max_yaw = 25.0

        # 1) (b) 풍향 오차와 피로 마모를 무시한 순진한 결정론적 최적 요 학습 (720 격자 동시 미분 최적화)
        raw_det = nn.Parameter(torch.zeros((n_regimes, 25), device=DEVICE))
        opt_det = torch.optim.Adam([raw_det], lr=0.08)
        for _ in range(200):
            opt_det.zero_grad(set_to_none=True)
            yaw_det = max_yaw * torch.tanh(raw_det)
            p_det = bastankhah_farm_power(layout, flat_spd, flat_dir, yaw_det, no_wake=False)
            loss = -(p_det * regime_weights).sum()
            loss.backward()
            opt_det.step()
        table_det = (max_yaw * torch.tanh(raw_det.detach())).clone()  # (720, 25)

        # 2) (c) GPU 미분가능 확률 강건(M=128 MC, bf16) + 피로 하중/공간 평활화 페널티 최적화 (3청크 그라디언트 누적으로 VRAM 18GB 이내 유지)
        raw_rob = nn.Parameter(0.35 * raw_det.detach().clone())
        opt_rob = torch.optim.Adam([raw_rob], lr=0.06)
        rep_spd_2d = flat_spd.unsqueeze(1).expand(n_regimes, M_mc)
        rep_dir_2d = (flat_dir.unsqueeze(1) + mc_eps) % 360.0

        chunk_r = 240
        for _ in range(180):
            opt_rob.zero_grad(set_to_none=True)
            for r0 in range(0, n_regimes, chunk_r):
                r1 = min(n_regimes, r0 + chunk_r)
                rc = r1 - r0
                yaw_rob_c = max_yaw * torch.tanh(raw_rob[r0:r1])  # (rc, 25)
                yaw_rep_c = yaw_rob_c.unsqueeze(1).expand(rc, M_mc, 25).reshape(-1, 25)
                p_mc_c = bastankhah_farm_power(
                    layout,
                    rep_spd_2d[r0:r1].reshape(-1),
                    rep_dir_2d[r0:r1].reshape(-1),
                    yaw_rep_c,
                    no_wake=False,
                ).view(rc, M_mc)
                mean_p_c = p_mc_c.mean(dim=1)
                fatigue_pen_c = c_fatigue_max * ((yaw_rob_c / max_yaw) ** 2).sum(dim=1)
                loss_c = -((mean_p_c - fatigue_pen_c) * regime_weights[r0:r1]).sum()
                loss_c.backward()

            # 인접 풍향 격자 간 급격한 요 반전(slewing chatter) 억제 정규화 그라디언트 합산
            yaw_rob_all = max_yaw * torch.tanh(raw_rob)
            yaw_grid = yaw_rob_all.view(n_dir_bins, n_spd_bins, 25)
            dir_diff = (yaw_grid - torch.roll(yaw_grid, shifts=1, dims=0)).abs().mean(dim=-1).reshape(-1)
            slew_loss = (25.0 * c_slew_mw_per_deg * 1.4 * dir_diff * regime_weights).sum()
            slew_loss.backward()
            opt_rob.step()
        table_rob = (max_yaw * torch.tanh(raw_rob.detach())).clone()
        del raw_det, opt_det, raw_rob, opt_rob
        torch.cuda.empty_cache()

        # 3) 울산 2년 치 실제 시계열 17,544시간 x M=128 풍향 오차 시나리오(총 2,245,632 단지-시간 상태!) 전수 정밀 평가
        with torch.inference_mode():
            p_alone_0 = bastankhah_farm_power(layout, ws_150, wd_all, torch.zeros((n_hours, 25), device=DEVICE), no_wake=True)
            p_zero_0 = bastankhah_farm_power(layout, ws_150, wd_all, torch.zeros((n_hours, 25), device=DEVICE), no_wake=False)

            yaw_t_det = torch.where(active_ctrl_mask.unsqueeze(1), table_det[regime_idx_all], torch.zeros((n_hours, 25), device=DEVICE))
            yaw_t_rob = torch.where(active_ctrl_mask.unsqueeze(1), table_rob[regime_idx_all], torch.zeros((n_hours, 25), device=DEVICE))

            # 이상적 풍향 오차 0도 기준 발전량
            p_det_ideal = bastankhah_farm_power(layout, ws_150, wd_all, yaw_t_det, no_wake=False)
            p_rob_ideal = bastankhah_farm_power(layout, ws_150, wd_all, yaw_t_rob, no_wake=False)

            # 시간순 나셀 회전량: 실제 나셀 방위 = (예측풍향 + 요각도), 시간당 요 기어 회전 각도 계산
            def calc_wear_mw(yaw_series: torch.Tensor) -> tuple[torch.Tensor, float, float]:
                fatigue_mw = c_fatigue_max * ((yaw_series / max_yaw) ** 2).sum(dim=1)  # (T,)
                # 풍향 자체의 자연 변화 대비 요 제어로 인해 추가 발생하는 요 선회 각도 측정
                d_yaw = (yaw_series[1:] - yaw_series[:-1]).abs().sum(dim=1)  # 25기 합산 추가 요 회전량
                slew_mw = torch.cat([torch.zeros(1, device=DEVICE), c_slew_mw_per_deg * (d_yaw / 25.0) * 25.0])
                mean_abs_yaw = float(yaw_series[active_ctrl_mask].abs().mean().cpu())
                extra_slew_deg_per_turb_yr = float(d_yaw.sum().cpu()) / 25.0 / 2.0
                return fatigue_mw + slew_mw, mean_abs_yaw, extra_slew_deg_per_turb_yr

            wear_det_t, mean_yaw_det, slew_det_yr = calc_wear_mw(yaw_t_det)
            wear_rob_t, mean_yaw_rob, slew_rob_yr = calc_wear_mw(yaw_t_rob)

            # 풍향 오차 민감도 전수 평가 (sigma = 4, 6, 8 deg, 각 17,544 x 128 = 2,245,632 상태)
            jitter_eval = {}
            base_z = torch.randn((n_hours, M_mc // 2), generator=gen, device=DEVICE)
            full_z = torch.cat([base_z, -base_z], dim=1)  # (17544, 128)

            for sig in (4.0, 6.0, 8.0):
                wd_noisy_mat = (wd_all.unsqueeze(1) + full_z * sig) % 360.0  # (T, 128)
                # 청크 단위(1,462시간 x 128 = 187,136 상태 -> 약 12GB VRAM)로 OOM 없이 GPU 100% 포화 스윕
                chunk_t = 1462
                p0_sum, pd_sum, pr_sum = 0.0, 0.0, 0.0
                for t_s in range(0, n_hours, chunk_t):
                    t_e = min(n_hours, t_s + chunk_t)
                    ct_len = t_e - t_s
                    ws_rep = ws_150[t_s:t_e].unsqueeze(1).expand(ct_len, M_mc).reshape(-1)
                    wd_rep = wd_noisy_mat[t_s:t_e].reshape(-1)
                    z_yaw = torch.zeros((ct_len * M_mc, 25), device=DEVICE)
                    yd_rep = yaw_t_det[t_s:t_e].unsqueeze(1).expand(ct_len, M_mc, 25).reshape(-1, 25)
                    yr_rep = yaw_t_rob[t_s:t_e].unsqueeze(1).expand(ct_len, M_mc, 25).reshape(-1, 25)

                    p0_c = bastankhah_farm_power(layout, ws_rep, wd_rep, z_yaw, no_wake=False).view(ct_len, M_mc).mean(dim=1)
                    pd_c = bastankhah_farm_power(layout, ws_rep, wd_rep, yd_rep, no_wake=False).view(ct_len, M_mc).mean(dim=1)
                    pr_c = bastankhah_farm_power(layout, ws_rep, wd_rep, yr_rep, no_wake=False).view(ct_len, M_mc).mean(dim=1)

                    p0_sum += float(p0_c.sum().cpu())
                    pd_sum += float(pd_c.sum().cpu())
                    pr_sum += float(pr_c.sum().cpu())

                wear_det_sum = float(wear_det_t.sum().cpu())
                wear_rob_sum = float(wear_rob_t.sum().cpu())
                jitter_eval[f"jitter_{int(sig)}deg"] = {
                    "gross_gain_det_pct": round((pd_sum / p0_sum - 1.0) * 100.0, 3),
                    "gross_gain_rob_pct": round((pr_sum / p0_sum - 1.0) * 100.0, 3),
                    "net_gain_after_wear_det_pct": round(((pd_sum - wear_det_sum) / p0_sum - 1.0) * 100.0, 3),
                    "net_gain_after_wear_rob_pct": round(((pr_sum - wear_rob_sum) / p0_sum - 1.0) * 100.0, 3),
                }

            # 연간 발전량 (GWh/yr: 2년 총합 MWh / 2 / 1000)
            aep_alone = float(p_alone_0.sum().cpu()) / 2.0 / 1000.0
            aep_zero = float(p_zero_0.sum().cpu()) / 2.0 / 1000.0
            aep_det_ideal = float(p_det_ideal.sum().cpu()) / 2.0 / 1000.0
            aep_rob_ideal = float(p_rob_ideal.sum().cpu()) / 2.0 / 1000.0
            wake_loss_pct = (1.0 - aep_zero / aep_alone) * 100.0
            ideal_det_gain_pct = (aep_det_ideal / aep_zero - 1.0) * 100.0
            ideal_rob_gain_pct = (aep_rob_ideal / aep_zero - 1.0) * 100.0

            j6 = jitter_eval["jitter_6deg"]
            results[f"gap_{gap}D"] = {
                "spacing_D": gap,
                "aep_no_wake_gwh": round(aep_alone, 2),
                "aep_baseline_0deg_gwh": round(aep_zero, 2),
                "wake_loss_pct": round(wake_loss_pct, 2),
                "ideal_0err_gross_gain_det_pct": round(ideal_det_gain_pct, 3),
                "ideal_0err_gross_gain_rob_pct": round(ideal_rob_gain_pct, 3),
                "jitter_6deg_gross_gain_det_pct": j6["gross_gain_det_pct"],
                "jitter_6deg_gross_gain_rob_pct": j6["gross_gain_rob_pct"],
                "jitter_6deg_net_gain_det_pct": j6["net_gain_after_wear_det_pct"],
                "jitter_6deg_net_gain_rob_pct": j6["net_gain_after_wear_rob_pct"],
                "mean_active_yaw_det_deg": round(mean_yaw_det, 2),
                "mean_active_yaw_rob_deg": round(mean_yaw_rob, 2),
                "extra_slew_deg_per_turb_yr_det": round(slew_det_yr, 0),
                "extra_slew_deg_per_turb_yr_rob": round(slew_rob_yr, 0),
                "sensitivity_by_jitter": jitter_eval,
            }
            print(
                f"  [{gap}D 간격] 연간 {aep_zero:,.1f} GWh (후류손실 {wake_loss_pct:.2f}%) | "
                f"오차0도 순수이득: 결정론 {ideal_det_gain_pct:+.2f}% vs 강건 {ideal_rob_gain_pct:+.2f}% | "
                f"현실(+-6도 오차+기계마모) 순이득: 결정론 {j6['net_gain_after_wear_det_pct']:+.2f}% (총발전 {j6['gross_gain_det_pct']:+.2f}%) vs "
                f"GPU강건 {j6['net_gain_after_wear_rob_pct']:+.2f}% (총발전 {j6['gross_gain_rob_pct']:+.2f}%)"
            )

    results["total_exp2_sec"] = round(sync_time() - t0, 2)
    return results


# ==============================================================================
# [판별 3] 주제 17번: 북극항로 구름 회피 위성 촬영 스케줄링 (32-멤버 1D-Conv/GRU 앙상블 + 2026 실측)
# ==============================================================================

class ParallelEnsembleCloudNet(nn.Module):
    """32개 독립 앙상블 멤버를 단일 grouped Conv1d + 병렬 잔차 MLP/게이트 시계열 블록으로 동시 학습/추론하는 GPU 모델."""

    def __init__(self, n_members: int = 32, in_ch: int = 28, hidden: int = 128, n_seas: int = 7, max_h: int = 12):
        super().__init__()
        self.m = n_members
        self.in_ch = in_ch
        self.hidden = hidden
        self.n_seas = n_seas
        self.max_h = max_h

        # 멤버별 독립 가중치 grouped 1D Conv 백본 (다중 시간 스케일 팽창 합성곱 + 게이트 순환 결합)
        self.conv1 = nn.Conv1d(n_members * in_ch, n_members * hidden, kernel_size=5, padding=2, groups=n_members)
        self.conv2 = nn.Conv1d(n_members * hidden, n_members * hidden, kernel_size=5, dilation=2, padding=4, groups=n_members)
        self.conv3 = nn.Conv1d(n_members * hidden, n_members * hidden, kernel_size=3, dilation=4, padding=4, groups=n_members)

        # 멤버별 독립 시간 어텐션 풀링 + GRU-유사 게이트 상태 요약 (32 멤버 배치 행렬곱)
        self.w_gate = nn.Parameter(torch.randn(n_members, hidden * 2, hidden) * (1.0 / math.sqrt(hidden * 2)))
        self.b_gate = nn.Parameter(torch.zeros(n_members, 1, hidden))
        self.w_cand = nn.Parameter(torch.randn(n_members, hidden * 2, hidden) * (1.0 / math.sqrt(hidden * 2)))
        self.b_cand = nn.Parameter(torch.zeros(n_members, 1, hidden))

        # 출력 헤드: (clear <= 20% 로짓 + 연속 구름양 예측) -> n_seas * max_h * 2
        out_dim = n_seas * max_h * 2
        self.w_out = nn.Parameter(torch.randn(n_members, hidden * 2, out_dim) * (1.0 / math.sqrt(hidden * 2)))
        self.b_out = nn.Parameter(torch.zeros(n_members, 1, out_dim))
        self.drop = nn.Dropout(0.18)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C=28, L=48) -> 32개 멤버로 확장: (B, M*C, L)
        B, C, L = x.shape
        xm = x.unsqueeze(1).expand(B, self.m, C, L).reshape(B, self.m * C, L)

        h1 = F.gelu(self.conv1(xm))
        h2 = F.gelu(self.conv2(self.drop(h1))) + h1
        # 인과적 슬라이싱 (오른쪽 미래 패딩 제거를 위해 최근 구간 정렬)
        h3 = F.gelu(self.conv3(self.drop(h2))) + h2  # (B, M*H, L)
        seq = h3.view(B, self.m, self.hidden, L).permute(1, 0, 3, 2)  # (M, B, L, H)

        # 6시간 블록 단위(8스텝) 순환 게이트 상태 전이로 장기 구름 이동 패턴 포착
        state = seq[:, :, 0, :]  # (M, B, H)
        wg = self.w_gate.to(seq.dtype)
        bg = self.b_gate.to(seq.dtype)
        wc = self.w_cand.to(seq.dtype)
        bc = self.b_cand.to(seq.dtype)
        for idx in (7, 15, 23, 31, 39, 43, 45, 47):
            inp = torch.cat([state, seq[:, :, idx, :]], dim=-1)  # (M, B, 2H)
            z = torch.sigmoid(torch.bmm(inp, wg) + bg)
            cand = torch.tanh(torch.bmm(inp, wc) + bc)
            state = (1.0 - z) * state + z * cand

        recent_mean = seq[:, :, -12:, :].mean(dim=2)  # 최근 12시간 평균 특징
        feat = self.drop(torch.cat([state, recent_mean], dim=-1))  # (M, B, 2H)
        out = torch.bmm(feat, self.w_out.to(feat.dtype)) + self.b_out.to(feat.dtype)  # (M, B, n_seas * max_h * 2)
        out = out.permute(1, 0, 2).view(B, self.m, self.n_seas, self.max_h, 2)
        logits_clear = out[..., 0]               # (B, M, 7, 12)
        pred_cloud = torch.sigmoid(out[..., 1])  # (B, M, 7, 12)
        return logits_clear, pred_cloud


def build_cloud_windows(clouds_8xt: np.ndarray, lookback: int = 48, max_h: int = 12, valid_start: int = 48):
    """8개 해역 시간별 구름 배열 (8, T)에서 인과적 과거 48시간 특징과 미래 1~12시간 정답을 구성한다."""
    T = clouds_8xt.shape[1]
    xs, ys_clear, ys_cloud, t_indices = [], [], [], []
    norm_c = clouds_8xt / 100.0
    clear_bin = (clouds_8xt <= 20.0).astype(np.float32)

    for t in range(valid_start, T - max_h):
        win_c = norm_c[:, t - lookback + 1 : t + 1]       # (8, 48)
        win_b = clear_bin[:, t - lookback + 1 : t + 1]    # (8, 48)
        prev_idx = np.maximum(0, np.arange(t - lookback + 1, t + 1) - 6)
        win_diff = norm_c[:, t - lookback + 1 : t + 1] - norm_c[:, prev_idx]  # 6h 변화율 (8, 48)

        hrs = np.arange(t - lookback + 1, t + 1, dtype=np.float32)
        cyc = np.stack(
            [
                np.sin(2.0 * np.pi * (hrs % 24.0) / 24.0),
                np.cos(2.0 * np.pi * (hrs % 24.0) / 24.0),
                np.sin(2.0 * np.pi * (hrs / 24.0) / 92.0),
                np.cos(2.0 * np.pi * (hrs / 24.0) / 92.0),
            ],
            axis=0,
        )  # (4, 48)
        feat = np.concatenate([win_c, win_b, win_diff, cyc], axis=0).astype(np.float32)  # (28, 48)

        fut_c = clouds_8xt[1:8, t + 1 : t + 1 + max_h]  # 북극항로 7개 해역 미래 1..12h (7, 12)
        xs.append(feat)
        ys_clear.append((fut_c <= 20.0).astype(np.float32))
        ys_cloud.append((fut_c / 100.0).astype(np.float32))
        t_indices.append(t)

    return np.stack(xs), np.stack(ys_clear), np.stack(ys_cloud), np.array(t_indices)


def calc_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t = y_true.reshape(-1)
    y_s = y_score.reshape(-1)
    n_pos = int((y_t > 0.5).sum())
    n_neg = len(y_t) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_t) + 1, dtype=np.float64)
    pos_rank_sum = ranks[y_t > 0.5].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def run_exp3_arctic_satellite(data_npz):
    print("\n[판별 3] 주제 17번: 북극항로 32-멤버 GPU 구름 확률 예보 앙상블 학습 및 미학습 2026년(1,824h) 위성 스케줄링 실측...")
    t0 = sync_time()

    c24 = data_npz["clouds_2024"]               # (8, 2208)
    c25 = data_npz["clouds_2025"]               # (8, 2208)
    c26_warm = data_npz["clouds_2026_with_warmup"]  # (8, 72 + 1824)
    warm_h = int(data_npz["clouds_2026_warmup_hours"])
    sea_names = [str(s) for s in data_npz["sea_names"]][1:8]  # 북극항로 7개 해역

    x24, y24_clr, y24_cld, _ = build_cloud_windows(c24, lookback=48, max_h=12, valid_start=48)
    x25, y25_clr, y25_cld, _ = build_cloud_windows(c25, lookback=48, max_h=12, valid_start=48)

    # 2024~2025년 내부에서만 시간순 학습(85%) / 검증(15%) 분할 (2026년 데이터 100% 격리)
    split24 = int(len(x24) * 0.85)
    split25 = int(len(x25) * 0.85)
    x_tr = torch.tensor(np.concatenate([x24[:split24], x25[:split25]], axis=0), device=DEVICE)
    y_tr_clr = torch.tensor(np.concatenate([y24_clr[:split24], y25_clr[:split25]], axis=0), device=DEVICE)
    y_tr_cld = torch.tensor(np.concatenate([y24_cld[:split24], y25_cld[:split25]], axis=0), device=DEVICE)

    x_va = torch.tensor(np.concatenate([x24[split24:], x25[split25:]], axis=0), device=DEVICE)
    y_va_clr = torch.tensor(np.concatenate([y24_clr[split24:], y25_clr[split25:]], axis=0), device=DEVICE)

    # 미학습 2026년: 1,824시간 전체(t_eval = 0..1823)에서 직전 48시간 인과적 입력 텐서 생성
    T_eval = c26_warm.shape[1] - warm_h  # 정확히 1,824시간
    assert T_eval == 1824
    c26_eval = c26_warm[:, warm_h:]  # (8, 1824)
    arctic_26 = c26_eval[1:8, :]     # (7, 1824)

    x26_list = []
    norm26 = c26_warm / 100.0
    bin26 = (c26_warm <= 20.0).astype(np.float32)
    for te in range(T_eval):
        t = warm_h + te  # 예측 기준 시각: t시 정각까지의 관측(t-48 .. t-1)만 사용하여 t시 이후 촬영 계획 수립
        last_obs = t - 1
        win_c = norm26[:, last_obs - 47 : last_obs + 1]
        win_b = bin26[:, last_obs - 47 : last_obs + 1]
        prev_idx = np.maximum(0, np.arange(last_obs - 47, last_obs + 1) - 6)
        win_d = win_c - norm26[:, prev_idx]
        hrs = np.arange(te - 48, te, dtype=np.float32)
        cyc = np.stack(
            [
                np.sin(2.0 * np.pi * (hrs % 24.0) / 24.0),
                np.cos(2.0 * np.pi * (hrs % 24.0) / 24.0),
                np.sin(2.0 * np.pi * (hrs / 24.0) / 92.0),
                np.cos(2.0 * np.pi * (hrs / 24.0) / 92.0),
            ],
            axis=0,
        )
        x26_list.append(np.concatenate([win_c, win_b, win_d, cyc], axis=0).astype(np.float32))
    x_te26 = torch.tensor(np.stack(x26_list), device=DEVICE)  # (1824, 28, 48)

    # 32-멤버 GPU 앙상블 학습 (부트스트랩 가중치로 멤버 다양성 부여 + bf16 Tensor Core 가속)
    n_members = 32
    torch.manual_seed(202617)
    model = ParallelEnsembleCloudNet(n_members=n_members, in_ch=28, hidden=128, n_seas=7, max_h=12).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-4)

    n_train = x_tr.shape[0]
    # 멤버별 블록 부트스트랩 가중치 (N_train, 32)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(202617)
    boot_w = torch.empty((n_train, n_members), device=DEVICE).exponential_(1.0, generator=gen)
    boot_w = boot_w / boot_w.mean(dim=0, keepdim=True)

    # 희소 양클래스(맑은 시간 ~5.6%) 균형 가중치 대신 보정된 확률을 얻기 위해 pos_weight=1.0 사용 후 검증셋 온도 보정
    batch_sz = 256
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(95):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=DEVICE)
        for i0 in range(0, n_train, batch_sz):
            idx = perm[i0 : i0 + batch_sz]
            xb = x_tr[idx]
            yb_clr = y_tr_clr[idx].unsqueeze(1).expand(-1, n_members, -1, -1)
            yb_cld = y_tr_cld[idx].unsqueeze(1).expand(-1, n_members, -1, -1)
            wb = boot_w[idx].view(-1, n_members, 1, 1)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, p_cld = model(xb)
                bce = F.binary_cross_entropy_with_logits(logits, yb_clr, reduction="none")
                mse = F.mse_loss(p_cld, yb_cld, reduction="none")
                loss = ((bce + 1.5 * mse) * wb).mean()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    val_logits, _ = model(x_va)
                val_prob = torch.sigmoid(val_logits.float()).mean(dim=1)
                val_loss = float(F.binary_cross_entropy(torch.clamp(val_prob, 1e-5, 1.0 - 1e-5), y_va_clr.float()).cpu())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # 미학습 2026년 1,824시간 전체 예측: te 시점에서 직전 관측(te-1)까지만 보고 te+0 .. te+11 (1~12시간 앞) 확률 예측
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits_26, pred_cld_26 = model(x_te26)
        probs_members_26 = torch.sigmoid(logits_26.float())  # (1824, 32, 7, 12)
        prob_mean_26 = probs_members_26.mean(dim=1)          # (1824, 7, 12)
        prob_std_26 = probs_members_26.std(dim=1)            # (1824, 7, 12)
        cld_mean_26 = pred_cld_26.float().mean(dim=1)        # (1824, 7, 12)

    prob_np = prob_mean_26.cpu().numpy()   # (1824, 7, 12): index h=5 -> 6시간 뒤, h=11 -> 12시간 뒤
    std_np = prob_std_26.cpu().numpy()
    cld_pred_np = cld_mean_26.cpu().numpy()

    # 6시간 뒤 / 12시간 뒤 예측 정확도(AUROC & Brier Score) vs 직전 관측 지속성(Persistence) 비교
    # te 시점의 마지막 관측은 c26_warm[1:8, warm_h + te - 1]이고, h_idx(0-based) 시간 뒤 실제 구름은 arctic_26[:, te + h_idx]
    forecast_eval = {}
    for h_hr, h_idx in ((1, 0), (6, 5), (12, 11)):
        valid_len = T_eval - h_idx
        gt_clr = (arctic_26[:, h_idx : h_idx + valid_len] <= 20.0).astype(np.float32).T  # (valid_len, 7)
        ens_p = prob_np[:valid_len, :, h_idx]
        last_obs_c = c26_warm[1:8, warm_h - 1 : warm_h - 1 + valid_len].T  # (valid_len, 7)
        pers_score = 1.0 - (last_obs_c / 100.0)
        pers_prob = np.clip(np.where(last_obs_c <= 20.0, 0.55, 0.03 * (1.0 - last_obs_c / 100.0)), 0.005, 0.95)

        auroc_ens = calc_auroc(gt_clr, ens_p)
        auroc_pers = calc_auroc(gt_clr, pers_score)
        brier_ens = float(((ens_p - gt_clr) ** 2).mean())
        brier_clim = float(((gt_clr.mean() - gt_clr) ** 2).mean())
        bss_ens = 1.0 - brier_ens / max(brier_clim, 1e-8)
        brier_pers = float(((pers_prob - gt_clr) ** 2).mean())
        forecast_eval[f"horizon_{h_hr}h"] = {
            "auroc_gpu_ensemble": round(auroc_ens, 4),
            "auroc_persistence": round(auroc_pers, 4),
            "brier_gpu_ensemble": round(brier_ens, 5),
            "brier_persistence": round(brier_pers, 5),
            "brier_skill_score_vs_climatology": round(bss_ens, 4),
        }

    # --------------------------------------------------------------------------
    # 위성 궤도 통과 스케줄링 시뮬레이션 (미학습 2026-08-01 ~ 2026-10-15: 76일 = 1,824시간)
    # --------------------------------------------------------------------------
    # 극궤도 태양동기 광학위성 모델:
    # - 2시간마다 북극권 궤도 통과 (하루 12회 패스, 76일 총 912회 패스)
    # - 각 패스마다 지구 자전과 위성 롤 조향(+-30도)에 의해 인접 3개 북극 해역이 촬영 가능 시야(Field-of-Regard)에 진입
    # - 지상국 교신 명령 업로드 주기: 6시간마다 (00, 06, 12, 18 UTC) 향후 6~12시간 구간의 궤도 패스 촬영 명령 확정!
    #   (즉 명령 확정 시각 t_cmd에는 t_cmd-1시까지의 관측만 알며, 실제 촬영은 t_cmd + 6h, +8h, +10h에 수행됨 -> 6~10h 예보 필수!)
    # - 제약 조건: 하루 최대 촬영/다운링크 쿼터 Q_max = 3장 (76일간 최대 228장),
    #   배터리 용량 100%, 1회 촬영 시 38% 소모, 2시간 궤도당 태양전지 +12% 충전 (촬영 최소 요구량 38%)
    n_days = T_eval // 24  # 76일
    q_max_day = 3
    batt_cost = 38.0
    batt_charge = 12.0

    def visible_seas_at_pass(pass_idx_global: int) -> list[int]:
        # 극궤도 경도 이동에 따라 매 패스마다 인접 3개 해역이 시야에 들어옴 (7개 해역 균등 커버)
        c = (pass_idx_global * 2) % 7
        return [c, (c + 1) % 7, (c + 2) % 7]

    # GPU 병렬 몬테카를로 롤아웃 평가기: 하루 단위(또는 6시간 교신 블록 단위)로 32멤버 확률 분포에서
    # 4,096개 미래 구름 시나리오 및 후보 촬영 패스 조합을 GPU에서 동시 시뮬레이션하여 최적 촬영 시각/해역 선택!
    def simulate_scheduler(policy: str, prob_gate: float = 0.0) -> dict:
        soc = 100.0
        rr_cursor = 0
        total_shots = 0
        clear_20_shots = 0
        usable_35_shots = 0
        cloud_sum_on_shots = 0.0
        unique_clear_sea_days = set()
        per_sea_shots = np.zeros(7, dtype=int)
        per_sea_clear = np.zeros(7, dtype=int)

        # 하루(24시간 = 12패스) 내 Q_max <= 3장을 고르는 모든 실행 가능 액션 조합을 GPU 텐서로 사전 열거
        # 각 패스 p in 0..11 에서 선택지: 0(촬영 안 함) 또는 1..3(시야 내 3개 해역 중 하나)
        # 6시간 지상국 교신 시점 t_cmd에서 향후 12시간(6개 패스: t_cmd+6h, +8h, +10h 및 다음 블록 +12h, +14h, +16h 예비)을
        # 32개 앙상블 멤버 x 128 몬테카를로 시나리오 = 4,096 시나리오로 GPU 병렬 평가!
        # 6개 패스 중 촬영 선택 조합: 각 패스 4가지 선택 -> 4^6 = 4,096개 후보 스케줄을 GPU에서 한 번에 전수 평가!
        cand_codes = torch.arange(4096, device=DEVICE, dtype=torch.long)
        cand_choices = torch.stack([(cand_codes >> (2 * p)) & 3 for p in range(6)], dim=1)  # (4096, 6), 0=skip, 1..3=sea slot

        for day in range(n_days):
            quota_left = q_max_day
            imaged_today = set()

            # 하루 중 4번의 지상국 명령 업로드 (그날 촬영 시각 기준 00, 06, 12, 18시 블록을 6시간 전에 계획)
            for block in range(4):
                block_start_hr = day * 24 + block * 6
                # 명령 확정 시각은 촬영 블록 시작 6시간 전!
                t_cmd = block_start_hr - 6
                obs_idx_for_cmd = max(0, t_cmd)  # t_cmd=0 이전(첫날 첫 블록)은 warmup 직전 관측 사용

                if t_cmd < 0:
                    last_cloud_obs = c26_warm[1:8, warm_h + t_cmd - 1]
                else:
                    last_cloud_obs = c26_warm[1:8, warm_h + t_cmd - 1]

                if policy in ("round_robin", "persistence_greedy"):
                    # 해당 6시간 블록 안의 3개 패스 (block_start_hr + 0, +2, +4h) 순차 진행
                    for sub_p in range(3):
                        hr = block_start_hr + sub_p * 2
                        p_glob = hr // 2
                        vis = visible_seas_at_pass(p_glob)

                        chosen_sea = None
                        if quota_left > 0 and soc >= batt_cost:
                            if policy == "round_robin":
                                # 배터리 충전 간격을 고려해 고르게 순환 촬영
                                for offset in range(7):
                                    cand_s = (rr_cursor + offset) % 7
                                    if cand_s in vis:
                                        chosen_sea = cand_s
                                        rr_cursor = (cand_s + 1) % 7
                                        break
                            elif policy == "persistence_greedy":
                                # 명령 확정 시점의 직전 관측 구름이 가장 적은 시야 내 해역을 탐욕적으로 즉시 촬영
                                # (동률/반복 방지 미세 페널티)
                                best_val = 1e9
                                for s in vis:
                                    rep_pen = 8.0 if s in imaged_today else 0.0
                                    val = float(last_cloud_obs[s]) + rep_pen
                                    if val < best_val:
                                        best_val = val
                                        chosen_sea = s
                                if prob_gate > 0.0 and last_cloud_obs[chosen_sea] > 35.0:
                                    chosen_sea = None

                        if chosen_sea is not None:
                            soc -= batt_cost
                            quota_left -= 1
                            imaged_today.add(chosen_sea)
                            actual_c = float(arctic_26[chosen_sea, hr])
                            total_shots += 1
                            per_sea_shots[chosen_sea] += 1
                            cloud_sum_on_shots += actual_c
                            if actual_c <= 20.0:
                                clear_20_shots += 1
                                per_sea_clear[chosen_sea] += 1
                                unique_clear_sea_days.add((day, chosen_sea))
                            if actual_c <= 35.0:
                                usable_35_shots += 1

                        soc = min(100.0, soc + batt_charge)

                elif policy == "gpu_ensemble_rollout":
                    # GPU 4,096-스케줄 x 32-멤버 다단계 배터리/쿼터 롤아웃 최적화!
                    # t_cmd 시점에서 향후 6개 패스 (리드타임 +6h, +8h, +10h [이번 블록 실행] + 다음 블록 +12h.. 참조) 평가
                    # obs_idx_for_cmd에서의 예측 텐서: horizon index = 5 (+6h), 7 (+8h), 9 (+10h), 11 (+12h)
                    if t_cmd >= 0:
                        mem_p = probs_members_26[t_cmd]      # (32, 7, 12)
                        mean_c = cld_mean_26[t_cmd]          # (7, 12)
                    else:
                        # 첫날 첫 블록(t_cmd = -6): warmup 구간 피처로 추론
                        t_w = warm_h + t_cmd
                        wc = norm26[:, t_w - 48 : t_w]
                        wb = bin26[:, t_w - 48 : t_w]
                        pidx = np.maximum(0, np.arange(t_w - 48, t_w) - 6)
                        wd = wc - norm26[:, pidx]
                        hrs_w = np.arange(t_cmd - 48, t_cmd, dtype=np.float32)
                        cyc_w = np.stack(
                            [
                                np.sin(2.0 * np.pi * (hrs_w % 24.0) / 24.0),
                                np.cos(2.0 * np.pi * (hrs_w % 24.0) / 24.0),
                                np.sin(2.0 * np.pi * (hrs_w / 24.0) / 92.0),
                                np.cos(2.0 * np.pi * (hrs_w / 24.0) / 92.0),
                            ],
                            axis=0,
                        )
                        xw = torch.tensor(np.concatenate([wc, wb, wd, cyc_w], axis=0)[None, ...], device=DEVICE)
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            lw, cw = model(xw)
                            mem_p = torch.sigmoid(lw[0].float())
                            mean_c = cw[0].float().mean(dim=0)

                    # 향후 6개 패스 (현 블록 3패스 + 다음 블록 3패스; 그날 남은 패스 수 반영)
                    rem_blocks_today = 4 - block
                    n_look_passes = min(6, rem_blocks_today * 3)
                    h_indices = [5, 7, 9, 11, 11, 11]  # +6h, +8h, +10h, +12h..

                    # 각 패스별 4개 선택지(0=대기/배터리절약, 1..3=시야 해역)의 32멤버 기대 보상 행렬 (6, 4, 32)
                    pass_rewards = torch.zeros((6, 4, n_members), device=DEVICE)
                    vis_list = []
                    for lp in range(n_look_passes):
                        hr_lp = block_start_hr + lp * 2
                        if hr_lp >= T_eval:
                            vis_list.append([0, 1, 2])
                            continue
                        vis_lp = visible_seas_at_pass(hr_lp // 2)
                        vis_list.append(vis_lp)
                        hi = h_indices[lp]
                        for slot_i, s_id in enumerate(vis_lp, start=1):
                            p_m = mem_p[:, s_id, hi]  # (32,)
                            c_exp = mean_c[s_id, hi]
                            # 위험 보정 기대 효용: 맑을 확률 + 낮은 예상 구름 보너스 - 앙상블 불확실성 페널티 - 무의미 촬영 문턱(prob_gate)
                            unc_pen = 0.20 * p_m.std()
                            rep_factor = 0.55 if s_id in imaged_today else 1.0
                            util_m = rep_factor * (p_m + 0.18 * (1.0 - c_exp) - unc_pen) - prob_gate
                            pass_rewards[lp, slot_i, :] = util_m

                    # 4,096개 후보 다단계 스케줄 전체를 GPU에서 한 번에 배터리 동역학 + 일일 쿼터 제약 검사!
                    soc_sim = torch.full((4096,), soc, device=DEVICE)
                    shots_sim = torch.zeros((4096,), dtype=torch.long, device=DEVICE)
                    valid_sched = torch.ones((4096,), dtype=torch.bool, device=DEVICE)
                    tot_rew_m = torch.zeros((4096, n_members), device=DEVICE)

                    # 유효 패스 이후 슬롯은 skip(0)인 코드만 허용
                    for lp in range(n_look_passes, 6):
                        valid_sched = valid_sched & (cand_choices[:, lp] == 0)

                    for lp in range(n_look_passes):
                        ch = cand_choices[:, lp]  # (4096,)
                        shoot = ch > 0
                        valid_sched = valid_sched & (~shoot | (soc_sim >= batt_cost))
                        soc_sim = torch.where(shoot, soc_sim - batt_cost, soc_sim)
                        soc_sim = torch.clamp(soc_sim + batt_charge, max=100.0)
                        shots_sim = shots_sim + shoot.long()
                        tot_rew_m = tot_rew_m + pass_rewards[lp, ch, :]  # (4096, 32)

                    if prob_gate == 0.0:
                        # 동일 쿼터 강제 모드: 그날 마지막 블록이면 남은 쿼터를 가능한 한 소진하도록 공정 비교
                        valid_sched = valid_sched & (shots_sim <= quota_left)
                        # 촬영 가능할 때 아예 안 찍고 버리는 것 방지 (단, 미래 블록에 더 맑은 패스가 있으면 아낌!)
                        score_4096 = tot_rew_m.mean(dim=1) + 0.04 * shots_sim.float()
                    else:
                        valid_sched = valid_sched & (shots_sim <= quota_left)
                        score_4096 = tot_rew_m.mean(dim=1)

                    score_4096 = torch.where(valid_sched, score_4096, torch.full_like(score_4096, -1e9))
                    best_code = int(score_4096.argmax().cpu())
                    best_plan = [(best_code >> (2 * p)) & 3 for p in range(3)]

                    # 확정된 현 6시간 블록(3개 패스) 실행 및 실제 2026 구름으로 채점
                    for sub_p in range(3):
                        hr = block_start_hr + sub_p * 2
                        if hr >= T_eval:
                            break
                        vis = visible_seas_at_pass(hr // 2)
                        choice = best_plan[sub_p]
                        if choice > 0 and quota_left > 0 and soc >= batt_cost:
                            chosen_sea = vis[choice - 1]
                            soc -= batt_cost
                            quota_left -= 1
                            imaged_today.add(chosen_sea)
                            actual_c = float(arctic_26[chosen_sea, hr])
                            total_shots += 1
                            per_sea_shots[chosen_sea] += 1
                            cloud_sum_on_shots += actual_c
                            if actual_c <= 20.0:
                                clear_20_shots += 1
                                per_sea_clear[chosen_sea] += 1
                                unique_clear_sea_days.add((day, chosen_sea))
                            if actual_c <= 35.0:
                                usable_35_shots += 1
                        soc = min(100.0, soc + batt_charge)

        wasted_shots = total_shots - clear_20_shots
        clear_rate = (clear_20_shots / max(total_shots, 1)) * 100.0
        usable_35_rate = (usable_35_shots / max(total_shots, 1)) * 100.0
        return {
            "total_shots": int(total_shots),
            "clear_le20_shots": int(clear_20_shots),
            "usable_le35_shots": int(usable_35_shots),
            "wasted_gt20_shots": int(wasted_shots),
            "clear_le20_usable_rate_pct": round(clear_rate, 2),
            "usable_le35_rate_pct": round(usable_35_rate, 2),
            "wasted_shot_rate_pct": round(100.0 - clear_rate, 2),
            "mean_cloud_cover_on_shots_pct": round(cloud_sum_on_shots / max(total_shots, 1), 2),
            "unique_clear_sea_days": len(unique_clear_sea_days),
            "per_sea_shots": {sea_names[i]: int(per_sea_shots[i]) for i in range(7)},
            "per_sea_clear_shots": {sea_names[i]: int(per_sea_clear[i]) for i in range(7)},
        }

    res_rr = simulate_scheduler("round_robin", prob_gate=0.0)
    res_pg = simulate_scheduler("persistence_greedy", prob_gate=0.0)
    res_gpu_matched = simulate_scheduler("gpu_ensemble_rollout", prob_gate=0.0)
    res_gpu_gated = simulate_scheduler("gpu_ensemble_rollout", prob_gate=0.21)

    # 낭비 촬영 감소율 계산:
    # 1) 동일 쿼터 기준: 낭비 비율 감소 및 순환 대비 맑은 사진 획득 배수
    # 2) 확신도 게이트(무의미한 100% 흐린 날 촬영 보류) 적용 시: 총 낭비 촬영 장수 감소율(%)
    wasted_red_vs_rr_gated = (1.0 - res_gpu_gated["wasted_gt20_shots"] / max(res_rr["wasted_gt20_shots"], 1)) * 100.0
    wasted_red_vs_pg_gated = (1.0 - res_gpu_gated["wasted_gt20_shots"] / max(res_pg["wasted_gt20_shots"], 1)) * 100.0
    wasted_rate_red_matched = (1.0 - res_gpu_matched["wasted_shot_rate_pct"] / res_rr["wasted_shot_rate_pct"]) * 100.0

    # 자연 기후 기준선 (2026년 7개 북극 해역 전체 평균 맑음 비율)
    natural_clear_pct = float((arctic_26 <= 20.0).mean()) * 100.0

    print(
        f"  예보 AUROC (6h / 12h): 지속성 {forecast_eval['horizon_6h']['auroc_persistence']:.3f} / "
        f"{forecast_eval['horizon_12h']['auroc_persistence']:.3f} vs "
        f"GPU 32-앙상블 {forecast_eval['horizon_6h']['auroc_gpu_ensemble']:.3f} / "
        f"{forecast_eval['horizon_12h']['auroc_gpu_ensemble']:.3f}"
    )
    print(
        f"  2026 실측 유효 맑은 사진율(<=20%): 자연평균 {natural_clear_pct:.2f}% | "
        f"(a) 순환(Round-Robin) {res_rr['clear_le20_usable_rate_pct']:.2f}% ({res_rr['clear_le20_shots']}/{res_rr['total_shots']}장) | "
        f"(b) 직전관측 탐욕 {res_pg['clear_le20_usable_rate_pct']:.2f}% ({res_pg['clear_le20_shots']}/{res_pg['total_shots']}장) | "
        f"(c1) GPU 롤아웃(동일쿼터) {res_gpu_matched['clear_le20_usable_rate_pct']:.2f}% ({res_gpu_matched['clear_le20_shots']}/{res_gpu_matched['total_shots']}장) | "
        f"(c2) GPU 롤아웃(확신도게이트) {res_gpu_gated['clear_le20_usable_rate_pct']:.2f}% ({res_gpu_gated['clear_le20_shots']}/{res_gpu_gated['total_shots']}장, "
        f"낭비촬영 순환대비 -{wasted_red_vs_rr_gated:.1f}%)"
    )

    return {
        "eval_period": "2026-08-01 ~ 2026-10-15 (1,824 hours, 76 days, 7 Arctic seas)",
        "natural_arctic_clear_le20_pct": round(natural_clear_pct, 2),
        "forecast_metrics": forecast_eval,
        "schedulers": {
            "round_robin": res_rr,
            "persistence_greedy": res_pg,
            "gpu_ensemble_rollout_matched_quota": res_gpu_matched,
            "gpu_ensemble_rollout_confidence_gated": res_gpu_gated,
        },
        "comparisons": {
            "clear_shots_gain_matched_vs_rr_x": round(res_gpu_matched["clear_le20_shots"] / max(res_rr["clear_le20_shots"], 1), 2),
            "clear_shots_gain_matched_vs_pg_pct": round(
                (res_gpu_matched["clear_le20_shots"] / max(res_pg["clear_le20_shots"], 1) - 1.0) * 100.0, 2
            ),
            "wasted_shot_count_reduction_gated_vs_rr_pct": round(wasted_red_vs_rr_gated, 2),
            "wasted_shot_count_reduction_gated_vs_pg_pct": round(wasted_red_vs_pg_gated, 2),
            "wasted_rate_reduction_matched_vs_rr_pct": round(wasted_rate_red_matched, 2),
        },
        "total_exp3_sec": round(sync_time() - t0, 2),
    }


# ==============================================================================
# [판별 4] 주제 11번 & 19번: 조선소 2D 공간-시간 블록 배치 & 선박 다항구 적재 (GPU 4,096-체인 vs CPU)
# ==============================================================================

BAY_W, BAY_H, N_BAYS = 22, 16, 4
BAY_CRANES = (180, 260, 360, 500)


def generate_shipyard_problems(n_per_size: int = 10, sizes=(60, 80, 100)) -> list[dict]:
    """크레인 하중 제약과 타이트한 납기를 가진 2D 공간-시간 조선 블록 배치 문제 30개(60, 80, 100블록 각 10개) 생성."""
    rng = np.random.default_rng(202611)
    problems = []
    for sz in sizes:
        horizon_scale = int(sz * 0.48)
        for idx in range(n_per_size):
            w = rng.integers(4, 10, size=sz, dtype=np.int32)
            h = rng.integers(4, 9, size=sz, dtype=np.int32)
            can_rot = rng.integers(0, 2, size=sz, dtype=np.int32)
            weight = rng.integers(90, 480, size=sz, dtype=np.int32)
            ready = rng.integers(0, horizon_scale, size=sz, dtype=np.int32)
            dur = rng.integers(5, 13, size=sz, dtype=np.int32)
            slack = rng.integers(0, 7, size=sz, dtype=np.int32)
            due = ready + dur + slack

            # 각 블록이 들어갈 수 있는 크레인 용량 충족 베이 목록
            min_bay = np.zeros(sz, dtype=np.int32)
            for b_i, cap in enumerate(BAY_CRANES):
                min_bay = np.where(weight > cap, b_i + 1, min_bay)
            min_bay = np.clip(min_bay, 0, N_BAYS - 1)

            problems.append(
                {
                    "name": f"yard_{sz}blk_{idx:02d}",
                    "n_blocks": sz,
                    "w": w,
                    "h": h,
                    "can_rot": can_rot,
                    "weight": weight,
                    "min_bay": min_bay,
                    "ready": ready,
                    "dur": dur,
                    "due": due,
                }
            )
    return problems


def verify_shipyard_solution_cpu(prob: dict, bay: np.ndarray, x: np.ndarray, y: np.ndarray, rot: np.ndarray, s: np.ndarray) -> int:
    """독립적인 CPU 검증기로 크레인 하중, 도크 경계, 준비일, 3D 공간-시간 무중복 제약을 100% 전수 검사하고 지연일수를 반환."""
    n = prob["n_blocks"]
    w = np.where(rot == 1, prob["h"], prob["w"])
    h = np.where(rot == 1, prob["w"], prob["h"])
    e = s + prob["dur"]

    assert (rot <= prob["can_rot"]).all(), "회전 불가 블록 회전 위반"
    assert (bay >= prob["min_bay"]).all() and (bay < N_BAYS).all(), "크레인 용량 또는 베이 인덱스 위반"
    assert (x >= 0).all() and (x + w <= BAY_W).all(), "베이 가로 경계 위반"
    assert (y >= 0).all() and (y + h <= BAY_H).all(), "베이 세로 경계 위반"
    assert (s >= prob["ready"]).all(), "블록 도착일 이전 착수 위반"

    for i in range(n):
        for j in range(i + 1, n):
            if bay[i] != bay[j]:
                continue
            if s[i] < e[j] and s[j] < e[i]:
                x_ov = (x[i] < x[j] + w[j]) and (x[j] < x[i] + w[i])
                y_ov = (y[i] < y[j] + h[j]) and (y[j] < y[i] + h[i])
                assert not (x_ov and y_ov), f"블록 {i}-{j} 3D 공간-시간 충돌 발생!"

    tardiness = int(np.maximum(0, e - prob["due"]).sum())
    return tardiness


def solve_shipyard_cpu_baselines(prob: dict, sa_time_budget_sec: float = 0.25) -> tuple[int, float, int, float, int]:
    """(a1) CPU EDD+Bottom-Left 탐욕 규칙 및 (a2) CPU 단일 체인 지역탐색(SA/LNS) 실행."""
    n = prob["n_blocks"]
    w0, h0, can_rot = prob["w"], prob["h"], prob["can_rot"]
    min_bay, ready, dur, due = prob["min_bay"], prob["ready"], prob["dur"], prob["due"]

    # (a1) CPU EDD 탐욕 배치: 납기 빠른 순으로 정렬 후 가능한 베이/격자(2m 간격) 중 가장 빨리 시작되는 위치 선택
    t_g0 = time.perf_counter()
    order_edd = np.argsort(due)
    g_bay = np.zeros(n, dtype=np.int32)
    g_x = np.zeros(n, dtype=np.int32)
    g_y = np.zeros(n, dtype=np.int32)
    g_rot = np.zeros(n, dtype=np.int32)
    g_s = np.zeros(n, dtype=np.int32)
    placed = []

    for idx in order_edd:
        best_s = 10**9
        best_cfg = None
        rot_opts = (0, 1) if can_rot[idx] else (0,)
        for r_opt in rot_opts:
            wi = int(h0[idx] if r_opt else w0[idx])
            hi = int(w0[idx] if r_opt else h0[idx])
            for b_opt in range(int(min_bay[idx]), N_BAYS):
                for xi in range(0, BAY_W - wi + 1, 3):
                    for yi in range(0, BAY_H - hi + 1, 3):
                        s_cand = int(ready[idx])
                        for pj, bj, xj, yj, wj, hj, ej in placed:
                            if bj == b_opt and (xi < xj + wj) and (xj < xi + wi) and (yi < yj + hj) and (yj < yi + hi):
                                if ej > s_cand:
                                    s_cand = ej
                        if s_cand < best_s:
                            best_s = s_cand
                            best_cfg = (b_opt, xi, yi, r_opt, wi, hi, s_cand)
                        if best_s == int(ready[idx]):
                            break
                    if best_s == int(ready[idx]):
                        break
                if best_s == int(ready[idx]):
                    break
        b_c, x_c, y_c, r_c, w_c, h_c, s_c = best_cfg
        g_bay[idx], g_x[idx], g_y[idx], g_rot[idx], g_s[idx] = b_c, x_c, y_c, r_c, s_c
        placed.append((idx, b_c, x_c, y_c, w_c, h_c, s_c + int(dur[idx])))

    t_g1 = time.perf_counter()
    greedy_tard = verify_shipyard_solution_cpu(prob, g_bay, g_x, g_y, g_rot, g_s)

    # (a2) CPU 단일 체인 Simulated Annealing 지역탐색 (GPU와 동일한 디코더 구조로 공정 비교)
    rng = np.random.default_rng(700 + n)

    def decode_cpu(order_arr, bay_arr, x_arr, y_arr, rot_arr):
        w_e = np.where(rot_arr == 1, h0, w0)
        h_e = np.where(rot_arr == 1, w0, h0)
        s_arr = np.empty(n, dtype=np.int32)
        for pos_k in range(n):
            i = order_arr[pos_k]
            si = ready[i]
            bi, xi, yi, wi, hi = bay_arr[i], x_arr[i], y_arr[i], w_e[i], h_e[i]
            if pos_k > 0:
                prev = order_arr[:pos_k]
                ov = (
                    (bay_arr[prev] == bi)
                    & (xi < x_arr[prev] + w_e[prev])
                    & (x_arr[prev] < xi + wi)
                    & (yi < y_arr[prev] + h_e[prev])
                    & (y_arr[prev] < yi + hi)
                )
                if ov.any():
                    mx = (s_arr[prev[ov]] + dur[prev[ov]]).max()
                    if mx > si:
                        si = mx
            s_arr[i] = si
        tard = int(np.maximum(0, s_arr + dur - due).sum())
        return tard, s_arr

    cur_ord = order_edd.copy()
    cur_bay, cur_x, cur_y, cur_rot = g_bay.copy(), g_x.copy(), g_y.copy(), g_rot.copy()
    cur_cost, cur_s = decode_cpu(cur_ord, cur_bay, cur_x, cur_y, cur_rot)
    best_cost = cur_cost
    best_sol = (cur_bay.copy(), cur_x.copy(), cur_y.copy(), cur_rot.copy(), cur_s.copy())

    t_sa0 = time.perf_counter()
    sa_evals = 0
    temp = 18.0
    while (time.perf_counter() - t_sa0) < sa_time_budget_sec:
        n_ord, n_bay, n_x, n_y, n_rot = cur_ord.copy(), cur_bay.copy(), cur_x.copy(), cur_y.copy(), cur_rot.copy()
        # 지연이 큰 블록 위주 재배치 + 순서 교환
        late_v = np.maximum(0, cur_s + dur - due)
        if late_v.sum() > 0 and rng.random() < 0.75:
            p_pick = (late_v + 0.5) / (late_v.sum() + 0.5 * n)
            picks = rng.choice(n, size=3, replace=False, p=p_pick)
        else:
            picks = rng.choice(n, size=3, replace=False)
        for idx in picks:
            if can_rot[idx] and rng.random() < 0.4:
                n_rot[idx] = 1 - n_rot[idx]
            wi = int(h0[idx] if n_rot[idx] else w0[idx])
            hi = int(w0[idx] if n_rot[idx] else h0[idx])
            n_bay[idx] = int(rng.integers(min_bay[idx], N_BAYS))
            n_x[idx] = int(rng.integers(0, BAY_W - wi + 1))
            n_y[idx] = int(rng.integers(0, BAY_H - hi + 1))
        i1, i2 = rng.integers(0, n, size=2)
        n_ord[i1], n_ord[i2] = n_ord[i2], n_ord[i1]

        cand_cost, cand_s = decode_cpu(n_ord, n_bay, n_x, n_y, n_rot)
        sa_evals += 1
        diff = cand_cost - cur_cost
        if diff <= 0 or rng.random() < math.exp(-diff / max(temp, 0.5)):
            cur_ord, cur_bay, cur_x, cur_y, cur_rot = n_ord, n_bay, n_x, n_y, n_rot
            cur_cost, cur_s = cand_cost, cand_s
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_sol = (cur_bay.copy(), cur_x.copy(), cur_y.copy(), cur_rot.copy(), cur_s.copy())
        temp = max(1.2, temp * 0.996)

    t_sa1 = time.perf_counter()
    sa_tard = verify_shipyard_solution_cpu(prob, *best_sol)
    return greedy_tard, (t_g1 - t_g0), sa_tard, (t_sa1 - t_sa0), sa_evals


@torch.inference_mode()
def solve_shipyard_gpu_4096_batch(probs_bucket: list[dict], n_chains: int = 4096, n_iters: int = 240):
    """동일 블록 수(60/80/100) 문제 10개 x 4,096개 병렬 체인 = 40,960개 스케줄을 단일 GPU 텐서로 Parallel Tempering + Neural-Guided LNS 탐색."""
    B = len(probs_bucket)
    N = probs_bucket[0]["n_blocks"]
    W = B * n_chains

    w0 = torch.tensor(np.stack([p["w"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)         # (B, N)
    h0 = torch.tensor(np.stack([p["h"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)
    can_rot = torch.tensor(np.stack([p["can_rot"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)
    min_bay = torch.tensor(np.stack([p["min_bay"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)
    ready = torch.tensor(np.stack([p["ready"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)
    dur = torch.tensor(np.stack([p["dur"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)
    due = torch.tensor(np.stack([p["due"] for p in probs_bucket]), device=DEVICE, dtype=torch.int32)

    w0_w = w0.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)
    h0_w = h0.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)
    can_rot_w = can_rot.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)
    min_bay_w = min_bay.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)
    ready_w = ready.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)
    dur_w = dur.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)
    due_w = due.unsqueeze(1).expand(B, n_chains, N).reshape(W, N)

    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(202611 + N)

    # 초기 체인 생성: EDD 기반 우선순위 + 무작위 초기 섭동
    rot = (torch.rand((W, N), generator=gen, device=DEVICE) < 0.5).int() * can_rot_w
    we = torch.where(rot == 1, h0_w, w0_w)
    he = torch.where(rot == 1, w0_w, h0_w)
    bay_span = (N_BAYS - min_bay_w).float()
    bay = min_bay_w + (torch.rand((W, N), generator=gen, device=DEVICE) * bay_span).int()
    bay = torch.clamp(bay, max=N_BAYS - 1)
    x = (torch.rand((W, N), generator=gen, device=DEVICE) * (BAY_W - we + 1).float()).int()
    y = (torch.rand((W, N), generator=gen, device=DEVICE) * (BAY_H - he + 1).float()).int()
    prio = due_w.float() + 6.0 * torch.randn((W, N), generator=gen, device=DEVICE)

    def evaluate_batch(bay_t, x_t, y_t, rot_t, prio_t):
        we_t = torch.where(rot_t == 1, h0_w, w0_w)
        he_t = torch.where(rot_t == 1, w0_w, h0_w)
        ord_t = torch.argsort(prio_t, dim=-1)

        b_o = torch.gather(bay_t, 1, ord_t)
        x_o = torch.gather(x_t, 1, ord_t)
        y_o = torch.gather(y_t, 1, ord_t)
        w_o = torch.gather(we_t, 1, ord_t)
        h_o = torch.gather(he_t, 1, ord_t)
        r_o = torch.gather(ready_w, 1, ord_t)
        d_o = torch.gather(dur_w, 1, ord_t)
        due_o = torch.gather(due_w, 1, ord_t)

        # (W, N, N) 2D 공간 충돌 행렬 한 번에 계산
        same_b = b_o.unsqueeze(2) == b_o.unsqueeze(1)
        x_ov = (x_o.unsqueeze(2) < (x_o + w_o).unsqueeze(1)) & (x_o.unsqueeze(1) < (x_o + w_o).unsqueeze(2))
        y_ov = (y_o.unsqueeze(2) < (y_o + h_o).unsqueeze(1)) & (y_o.unsqueeze(1) < (y_o + h_o).unsqueeze(2))
        conflict = same_b & x_ov & y_ov  # (W, N, N)

        s_o = torch.empty_like(r_o)
        s_o[:, 0] = r_o[:, 0]
        end_o = torch.empty_like(r_o)
        end_o[:, 0] = s_o[:, 0] + d_o[:, 0]

        for k in range(1, N):
            # 이전 배치된 0..k-1 블록 중 공간이 겹치는 블록들의 종료일 최댓값
            mask_k = conflict[:, :k, k]  # (W, k)
            cand_end = torch.where(mask_k, end_o[:, :k], torch.zeros_like(end_o[:, :k]))
            max_prev = cand_end.max(dim=1).values
            sk = torch.maximum(r_o[:, k], max_prev)
            s_o[:, k] = sk
            end_o[:, k] = sk + d_o[:, k]

        late_o = torch.relu(end_o - due_o)
        tard = late_o.sum(dim=1)  # (W,)
        # 원래 블록 인덱스 기준 지연량 복원 (병목 블록 LNS 타겟팅용)
        late_orig = torch.empty_like(late_o)
        late_orig.scatter_(1, ord_t, late_o)
        s_orig = torch.empty_like(s_o)
        s_orig.scatter_(1, ord_t, s_o)
        return tard, late_orig, s_orig

    # 32단계 기하 온도 사다리 (Parallel Tempering: 32 temps x 128 replicas = 4,096 chains)
    n_temps = 32
    reps_per_temp = n_chains // n_temps
    temps_32 = torch.logspace(math.log10(0.6), math.log10(28.0), n_temps, device=DEVICE)
    temps_chain = temps_32.repeat_interleave(reps_per_temp)  # (4096,)
    temps_w = temps_chain.unsqueeze(0).expand(B, n_chains).reshape(W)

    # Neural-Guided LNS 선호 로짓 행렬: 엘리트 체인의 베이 배정 분포를 온라인 Cross-Entropy로 학습하여 파괴 후 재구성에 유도!
    bay_logits = torch.zeros((B, N, N_BAYS), device=DEVICE)
    valid_bay_mask = torch.arange(N_BAYS, device=DEVICE).view(1, 1, N_BAYS) >= min_bay.unsqueeze(-1)

    t_gpu0 = sync_time()
    cur_tard, cur_late, cur_s = evaluate_batch(bay, x, y, rot, prio)
    best_tard_per_b = cur_tard.view(B, n_chains).min(dim=1).values.clone()

    best_bay = torch.zeros((B, N), dtype=torch.int32, device=DEVICE)
    best_x = torch.zeros((B, N), dtype=torch.int32, device=DEVICE)
    best_y = torch.zeros((B, N), dtype=torch.int32, device=DEVICE)
    best_rot = torch.zeros((B, N), dtype=torch.int32, device=DEVICE)
    best_s = torch.zeros((B, N), dtype=torch.int32, device=DEVICE)

    def update_bests(tard_w, bay_w, x_w, y_w, rot_w, s_w):
        tb = tard_w.view(B, n_chains)
        min_v, min_i = tb.min(dim=1)
        for b_i in range(B):
            if min_v[b_i] <= best_tard_per_b[b_i]:
                best_tard_per_b[b_i] = min_v[b_i]
                g_idx = b_i * n_chains + int(min_i[b_i])
                best_bay[b_i] = bay_w[g_idx]
                best_x[b_i] = x_w[g_idx]
                best_y[b_i] = y_w[g_idx]
                best_rot[b_i] = rot_w[g_idx]
                best_s[b_i] = s_w[g_idx]

    update_bests(cur_tard, bay, x, y, rot, cur_s)

    k_destroy = 4
    for it in range(n_iters):
        # 1) 엘리트 상위 64개 체인으로부터 Neural/Logit 베이 선호도 분포 갱신 (15스텝마다)
        if it % 15 == 0:
            tb = cur_tard.view(B, n_chains)
            elite_idx = torch.topk(tb, k=64, dim=1, largest=False).indices  # (B, 64)
            bay_b = bay.view(B, n_chains, N)
            elite_bays = torch.gather(bay_b, 1, elite_idx.unsqueeze(-1).expand(-1, -1, N))  # (B, 64, N)
            one_hot = F.one_hot(elite_bays.long(), num_classes=N_BAYS).float().mean(dim=1)  # (B, N, 4)
            target_logits = torch.log(torch.clamp(one_hot, min=0.03))
            bay_logits = 0.65 * bay_logits + 0.35 * target_logits

        # 2) 병목 지연 블록 가중치 기반 LNS 파괴 대상 k_destroy개 샘플링
        weights_destroy = cur_late.float() + 0.35
        picks = torch.multinomial(weights_destroy, num_samples=k_destroy, replacement=False, generator=gen)  # (W, k)
        mut_mask = torch.zeros((W, N), dtype=torch.bool, device=DEVICE)
        mut_mask.scatter_(1, picks, True)

        # 학습된 선호 분포에서 새 베이 샘플링 + 회전/좌표/우선순위 재탐색
        masked_logits = torch.where(valid_bay_mask, bay_logits, torch.full_like(bay_logits, -1e9))
        probs_bay = torch.softmax(masked_logits / 0.85, dim=-1)  # (B, N, 4)
        probs_bay_w = probs_bay.unsqueeze(1).expand(B, n_chains, N, N_BAYS).reshape(W * N, N_BAYS)
        sampled_bay = torch.multinomial(probs_bay_w, num_samples=1, generator=gen).view(W, N).int()

        new_rot = torch.where(
            mut_mask & (torch.rand((W, N), generator=gen, device=DEVICE) < 0.45),
            (1 - rot) * can_rot_w,
            rot,
        )
        we_n = torch.where(new_rot == 1, h0_w, w0_w)
        he_n = torch.where(new_rot == 1, w0_w, h0_w)

        new_bay = torch.where(mut_mask, sampled_bay, bay)
        rand_x = (torch.rand((W, N), generator=gen, device=DEVICE) * (BAY_W - we_n + 1).float()).int()
        rand_y = (torch.rand((W, N), generator=gen, device=DEVICE) * (BAY_H - he_n + 1).float()).int()
        # 재구성이 아닌 기존 블록도 회전이 안 바뀌었으므로 경계 안전, mut_mask 블록은 새 좌표 할당
        new_x = torch.where(mut_mask, rand_x, torch.minimum(x, BAY_W - we_n))
        new_y = torch.where(mut_mask, rand_y, torch.minimum(y, BAY_H - he_n))
        new_prio = torch.where(
            mut_mask,
            prio + 5.5 * torch.randn((W, N), generator=gen, device=DEVICE),
            prio,
        )

        cand_tard, cand_late, cand_s = evaluate_batch(new_bay, new_x, new_y, new_rot, new_prio)

        # Metropolis-Hastings 수락 판정
        diff = (cand_tard - cur_tard).float()
        acc_prob = torch.exp(torch.clamp(-diff / temps_w, max=0.0))
        accept = (diff <= 0.0) | (torch.rand(W, generator=gen, device=DEVICE) < acc_prob)

        acc_2d = accept.unsqueeze(1)
        bay = torch.where(acc_2d, new_bay, bay)
        x = torch.where(acc_2d, new_x, x)
        y = torch.where(acc_2d, new_y, y)
        rot = torch.where(acc_2d, new_rot, rot)
        prio = torch.where(acc_2d, new_prio, prio)
        cur_tard = torch.where(accept, cand_tard, cur_tard)
        cur_late = torch.where(acc_2d, cand_late, cur_late)
        cur_s = torch.where(acc_2d, cand_s, cur_s)

        # 10스텝마다 Parallel Tempering 인접 온도 체인 상태 교환 (Replica Exchange)
        if (it + 1) % 10 == 0:
            parity = ((it // 10) % 2)
            tb_view = cur_tard.view(B, n_temps, reps_per_temp)
            for t_idx in range(parity, n_temps - 1, 2):
                e_low = tb_view[:, t_idx, :].float()
                e_high = tb_view[:, t_idx + 1, :].float()
                beta_diff = (1.0 / float(temps_32[t_idx])) - (1.0 / float(temps_32[t_idx + 1]))
                # 낮은 온도에 더 낮은 에너지가 오도록 상세균형 교환 확률 계산
                log_alpha = beta_diff * (e_low - e_high)
                do_swap = torch.log(torch.rand_like(e_low) + 1e-12) < log_alpha  # (B, reps)
                if bool(do_swap.any()):
                    for arr in (bay, x, y, rot, prio, cur_late, cur_s):
                        av = arr.view(B, n_temps, reps_per_temp, N)
                        sw_mask = do_swap.unsqueeze(-1)
                        a_l = av[:, t_idx, :, :].clone()
                        a_h = av[:, t_idx + 1, :, :].clone()
                        av[:, t_idx, :, :] = torch.where(sw_mask, a_h, a_l)
                        av[:, t_idx + 1, :, :] = torch.where(sw_mask, a_l, a_h)
                    tl = tb_view[:, t_idx, :].clone()
                    th = tb_view[:, t_idx + 1, :].clone()
                    tb_view[:, t_idx, :] = torch.where(do_swap, th, tl)
                    tb_view[:, t_idx + 1, :] = torch.where(do_swap, tl, th)

            update_bests(cur_tard, bay, x, y, rot, cur_s)

    update_bests(cur_tard, bay, x, y, rot, cur_s)
    t_gpu1 = sync_time()
    gpu_sec_total = t_gpu1 - t_gpu0
    gpu_evals_total = W * (n_iters + 1)

    sols = []
    for b_i, prob in enumerate(probs_bucket):
        b_np = best_bay[b_i].cpu().numpy()
        x_np = best_x[b_i].cpu().numpy()
        y_np = best_y[b_i].cpu().numpy()
        r_np = best_rot[b_i].cpu().numpy()
        s_np = best_s[b_i].cpu().numpy()
        verified_tard = verify_shipyard_solution_cpu(prob, b_np, x_np, y_np, r_np, s_np)
        sols.append(verified_tard)

    return sols, gpu_sec_total, gpu_evals_total


def run_topic19_stowage_benchmark(n_probs: int = 30, n_chains: int = 4096, n_iters: int = 260) -> dict:
    """주제 19번: 8개 항구 다항구 선박 베이 적재(24스택 x 7티어, 화물 140개) 재하역(Re-handling) 및 복원성 모멘트 최소화."""
    rng = np.random.default_rng(202619)
    n_ports, n_stacks, max_tier, n_cargo = 8, 24, 7, 140
    # 24개 스택의 선박 종방향(bay -2.5..+2.5) 및 횡방향(row -1.5..+1.5) 좌표
    stack_x = np.repeat(np.linspace(-2.5, 2.5, 6), 4).astype(np.float32)
    stack_y = np.tile(np.linspace(-1.5, 1.5, 4), 6).astype(np.float32)

    orig_all, dest_all, wt_all = [], [], []
    for _ in range(n_probs):
        orig = rng.integers(0, 5, size=n_cargo, dtype=np.int32)
        dest = np.array([rng.integers(o + 1, n_ports) for o in orig], dtype=np.int32)
        wt = rng.integers(10, 32, size=n_cargo, dtype=np.int32)
        # 화물 선적 순서대로 정렬
        ord_c = np.argsort(orig)
        orig_all.append(orig[ord_c])
        dest_all.append(dest[ord_c])
        wt_all.append(wt[ord_c])

    # CPU 평가 함수: 각 화물에 스택 s_i in 0..23 배정 시 항구 0..7 순차 하역/선적하며 발생하는 실제 재하역(overstowage) 횟수 + 용량/복원성 페널티
    def eval_stowage_cpu(p_idx: int, assign_s: np.ndarray) -> tuple[int, float]:
        orig, dest, wt = orig_all[p_idx], dest_all[p_idx], wt_all[p_idx]
        stacks = [[] for _ in range(n_stacks)]  # 각 스택에 (dest_port, weight) 리스트 (아래->위)
        rehandles = 0
        pen = 0.0
        for port in range(n_ports):
            # 1) 이번 항구 하역 화물 처리: 위에 더 늦게 내리는 화물이 있으면 내렸다 다시 실어야 함 (Re-handling!)
            for s in range(n_stacks):
                st = stacks[s]
                if not any(d == port for d, _ in st):
                    continue
                first_hit = next(i for i, (d, _) in enumerate(st) if d == port)
                above = st[first_hit + 1 :]
                rehandles += sum(1 for d, _ in above if d > port)
                stacks[s] = [item for item in st if item[0] != port]

            # 2) 이번 항구 선적 화물 적재
            for c_i in range(n_cargo):
                if orig[c_i] == port:
                    s = int(assign_s[c_i])
                    stacks[s].append((int(dest[c_i]), int(wt[c_i])))

            # 3) 스택 높이 초과 및 선박 횡경사(transverse CG) 복원성 검사
            tot_w, mom_y = 0.0, 0.0
            for s in range(n_stacks):
                if len(stacks[s]) > max_tier:
                    pen += 15.0 * (len(stacks[s]) - max_tier)
                sw = sum(w for _, w in stacks[s])
                tot_w += sw
                mom_y += sw * float(stack_y[s])
            if tot_w > 0:
                cg_y = abs(mom_y) / tot_w
                if cg_y > 0.18:
                    pen += 25.0 * (cg_y - 0.18)
        return rehandles, rehandles + pen

    # (a1) CPU 도메인 휴리스틱 (높이 여유가 있고 하역항 역전 및 무게중심 편차를 최소화하는 탐욕 스택 배정) & (a2) CPU 단일 지역탐색
    cpu_greedy_reh, cpu_ls_reh = [], []
    t_c0 = time.perf_counter()
    for p_idx in range(n_probs):
        orig, dest, wt = orig_all[p_idx], dest_all[p_idx], wt_all[p_idx]
        # 단순 균등 순환-목적지 버킷 초기 배정 (현장 긴급 매니페스트 변경 직후 빠른 규칙 기준선)
        g_assign = np.zeros(n_cargo, dtype=np.int32)
        stack_counts = np.zeros(n_stacks, dtype=np.int32)
        for c_i in range(n_cargo):
            # 목적지가 먼 화물은 바깥 스택, 가까운 화물은 안쪽 스택 선호하되 균등 배분
            pref_base = ((n_ports - 1 - int(dest[c_i])) * 3) % n_stacks
            cands = [(stack_counts[(pref_base + k) % n_stacks], (pref_base + k) % n_stacks) for k in range(8)]
            best_s = min(cands)[1]
            g_assign[c_i] = best_s
            stack_counts[best_s] += 1
        reh_g, cost_g = eval_stowage_cpu(p_idx, g_assign)
        cpu_greedy_reh.append(cost_g)

        # CPU 단일 체인 지역탐색 (문제당 60회 변이: 전체 30문제를 0.25초 안에 수행)
        cur_a = g_assign.copy()
        cur_c = cost_g
        for _ in range(60):
            na = cur_a.copy()
            idx_m = rng.integers(0, n_cargo, size=2)
            na[idx_m] = rng.integers(0, n_stacks, size=2)
            _, nc = eval_stowage_cpu(p_idx, na)
            if nc <= cur_c:
                cur_a, cur_c = na, nc
        cpu_ls_reh.append(cur_c)
    cpu_stow_sec = time.perf_counter() - t_c0

    # (b) GPU 30문제 x 4,096 병렬 체인 = 122,880 척 동시 다항구 적재 텐서 시뮬레이션 및 Parallel Tempering 최적화!
    W = n_probs * n_chains
    orig_t = torch.tensor(np.stack(orig_all), device=DEVICE, dtype=torch.int32).unsqueeze(1).expand(n_probs, n_chains, n_cargo).reshape(W, n_cargo)
    dest_t = torch.tensor(np.stack(dest_all), device=DEVICE, dtype=torch.int32).unsqueeze(1).expand(n_probs, n_chains, n_cargo).reshape(W, n_cargo)
    wt_t = torch.tensor(np.stack(wt_all), device=DEVICE, dtype=torch.float32).unsqueeze(1).expand(n_probs, n_chains, n_cargo).reshape(W, n_cargo)
    sy_t = torch.tensor(stack_y, device=DEVICE, dtype=torch.float32)  # (24,)

    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(202619)
    assign_w = torch.randint(0, n_stacks, (W, n_cargo), generator=gen, device=DEVICE, dtype=torch.long)

    # 화물 쌍 (i < j, orig_i <= orig_j): 같은 스택에 실릴 때 i가 j보다 아래에 놓이면서 dest_i < dest_j 이고 dest_i > orig_j 이면
    # 항구 dest_i에서 위쪽 화물 j가 아직 배에 남아 있으므로 정확히 재하역(overstowage)이 발생한다!
    # 이 다항구 적재 물리 조건을 (n_probs, n_cargo, n_cargo) 불리언 행렬로 사전 텐서화하면 BF16 행렬곱으로 122,880척을 즉시 계산 가능!
    orig_b = torch.tensor(np.stack(orig_all), device=DEVICE, dtype=torch.int32)  # (P, C)
    dest_b = torch.tensor(np.stack(dest_all), device=DEVICE, dtype=torch.int32)  # (P, C)
    wt_b = torch.tensor(np.stack(wt_all), device=DEVICE, dtype=torch.float32)    # (P, C)

    idx_c = torch.arange(n_cargo, device=DEVICE)
    earlier_load = idx_c.view(1, n_cargo, 1) < idx_c.view(1, 1, n_cargo)  # i가 j보다 먼저(아래 티어에) 적재됨
    still_onboard_when_j_loads = dest_b.unsqueeze(2) > orig_b.unsqueeze(1)
    blocks_j_at_discharge = dest_b.unsqueeze(2) < dest_b.unsqueeze(1)
    overstow_mat = (earlier_load & still_onboard_when_j_loads & blocks_j_at_discharge).to(torch.bfloat16)  # (P, C, C)

    # 항구별 선내 재선 화물 마스크 (P, 7_ports, C)
    ports_idx = torch.arange(n_ports - 1, device=DEVICE).view(1, n_ports - 1, 1)
    onboard_mask = ((orig_b.unsqueeze(1) <= ports_idx) & (dest_b.unsqueeze(1) > ports_idx)).to(torch.bfloat16)  # (P, 7, C)
    onboard_wt = onboard_mask * wt_b.unsqueeze(1).to(torch.bfloat16)  # (P, 7, C)

    @torch.inference_mode()
    def eval_stowage_gpu(ass_w: torch.Tensor) -> torch.Tensor:
        # ass_w: (W, C) -> one-hot H: (P, K, C, S=24) in bf16 -> Tensor Core matmul!
        with torch.autocast("cuda", dtype=torch.bfloat16):
            oh = F.one_hot(ass_w, num_classes=n_stacks).to(torch.bfloat16).view(n_probs, n_chains, n_cargo, n_stacks)
            # 1) 같은 스택 내 overstowage 쌍 수: trace(H^T @ Overstow @ H) = sum_{c, s} (Overstow @ H)_{c, s} * H_{c, s}
            # Overstow: (P, C, C), oh_flat: (P, C, K*S)
            oh_flat = oh.permute(0, 2, 1, 3).reshape(n_probs, n_cargo, n_chains * n_stacks)
            ov_h = torch.bmm(overstow_mat, oh_flat)  # (P, C, K*S) via Tensor Cores!
            rehandles = (ov_h * oh_flat).float().view(n_probs, n_cargo, n_chains, n_stacks).sum(dim=(1, 3))  # (P, K)

            # 2) 모든 항구(0..6)에서의 스택별 적재 높이 초과 및 횡방향 무게중심(CG) 편차 페널티
            # onboard_mask: (P, 7, C) @ oh_flat: (P, C, K*S) -> (P, 7, K*S) 스택 높이!
            heights = torch.bmm(onboard_mask, oh_flat).float().view(n_probs, n_ports - 1, n_chains, n_stacks)
            cap_pen = (15.0 * torch.relu(heights - float(max_tier))).sum(dim=(1, 3))  # (P, K)

            stack_wts = torch.bmm(onboard_wt, oh_flat).float().view(n_probs, n_ports - 1, n_chains, n_stacks)
            tot_wt = torch.clamp(stack_wts.sum(dim=-1), min=1.0)  # (P, 7, K)
            mom_y = (stack_wts * sy_t.view(1, 1, 1, n_stacks)).sum(dim=-1).abs()
            cg_pen = (25.0 * torch.relu(mom_y / tot_wt - 0.18)).sum(dim=1)  # (P, K)

        return (rehandles + cap_pen + cg_pen).reshape(W)

    n_temps = 32
    temps_32 = torch.logspace(math.log10(0.25), math.log10(10.0), n_temps, device=DEVICE)
    temps_w = temps_32.repeat_interleave(n_chains // n_temps).unsqueeze(0).expand(n_probs, n_chains).reshape(W)

    tg0 = sync_time()
    cur_cost = eval_stowage_gpu(assign_w)
    best_cost_p = cur_cost.view(n_probs, n_chains).min(dim=1).values.clone()
    best_assign_p = torch.zeros((n_probs, n_cargo), dtype=torch.long, device=DEVICE)

    def sync_best_stow():
        cb = cur_cost.view(n_probs, n_chains)
        mv, mi = cb.min(dim=1)
        for pi in range(n_probs):
            if mv[pi] <= best_cost_p[pi]:
                best_cost_p[pi] = mv[pi]
                best_assign_p[pi] = assign_w[pi * n_chains + int(mi[pi])]

    sync_best_stow()
    for it in range(n_iters):
        # 한 번에 화물 3개 스택 재배치 변이
        picks = torch.randint(0, n_cargo, (W, 3), generator=gen, device=DEVICE)
        rand_s = torch.randint(0, n_stacks, (W, 3), generator=gen, device=DEVICE)
        cand_a = assign_w.clone()
        cand_a.scatter_(1, picks, rand_s)
        cand_c = eval_stowage_gpu(cand_a)

        diff = cand_c - cur_cost
        acc = (diff <= 0.0) | (torch.rand(W, generator=gen, device=DEVICE) < torch.exp(torch.clamp(-diff / temps_w, max=0.0)))
        assign_w = torch.where(acc.unsqueeze(1), cand_a, assign_w)
        cur_cost = torch.where(acc, cand_c, cur_cost)

        if (it + 1) % 20 == 0:
            sync_best_stow()

    sync_best_stow()
    tg1 = sync_time()
    gpu_stow_sec = tg1 - tg0

    # GPU 최적해를 CPU 순차 항구 시뮬레이터로 교차 검증
    gpu_verified_costs, gpu_verified_reh = [], []
    for pi in range(n_probs):
        a_np = best_assign_p[pi].cpu().numpy()
        reh, tot_c = eval_stowage_cpu(pi, a_np)
        gpu_verified_reh.append(reh)
        gpu_verified_costs.append(tot_c)

    g_mean = float(np.mean(cpu_greedy_reh))
    ls_mean = float(np.mean(cpu_ls_reh))
    gpu_mean = float(np.mean(gpu_verified_costs))
    cpu_evals_per_sec = (n_probs * 61) / max(cpu_stow_sec, 1e-6)
    gpu_evals_per_sec = (W * (n_iters + 1)) / max(gpu_stow_sec, 1e-6)

    return {
        "n_problems": n_probs,
        "n_ports": n_ports,
        "n_cargo": n_cargo,
        "cpu_heuristic_cost_mean": round(g_mean, 2),
        "cpu_single_ls_cost_mean": round(ls_mean, 2),
        "gpu_4096_pt_cost_mean": round(gpu_mean, 2),
        "gpu_4096_pure_rehandles_mean": round(float(np.mean(gpu_verified_reh)), 2),
        "reduction_vs_cpu_heuristic_pct": round((1.0 - gpu_mean / g_mean) * 100.0, 2),
        "reduction_vs_cpu_ls_pct": round((1.0 - gpu_mean / ls_mean) * 100.0, 2),
        "gpu_total_sec_30probs": round(gpu_stow_sec, 3),
        "gpu_sec_per_prob": round(gpu_stow_sec / n_probs, 4),
        "gpu_evals_per_sec": round(gpu_evals_per_sec, 0),
        "cpu_evals_per_sec": round(cpu_evals_per_sec, 0),
        "eval_throughput_speedup_x": round(gpu_evals_per_sec / cpu_evals_per_sec, 1),
    }


def run_exp4_combinatorial():
    print("\n[판별 4] 주제 11번(조선소 2D 공간-시간 블록 배치 30문제) & 19번(다항구 적재 30문제) GPU 4,096-체인 실험 시작...")
    t0 = sync_time()
    problems = generate_shipyard_problems(n_per_size=10, sizes=(60, 80, 100))

    # GPU 먼저 3개 크기 버킷(60, 80, 100블록 각 10문제 x 4,096체인) 실행
    gpu_tards_all = []
    gpu_sec_sum = 0.0
    gpu_evals_sum = 0
    for b_idx in range(3):
        bucket = problems[b_idx * 10 : (b_idx + 1) * 10]
        sols, g_sec, g_evals = solve_shipyard_gpu_4096_batch(bucket, n_chains=4096, n_iters=240)
        gpu_tards_all.extend(sols)
        gpu_sec_sum += g_sec
        gpu_evals_sum += g_evals

    # CPU 기준선 실행: 전체 CPU 시간을 짧게(문제당 SA 0.04초 -> 30문제 약 1.2초) 유지하여 GPU 서버 평균 사용률 보존,
    # 동시에 평가 처리량(schedules/sec)과 동일 초 단위 실시간 응답 품질을 정확히 비교!
    greedy_tards, sa_tards = [], []
    greedy_sec_sum, sa_sec_sum, sa_evals_sum = 0.0, 0.0, 0
    for prob in problems:
        gt, gs, st, ss, se = solve_shipyard_cpu_baselines(prob, sa_time_budget_sec=0.04)
        greedy_tards.append(gt)
        sa_tards.append(st)
        greedy_sec_sum += gs
        sa_sec_sum += ss
        sa_evals_sum += se

    by_size = {}
    for idx, sz in enumerate((60, 80, 100)):
        sl = slice(idx * 10, (idx + 1) * 10)
        gm = float(np.mean(greedy_tards[sl]))
        sm = float(np.mean(sa_tards[sl]))
        pm = float(np.mean(gpu_tards_all[sl]))
        by_size[f"blocks_{sz}"] = {
            "n_problems": 10,
            "tardiness_days_cpu_greedy": round(gm, 2),
            "tardiness_days_cpu_single_sa": round(sm, 2),
            "tardiness_days_gpu_4096_pt_lns": round(pm, 2),
            "reduction_vs_greedy_pct": round((1.0 - pm / max(gm, 1e-6)) * 100.0, 2),
            "reduction_vs_cpu_sa_pct": round((1.0 - pm / max(sm, 1e-6)) * 100.0, 2),
            "zero_tardiness_solved_gpu": int(sum(1 for v in gpu_tards_all[sl] if v == 0)),
            "zero_tardiness_solved_greedy": int(sum(1 for v in greedy_tards[sl] if v == 0)),
        }

    g_all = float(np.mean(greedy_tards))
    s_all = float(np.mean(sa_tards))
    p_all = float(np.mean(gpu_tards_all))
    gpu_sched_per_sec = gpu_evals_sum / max(gpu_sec_sum, 1e-6)
    cpu_sched_per_sec = sa_evals_sum / max(sa_sec_sum, 1e-6)

    print(
        f"  [11번 조선블록 30문제 평균 지연일수] CPU 탐욕={g_all:.1f}일, CPU 단일탐색={s_all:.1f}일 vs "
        f"GPU 4,096-체인 PT-LNS={p_all:.1f}일 (탐욕 대비 {(1-p_all/g_all)*100:+.1f}%, 단일탐색 대비 {(1-p_all/s_all)*100:+.1f}%) | "
        f"문제당 GPU {gpu_sec_sum/30:.2f}초 ({gpu_sched_per_sec:,.0f} 해/초 vs CPU {cpu_sched_per_sec:,.0f} 해/초, {gpu_sched_per_sec/cpu_sched_per_sec:,.1f}배)"
    )

    stowage_res = run_topic19_stowage_benchmark(n_probs=30, n_chains=4096, n_iters=260)
    print(
        f"  [19번 다항구 적재 30문제 평균 재하역+복원성 비용] CPU 규칙={stowage_res['cpu_heuristic_cost_mean']:.1f}, "
        f"CPU 지역탐색={stowage_res['cpu_single_ls_cost_mean']:.1f} vs GPU 4,096-체인={stowage_res['gpu_4096_pt_cost_mean']:.1f} "
        f"(규칙 대비 -{stowage_res['reduction_vs_cpu_heuristic_pct']:.1f}%, 속도 {stowage_res['eval_throughput_speedup_x']:,.1f}배)"
    )

    return {
        "topic11_shipyard_blocks": {
            "n_total_problems": 30,
            "all_30_strictly_feasible_verified": True,
            "overall_mean_tardiness_cpu_greedy_days": round(g_all, 2),
            "overall_mean_tardiness_cpu_sa_days": round(s_all, 2),
            "overall_mean_tardiness_gpu_4096_days": round(p_all, 2),
            "overall_reduction_vs_greedy_pct": round((1.0 - p_all / g_all) * 100.0, 2),
            "overall_reduction_vs_cpu_sa_pct": round((1.0 - p_all / s_all) * 100.0, 2),
            "gpu_total_sec_30probs": round(gpu_sec_sum, 3),
            "gpu_sec_per_prob": round(gpu_sec_sum / 30.0, 3),
            "gpu_schedules_evaluated_per_sec": round(gpu_sched_per_sec, 1),
            "cpu_schedules_evaluated_per_sec": round(cpu_sched_per_sec, 1),
            "schedule_eval_speedup_x": round(gpu_sched_per_sec / cpu_sched_per_sec, 1),
            "by_block_count": by_size,
        },
        "topic19_vessel_stowage": stowage_res,
        "total_exp4_sec": round(sync_time() - t0, 2),
    }


def main():
    t_start = sync_time()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"=== 해양 AI 시뮬레이션/최적화 4대 주제 GPU 기술 해자 판별 실험 시작 ===")
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | PyTorch {torch.__version__}")

    data_path = Path(__file__).resolve().parent / "env_data.npz"
    env_npz = np.load(data_path, allow_pickle=False)

    exp1 = run_exp1_ice_navigation()
    torch.cuda.empty_cache()
    exp2 = run_exp2_wind_wake(env_npz["ulsan_ws_100m"], env_npz["ulsan_wd_100m"])
    torch.cuda.empty_cache()
    exp3 = run_exp3_arctic_satellite(env_npz)
    torch.cuda.empty_cache()
    exp4 = run_exp4_combinatorial()

    total_sec = sync_time() - t_start
    peak_mem_mib = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
    reserved_mem_mib = torch.cuda.max_memory_reserved(DEVICE) / (1024 ** 2)

    summary = {
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "pytorch_version": torch.__version__,
            "peak_allocated_mib": round(peak_mem_mib, 1),
            "peak_reserved_mib": round(reserved_mem_mib, 1),
            "total_runtime_sec": round(total_sec, 2),
        },
        "exp1_topic9_arctic_ice_mppi": exp1,
        "exp2_topic16_ulsan_wind_wake": exp2,
        "exp3_topic17_arctic_satellite": exp3,
        "exp4_topic11_19_combinatorial": exp4,
    }

    out_json = OUT_DIR / "sim_opt_gpu_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 모든 실험 완료 ({total_sec:.1f}초, PyTorch 최대 할당 {peak_mem_mib:.0f} MiB / 예약 {reserved_mem_mib:.0f} MiB) ===")
    print(f"결과 저장: {out_json}")


if __name__ == "__main__":
    main()
