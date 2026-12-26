"""실종자 수색 순차적 심층강화학습(Belief-Space DRL, PPO) 프로토타입:
정적 확장 사각형(drift_learn.py)의 한계를 넘어, 3분마다(6시간 = 120스텝) 베이지안 입자 확률지도를
실시간 갱신(미발견 구역 소거 + 해류 이동 반영)하며 수색 침로를 순차적으로 결정한다.

누수 방지 원칙:
- 2012-01-01 이전 부표(172개)로만 표류 예측기, 경험적 잔차 입자군, PPO 정책을 학습한다.
- 평가 지표는 학습에 전혀 쓰지 않은 2012~2021년 부표(64개, 1,993건)의 실제 표류 궤적 발견율이다.
- 함정 최대 속도(37 km/h)와 1분 단위 연속 탐지 폭(1.0 km)을 엄격히 준수한다.

자료: drift_search.py와 같은 폴더를 쓴다
실행: uv run --python 3.12 --with numpy,numcodecs,torch checks/drift_drl.py 내려받을_폴더
"""
import sys
import time

import numpy as np
import torch
from torch import nn

from drift_search import ERROR, HOURS, PAST, SPEED, WIDTH, cases, square

SPLIT = np.datetime64("2012-01-01")
DELAYS = (3, 6, 12)
DT_MIN = 3  # 3분마다 침로 결정 (1.85 km/스텝, 6시간 = 120스텝)
STEPS_PER_EP = HOURS * 60 // DT_MIN
N_HEADINGS = 16
N_PARTICLES = 192
GRID = 9  # 9x9 함정 중심 국소/광역 확률지도


def get_device():
    # CUDA GPU(예: RTX 6000 Ada)에서는 GPU 벡터화를 쓰고, 소형 배치 scatter_add 동기화가 느린 MPS에서는 CPU를 쓴다.
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def prepare_rotated(data, mask):
    """실종 전 6시간 평균 물살이 +x 방향이 되도록 회전한 궤적과 관측 특징을 만든다."""
    track = torch.tensor(data["track"][mask], dtype=torch.float32)  # [N, 31, 2]
    flow = -track[:, 0] / PAST
    speed = flow.norm(dim=1, keepdim=True)
    unit = flow / speed.clamp(min=1e-6)
    turn = torch.stack([unit, torch.stack([-unit[:, 1], unit[:, 0]], 1)], 1)
    rot = track @ turn.transpose(1, 2)

    lat = torch.tensor((data["lat"][mask] - 35.5) / 2.0, dtype=torch.float32)[:, None]
    lon = torch.tensor((data["lon"][mask] - 128.5) / 2.5, dtype=torch.float32)[:, None]
    doy = (data["when"][mask].astype("datetime64[D]") - data["when"][mask].astype("datetime64[Y]")).astype(float)
    season = torch.tensor(np.c_[np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], dtype=torch.float32)
    cloth = torch.tensor(data["cloth"][mask].astype(np.float32))[:, None]
    meta = torch.cat([lat, lon, season, cloth, speed], 1)  # 6 dims
    return rot, meta


def obs_features(rot, meta, delay_h):
    """사고 시점에 관측 가능한 특징 벡터(22차원)."""
    past = rot[:, : PAST + 1].diff(dim=1)  # [N, 6, 2]
    mean_v = past.mean(1)
    d = torch.full((len(rot), 1), float(delay_h) / 12.0, dtype=torch.float32)
    return torch.cat([past.flatten(1), mean_v, d, mean_v * d, meta, torch.ones(len(rot), 1)], 1)


def interp_track(rot, times_h):
    """rot([N, 31, 2])를 실종 후 times_h([T]) 시각의 위치([N, T, 2])로 선형 보간한다."""
    t = times_h + PAST
    low = t.long().clamp(max=rot.shape[1] - 2)
    frac = (t - low).view(1, -1, 1)
    return rot[:, low, :] + frac * (rot[:, low + 1, :] - rot[:, low, :])


def fit_drift_predictor(train_rot, train_meta):
    """학습 부표만으로 수색 구간(0~6시간, 1시간 간격 7개 시점)의 평균 표류 위치와
    경험적 잔차 궤적 풀(비정규·이방성 해양 분산 모델)을 학습한다.
    """
    predictors = {}
    residuals = {}
    hour_offsets = torch.arange(HOURS + 1, dtype=torch.float32)
    for delay in DELAYS:
        x = obs_features(train_rot, train_meta, delay)
        y = interp_track(train_rot, delay + hour_offsets).reshape(len(train_rot), -1)  # [N, 14]
        reg = 20.0 * torch.eye(x.shape[1])
        reg[-1, -1] = 0.0
        w = torch.linalg.solve(x.T @ x + reg, x.T @ y)
        pred = (x @ w).reshape(len(train_rot), HOURS + 1, 2)
        res = interp_track(train_rot, delay + hour_offsets) - pred  # [N, 7, 2]
        predictors[delay] = w
        residuals[delay] = res
    return predictors, residuals


def build_grid_obs(vessel, particles, weights, cell_size):
    """함정 중심 9x9 베이지안 사후 확률지도를 벡터화 계산한다."""
    B, M, _ = particles.shape
    rel = particles - vessel[:, None, :]  # [B, M, 2]
    half = GRID / 2.0
    gx = torch.floor(rel[..., 0] / cell_size + half).long()
    gy = torch.floor(rel[..., 1] / cell_size + half).long()
    inside = (gx >= 0) & (gx < GRID) & (gy >= 0) & (gy < GRID)
    idx = (gy.clamp(0, GRID - 1) * GRID + gx.clamp(0, GRID - 1))
    grid = torch.zeros(B, GRID * GRID, device=vessel.device)
    grid.scatter_add_(1, idx, weights * inside.float())
    return grid.view(B, 1, GRID, GRID)


class BeliefSearchPolicy(nn.Module):
    """국소/광역 2채널 9x9 확률지도 CNN + 상태 벡터 MLP 기반 Actor-Critic 정책망."""

    def __init__(self, scalar_dim=11):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(),
        )
        # 9x9 -> stride2: 5x5 -> stride2: 3x3 -> 32*9 = 288
        self.head = nn.Sequential(nn.Linear(288 + scalar_dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.actor = nn.Linear(128, N_HEADINGS)
        self.critic = nn.Linear(128, 1)

    def forward(self, grids, scalars):
        h = self.head(torch.cat([self.conv(grids), scalars], -1))
        return self.actor(h), self.critic(h).squeeze(-1)


class VectorSearchEnv:
    """실제 부표 잔차 분포 위에서 돌아가는 벡터화 POMDP 베이지안 수색 환경."""

    def __init__(self, predictors, residuals, device):
        self.device = device
        self.predictors = {d: w.to(device) for d, w in predictors.items()}
        self.residuals = {d: r.to(device) for d, r in residuals.items()}
        angles = torch.linspace(0, 2 * np.pi, N_HEADINGS + 1, device=device)[:-1]
        self.dirs = torch.stack([angles.cos(), angles.sin()], -1)  # [16, 2]
        self.sub_frac = torch.arange(1, DT_MIN + 1, device=device, dtype=torch.float32) / DT_MIN  # [3]
        self.step_km = SPEED * (DT_MIN / 60.0)
        self.half_w = WIDTH / 2.0

    def _interp_hourly(self, traj_h, hour_val):
        """traj_h([..., HOURS+1, 2])를 연속 시각 hour_val(0..HOURS)에서 선형 보간."""
        lo = min(int(hour_val), HOURS - 1)
        frac = hour_val - lo
        return traj_h[..., lo, :] + frac * (traj_h[..., lo + 1, :] - traj_h[..., lo, :])

    def make_batch(self, rot, meta, delay, batch_idx, wrong_noise, gen=None):
        """배치 크기 B의 에피소드(예측 중심, 입자군, 실제 목표 궤적)를 초기화한다."""
        x = obs_features(rot[batch_idx], meta[batch_idx], delay).to(self.device)
        pred_h = (x @ self.predictors[delay]).view(len(batch_idx), HOURS + 1, 2)  # [B, 7, 2]
        res_pool = self.residuals[delay]  # [N_train, 7, 2]
        B = len(batch_idx)
        # 학습셋 잔차 풀에서 M개 입자를 복원 추출 + 신고 오차 N(0, ERROR) 반영
        pick = torch.randint(len(res_pool), (B, N_PARTICLES), device=self.device, generator=gen)
        part_h = pred_h[:, None, :, :] + res_pool[pick]  # [B, M, 7, 2]
        if gen is not None:
            p_err = torch.randn(B, N_PARTICLES, 1, 2, device=self.device, generator=gen) * ERROR
        else:
            p_err = torch.randn(B, N_PARTICLES, 1, 2, device=self.device) * ERROR
        part_h = part_h + p_err
        # 실제 목표의 1분 단위 궤적 (수색 시작~종료, 총 361분)
        minutes = torch.arange(HOURS * 60 + 1, dtype=torch.float32) / 60.0
        true_min = interp_track(rot[batch_idx], delay + minutes).to(self.device) - wrong_noise.to(self.device)[:, None, :]
        return pred_h, part_h, true_min

    def get_obs(self, vessel, part_pos, weights, pred_vel, prev_dir, step_idx, delay):
        g_fine = build_grid_obs(vessel, part_pos, weights, cell_size=1.5)
        g_wide = build_grid_obs(vessel, part_pos, weights, cell_size=4.5)
        grids = torch.cat([g_fine, g_wide], 1)  # [B, 2, 9, 9]

        mass = weights.sum(1, keepdim=True)
        norm_w = weights / mass.clamp(min=1e-6)
        mean_p = (part_pos * norm_w[..., None]).sum(1)
        rel_mean = (mean_p - vessel) / 10.0
        var_p = ((part_pos - mean_p[:, None, :]) ** 2 * norm_w[..., None]).sum(1)
        std_p = var_p.clamp(min=1e-6).sqrt() / 10.0
        # 가장 확률 밀도가 높은 근접 입자 방향 (3x3 fine grid 최댓값 대신 weighted nearest-peak)
        rem_t = torch.full((len(vessel), 1), (STEPS_PER_EP - step_idx) / STEPS_PER_EP, device=self.device)
        d_feat = torch.full((len(vessel), 1), delay / 12.0, device=self.device)
        scalars = torch.cat([rel_mean, std_p, mass, rem_t, pred_vel, prev_dir, d_feat], 1)  # 11 dims
        return grids, scalars

    def step_sweep(self, vessel, action, part_h, weights, true_min, step_idx):
        """선택한 침로로 DT_MIN분 전진하며 1분 단위 세분화로 입자 소거 및 실제 표적 탐지 판정."""
        direction = self.dirs[action]  # [B, 2]
        # 1분 간격 3개 하위 위치 [B, 3, 2]
        v_sub = vessel[:, None, :] + direction[:, None, :] * (self.step_km * self.sub_frac)[None, :, None]
        # 해당 3분 동안의 입자 위치 (스텝 중간 시각 근사)
        h_mid = (step_idx + 0.5) * DT_MIN / 60.0
        p_pos = self._interp_hourly(part_h, h_mid)  # [B, M, 2]
        # 입자와 1분 단위 함정 위치 간 최소 거리 [B, M]
        dist_p = (p_pos[:, :, None, :] - v_sub[:, None, :, :]).norm(dim=-1).min(dim=-1).values
        swept = dist_p < self.half_w
        reward = (weights * swept.float()).sum(1)
        new_weights = weights * (~swept).float()

        # 실제 목표 부표의 1분 단위 실제 위치와 비교 (tunneling 없음)
        m0 = step_idx * DT_MIN + 1
        t_sub = true_min[:, m0 : m0 + DT_MIN, :]  # [B, 3, 2]
        hit_now = ((v_sub - t_sub).norm(dim=-1) < self.half_w).any(1)
        return v_sub[:, -1, :], direction, new_weights, reward, hit_now


def eval_expanding_square(rot, meta, predictors, delay, wrong_trials):
    """속도 제약이 엄격히 적용된 확장 사각형 기준선 (신고 위치 / 예측식 중심)."""
    sq = torch.tensor(square(), dtype=torch.float32)  # [360, 2], 1분 간격
    minutes = torch.arange(len(sq), dtype=torch.float32) / 60.0
    true_min = interp_track(rot, delay + minutes)  # [N, 360, 2]
    x = obs_features(rot, meta, delay)
    pred_h = (x @ predictors[delay]).view(len(rot), HOURS + 1, 2)
    # 예측 중심을 따라 이동하는 확장 사각형에 호장 기반 최대 속도 제약 적용
    c0, c1 = pred_h[:, 0:1, :], pred_h[:, -1:, :]
    centre = c0 + (c1 - c0) * (minutes / HOURS)[None, :, None]
    traj = centre + sq[None, :, :]
    seg = traj.diff(dim=1).norm(dim=-1).clamp(min=1e-6)
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)
    target_s = torch.minimum((minutes * SPEED)[None, :], cum[:, -1:])
    idx = torch.searchsorted(cum.contiguous(), target_s.contiguous(), right=True).clamp(1, traj.shape[1] - 1)
    s0, s1 = cum.gather(1, idx - 1), cum.gather(1, idx)
    alpha = ((target_s - s0) / (s1 - s0).clamp(min=1e-6)).clamp(0, 1)[..., None]
    vessel_pred = traj.gather(1, (idx - 1)[..., None].expand(-1, -1, 2)) + alpha * (
        traj.gather(1, idx[..., None].expand(-1, -1, 2)) - traj.gather(1, (idx - 1)[..., None].expand(-1, -1, 2))
    )
    assert (vessel_pred.diff(dim=1).norm(dim=-1) <= SPEED / 60 + 1e-3).all()

    hits_lkp, hits_pred = [], []
    for wrong in wrong_trials:
        hits_lkp.append(((wrong[:, None] + sq[None] - true_min).norm(dim=-1) < WIDTH / 2).any(1).float().mean().item())
        hits_pred.append(((wrong[:, None] + vessel_pred - true_min).norm(dim=-1) < WIDTH / 2).any(1).float().mean().item())
    return float(np.mean(hits_lkp)), float(np.mean(hits_pred))


@torch.no_grad()
def eval_greedy_belief(env, rot, meta, delay, wrong_trials):
    """매 스텝 16방향 중 현재 베이지안 확률 질량을 가장 많이 소거하는 침로를 탐욕 선택 (동점이면 사후 평균 방향)."""
    hits = []
    B = len(rot)
    all_idx = torch.arange(B)
    for trial_i, wrong in enumerate(wrong_trials):
        gen = torch.Generator(device=env.device).manual_seed(100 + trial_i)
        pred_h, part_h, true_min = env.make_batch(rot, meta, delay, all_idx, wrong, gen=gen)
        vessel = pred_h[:, 0, :].clone()
        weights = torch.full((B, N_PARTICLES), 1.0 / N_PARTICLES, device=env.device)
        found_any = torch.zeros(B, dtype=torch.bool, device=env.device)
        for s in range(STEPS_PER_EP):
            h_mid = (s + 0.5) * DT_MIN / 60.0
            p_pos = env._interp_hourly(part_h, h_mid)  # [B, M, 2]
            # 16방향 모두 시험해 예상 소거 질량 계산 (메모리 절약을 위해 방향별 루프)
            best_gain = torch.full((B,), -1.0, device=env.device)
            best_act = torch.zeros(B, dtype=torch.long, device=env.device)
            # 사후 평균 쪽 방향 보너스(소거량 0일 때 중심 복귀)
            mass = weights.sum(1, keepdim=True).clamp(min=1e-6)
            mean_dir = (p_pos * (weights / mass)[..., None]).sum(1) - vessel
            mean_dir = mean_dir / mean_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            for a in range(N_HEADINGS):
                d = env.dirs[a]
                v_sub = vessel[:, None, :] + d[None, None, :] * (env.step_km * env.sub_frac)[None, :, None]
                dist_p = (p_pos[:, :, None, :] - v_sub[:, None, :, :]).norm(dim=-1).min(dim=-1).values
                gain = (weights * (dist_p < env.half_w).float()).sum(1) + 1e-4 * (mean_dir * d[None, :]).sum(1)
                better = gain > best_gain
                best_gain = torch.where(better, gain, best_gain)
                best_act = torch.where(better, torch.full_like(best_act, a), best_act)
            vessel, _, weights, _, hit_now = env.step_sweep(vessel, best_act, part_h, weights, true_min, s)
            found_any |= hit_now
        hits.append(found_any.float().mean().item())
    return float(np.mean(hits))


def train_ppo(env, train_rot, train_meta, seed=0, iters=120, batch_size=128):
    """학습 부표(<2012)에서만 PPO로 순차적 베이지안 수색 정책을 학습한다."""
    torch.manual_seed(seed)
    policy = BeliefSearchPolicy().to(env.device)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    rng_cpu = torch.Generator().manual_seed(seed)
    rng_dev = torch.Generator(device=env.device).manual_seed(seed)

    gamma, lam, clip_eps = 0.99, 0.95, 0.2
    for it in range(iters):
        delay = DELAYS[it % len(DELAYS)]
        pick = torch.randint(len(train_rot), (batch_size,), generator=rng_cpu)
        wrong = torch.randn(batch_size, 2, generator=rng_cpu) * ERROR
        pred_h, part_h, true_min = env.make_batch(train_rot, train_meta, delay, pick, wrong, gen=rng_dev)
        pred_vel = (pred_h[:, -1, :] - pred_h[:, 0, :]) / HOURS  # [B, 2]
        vessel = pred_h[:, 0, :].clone()
        weights = torch.full((batch_size, N_PARTICLES), 1.0 / N_PARTICLES, device=env.device)
        prev_dir = torch.tensor([[1.0, 0.0]], device=env.device).expand(batch_size, 2)

        obs_g, obs_s, acts, logps, rews, vals = [], [], [], [], [], []
        with torch.no_grad():
            for s in range(STEPS_PER_EP):
                h_now = s * DT_MIN / 60.0
                p_pos = env._interp_hourly(part_h, h_now)
                g, sc = env.get_obs(vessel, p_pos, weights, pred_vel, prev_dir, s, delay)
                logits, val = policy(g, sc)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                vessel, prev_dir, weights, rew, _ = env.step_sweep(vessel, act, part_h, weights, true_min, s)
                obs_g.append(g)
                obs_s.append(sc)
                acts.append(act)
                logps.append(dist.log_prob(act))
                rews.append(rew)
                vals.append(val)

        # GAE 계산
        rews_t = torch.stack(rews)  # [T, B]
        vals_t = torch.stack(vals)  # [T, B]
        adv = torch.zeros_like(rews_t)
        last_gae = torch.zeros(batch_size, device=env.device)
        for s in reversed(range(STEPS_PER_EP)):
            next_v = vals_t[s + 1] if s + 1 < STEPS_PER_EP else 0.0
            delta = rews_t[s] + gamma * next_v - vals_t[s]
            last_gae = delta + gamma * lam * last_gae
            adv[s] = last_gae
        ret = adv + vals_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO 미니배치 업데이트 (3 에폭)
        flat_g = torch.cat(obs_g)
        flat_s = torch.cat(obs_s)
        flat_a = torch.cat(acts)
        flat_lp = torch.cat(logps)
        flat_adv = adv.reshape(-1)
        flat_ret = ret.reshape(-1)
        N = len(flat_a)
        for _ in range(3):
            perm = torch.randperm(N, device=env.device)
            for i in range(0, N, 2048):
                mb = perm[i : i + 2048]
                logits, v_pred = policy(flat_g[mb], flat_s[mb])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(flat_a[mb]) - flat_lp[mb]).exp()
                surr1 = ratio * flat_adv[mb]
                surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * flat_adv[mb]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * (v_pred - flat_ret[mb]).pow(2).mean() - 0.01 * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
        if (it + 1) % 30 == 0:
            print(f"  [iter {it + 1:3d}/{iters}] delay={delay:2d}h 평균 입자소거율 {rews_t.sum(0).mean():.1%}", flush=True)
    return policy


@torch.no_grad()
def eval_ppo(env, policy, rot, meta, delay, wrong_trials):
    """학습된 PPO 정책을 미학습 실제 부표에서 결정론적(argmax) 평가한다."""
    policy.eval()
    hits, belief_cov = [], []
    B = len(rot)
    all_idx = torch.arange(B)
    for trial_i, wrong in enumerate(wrong_trials):
        gen = torch.Generator(device=env.device).manual_seed(100 + trial_i)
        pred_h, part_h, true_min = env.make_batch(rot, meta, delay, all_idx, wrong, gen=gen)
        pred_vel = (pred_h[:, -1, :] - pred_h[:, 0, :]) / HOURS
        vessel = pred_h[:, 0, :].clone()
        weights = torch.full((B, N_PARTICLES), 1.0 / N_PARTICLES, device=env.device)
        prev_dir = torch.tensor([[1.0, 0.0]], device=env.device).expand(B, 2)
        found_any = torch.zeros(B, dtype=torch.bool, device=env.device)
        for s in range(STEPS_PER_EP):
            h_now = s * DT_MIN / 60.0
            p_pos = env._interp_hourly(part_h, h_now)
            g, sc = env.get_obs(vessel, p_pos, weights, pred_vel, prev_dir, s, delay)
            act = policy(g, sc)[0].argmax(dim=-1)
            vessel, prev_dir, weights, _, hit_now = env.step_sweep(vessel, act, part_h, weights, true_min, s)
            found_any |= hit_now
        hits.append(found_any.float().mean().item())
        belief_cov.append((1.0 - weights.sum(1)).mean().item())
    return float(np.mean(hits)), float(np.mean(belief_cov))


if __name__ == "__main__":
    t0 = time.time()
    device = get_device()
    data = cases(sys.argv[1])
    new = data["when"] >= SPLIT
    new = np.isin(data["buoy"], np.unique(data["buoy"][new]))
    assert not set(data["buoy"][new]) & set(data["buoy"][~new])

    train_rot, train_meta = prepare_rotated(data, ~new)
    test_rot, test_meta = prepare_rotated(data, new)
    print(f"장치 {device} | 학습 부표 {len(np.unique(data['buoy'][~new]))}개({len(train_rot):,}건), "
          f"시험 부표 {len(np.unique(data['buoy'][new]))}개({len(test_rot):,}건)")

    predictors, residuals = fit_drift_predictor(train_rot, train_meta)
    env = VectorSearchEnv(predictors, residuals, device)
    iters, batch_size = (300, 512) if device.type == "cuda" else (120, 128)
    policy = train_ppo(env, train_rot, train_meta, seed=0, iters=iters, batch_size=batch_size)
    print(f"PPO 학습 완료 ({time.time() - t0:.1f}초, {iters * batch_size:,} 에피소드, 스텝당 {DT_MIN}분 × {STEPS_PER_EP}스텝)")

    # 시험 부표에 동일한 신고 오차 5회 반복 평균으로 공정 비교한다.
    rng = torch.Generator().manual_seed(42)
    wrong_trials = [torch.randn(len(test_rot), 2, generator=rng) * ERROR for _ in range(5)]
    for delay in DELAYS:
        lkp, sq_pred = eval_expanding_square(test_rot, test_meta, predictors, delay, wrong_trials)
        greedy = eval_greedy_belief(env, test_rot, test_meta, delay, wrong_trials)
        ppo_hit, ppo_cov = eval_ppo(env, policy, test_rot, test_meta, delay, wrong_trials)
        print(f"{delay:2d}시간 뒤 도착 (6시간 수색, 5회 평균): "
              f"신고위치 사각형 {lkp:.1%} | 예측식 사각형 {sq_pred:.1%} | 베이지안 탐욕 {greedy:.1%} | "
              f"Belief-Space DRL(PPO) {ppo_hit:.1%} (입자소거율 {ppo_cov:.1%})")
