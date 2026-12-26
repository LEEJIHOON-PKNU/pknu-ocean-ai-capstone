"""실종자 수색 작은 시험: 옛 부표로 어디서부터 어떤 모양으로 찾을지 강화학습으로 익히고, 본 적 없는 나중 부표로 채점한다.
자료: drift_search.py와 같은 폴더를 쓴다
실행: uv run --python 3.12 --with numpy,numcodecs,torch drift_learn.py 내려받을_폴더
"""
import sys

import numpy as np
import torch

from drift_search import ERROR, HOURS, PAST, SPEED, WIDTH, cases, square

SPLIT, DELAYS, STEPS, SEEDS = np.datetime64("2012-01-01"), (3, 6, 12), 1500, 3  # 이날부터의 부표는 시험에만 쓴다

data = cases(sys.argv[1])
new = data["when"] >= SPLIT
new = np.isin(data["buoy"], np.unique(data["buoy"][new]))  # 한 부표가 양쪽에 걸치면 시험 쪽에 둔다
assert not set(data["buoy"][new]) & set(data["buoy"][~new])
torch.manual_seed(0)
SHAPE = torch.tensor(square(), dtype=torch.float32)
CLOCK = torch.arange(len(SHAPE)) / 60


def turned(pick):
    """물살 방향이 늘 오른쪽이 되게 돌린 경로. 방향을 외우지 못하게 하고 사례를 아낀다."""
    track = torch.tensor(data["track"][pick], dtype=torch.float32)
    flow = -track[:, 0] / PAST
    unit = flow / flow.norm(dim=1, keepdim=True).clamp(min=1e-6)
    turn = torch.stack([unit, torch.stack([-unit[:, 1], unit[:, 0]], 1)], 1)
    return track @ turn.transpose(1, 2)


def body(track, start):
    """수색하는 동안 1분 간격으로 흘러간 자리."""
    t = start[:, None] + CLOCK + PAST
    low = t.long().clamp(max=track.shape[1] - 2)
    at = lambda k: track.gather(1, k[..., None].expand(-1, -1, 2))
    return at(low) + (t - low)[..., None] * (at(low + 1) - at(low))


def search(track, start, wrong, plan):
    """plan = 처음 중심(2), 끝 중심(2), 간격, 길쭉함, 각도. 찾으면 1.
    주의: 중심 이동(centre)과 수색 패턴(path)을 합친 실제 항적 전체에 함정 최대 속도(SPEED) 제약을 엄격 적용한다.
    """
    first, last, gap, long, angle = plan[:, None, :2], plan[:, None, 2:4], plan[:, 4:5].exp(), plan[:, 5:6].exp(), plan[:, 6:7]
    x, y = SHAPE[:, 0] * gap * long, SHAPE[:, 1] * gap / long
    path = torch.stack([x * angle.cos() - y * angle.sin(), x * angle.sin() + y * angle.cos()], -1)
    centre = first + (last - first) * (CLOCK / HOURS)[None, :, None]
    traj = centre + path  # [B, T, 2] 실제 함정 항적
    seg = traj.diff(dim=1).norm(dim=-1).clamp(min=1e-6)
    cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)  # 누적 이동 거리(km)
    # 함정은 매 분 최대 SPEED/60 km까지만 전진할 수 있으므로 누적 호장 기준으로 재표본화한다.
    target_s = torch.minimum((CLOCK * SPEED)[None, :], cum[:, -1:])
    idx = torch.searchsorted(cum.contiguous(), target_s.contiguous(), right=True).clamp(1, traj.shape[1] - 1)
    s0 = cum.gather(1, idx - 1)
    s1 = cum.gather(1, idx)
    alpha = ((target_s - s0) / (s1 - s0).clamp(min=1e-6)).clamp(0, 1)[..., None]
    p0 = traj.gather(1, (idx - 1)[..., None].expand(-1, -1, 2))
    p1 = traj.gather(1, idx[..., None].expand(-1, -1, 2))
    vessel = p0 + alpha * (p1 - p0)
    assert (vessel.diff(dim=1).norm(dim=-1) <= SPEED / 60 + 1e-3).all(), "함정 최대 속도 제약을 초과했다"
    return ((wrong[:, None] + vessel - body(track, start)).norm(dim=-1) < WIDTH / 2).any(1).float()


def see(track, start):
    """수색하는 쪽이 아는 것: 실종 전 6시간의 물살과 지난 시간."""
    past = track[:, : PAST + 1].diff(dim=1)
    return torch.cat([past.flatten(1), past.mean(1), start[:, None] / 12, past.mean(1) * start[:, None] / 12], 1)


def simple(track, start, how):
    flow, plan = -track[:, 0] / PAST, torch.zeros(len(track), 7)
    if how != "신고 위치 둘레":
        plan[:, :2] = plan[:, 2:4] = flow * start[:, None]
    if how == "물살을 따라 계속 옮김":
        plan[:, 2:4] += flow * HOURS
    return plan


def line(track, start):
    """옛 부표로 만든 평범한 예측식(능형 회귀): 수색 처음과 끝에 어디까지 흘러가 있을까."""
    x = torch.cat([see(track, start), torch.ones(len(track), 1)], 1)
    where = body(track, start)
    y = torch.cat([where[:, 0], where[:, -1]], 1)
    return torch.linalg.solve(x.T @ x + 10 * torch.eye(x.shape[1]), x.T @ y)


def learn(track, weight, seed):
    """예측식에서 출발해, 실제로 찾았는지만 점수로 받아 위치와 모양을 고쳐 나간다(정책 경사)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(17, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 7))
    torch.nn.init.zeros_(net[-1].weight), torch.nn.init.zeros_(net[-1].bias)
    wide = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.3])
    walk = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(STEPS):
        pick = torch.randint(len(track), (512,), generator=g)
        t, start = track[pick], 3 + 9 * torch.rand(512, generator=g)
        wrong, push = torch.randn(512, 2, generator=g) * ERROR, torch.randn(512, 7, generator=g)
        mean = plan_of(net, weight, t, start)
        good = [search(t, start, wrong, mean.detach() + s * push * wide) for s in (1, -1)]  # 같은 사례를 반대쪽으로도 흔들어 비교한다
        gain = (good[0] - good[1])[:, None] / 2
        loss = -(gain * push / wide * mean).sum(1).mean()
        walk.zero_grad(), loss.backward(), walk.step()
    return net


def plan_of(net, weight, track, start):
    x = see(track, start)
    base = torch.cat([x, torch.ones(len(x), 1)], 1) @ weight
    return torch.cat([base, torch.zeros(len(x), 3)], 1) + net(x)


if __name__ == "__main__":
    old, test = turned(~new), turned(new)
    print(f"배운 부표 {len(np.unique(data['buoy'][~new]))}개 {len(old):,}건, 시험 부표 {len(np.unique(data['buoy'][new]))}개 {len(test):,}건")
    many = torch.cat([old] * len(DELAYS)), torch.cat([torch.full((len(old),), float(d)) for d in DELAYS])
    weight = line(*many)
    nets = [learn(old, weight, seed) for seed in range(SEEDS)]
    wrong = torch.randn(len(test), 2, generator=torch.Generator().manual_seed(9)) * ERROR
    for delay in DELAYS:
        start = torch.full((len(test),), float(delay))
        score = {how: search(test, start, wrong, simple(test, start, how)) for how in ("신고 위치 둘레", "직전 물살만큼 옮김", "물살을 따라 계속 옮김")}
        zero = torch.zeros(len(test), 3)
        score["예측식"] = search(test, start, wrong, torch.cat([torch.cat([see(test, start), torch.ones(len(test), 1)], 1) @ weight, zero], 1))
        for seed, net in enumerate(nets):
            score[f"강화학습 {seed + 1}"] = search(test, start, wrong, plan_of(net, weight, test, start).detach())
        print(f"{delay}시간 뒤: " + ", ".join(f"{how} {s.mean():.0%}" for how, s in score.items()))
