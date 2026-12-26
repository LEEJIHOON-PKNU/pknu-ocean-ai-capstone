"""깨진 얼음 사이로 배 몰기 기준선: 똑바로 가는 배와, 앞쪽 얼음이 적은 방향으로 트는 간단한 규칙을 견준다.
시뮬레이터: https://github.com/IvanIZ/BenchNPIN 의 ship-ice-v0 (내려받아 설치된다)
실행: uv run --python 3.10 --with benchnpin ice_ship.py 빈_폴더
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

FIELDS, WORKERS = 16, 4  # 얼음 양마다 지나는 얼음판 수, 그것을 나눠 돌리는 수
WIDTH = 12.0  # 뱃길 폭


def steer(ship):
    """좌우 40도 안에서 앞쪽 얼음이 가장 적고 뱃길을 벗어나지 않는 방향을 고른다."""
    x, y, heading = ship["state"][:3]
    ice = [(np.mean(p, 0) - (x, y), np.ptp(p, 0).max() / 2) for p in map(np.asarray, ship["obs"])]

    def cost(h):
        ahead, side = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        block = sum(r * r * (1.5 - c @ ahead / 5) for c, r in ice if 0 < c @ ahead < 5 and abs(c @ side) < 0.35 + r)
        there = x + 2.5 * np.cos(h)
        return block + 0.05 * abs(h - np.pi / 2) + 9 * max(0, 1.2 - there) + 9 * max(0, there - (WIDTH - 1.2))

    return min(np.pi / 2 + np.radians(np.arange(-40, 41, 10)), key=cost) - heading


def sail(job):
    os.environ["MPLBACKEND"] = "Agg"
    import benchnpin.environments  # noqa: F401  (gymnasium에 환경을 등록한다)
    import gymnasium as gym
    from benchnpin.common.utils.utils import DotDict

    ice, first = job
    env = gym.make("ship-ice-v0", cfg=DotDict({"concentration": ice, "egocentric_obs": True, "output_dir": sys.argv[1]})).unwrapped
    runs = []
    for field in range(first, FIELDS, WORKERS):
        both = []
        for rule in (False, True):  # 같은 얼음판을 두 방법으로 지난다
            env.episode_idx = field - 1 if field else None
            _, ship = env.reset()
            done, steps = False, 0
            while not done and steps < 150:
                turn = float(np.clip(steer(ship) / (env.max_yaw_rate_step * env.dt), -1, 1)) if rule else 0.0
                _, _, done, _, ship = env.step(turn)
                steps += 1
            both.append((ship["total_work"], ship["state"][1] >= env.goal[1]))
        runs.append(both)
    return runs


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    with ProcessPoolExecutor(2 * WORKERS) as pool:
        jobs = {ice: [pool.submit(sail, (ice, k)) for k in range(WORKERS)] for ice in (0.2, 0.4)}
        for ice, waiting in jobs.items():
            runs = np.array(sum((w.result() for w in waiting), []), float)
            work, there = runs[..., 0], runs[..., 1].mean(0)
            print(f"바다의 {ice:.0%}가 얼음인 얼음판 {len(runs)}개: 얼음을 민 일 똑바로 {work[:, 0].mean():.1f}, 규칙 {work[:, 1].mean():.1f}. "
                  f"규칙이 나은 얼음판 {(work[:, 1] < work[:, 0]).mean():.0%}. 도착 {there[0]:.0%}, {there[1]:.0%}")
