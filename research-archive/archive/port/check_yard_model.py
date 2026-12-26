"""작은 신경망이 밝기 기준선보다 빈 블록을 잘 찾는지, 같은 7부두 안에서 날짜를 나눠 확인한다.

    uv run --with numpy,torch check_yard_model.py yard.npz

yard.npz는 check_yard_baseline.py가 만든다. 다른 부두에서도 통하는지는 이 실험으로 알 수 없다.
"""

import sys

import numpy as np
import torch
from torch import nn

from check_yard_baseline import BLOCKS, STACKS, darkness, samples


def patches(z, scene, block):
    """블록 둘레 110m × 180m를 VV·VH로 잘라 장면 중앙값을 빼고, 궤도 방향을 셋째 층으로 붙인다."""
    out = np.empty((scene.size, 3, 11, 18), "f4")
    for n, (k, b) in enumerate(zip(scene, block)):
        ascending = z["orbit"][k] == 54
        top, left = round(sum(BLOCKS[b]) / 2 - 5.5), 25 if ascending else 28
        for c, name in enumerate(("vv", "vh")):
            db = 10 * np.log10(np.maximum(z[name][k][:, left:left + 18], 1e-6))
            out[n, c] = db[top:top + 11] - np.median(db[STACKS])
        out[n, 2] = ascending
    return out


def predict(x, y, train, test, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = x[train][:, :2].mean((0, 2, 3), keepdims=True), x[train][:, :2].std((0, 2, 3), keepdims=True)
    x = torch.tensor(np.concatenate([(x[:, :2] - mean) / std, x[:, 2:]], 1))
    net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                        nn.Conv2d(16, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
                        nn.AdaptiveAvgPool2d((11, 2)), nn.Flatten(), nn.Dropout(.4), nn.Linear(24 * 22, 1))
    step = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=3e-2)
    empty, used = np.flatnonzero(train & y), np.flatnonzero(train & ~y)
    for _ in range(350):
        i = np.r_[rng.choice(empty, 24), rng.choice(used, 40)]
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[i]).squeeze(1), torch.tensor(y[i], dtype=torch.float32))
        step.zero_grad()
        loss.backward()
        step.step()
    net.eval()
    with torch.no_grad():
        return net(x[test]).squeeze(1).numpy()


def compare(name, model, dark, y, when):
    found = lambda s, i: (s[i][y[i]] > np.quantile(s[i][~y[i]], .95)).mean()
    rng, days, everything = np.random.default_rng(0), np.unique(when), np.arange(y.size)
    draws = [np.concatenate([np.flatnonzero(when == d) for d in rng.choice(days, days.size)]) for _ in range(400)]
    low, high = np.percentile([found(model, i) - found(dark, i) for i in draws], (2.5, 97.5))
    print(f"{name}: 오경보 5%에서 밝기 {found(dark, everything):.0%}, 신경망 {found(model, everything):.0%} "
          f"(차이의 95% 구간 {low * 100:+.0f}~{high * 100:+.0f}%p)")


def main(path):
    z = {k: v for k, v in np.load(path).items()}
    scene, when, block, truth, _ = samples(z)
    dark = (darkness(z["vv"], z["orbit"]) + darkness(z["vh"], z["orbit"]))[scene, block]
    x = patches(z, scene, block)
    days = np.unique(when)
    fold = np.searchsorted(days, when) * 6 // days.size  # 기간을 여섯 토막으로 나눠 한 토막씩 시험
    for name, use in (("반쯤 찬 블록도 쓰는 것으로", truth < 2), ("반쯤 찬 블록 제외", truth >= 0)):
        y, model = truth[use] == 1, np.empty(use.sum())
        for f in range(6):
            test = fold[use] == f
            edge = when[use][test]
            train = (when[use] < edge.min() - 4) | (when[use] > edge.max() + 4)  # 같은 광학영상을 나눠 갖지 않게 띄운다
            model[test] = np.mean([predict(x[use], y, train, test, seed) for seed in range(3)], 0)
        compare(name, model, dark[use], y, when[use])


if __name__ == "__main__":
    main(sys.argv[1])
