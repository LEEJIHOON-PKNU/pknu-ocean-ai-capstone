"""신호를 끈 배 찾기 기준선: 작은 CNN이 잘라 놓은 레이더 위성사진 조각에서 배를 길이별로 몇 % 찾는가.
자료(로그인 필요 없음): https://doi.org/10.6084/m9.figshare.24309469 의 detection_tiles.zip,
                       https://doi.org/10.6084/m9.figshare.24309475 의 bar_chart_by_country.csv.zip
실행: uv run --with torch,zarr,pandas dark_ships.py <detection_tiles를 푼 폴더> bar_chart_by_country.csv
"""
import sys

import numpy as np
import pandas as pd
import torch
import zarr
from torch import nn

sea = pd.read_csv(sys.argv[2]).set_index("eez_iso3").loc["KOR"]
dark, seen = sea.unmatched_fishing, sea.matched_fishing + sea.matched_unknown_likelyfish
print(f"한국 해역에서 위성에 잡힌 어선 가운데 위치 신호와 맞지 않은 비율(2017~2021년): {dark / (dark + seen):.0%}")

data = zarr.open_group(sys.argv[1] + "/detection_tiles_v4.zarr", mode="r")
part = zarr.open_group(sys.argv[1] + "/detection_tiles_v4.zarr.index", mode="r")  # 자료를 만든 곳이 나눈 학습·시험 구분
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
tiles = torch.tensor(data["tiles"][:].astype("f4") / 255).permute(0, 3, 1, 2).to(device)
ship, length = data["presence"][:] == 1, data["length_m"][:].astype("f4")
label = torch.tensor(ship.astype("f4")).to(device)
train, check, test = (part[k][:] for k in ("train/0/train", "train/0/validation", "test/base"))
assert not set(test) & (set(train) | set(check))


def scores(net, rows):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(tiles[rows[i : i + 512]])[:, 0] for i in range(0, len(rows), 512)]).cpu().numpy()


groups = {"25m 미만": (0.1, 25), "25~50m": (25, 50), "50m 이상": (50, 1000)}
table = []
for seed in range(3):
    torch.manual_seed(seed)
    layers, width = [], 2
    for w in (16, 32, 64, 128):
        layers += [nn.Conv2d(width, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
        width = w
    net = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(0.4), nn.Linear(width * 25, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    for _ in range(5):
        net.train()
        for rows in torch.tensor(train)[torch.randperm(len(train))].split(128):
            x = tiles[rows]
            x = x.flip(2) if torch.rand(1) < 0.5 else x
            x = x.flip(3) if torch.rand(1) < 0.5 else x
            loss = nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], label[rows])
            opt.zero_grad(); loss.backward(); opt.step()
    limit = np.quantile(scores(net, check)[~ship[check]], 0.95)  # 시험 자료를 보지 않고 헛경보 5% 문턱을 정한다
    s = scores(net, test)
    row = {"헛경보": (s[~ship[test]] > limit).mean()}
    for name, (a, b) in groups.items():
        row[name] = (s[ship[test] & (length[test] >= a) & (length[test] < b)] > limit).mean()
    table.append(row)
table = pd.DataFrame(table)
print("시험한 배의 수", {k: int((ship[test] & (length[test] >= a) & (length[test] < b)).sum()) for k, (a, b) in groups.items()})
print((table * 100).round(1).to_string())
print("평균", (table.mean() * 100).round(0).to_dict())
