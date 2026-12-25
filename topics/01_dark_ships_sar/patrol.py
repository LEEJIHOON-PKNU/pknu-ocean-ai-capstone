"""순찰할 해역 고르기 기준선: 한국 부근 해역의 5%만 순찰할 때 신호 없는 어선을 몇 % 만나는가.
자료: https://doi.org/10.6084/m9.figshare.24309475 의 industrial_vessels_v20240102.csv.zip (1.7GB, 로그인 필요 없음)
실행: uv run --with pandas,pyarrow,scipy,scikit-learn patrol.py industrial_vessels_v20240102.csv.zip
"""
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingRegressor

SOUTH, NORTH, WEST, EAST, STEP = 32.0, 38.5, 124.0, 131.0, 0.1  # 중국·일본·북한 쪽 바다도 일부 들어간다
box = zipfile.ZipFile(sys.argv[1])
name = next(n for n in box.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
columns = {"scene_id": pa.string(), "timestamp": pa.string(), "lat": pa.float64(), "lon": pa.float64(),
           "fishing_score": pa.float32(), "length_m": pa.float32(), "matched_category": pa.string()}
near = []
for batch in pv.open_csv(box.open(name), pv.ReadOptions(block_size=32 << 20),
                         convert_options=pv.ConvertOptions(include_columns=list(columns), column_types=columns)):
    inside = [pc.greater_equal(batch["lat"], SOUTH), pc.less(batch["lat"], NORTH), pc.greater_equal(batch["lon"], WEST), pc.less(batch["lon"], EAST)]
    near.append(pa.Table.from_batches([batch]).filter(pc.and_(pc.and_(*inside[:2]), pc.and_(*inside[2:]))))
ships = pa.concat_tables(near).to_pandas()
dark = ships.matched_category == "unmatched"
print(f"2017~2021년 사진 {ships.scene_id.nunique():,}장, 배 {len(ships):,}척, 신호 없는 배 {dark.mean():.0%}")
print(f"25m 미만인 비율: 신호 없는 배 {(ships.length_m[dark] < 25).mean():.0%}, 신호 있는 배 {(ships.length_m[~dark] < 25).mean():.0%}")

time = pd.to_datetime(ships.timestamp.str[:19])
month = (time.dt.year - 2017) * 12 + time.dt.month - 1
row, col = ((ships.lat - SOUTH) / STEP).astype(int), ((ships.lon - WEST) / STEP).astype(int)
size = (60, round((NORTH - SOUTH) / STEP), round((EAST - WEST) / STEP))
# 시험 연도(2020~2021년, month >= 36) 누수를 막기 위해 2017~2019년 학습 구간만으로 해역 마스크를 만든다.
sea = np.zeros(size[1:], bool)
in_train = month < 36
sea[row[in_train], col[in_train]] = True  # 학습 3년 동안 배가 한 번이라도 잡힌 칸
count = np.zeros(size)
boat = dark & (ships.fishing_score >= 0.5)
np.add.at(count, (month[boat], row[boat], col[boat]), 1)
pick, test = int(sea.sum() * 0.05), range(36, 60)  # 2020~2021년으로 시험한다
print(f"주의: 위경도 상자({SOUTH}~{NORTH}N, {WEST}~{EAST}E) 기준이며 한국 EEZ 외 주변 해역이 포함된다. 학습 해역 {sea.sum()}칸 중 {pick}칸(5%) 선택")


def caught(guess):
    """달마다 짐작이 큰 순서로 해역의 5%를 골랐을 때 그 안에 들어온 어선의 비율."""
    return np.mean([count[t][sea][np.argsort(-guess(t)[sea], kind="stable")[:pick]].sum() / count[t].sum() for t in test])


def clues(t):
    past = [count[t - 1], count[t - 2], count[t - 12], count[:t].mean(0), count[t % 12 : t : 12].mean(0)]
    wide = [gaussian_filter(p, 1.5) for p in past]
    where = np.meshgrid(np.arange(size[1]), np.arange(size[2]), indexing="ij")
    return np.stack([*past, *wide, *where, np.full(size[1:], np.sin(t % 12 * np.pi / 6)), np.full(size[1:], np.cos(t % 12 * np.pi / 6))], -1)[sea]


train = range(12, 36)
model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
model.fit(np.concatenate([clues(t) for t in train]), np.concatenate([np.log1p(count[t][sea]) for t in train]))


def learned(t):
    guess = np.zeros(size[1:])
    guess[sea] = model.predict(clues(t))
    return guess


rng = np.random.default_rng(0)
print(f"해역 {sea.sum()}칸 가운데 {pick}칸(5%)을 순찰할 때 만나는 신호 없는 어선")
for how, guess in {"무작위로 고름": lambda t: rng.random(size[1:]), "지난달 많았던 곳": lambda t: count[t - 1], "그때까지 많았던 곳": lambda t: count[:t].sum(0),
                   "간단한 모델": learned, "그달 위치를 미리 다 알 때": lambda t: count[t]}.items():
    print(f"  {how:14s} {caught(guess):.0%}")
