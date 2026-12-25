"""충돌 회피 기준선: 배들의 실제 하루 기록에서 그대로 가면 바짝 스칠 만남을 찾고, 사람이 결국 얼마나 떨어져 지나갔는지 잰다.
자료(로그인 필요 없음): https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/index.html 의 하루치 zip(약 400MB, 미국 바다)
실행: uv run --with pandas,pyarrow,scipy ship_encounters.py AIS_2024_07_10.zip
"""
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

NEAR, KNOT = 0.926, 1.852 / 60  # 0.5해리(km), 1노트로 1분 동안 가는 거리(km)
box = zipfile.ZipFile(sys.argv[1])
d = pd.read_csv(box.open(box.namelist()[0]), usecols=["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "Length"], engine="pyarrow")
d = d[(d.Length >= 50) & (d.SOG < 40)]
d["minute"] = (pd.to_datetime(d.BaseDateTime) - pd.to_datetime(d.BaseDateTime).min().normalize()).dt.total_seconds() / 60
clock, place = np.arange(1440), []
for _, ship in d.sort_values("minute").groupby("MMSI"):
    if len(ship) > 30 and (ship.SOG > 5).mean() > 0.1:
        at = np.stack([np.interp(clock, ship.minute, ship[c]) for c in ("LAT", "LON")], -1)
        after = np.searchsorted(ship.minute, clock).clip(1, len(ship) - 1)
        gap = ship.minute.to_numpy()[after] - ship.minute.to_numpy()[after - 1]
        at[(gap > 5) | (clock < ship.minute.iloc[0]) | (clock > ship.minute.iloc[-1])] = np.nan  # 5분 넘게 끊긴 곳은 쓰지 않는다
        place.append(at)
place = np.array(place)  # 배, 분, (위도, 경도)
move = np.full_like(place, np.nan)
move[:, 3:] = (place[:, 3:] - place[:, :-3]) * 111.2 / 3  # 지난 3분의 평균 속도(북쪽, 동쪽 km/분)
move[..., 1] *= np.cos(np.radians(place[..., 0]))
lat, lon = np.radians(place).transpose(2, 0, 1)
globe = 6371 * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)  # 가까운 배를 찾는 데만 쓴다
speed, course = np.hypot(move[..., 0], move[..., 1]), np.degrees(np.arctan2(move[..., 1], move[..., 0]))
turned = lambda a, b: np.abs((a - b + 180) % 360 - 180)
steady = np.zeros(speed.shape, bool)
steady[:, 8:] = turned(course[:, 8:], course[:, 3:-5]) < 3  # 5분 전과 방향이 같다

met = {}
for m in range(8, 1440 - 30):
    ships = np.flatnonzero((speed[:, m] > 5 * KNOT) & steady[:, m])
    pairs = cKDTree(globe[ships, m]).query_pairs(20, output_type="ndarray") if len(ships) > 1 else np.empty((0, 2), int)
    a, b = ships[pairs[:, 0]], ships[pairs[:, 1]]
    apart = (place[b, m] - place[a, m]) * 111.2
    apart[:, 1] *= np.cos(np.radians(place[a, m, 0]))
    drift = move[b, m] - move[a, m]
    closing = (drift**2).sum(1)
    left = -(apart * drift).sum(1) / np.maximum(closing, 1e-9)  # 가장 가까워질 때까지 남은 시간(분)
    miss = np.hypot(*(apart + drift * left[:, None]).T)
    for i in np.flatnonzero((left > 10) & (left < 15) & (miss < NEAR) & (closing > (5 * KNOT) ** 2)):
        met.setdefault((a[i], b[i]), (m, miss[i]))

passed, helm, wrong = [], [], []
for (a, b), (m, miss) in met.items():
    gap = (place[b, m : m + 30] - place[a, m : m + 30]) * 111.2
    gap = np.hypot(gap[:, 0], gap[:, 1] * np.cos(np.radians(place[a, m, 0])))
    if np.isfinite(gap).all():
        end = gap.argmin()
        passed.append(gap[end])
        helm.append(max(turned(course[s, m : m + end + 1], course[s, m]).max() for s in (a, b)))
        wrong.append(abs(gap[end] - miss))
passed, helm, wrong = np.array(passed) / 1.852, np.array(helm), np.array(wrong) / 1.852
assert np.median(wrong[helm < 5]) < 0.1  # 아무도 방향을 바꾸지 않았다면 예상한 거리로 지나가야 한다
print(f"{box.namelist()[0]}: 길이 50m 이상이고 움직인 배 {len(place):,}척, 10~15분 뒤 0.5해리 안으로 스칠 만남 {len(passed):,}건")
print(f"실제로 지나간 거리의 중앙값 {np.median(passed):.2f}해리, 그대로 0.5해리 안을 지나간 만남 {(passed < 0.5).mean():.0%}, 한쪽이라도 10도 넘게 튼 만남 {(helm > 10).mean():.0%}")
