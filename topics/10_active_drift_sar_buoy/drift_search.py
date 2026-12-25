"""실종자 수색 기준선: 바다에 실제로 떠다닌 부표를 실종자로 보고, 정해진 모양으로 수색하면 몇 %를 찾는가.
가까이 떠 있던 부표 두 개로, 신고 뒤 GPS 부표를 던져 함께 흘려보내면 얼마나 나아지는지도 잰다.
자료(로그인 필요 없음): https://registry.opendata.aws/noaa-oar-hourly-gdp/ 에서 한국 부근만 골라 받는다
실행: uv run --python 3.12 --with numpy,numcodecs drift_search.py 내려받을_폴더
"""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/latest/gdp-v2.01.1.zarr/"
POINTS, BUOYS = 197214787, 19396
# shortcut: 2.01.1판에서 한국 부근이 든 조각만 적었다. 판이 바뀌면 range(512)로 한 번 훑어 다시 찾는다
PIECES = [int(p) for p in """1 3 4 7 9 13 21 23 28 30 31 33 34 35 39 40 45 50 51 52 53 59 63 66
67 69 71 72 74 75 82 83 87 89 91 92 93 96 98 102 104 105 106 108 111 112 116 118
120 125 126 128 144 145 146 148 149 150 151 154 155 156 157 158 159 160 162 164 165 166 167 169
170 173 174 175 177 178 180 181 182 183 184 185 188 189 197 201 202 203 209 210 211 213 215 218
219 220 222 223 224 225 227 229 232 234 238 239 240 243 244 246 248 249 253 254 255 285 288 290
292 294 301 314 315 325 328 329 333 350 352 353 358 374 375 377 378 379 415 416 421 448 449 454
455 457 480 482 483 486 488 489""".split()]
SPEED, HOURS, WIDTH, ERROR = 37, 6, 1.0, 1.0  # 경비함정 시속 km, 수색 시간, 한 번 지나갈 때 보이는 폭 km, 신고 위치 오차 km
PAST, NEXT = 6, 24  # 실종 앞뒤로 기록이 이어져 있어야 하는 시간


def fetch(name, piece, kind, size=385186):
    from numcodecs import Blosc
    for wait in (0, 2, 10, 30):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(f"{ROOT}{name}/{piece}", timeout=15) as r:
                return np.frombuffer(Blosc().decode(r.read()), kind)[: POINTS - piece * size]
        except OSError as e:
            print(f"{name}/{piece} 받기 실패({e}), 다시 시도한다", file=sys.stderr)
    raise SystemExit("자료 서버가 답하지 않는다. 나중에 다시 실행한다.")


def near_korea(piece):
    lat, lon = fetch("lat", piece, "<f8"), fetch("lon", piece, "<f8")
    here = np.flatnonzero((lat > 32) & (lat < 39) & (lon > 124) & (lon < 133))
    return here + piece * 385186, lat[here], lon[here], fetch("time", piece, "<f8")[here] if len(here) else lat[:0]


def cases(folder):
    """사례마다 실종 6시간 전부터 24시간 뒤까지 한 시간 간격 위치. 실종된 곳이 (0, 0)이고 단위는 km."""
    path = Path(folder) / "cases.npz"
    if not path.exists():
        with ThreadPoolExecutor(40) as pool:
            at, lat, lon, when = map(np.concatenate, zip(*pool.map(near_korea, PIECES)))
        owner = np.searchsorted(np.cumsum(fetch("rowsize", 0, "<i4", BUOYS)), at, side="right")
        cloth = {p: fetch("drogue_status", p, "|i1", 1540741) for p in np.unique(at // 1540741)}
        row = np.arange(len(at) - PAST - NEXT)
        whole = (owner[row] == owner[row + PAST + NEXT]) & (when[row + PAST + NEXT] - when[row] == (PAST + NEXT) * 3600)
        row = row[whole & (when[row] // 3600 % 24 == 0)] + PAST  # 하루에 하나씩, 모두 같은 시각에 시작한다
        near = row[:, None] + np.arange(-PAST, NEXT + 1)
        track = np.stack([(lon[near] - lon[row, None]) * np.cos(np.radians(lat[row, None])), lat[near] - lat[row, None]], -1) * 111.2
        Path(folder).mkdir(exist_ok=True)
        np.savez_compressed(path, track=track, buoy=owner[row], when=when[row].astype("datetime64[s]"), lat=lat[row], lon=lon[row],
                            cloth=np.array([cloth[a // 1540741][a % 1540741] for a in at[row]], bool))
    return np.load(path)


def square():
    """가운데서 바깥으로 넓혀 가는 네모(수색에서 쓰는 확장 사각형)를 1분 간격 위치로 만든다."""
    points, leg = [np.zeros(2)], 1
    while len(points) < 200:
        for turn in range(2):
            points.append(points[-1] + np.array([(1, 0), (0, 1), (-1, 0), (0, -1)][(len(points) - 1) % 4]) * WIDTH * leg)
        leg += 1
    points = np.array(points)
    gone = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    now = np.arange(0, HOURS, 1 / 60) * SPEED
    assert gone[-1] > now[-1]
    return np.c_[np.interp(now, gone, points[:, 0]), np.interp(now, gone, points[:, 1])]


def moved(tracks, hours):
    """실종된 곳에서 hours 시간 뒤까지 흘러간 자리."""
    clock = np.arange(-PAST, NEXT + 1)
    return np.stack([[np.interp(hours, clock, t[:, k]) for k in (0, 1)] for t in tracks]).transpose(0, 2, 1)


def found(tracks, start, middle, tries=1):
    """middle을 가운데로 삼아 네모를 돌 때 만나는 비율. 신고 위치 오차는 사례마다 tries번 새로 뽑아 평균한다."""
    path, dice = square(), np.random.default_rng(0)
    gap = middle + path - moved(tracks, start + np.arange(len(path)) / 60)
    return np.mean([(np.hypot(*(gap + dice.normal(0, ERROR, (len(gap), 1, 2))).transpose(2, 0, 1)) < WIDTH / 2).any(1).mean() for _ in range(tries)])


def neighbours(data):
    """같은 시각에 가장 가까이 떠 있던 다른 부표와 그 거리."""
    pairs = []
    for when in np.unique(data["when"]):
        k = np.flatnonzero(data["when"] == when)
        spot = np.c_[data["lon"][k] * np.cos(np.radians(data["lat"][k].mean())), data["lat"][k]] * 111.2
        far = np.hypot(*(spot[:, None] - spot).transpose(2, 0, 1)) + np.diag(np.full(len(k), np.inf))
        pairs += [(k[a], k[b], far[a, b]) for a, b in enumerate(far.argmin(1)) if far[a, b] < 20]
    person, float_, far = np.array(pairs).T
    return person.astype(int), float_.astype(int), far


if __name__ == "__main__":
    data = cases(sys.argv[1])
    tracks, buoy = data["track"], data["buoy"]
    far = np.median(np.hypot(*tracks[:, [PAST + 6, PAST + 12, PAST + 24]].transpose(2, 0, 1)), 0)
    print(f"부표 {len(np.unique(buoy))}개, 사례 {len(tracks):,}건, {data['when'].min().astype('M8[D]')}~{data['when'].max().astype('M8[D]')}. "
          f"흘러간 거리의 중앙값은 6시간 {far[0]:.1f}km, 12시간 {far[1]:.1f}km, 24시간 {far[2]:.1f}km")
    busan = (abs(data["lat"] - 35.05) < 0.35) & (abs(data["lon"] - 129.1) < 0.5)
    print(f"부산 앞 약 50km 안에서 시작한 사례는 {busan.sum()}건뿐이다")
    flow = -tracks[:, :1] / PAST  # 실종 직전 6시간 동안 한 시간에 흘러간 거리
    for start in (3, 6, 12):
        for name, who in (("전체", data["cloth"] >= 0), ("물속 천이 떨어져 바람을 더 타는 부표", ~data["cloth"])):
            t = tracks[who]
            print(f"{start}시간 뒤에 시작해 {HOURS}시간 수색, {name}: 신고 위치 둘레 {found(t, start, 0):.0%}, 직전 흐름만큼 옮긴 곳 "
                  f"{found(t, start, flow[who] * start):.0%}, 실제로 흘러간 곳 {found(t, start, moved(t, np.array([start]))):.0%}")

    person, float_, far = neighbours(data)
    late, minutes = 1, np.arange(len(square())) / 60  # 신고 1시간 뒤 신고 위치에 던진다. 그 전 1시간은 부표와 같은 빠르기로 흘렀다고 본다
    rng_err = np.random.default_rng(7)
    for low, high in ((0, 3), (3, 10), (10, 20)):
        k = (far >= low) & (far < high)
        a, b = person[k], float_[k]
        pair_keys = np.array([f"{min(p)}-{max(p)}" for p in zip(buoy[a], buoy[b])])
        unique_pairs, first_idx = np.unique(pair_keys, return_index=True)
        same_drogue = data["cloth"][a] == data["cloth"][b]
        diff_drogue = ~same_drogue
        print(f"--- 부표 간격 {low}~{high}km: 고유 {len(unique_pairs)}쌍 (양방향·일별 표본 {k.sum()}건 | 동일 드로그 {same_drogue.sum()}건, 서로 다른 드로그 {diff_drogue.sum()}건) ---")
        for start in (3, 6, 12):
            dropped, there = moved(tracks[b], np.array([late])), moved(tracks[b], np.array([start]))
            # 투하 지연 1시간을 보정한 부표 추정 중심 (t=start 시점과 수색 전 구간)
            est_start = (there - dropped)[:, 0] + ((there - dropped)[:, 0] / (start - late)) * late
            middle = moved(tracks[b], start + minutes) - dropped + (there - dropped) / (start - late) * late
            # 오차 비교: (1) 직전 6시간 물살 추정, (2) t=0 동시 출발 이상적 부표, (3) 1시간 지연+1km 신고오차 현실 부표
            err_flow = np.hypot(*(tracks[a, PAST + start] - flow[a, 0] * start).T)
            err_ideal = np.hypot(*(tracks[a, PAST + start] - tracks[b, PAST + start]).T)
            noise = rng_err.normal(0, ERROR, (len(a), 2))
            err_real = np.hypot(*(tracks[a, PAST + start] - (est_start + noise)).T)
            # 고유 쌍 단위 평균(양방향·연속일 중복 편향 제거)
            pair_win = np.mean([np.mean(err_real[pair_keys == u] < err_flow[pair_keys == u]) > 0.5 for u in unique_pairs])
            hit_flow = found(tracks[a], start, flow[a] * start, 20)
            hit_buoy = found(tracks[a], start, middle, 20)
            extra = ""
            if diff_drogue.any():
                e_same = np.median(err_ideal[same_drogue])
                e_diff = np.median(err_ideal[diff_drogue])
                extra = f" | 동일드로그 오차 {e_same:.2f}km vs 다른드로그 {e_diff:.2f}km"
            print(f"  {start:2d}시간 뒤: 발견율 직전물살 {hit_flow:.0%} -> 부표동화 {hit_buoy:.0%} | "
                  f"중앙오차 물살 {np.median(err_flow):.1f}km / 동시부표 {np.median(err_ideal):.1f}km / 지연+오차부표 {np.median(err_real):.1f}km | "
                  f"고유쌍 승률 {pair_win:.0%}{extra}")
