"""레이더로 센 부산항 신항 접안 선박 수를 해양수산부 접안시간 기록과 부두별로 맞춰 본다.

    uv run --with numpy,rasterio check_berth_baseline.py 시설별실적.csv berth.npz

CSV는 https://www.data.go.kr/data/15133155/fileData.do 에서 받는다. 2025년 8월~2026년 7월 자료로 확인했다.
"""

from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np

from check_yard_baseline import API, ask, read, search

PORT = (477660, 3878040, 485870, 3884160)  # 신항 전체. 10m 격자로 612행 821열
# 안벽선의 시작 열·행, 끝 열·행, 물 쪽 방향과 부두별 구간(10m 단위). 광학영상에서 읽었다.
QUAYS = [((277, 249), (702, 249), (0, 1), {"3부두": (0, 110), "2부두": (110, 305), "1부두": (305, 425)}),
         ((356, 390), (707, 321), (-.196, -.981), {"6부두": (0, 105), "5부두": (110, 240), "4부두": (242, 358)}),
         ((182.5, 203), (182.5, 308), (1, 0), {"7부두": (0, 105)})]


def recorded(path):
    """한 달 동안의 접안시간 합을 그 달의 시간으로 나누면 평균 접안 척수가 된다."""
    with open(path, encoding="cp949", newline="") as f:
        rows = [(r["사용년월"], r["사용월"], r["시설명"], int(r["접안시간"])) for r in csv.DictReader(f)]
    months = sorted({r[:2] for r in rows})
    hours = sum(monthrange(int(y), int(m))[1] * 24 for y, m in months)
    piers = [p for *_, group in QUAYS for p in group]
    return months, {p: sum(h for *_, name, h in rows if name.startswith(f"신항 {p} ")) / hours for p in piers}


def download(path, months):
    first, last = ("-".join(months[i]) for i in (0, -1))
    scenes = [x for x in search("sentinel-1-rtc") if x["properties"]["sat:relative_orbit"] == 54
              and "vv" in x["assets"] and first <= x["properties"]["datetime"][:7] <= last]
    token = ask(f"{API}/sas/v1/token/sentinel1euwestrtc/sentinel1-grd-rtc")["token"]
    with ThreadPoolExecutor(8) as pool:
        power = np.stack(list(pool.map(read, [(x, "vv", token, PORT) for x in scenes])))[:, 0]
    np.savez_compressed(path, power=power[(power > 0).mean((1, 2)) > .9])


def along(power, start, end, out):
    """안벽 앞 10~40m 물 위의 밝기를 안벽을 따라 10m마다 재고 50m씩 고른다(dB)."""
    length = np.hypot(end[0] - start[0], end[1] - start[1])
    u = np.arange(length)
    x, y = (a + (b - a) * u / length for a, b in zip(start, end))
    strips = [power[:, np.rint(y + k * out[1]).astype(int), np.rint(x + k * out[0]).astype(int)] for k in (1, 2, 3, 4)]
    db = 10 * np.log10(np.maximum(np.mean(strips, 0), 1e-6))
    return np.stack([np.convolve(row, np.ones(5) / 5, "same") for row in db])


def split_level(values):
    """배와 물을 가르는 밝기를 두 무리의 차이가 가장 큰 곳으로 정한다(오츠 방법)."""
    count, edge = np.histogram(values, 200)
    mid, share = (edge[1:] + edge[:-1]) / 2, np.cumsum(count) / count.sum()
    mean = np.cumsum(count * mid) / count.sum()
    return mid[((mean[-1] * share - mean) ** 2 / np.maximum(share * (1 - share), 1e-9)).argmax()]


def ships(bright):
    """120m 이상 밝게 이어진 구간을 배로 센다. 370m보다 길면 여러 척이 붙은 것으로 본다."""
    edge = np.flatnonzero(np.diff(np.r_[0, bright.astype(int), 0]))
    return sum(max(1, round((b - a) / 37)) for a, b in zip(edge[::2], edge[1::2]) if b - a >= 12)


def main(records, cache):
    months, record = recorded(records)
    if not cache.exists():
        download(cache, months)
    power = np.load(cache)["power"]
    radar = {}
    for start, end, out, piers in QUAYS:
        db = along(power, start, end, out)
        level = split_level(db)
        for pier, (a, b) in piers.items():
            radar[pier] = np.array([ships(row[a:b] > level) for row in db])
    print(f"{'-'.join(months[0])}~{'-'.join(months[-1])}, 레이더 {len(power)}장(상승 궤도)")
    for pier in sorted(radar):
        n = radar[pier]
        print(f"신항 {pier}: 기록 {record[pier]:.2f}척, 레이더 {n.mean():.2f}척 (표준오차 {n.std() / n.size ** .5:.2f})")
    a, b = (np.array(v) for v in zip(*((record[p], radar[p].mean()) for p in radar)))
    print(f"합계: 기록 {a.sum():.1f}척, 레이더 {b.sum():.1f}척. 부두별 상관 {np.corrcoef(a, b)[0, 1]:.2f}, 평균 차이 {abs(a - b).mean():.2f}척")


if __name__ == "__main__":
    assert ships(np.repeat([True, False, True, False, True], [30, 5, 11, 5, 74])) == 3  # 한 척, 너무 짧음, 두 척
    main(Path(sys.argv[1]), Path(sys.argv[2]))
