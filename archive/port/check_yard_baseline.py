"""부산항 신항 7부두의 빈 장치장 블록을 레이더 밝기만으로 찾는 기준선을 공개 위성영상에서 다시 계산한다.

    uv run --with numpy,rasterio check_yard_baseline.py yard.npz

yard.npz가 없으면 영상을 내려받아 만들고, 있으면 그대로 쓴다.
정답은 가까운 날의 광학영상 색에서 자동으로 만든 것이다. 사람이 따로 확인한 정답이 아니다.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import numpy as np

API = "https://planetarycomputer.microsoft.com/api"
START, END = "2024-04-15", "2026-12-21"
YARD = (478880, 3880280, 479530, 3882260)  # 좌·하·우·상(EPSG:32652). 10m 격자로 198행 65열
AROUND = (478160, 3879660, 481160, 3882660)  # 구름을 판정할 주변 3km
# 광학영상에서 맨땅 띠의 간격을 재어 맞춘 블록 경계(행). 북쪽 14개와 남쪽 9개다.
BLOCKS = [(32.6 + 3.83 * i, 36.43 + 3.83 * i) for i in range(14)] + [(86.8 + 3.9 * i, 90.7 + 3.9 * i) for i in range(9)]
STACKS = slice(33, 121)  # 장치장이 있는 행


def ask(url, body=None):
    request = Request(url, body and json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "python"})
    with urlopen(request, timeout=60) as reply:
        return json.load(reply)


def search(collection):
    found = ask(f"{API}/stac/v1/search", {
        "collections": [collection], "intersects": {"type": "Point", "coordinates": [128.785, 35.07]},
        "datetime": f"{START}T00:00:00Z/{END}T23:59:59Z", "limit": 1000})
    assert not any(link["rel"] == "next" for link in found["links"]), "검색 결과가 잘렸다"
    return sorted(found["features"], key=lambda item: item["properties"]["datetime"])


def read(job):
    import rasterio
    from rasterio.windows import from_bounds

    item, asset, token, box = job
    for left in (2, 1, 0):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="20"), \
                    rasterio.open(f"/vsicurl/{item['assets'][asset]['href']}?{token}") as src:
                window = from_bounds(*box, src.transform).round_offsets().round_lengths()
                return src.read(window=window, boundless=True, fill_value=0)
        except rasterio.errors.RasterioIOError:
            if not left:
                raise


def download(path):
    day = lambda item: item["properties"]["datetime"][:10]
    optical = {day(x): x for x in search("sentinel-2-l2a") if "T52SDD" in x["id"]}
    radar = [x for x in search("sentinel-1-rtc")
             if x["properties"]["sat:relative_orbit"] in (54, 61) and {"vv", "vh"} <= x["assets"].keys()]
    s2 = ask(f"{API}/sas/v1/token/sentinel2l2a01/sentinel2-l2")["token"]
    s1 = ask(f"{API}/sas/v1/token/sentinel1euwestrtc/sentinel1-grd-rtc")["token"]
    with ThreadPoolExecutor(14) as pool:
        scl = dict(zip(optical, pool.map(read, [(x, "SCL", s2, AROUND) for x in optical.values()])))
        # 3 구름 그림자, 8·9 구름. 10(옅은 구름)은 맑은 날에도 자주 붙어 쓰지 않는다.
        clear = [d for d, s in scl.items() if (s > 0).mean() > .95 and np.isin(s, (3, 8, 9)).mean() < .12]
        rgb = np.stack(list(pool.map(read, [(optical[d], "visual", s2, YARD) for d in clear])))
        vv, vh = (np.stack(list(pool.map(read, [(x, p, s1, YARD) for x in radar])))[:, 0] for p in ("vv", "vh"))
    seen = (np.minimum(vv, vh) > 0).mean((1, 2)) > .9
    np.savez_compressed(path, passes=list(optical), clear=clear, rgb=rgb, vv=vv[seen], vh=vh[seen],
                        radar=np.array([day(x) for x in radar])[seen],
                        orbit=np.array([x["properties"]["sat:relative_orbit"] for x in radar])[seen])


def per_block(rows):
    """행마다 구한 값을 블록별 평균으로 바꾼다. 이웃 블록이 섞이지 않게 양 끝 0.45행씩 뺀다."""
    r = np.arange(rows.shape[-1])
    weights = [np.clip(np.minimum(r + 1, b - .45) - np.maximum(r, a + .45), 0, 1) for a, b in BLOCKS]
    return np.stack([(rows * w).sum(-1) / w.sum() for w in weights], -1)


def label(rgb):
    """맨땅 화소 비율로 빈 블록 1, 쓰는 블록 0, 반쯤 찬 블록 -1을 매긴다. 둘째 값은 그 날을 쓸 만큼 밝은지다.

    맨땅은 밝은 황갈색이다. 색비율 기준은 맨땅이 확실한 행 221개의 중앙값(빨강 .40, 초록 .33)이다.
    """
    c = rgb[..., 29:43].astype(float)
    total = np.maximum(c.sum(1), 1)
    typical = np.median(total[:, STACKS], (1, 2))
    ground = ((abs(c[:, 0] / total - .40) < .03) & (abs(c[:, 1] / total - .33) < .015)
              & (total > .95 * typical[:, None, None]))
    share = per_block(ground.mean(2))
    change = (c[:, 0] - c[:, 1]).std(2)
    even = per_block(change / np.median(change[:, STACKS], 1, keepdims=True))
    empty = (share >= .6) | (even < .5) & (share >= .2)  # 뒤 조건은 옆 블록 그늘이 드리운 맨땅
    used = (share < .3) & (even > .75)
    return np.where(empty, 1, np.where(used, 0, -1)), typical >= .6 * np.median(typical)


def darkness(power, orbit):
    """블록이 그 장면의 다른 블록보다 얼마나 어두운지(dB). 두 궤도는 보는 방향이 달라 읽을 열도 다르다."""
    rows = np.where((orbit == 54)[:, None], power[..., 27:42].mean(2), power[..., 30:45].mean(2))
    db = 10 * np.log10(np.maximum(per_block(rows), 1e-6))
    return np.median(db, 1, keepdims=True) - db


def score(dark, empty, when):
    def once(i):
        hit, rest = dark[i][empty[i]], dark[i][~empty[i]]
        return (hit > np.quantile(rest, .95)).mean(), (hit[:, None] > rest).mean()

    rng, days = np.random.default_rng(0), np.unique(when)
    draws = [np.concatenate([np.flatnonzero(when == d) for d in rng.choice(days, days.size)]) for _ in range(400)]
    low, high = np.percentile([once(i) for i in draws if empty[i].sum() > 3], (2.5, 97.5), axis=0)
    found, auc = once(np.arange(empty.size))
    return f"오경보 5%에서 찾은 비율 {found:.0%} (95% 구간 {low[0]:.0%}~{high[0]:.0%}), AUC {auc:.3f} ({low[1]:.2f}~{high[1]:.2f})"


def samples(z):
    """레이더 장면·블록마다 가장 가까운 맑은 날의 상태를 붙인다. 4일 넘게 차이 나면 버린다."""
    state, bright = label(z["rgb"])
    day = np.array([date.fromisoformat(d).toordinal() for d in z["clear"]])[bright]
    state = state[bright]
    rows = []
    for k, t in enumerate(date.fromisoformat(d).toordinal() for d in z["radar"]):
        near = np.abs(day - t).argmin()
        gap = abs(day[near] - t)
        if gap <= 4 and t >= date(2024, 8, 1).toordinal():  # 개장 직후에는 장치장이 덜 차서 뺀다
            rows += [(k, t, b, s, gap) for b, s in enumerate(state[near])]
    return np.array(rows).T


def longest_gap(days):
    days = sorted(date.fromisoformat(d).toordinal() for d in days)
    return max(b - a for a, b in zip(days, days[1:]))


def main(path):
    if not path.exists():
        download(path)
    z = np.load(path)
    print(f"광학위성 통과 {len(z['passes'])}일 중 맑은 날 {len(z['clear'])}일({len(z['clear']) / len(z['passes']):.0%})")
    state, bright = label(z["rgb"])
    optical = {d: s for d, s, ok in zip(z["clear"].tolist(), state, bright) if ok}
    radar = set(z["radar"].tolist())
    # 레이더 두 궤도를 모두 쓸 수 있는 2025년 8월 12일부터 센다.
    gaps = [longest_gap(d for d in days if d >= "2025-08-12") for days in (optical, radar, radar | optical.keys())]
    print("2025년 8월 12일 이후 가장 긴 공백: 맑은 광학 {}일, 레이더 {}일, 둘을 합치면 {}일".format(*gaps))
    print("2026년 5월 이후 빈 블록:", " | ".join(
        f"{d[5:]} {'·'.join(str(b + 1) for b in np.flatnonzero(s == 1)) or '없음'}" for d, s in optical.items() if d >= "2026-05-01"))
    scene, when, block, truth, gap = samples(z)
    print(f"레이더 {np.unique(scene).size}장, 광학과 평균 {gap.mean():.1f}일 차이. "
          f"빈 블록 {(truth == 1).sum()}건, 쓰는 블록 {(truth == 0).sum()}건, 반쯤 찬 블록 {(truth == -1).sum()}건")
    dark = (darkness(z["vv"], z["orbit"]) + darkness(z["vh"], z["orbit"]))[scene, block]
    orbit = z["orbit"][scene]
    for name, use in (("반쯤 찬 블록도 쓰는 것으로", truth < 2), ("반쯤 찬 블록 제외", truth >= 0),
                      ("  제외, 상승 궤도 54", (truth >= 0) & (orbit == 54)), ("  제외, 하강 궤도 61", (truth >= 0) & (orbit == 61))):
        print(f"{name}: {score(dark[use], truth[use] == 1, when[use])}")


if __name__ == "__main__":
    assert len(BLOCKS) == 23 and np.allclose(per_block(np.ones(198)), 1)
    main(Path(sys.argv[1]))
