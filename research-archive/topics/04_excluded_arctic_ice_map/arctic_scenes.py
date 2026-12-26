"""시범운항선이 북극해를 지난 때(2026년 8월 31일~9월 9일) 앞뒤로 북극항로를 찍은 레이더 위성사진이 몇 장 공개돼 있는지 센다.
자료(로그인 필요 없음): https://planetarycomputer.microsoft.com/dataset/sentinel-1-grd
실행: python3 arctic_scenes.py
"""
import json
import urllib.request

SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SEAS = {"베링해협·축치해": [-180, 66, -165, 72], "축치해 서쪽": [172, 68, 180, 72], "동시베리아해": [150, 69, 172, 76],
        "랍테프해": [110, 72, 150, 79], "카라해": [60, 70, 100, 80]}  # 서쪽, 남쪽, 동쪽, 북쪽 끝
LIMIT = 250

every = {}
for sea, box in SEAS.items():
    ask = {"collections": ["sentinel-1-grd"], "bbox": box, "datetime": "2026-08-29/2026-09-10", "limit": LIMIT}
    request = urllib.request.Request(SEARCH, json.dumps(ask).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as r:
        found = json.load(r)["features"]
    assert len(found) < LIMIT, "한 번에 받을 수 있는 수를 넘었다"
    every |= {f["id"]: f["properties"] for f in found}
    print(f"{sea} {len(found)}장, 사진이 있는 날 {len({f['properties']['datetime'][:10] for f in found})}일")
wide = sum(p["sar:instrument_mode"] == "EW" for p in every.values())
print(f"겹친 것을 빼면 {len(every)}장, 그중 학습 자료와 같은 방식(EW)으로 찍은 사진 {wide}장")
