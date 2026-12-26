"""북극항로 위성 촬영 기준선: 2026년 8월~10월 중순, 사진이 찍힐 만큼 하늘이 맑은 시간이 해역마다 얼마나 되는가.
자료(로그인 필요 없음): https://open-meteo.com/en/docs/historical-weather-api (직접 내려받는다)
실행: uv run --with numpy arctic_clouds.py
"""
import json
import urllib.request

import numpy as np

SEAS = {"부산 앞바다": (35.0, 129.3), "베링 해협": (65.8, -168.8), "축치해": (69.5, -175), "동시베리아해": (72, 160), "랍테프해": (75, 130),
        "빌키츠키 해협": (77.9, 103), "카라해": (75, 75), "바렌츠해": (72, 45)}
lat, lon = (",".join(str(p[i]) for p in SEAS.values()) for i in (0, 1))
ask = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2026-08-01&end_date=2026-10-15&hourly=cloud_cover"
with urllib.request.urlopen(ask, timeout=60) as r:
    places = json.load(r)
for sea, place in zip(SEAS, places, strict=True):
    cloud = np.array(place["hourly"]["cloud_cover"], float)
    assert np.isfinite(cloud).all()
    print(f"{sea} {len(cloud):,}시간 가운데 구름이 20% 이하인 시간 {(cloud <= 20).mean():.0%}, 평균 구름 {cloud.mean():.0f}%")
