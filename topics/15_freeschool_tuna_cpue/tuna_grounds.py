"""참치 어장 고르기 기준선: 인도양 선망어선의 지난 어획만 보고 다음 달 바다의 5%를 고르면 어획의 몇 %가 들어오는가.
자료(로그인 필요 없음): https://iotc.org/data/datasets/latest/CE/All 에서 받은 zip
실행: uv run --with numpy tuna_grounds.py 받은_파일.zip
"""
import csv
import io
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np

catch, korea = defaultdict(Counter), 0.0
with zipfile.ZipFile(sys.argv[1]) as box:
    name = next(n for n in box.namelist() if "-CA-" in n)
    for r in csv.DictReader(io.TextIOWrapper(box.open(name), "utf8")):
        if r["FISHERY_GROUP_CODE"] == "PS" and int(r["YEAR"]) >= 2005 and r["CATCH_UNIT_CODE"] == "MT" and r["MONTH_START"] == r["MONTH_END"]:
            tons = float(r["CATCH"] or 0)
            korea += tons * (r["FLEET_CODE"] == "KOR")
            if r["SPECIES_CODE"] in ("SKJ", "YFT", "BET") and r["FISHING_GROUND_CODE"][0] == "5" and tons > 0:  # 가다랑어·황다랑어·눈다랑어, 1도 칸
                catch[int(r["YEAR"]) * 12 + int(r["MONTH_START"]) - 1][r["FISHING_GROUND_CODE"]] += tons
# 시험 기간(2022년~) 누수를 막기 위해 2015~2021년 학습 구간에 어획이 있었던 칸만으로 해역 마스크를 만든다.
sea = sorted({c for m in catch if 2015 * 12 <= m < 2022 * 12 for c in catch[m]})
test, pick = [m for m in catch if m >= 2022 * 12], round(len(sea) * 0.05)
print(f"한국 배가 2005년부터 잡은 양 {korea / 1e4:.1f}만 t. 시험 {len(test)}달(2022~2025년), 학습 해역 {len(sea):,}칸에서 {pick}칸(5%)을 고른다")


def caught(guess):
    best = {m: sorted(sea, key=lambda c: -guess(m)[c])[:pick] for m in test}
    return sum(catch[m][c] for m in test for c in best[m]) / sum(catch[m].total() for m in test)


def years(m):
    return sum((catch[m - 12 * i] for i in range(1, 6)), Counter())


for how, guess in {"지난달": lambda m: catch[m - 1], "작년 같은 달": lambda m: catch[m - 12], "지난 5년의 같은 달": years,
                   "지난달과 5년을 함께": lambda m: years(m) + Counter({c: 3 * x for c, x in catch[m - 1].items()}), "그달을 미리 알 때": lambda m: catch[m]}.items():
    print(f"  {how:12s} {caught(guess):.0%}")
