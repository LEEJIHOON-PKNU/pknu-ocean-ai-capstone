"""같은 크기 배의 연료 차이: HMM의 24,000TEU급 컨테이너선 12척이 같은 해에 1해리를 가며 쓴 연료를 비교한다.
자료(로그인 필요 없음): https://mrv.emsa.europa.eu/ 에서 해마다 나오는 엑셀 파일. EU를 오간 항해만 들어 있다.
실행: uv run --with openpyxl hmm_fuel.py 2021.xlsx 2022.xlsx 2023.xlsx 2024.xlsx 2025.xlsx
"""
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import openpyxl

warnings.filterwarnings("ignore", message="Workbook contains no default style")
CITIES = "ALGECIRAS COPENHAGEN DUBLIN GDANSK HAMBURG HELSINKI LEHAVRE OSLO ROTTERDAM SOUTHAMPTON STOCKHOLM STPETERSBURG".split()


def read(path):
    rows = openpyxl.load_workbook(path, read_only=True).worksheets[0].iter_rows(min_row=3, values_only=True)
    head = [str(h) for h in next(rows)]
    name, imo = head.index("Name"), head.index("IMO Number")
    fuel = next(i for i, h in enumerate(head) if re.match(r"(annual average )?fuel consumption per distance \[", h, re.I))
    ships, every = {}, set()
    for r in rows:
        if r[imo]:
            every.add(r[imo])
        key = re.sub(r"[^A-Z]", "", str(r[name]).upper())
        if key.startswith("HMM") and key[3:] in CITIES:
            ships[key[3:]] = r[fuel]
    return path, ships, every


if __name__ == "__main__":
    seen = set()
    with ProcessPoolExecutor() as pool:
        for path, ships, every in pool.map(read, sys.argv[1:]):
            seen |= every
            ok = {k: v for k, v in ships.items() if isinstance(v, (int, float)) and 100 < v < 800}
            low, high = min(ok, key=ok.get), max(ok, key=ok.get)
            print(f"{path[-9:-5]}년 {len(ok)}척: {ok[low]:.0f}kg({low}) ~ {ok[high]:.0f}kg({high}), 차이 {ok[high] / ok[low] - 1:.0%}, 뺀 기록 { {k: v for k, v in ships.items() if k not in ok} }")
    print(f"모든 해를 합친 배 {len(seen):,}척")
