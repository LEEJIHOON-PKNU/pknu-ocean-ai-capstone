"""조선소 블록 배치 기준선: 대회 시작 키트의 단순한 규칙이 납기를 며칠 어기는지 공개된 풀이와 비교한다.
자료: 시작 키트와 풀이 결과는 https://github.com/Yatsuiii/ogc2026 의 ogc2026/ 폴더와 dev/full40_v117_guide_300.json,
      문제 40개는 https://github.com/leessanghu/OGC-project 의 train/ 폴더
실행: uv run --with numpy,shapely yard_blocks.py 시작_키트_폴더 full40_v117_guide_300.json prob_1.json prob_5.json ...
"""
import contextlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, sys.argv[1])
LIMIT = 45  # 규칙에 주는 시간(초)


def greedy(path):
    import baseline_greedy
    import utils

    problem = json.loads(Path(path).read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        result = utils.check_feasibility(problem, baseline_greedy.greedyalgorithm(problem, LIMIT))
    return problem["name"], len(problem["bays"]), len(problem["blocks"]), result["obj1"] if result["feasible"] else None


if __name__ == "__main__":
    solved = json.loads(Path(sys.argv[2]).read_text())
    late = [s["z1"] for s in solved.values()]
    print(f"공개된 풀이: {len(late)}문제 가운데 {late.count(0)}문제는 하루도 늦지 않고, 나머지는 모두 합쳐 {sum(late):,.0f}일 늦는다. 문제마다 {min(s['sec'] for s in solved.values()):.0f}~{max(s['sec'] for s in solved.values()):.0f}초")
    with ProcessPoolExecutor(4) as pool:
        for name, bays, blocks, days in pool.map(greedy, sys.argv[3:]):
            rule = f"{LIMIT}초 안에 답을 못 냄" if days is None else f"{days:,.0f}일"
            print(f"{name} 도크 {bays}곳, 블록 {blocks}개: 규칙 {rule}, 공개된 풀이 {solved[name]['z1']:,.0f}일")
