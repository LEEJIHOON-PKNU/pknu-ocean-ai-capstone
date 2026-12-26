"""부산항 입출항 이력 CSV로 CAPSTONE_TOPICS.md의 체류시간 기준선을 재계산한다. 2025년 자료는 쓰지 않는다."""

from collections import defaultdict
import csv
from datetime import datetime
from math import ceil
from statistics import median, quantiles
import sys
from typing import NamedTuple


class Call(NamedTuple):
    arrival: datetime
    departure: datetime
    ship: str
    port: tuple[str, str]
    size: int
    number: str

    @property
    def hours(self):
        return (self.departure - self.arrival).total_seconds() / 3600


def read_calls(path):
    calls = []
    with open(path, encoding="cp949", newline="") as f:
        for r in csv.DictReader(f):
            if r["선박종류명"] != "풀컨테이너선":
                continue
            a, b = map(datetime.fromisoformat, (r["입항일시"], r["출항일시"]))
            if not 2019 <= a.year <= 2024 or str(a.year) != r["입항연도"] or b <= a:
                continue
            # 학습 연도에 들어와 검증 연도에 나간 배는 정답이 미래에 정해지므로 뺀다.
            if b.year > 2024 or (a.year < 2024 and b.year > 2023):
                continue
            port = r["전출항지코드1"], r["전출항지코드2"]
            calls.append(Call(a, b, r["선박키"], port, int(r["총톤수"]) // 10000, r["입항회수"]))
    assert len({(c.ship, c.arrival.year, c.number) for c in calls}) == len(calls)
    return calls


def p50_p90(hours):
    return median(hours), quantiles(hours, n=10, method="inclusive")[-1]


def fit(train):
    """같은 배·전출항지 → 같은 배 → 비슷한 톤수 → 전체 순서로, 기록이 5건 이상인 이력을 쓴다."""
    history = defaultdict(list)
    for c in train:
        for key in ((c.ship, c.port), c.ship, c.size):
            history[key].append(c.hours)
    known = {k: p50_p90(v) for k, v in history.items() if len(v) >= 5}
    overall = p50_p90([c.hours for c in train])

    def predict(c):
        return next((known[k] for k in ((c.ship, c.port), c.ship, c.size) if k in known), overall)

    return overall, predict


def report(label, calls, predict):
    error = covered = 0
    for c in calls:
        p50, p90 = predict(c)
        error += abs(c.hours - p50)
        covered += c.hours <= p90
    print(f"{label}  중앙값 MAE {error / len(calls):.2f}시간  90% 상한 포함률 {covered / len(calls):.1%}")


if __name__ == "__main__":
    calls = read_calls(sys.argv[1])
    train = [c for c in calls if c.arrival.year <= 2023]
    check = [c for c in calls if c.arrival.year == 2024]
    assert (len(train), len(check)) == (65432, 12860)
    overall, predict = fit(train)
    print(f"학습 {len(train):,}건, 2024년 검증 {len(check):,}건")
    report("전체 이력      ", check, lambda c: overall)
    report("배별 이력 우선 ", check, predict)

    # 상한은 2022년까지 학습하고 2023년 잔차로 보정해, 검증 연도를 보지 않고 맞춘다.
    _, early = fit([c for c in train if c.departure.year <= 2022])
    held = [c for c in train if c.arrival.year == 2023]
    offset = sorted(c.hours - early(c)[1] for c in held)[ceil(.9 * (len(held) + 1)) - 1]
    report("2022년까지 학습", check, early)
    report(f"상한 +{offset:.2f}시간 ", check, lambda c: (early(c)[0], early(c)[1] + offset))
