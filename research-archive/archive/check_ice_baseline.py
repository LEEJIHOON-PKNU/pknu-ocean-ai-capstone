"""G02202 V6 연간 원본 2개로 CAPSTONE_TOPICS.md와 CAPSTONE_PLAN.md의 해빙 수치를 재계산한다."""

from datetime import date
from pathlib import Path
import sys

import h5py
import numpy as np


def read_year(folder, year):
    path = folder / f"sic_psn25_{year}0101-{year}1231_v06r00.nc"
    # 북위 70도, 서경 170도에 가장 가까운 격자 (183, 82) 주변의 예시 영역
    roi = np.s_[:, 151:215, 50:114]
    with h5py.File(path) as data:
        start = (date(year, 1, 1) - date(1970, 1, 1)).days
        np.testing.assert_array_equal(data["time"][:], start + np.arange(365))
        sic = data["cdr_seaice_conc"]
        np.testing.assert_allclose(sic.attrs["scale_factor"], 0.01)
        # h5py로 읽은 원시 농도는 0~100이다. 뺄셈 전에 부호 있는 정수로 바꾼다.
        value = sic[roi].astype(np.int16)
        valid = (data["cdr_supplementary/surface_type_mask"][roi] == 50) & (value <= 100)
        valid &= data["cdr_seaice_conc_interp_temporal_flag"][roi] == 0
        valid &= (data["cdr_seaice_conc_qa_flag"][roi] & 8) == 0
    return value, valid


def find_edge(ice, valid):
    edge = np.zeros_like(valid)
    for axis in (1, 2):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(left), tuple(right)
        boundary = valid[a] & valid[b] & (ice[a] != ice[b])
        edge[a] |= boundary
        edge[b] |= boundary
    return edge


def compare(value, valid, days):
    ice = value >= 15
    edge = find_edge(ice, valid)
    common = valid[days] & valid[days - 7] & valid[days - 1]
    n = common.sum(axis=(1, 2))
    assert n.min() > 0
    print(f"유효 {n.sum():,}칸, 경계 {(common & edge[days]).sum():,}칸")
    results = {}
    for lead in (7, 1):
        delta = abs(value[days - lead] - value[days])
        missed = (common & ice[days] & ~ice[days - lead]).sum(axis=(1, 2))
        extra = (common & ~ice[days] & ice[days - lead]).sum(axis=(1, 2))
        results[lead] = ((delta * common).sum(axis=(1, 2)) / n, missed)
        print(f"{lead}일 전 지도  전체 MAE {delta[common].mean():.2f}%p  "
              f"경계 MAE {delta[common & edge[days]].mean():.2f}%p  "
              f"누락 {missed.sum():,}칸  과대 {extra.sum():,}칸")
    return results


def rank_zones(value, valid):
    """16×16칸 구역 16곳 중 3곳만 볼 때, 7일 뒤 해빙 구분이 바뀔 칸을 얼마나 찾는지 잰다."""
    ice, today = value >= 15, np.arange(6, len(value) - 7)

    def per_zone(cells):
        return cells.reshape(len(today), 4, 16, 4, 16).sum(axis=(2, 4)).reshape(len(today), 16)

    def flipped(a, b):
        return per_zone((ice[a] != ice[b]) & valid[a] & valid[b])

    truth = flipped(today, today + 7)
    print(f"2023년 {len(today)}일, 7일 안에 구분이 바뀐 {truth.sum():,}칸 중 3구역에서 찾은 비율")
    for label, score in (("최근 6일 변화가 큰 곳", flipped(today - 6, today)),
                         ("오늘 경계가 긴 곳", per_zone(find_edge(ice, valid)[today])),
                         ("정답을 아는 상한", truth)):
        top = np.argsort(-score, axis=1, kind="stable")[:, :3]
        print(f"  {label}  {np.take_along_axis(truth, top, axis=1).sum() / truth.sum():.1%}")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    # 7일 입력과 7일 예측이 같은 해에 들어가는 첫 목표일은 1월 14일이다.
    print("2022년 352일", end="  ")
    annual = compare(*read_year(folder, 2022), np.arange(13, 365))
    error1, misses1 = annual[1]
    error7, misses7 = annual[7]
    improved = error1 < error7
    more_misses = misses1 > misses7
    print(f"MAE 감소 {improved.sum()}일, 그중 누락 증가 {(improved & more_misses).sum()}일")
    assert (improved.sum(), (improved & more_misses).sum()) == (351, 75)
    value, valid = read_year(folder, 2023)
    for entry in (date(2023, 6, 13), date(2023, 8, 5), date(2023, 9, 7)):
        print(entry, end="  ")
        compare(value, valid, np.array([(entry - date(2023, 1, 1)).days]))
    rank_zones(value, valid)
