"""해상풍력 단지 기준선: 울산 앞바다 실제 바람에서 앞 발전기의 바람 그늘 때문에 잃는 전기와, 방향을 틀어 되찾는 양을 잰다.
자료(로그인 필요 없음): https://open-meteo.com/en/docs/historical-weather-api (울산 앞바다 100m 높이 바람, 2024~2025년, 직접 내려받는다)
실행: uv run --python 3.12 --with floris wind_wake.py
"""
import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np

WIND = ("https://archive-api.open-meteo.com/v1/archive?latitude=35.45&longitude=130.05&start_date=2024-01-01&end_date=2025-12-31"
        "&hourly=wind_speed_100m,wind_direction_100m&wind_speed_unit=ms")
DIAMETER, SIDE, GAPS = 242, 5, (7, 5)  # 15MW 발전기의 날개 지름(m), 한 줄에 세우는 대수, 날개 지름의 몇 배씩 띄우는가
STRONG = 13  # 이보다 센 바람(m/s)에서는 그늘 속 발전기도 거의 최대로 돌아 방향을 틀 이유가 없다


def farm(job):
    from floris import FlorisModel
    from floris.optimization.yaw_optimization.yaw_optimizer_sr import YawOptimizationSR

    gap, toward, speed = job
    model = FlorisModel("defaults")
    x, y = np.meshgrid(np.arange(SIDE) * gap * DIAMETER, np.arange(SIDE) * gap * DIAMETER)
    model.set(layout_x=x.ravel(), layout_y=y.ravel(), turbine_type=["iea_15MW"], reference_wind_height=150.0,
              wind_speeds=speed, wind_directions=toward, turbulence_intensities=np.full(len(speed), 0.06))
    model.run()
    straight = model.get_farm_power()
    model.run_no_wake()
    alone = model.get_farm_power()
    if speed[0] > STRONG:
        return straight, alone, straight
    best = YawOptimizationSR(model, minimum_yaw_angle=-25, maximum_yaw_angle=25).optimize(print_progress=False)["farm_power_opt"]
    return straight, alone, np.maximum(np.array(best), straight)


if __name__ == "__main__":
    with urllib.request.urlopen(WIND, timeout=60) as r:
        hour = json.load(r)["hourly"]
    wind = np.array(hour["wind_speed_100m"], float) * 1.5**0.11  # 100m 바람을 날개 가운데인 150m 바람으로 바꾼다
    # 발전기를 네모반듯하게 세웠으므로 바람이 90도 돌아도 결과가 같다. 그래서 방향은 0~90도만 계산한다.
    share = np.histogram2d(np.array(hour["wind_direction_100m"], float) % 90, wind, bins=[np.arange(0, 91, 5), np.arange(3.5, 26)])[0] / len(wind)
    toward, speed = (a.ravel() for a in np.meshgrid(np.arange(2.5, 90, 5), np.arange(4.0, 26), indexing="ij"))
    parts = [np.flatnonzero(speed <= STRONG)[i::4] for i in range(4)] + [np.flatnonzero(speed > STRONG)]
    jobs = [(gap, toward[p], speed[p]) for gap in GAPS for p in parts]
    print(f"울산 앞바다 {len(wind):,}시간, 150m 높이 평균 바람 {wind.mean():.1f}m/s, 15MW 발전기 {SIDE * SIDE}대")
    with ProcessPoolExecutor(5) as pool:
        done = list(pool.map(farm, jobs))
    for n, gap in enumerate(GAPS):
        straight, alone, best = sum((np.array(d) * share.ravel()[p]).sum(1) for d, p in zip(done[n * len(parts):], parts)) * 8766 / 1e9
        print(f"날개 지름의 {gap}배 간격: 1년 {straight:,.0f}GWh, 바람 그늘로 {1 - straight / alone:.1%}를 잃고, 방향을 가장 좋게 틀면 {best / straight - 1:.1%} 늘어난다")
