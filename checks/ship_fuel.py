"""배 연료 사용량 기준선: 날씨와 속도로 연료를 맞히고, 처음 보는 배에서도 되는지 본다.
자료: https://huggingface.co/datasets/krohnedigital/FuelCast (parquet 3개)
실행: uv run --with pandas,pyarrow,scikit-learn ship_fuel.py CPS_Poseidon.parquet CPS_Triton.parquet OSS_Ceto.parquet
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def load(path):
    d = pd.read_parquet(path)
    if "index" in d.columns:
        d = d.dropna(subset=["index"]).sort_values("index")
    fuel = d["Consumer_Total_MomentaryFuel"].astype(float)
    # 엔진 출력은 연료와 거의 같은 값이라 입력에서 뺀다.
    x = d[[c for c in d if c.startswith("Weather_") or c.startswith("Ship_Speed") or c == "Environment_SeaFloorDepth"]].astype(float)
    for wind in ("WindDirection10M", "WaveDirection") if "Ship_Heading" in d else ():
        x["rel_" + wind] = np.cos(np.radians(d["Weather_" + wind].astype(float) - d["Ship_Heading"].astype(float)))
    sailing = (d["Ship_SpeedOverGround"].astype(float) > 2) & (fuel > 0)
    return x[sailing].reset_index(drop=True), fuel[sailing].reset_index(drop=True)


def error(train_x, train_y, test_x, test_y):
    guess = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(train_x, train_y).predict(test_x)
    return 100 * np.abs(guess - test_y).sum() / test_y.sum()


ships = {p.split("/")[-1][:-8]: load(p) for p in sys.argv[1:]}
cols = sorted(set.intersection(*(set(x) for x, _ in ships.values())))
for name, (x, y) in ships.items():
    cut = int(len(y) * 0.7)
    same = error(x[cols][:cut], y[:cut], x[cols][cut:], y[cut:])
    others = [(ox[cols], oy / oy.mean()) for n, (ox, oy) in ships.items() if n != name]
    train_x, train_y = pd.concat([o[0] for o in others]), pd.concat([o[1] for o in others])
    model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(train_x, train_y)
    # 누수 없는 초기 보정: 처음 보는 배의 앞 5% 운항 기록만으로 평균 스케일과 추진 3승 물리식(c0 + c2*v^2 + c3*v^3)을 맞춘다.
    cal = max(50, int(len(y) * 0.05))
    pred_cal = model.predict(x[cols][cal:]) * y[:cal].mean()
    fewshot = 100 * np.abs(pred_cal - y[cal:]).sum() / y[cal:].sum()
    v_cal = x["Ship_SpeedOverGround"].iloc[:cal].to_numpy()
    v_tst = x["Ship_SpeedOverGround"].iloc[cal:].to_numpy()
    coef, *_ = np.linalg.lstsq(np.c_[np.ones_like(v_cal), v_cal**2, v_cal**3], y.iloc[:cal].to_numpy(), rcond=None)
    pred_phys = np.clip(coef[0] + coef[1] * (v_tst**2) + coef[2] * (v_tst**3), 1e-4, None)
    phys = 100 * np.abs(pred_phys - y[cal:]).sum() / y[cal:].sum()
    # 상한 비교: 전체 평균을 미리 안다고 가정(오라클 스케일링)
    oracle = 100 * np.abs(model.predict(x[cols]) * y.mean() - y).sum() / y.sum()
    flat = 100 * np.abs(y[cal:] - y[:cal].mean()).sum() / y[cal:].sum()
    print(f"{name}: 같은 배 뒤 30% {same:.0f}% | 처음 보는 배(앞5% 보정 ML {fewshot:.0f}%, 3승 물리식 {phys:.1f}%, 전체평균 상한 {oracle:.0f}%, 평균고정 {flat:.0f}%)")
