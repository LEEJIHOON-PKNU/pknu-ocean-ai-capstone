"""배 엔진 이상 찾기 기준선: 다른 날의 멀쩡한 기록으로 배우고, 처음 보는 시험에서 고장을 찾는다.
시험 파일의 정상 구간 라벨로 문턱을 맞추는 누수를 없애기 위해, 학습 시험끼리의 교차검증(nested LOO)으로
헛경보 5% 문턱을 미리 고정한 뒤 시험 파일의 탐지율·실제 헛경보율·AUROC를 함께 잰다.
자료: https://zenodo.org/records/19857425 (zip을 풀어 나온 폴더를 넘긴다)
실행: uv run --with pandas,scikit-learn engine_fault.py Marine_Engine_Fault_Data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

runs = {p.stem: pd.read_csv(p, skiprows=[1, 2]) for p in sorted(Path(sys.argv[1]).glob("*/*.csv"))}
cols = list(next(iter(runs.values())).columns)
given = ["Engine Speed", "Water Brake Weight", "Engine room Temp.", "Charge Air IC Cooling Water Temp. In"]  # 운전 조건
# 직접 잰 센서만 쓴다. 뒤쪽 열은 계산값이고, 필터·배기 압력은 일부 시험에서 재지 않았다.
skip = {"Compressor Filter Loss", "Turbine Back Pressure", *given}
watch = [c for c in cols[cols.index("Engine Speed") : cols.index("TCH LO Cooling water flow") + 1] if c not in skip]
exhaust = [i for i, c in enumerate(watch) if "Exh.Gas" in c]  # 배기가스 온도 센서 5개
healthy = {k: d[d["Anomaly State"] == 0] for k, d in runs.items()}
healthy = {k: d for k, d in healthy.items() if len(d)}  # 노즐 시험 두 개는 멀쩡한 구간이 없어 뺀다


def smooth(score):
    return pd.Series(score).rolling(30, min_periods=1).mean().to_numpy()


def fit_and_score(train_dfs, target_df):
    """train_dfs의 정상 구간으로 회귀식을 배우고, target_df의 처음 5분 이후 구간 점수를 반환한다."""
    train = pd.concat(train_dfs)
    model = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(10.0)).fit(train[given], train[watch])
    gap = lambda d: d[watch].to_numpy() - model.predict(d[given])
    width = np.concatenate([gap(d) - gap(d).mean(0) for d in train_dfs]).std(0) + 1e-9
    g = gap(target_df)
    bad = target_df["Anomaly State"].to_numpy() == 1
    first = np.where(target_df["Time_rel"] - target_df["Time_rel"].iloc[0] <= 300)[0]  # 처음 5분은 언제나 멀쩡한 구간
    assert not bad[first].any()
    rest = np.setdiff1d(np.arange(len(target_df)), first)
    off = np.abs((g - g[first].mean(0)) / width)
    plain = smooth(np.abs(g / width).mean(1))
    zeroed = smooth(off.mean(1))
    few = smooth(off[:, exhaust].mean(1))
    scores = {
        "plain": (plain[first], plain[rest]),
        "zeroed": (zeroed[first], zeroed[rest]),
        "few": (few[first], few[rest]),
    }
    return scores, bad[rest]


# 학습 시험끼리 nested leave-one-run-out으로 누수 없는 문턱 2종(시험별 q95 중앙값, 앞 5분 평균 대비 배율)을 보정한다.
names = list(healthy)
summary = []
for name in names:
    others = [k for k in names if k != name]
    run_q95 = {m: [] for m in ("plain", "zeroed", "few")}
    run_ratio = {m: [] for m in ("plain", "zeroed", "few")}
    for cal in others:
        sub_scores, sub_bad = fit_and_score([healthy[k] for k in others if k != cal], runs[cal])
        for m in run_q95:
            s0, sr = sub_scores[m]
            run_q95[m].append(float(np.quantile(sr[~sub_bad], 0.95)))
            run_ratio[m].append(float(np.quantile(sr[~sub_bad] / (s0.mean() + 1e-6), 0.95)))

    test_scores, bad = fit_and_score([healthy[k] for k in others], runs[name])
    row = {}
    for m in ("plain", "zeroed", "few"):
        s0, sr = test_scores[m]
        tau_med = float(np.median(run_q95[m]))
        tau_ada = float(np.median(run_ratio[m])) * float(s0.mean() + 1e-6)
        row[f"{m}_rec_med"] = float((sr[bad] > tau_med).mean())
        row[f"{m}_fpr_med"] = float((sr[~bad] > tau_med).mean())
        row[f"{m}_rec_ada"] = float((sr[bad] > tau_ada).mean())
        row[f"{m}_fpr_ada"] = float((sr[~bad] > tau_ada).mean())
        row[f"{m}_auc"] = float(roc_auc_score(bad, sr))
        row[f"{m}_ora"] = float((sr[bad] > np.quantile(sr[~bad], 0.95)).mean())
    summary.append(row)
    print(f"{name:28s} "
          f"38센서 AUC {row['zeroed_auc']:.2f} (고정 {row['zeroed_rec_med']:3.0%}/{row['zeroed_fpr_med']:3.0%}, 적응 {row['zeroed_rec_ada']:3.0%}/{row['zeroed_fpr_ada']:3.0%}) | "
          f"배기5개 AUC {row['few_auc']:.2f} (고정 {row['few_rec_med']:3.0%}/{row['few_fpr_med']:3.0%})")

df = pd.DataFrame(summary)
print("-" * 112)
print(f"누수 제거 평균 (센서 {len(watch)}개, nested LOO 보정 — 탐지율/실제 헛경보율):")
for label, m in (("그대로      ", "plain"), ("5분 영점    ", "zeroed"), ("배기온도 5개", "few")):
    print(f"  {label}: AUROC {df[f'{m}_auc'].mean():.3f} | "
          f"중앙값 문턱 {df[f'{m}_rec_med'].mean():4.0%}/{df[f'{m}_fpr_med'].mean():4.0%} | "
          f"앞5분 적응문턱 {df[f'{m}_rec_ada'].mean():4.0%}/{df[f'{m}_fpr_ada'].mean():4.0%} "
          f"(참고: 사후 5% 오라클 상한 {df[f'{m}_ora'].mean():4.0%})")
