"""비슷한 해양사고 찾기 기준선: 글자 비교와 뜻 비교(작은 공개 모델)로 원인이 같은 과거 사건을 찾는다.
자료: https://www.data.go.kr/data/15152753/fileData.do (재결요약서 XLSX)
실행: uv run --with openpyxl,scikit-learn,sentence-transformers accident_cases.py 재결요약서_내용_정보.xlsx
"""
import re
import sys
from collections import Counter

import numpy as np
import openpyxl
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

table = openpyxl.load_workbook(sys.argv[1], read_only=True).worksheets[0].iter_rows(min_row=2, values_only=True)
# 열 순서: 재결ID, 제목, 심판부, 해양사고관련자, 사건개요, 주문 ...
cases = sorted((int(r[0][2:6]), r[4], r[1] or "") for r in table if r[4] and r[5] and len(r[4]) > 40)
year = np.array([c[0] for c in cases])
print(len(cases), "건,", year.min(), "~", year.max(), "/ 2010년 이후", int((year >= 2010).sum()), "건")
print("연대별", dict(sorted(Counter((year // 10 * 10).tolist()).items())))

# 제목에 쉼표로 적힌 낱말 가운데 '충돌' 같은 사고 종류는 빼고 원인만 남긴다.
kind = re.compile("충돌|손상|침몰|좌초|화재|폭발|전복|사망|부상|침수|실종|사건|접촉|안전|운항저해|조난|행방")
cause = [{w.strip() for w in re.split("[,·]", c[2]) if len(w.strip()) > 2 and not kind.search(w)} for c in cases]
cut = np.quantile(year, 0.8)
old = np.where(year <= cut)[0]
rng = np.random.default_rng(0)
new = rng.permutation([i for i in np.where(year > cut)[0] if cause[i]])[:600]
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=150_000, sublinear_tf=True)
past = vec.fit_transform([cases[i][1] for i in old])
near = np.argsort(-(vec.transform([cases[i][1] for i in new]) @ past.T).toarray(), axis=1)[:, :5]
model = SentenceTransformer("intfloat/multilingual-e5-small")  # 재결서로 배운 적 없는 모델
hit = lambda picks: np.mean([any(cause[old[j]] & cause[i] for j in p) for i, p in zip(new, picks)])
scores = {"글자 비교(TF-IDF)": hit(near), "무작위": hit(rng.integers(0, len(old), (len(new), 5)))}
for max_len in (256, 512):
    model.max_seq_length = max_len
    read = lambda ids, role: model.encode([role + cases[i][1] for i in ids], batch_size=64, normalize_embeddings=True)
    alike = np.argsort(-(read(new, "query: ") @ read(old, "passage: ").T), axis=1)[:, :5]
    scores[f"뜻 비교(e5-small, {max_len}토큰)"] = hit(alike)
print(f"{int(cut)}년까지의 사건에서 5건을 골랐을 때 제목 원인 키워드가 겹치는 비율 (주의: 정확 일치 기준):")
for k, v in scores.items():
    print(f"  {k:28s} {v:.1%}")
