# 국립부경대학교 수산·해양 AI 캡스톤 워크스페이스 (`ocean-ai`)

> **2026 국립부경대학교 AI 부트캠프 · GPU 활용 수산·해양 고급캡스톤 프로젝트**
>
> - **공식 주제명**: **원양 참치 어선의 헛항해 손실 예방을 위한 실시간 해류 보정 어장 탐색 및 스마트부이 회수 AI**
> - **공식 부제**: 어선 방문 편향 보정 · 85% 예측 하한 추론 · GPU 다수 입자 표류 시뮬레이션 기반 조타실 내비게이션
> - **영문 주제명**: *Real-Time Current-Corrected Tuna Search and Smart-Buoy Recovery AI for Preventing Empty-Voyage Losses*
>
> 인공부이(FAD) 규제로 비중이 커진 **자유어군(Free-School) 탐색의 하루 3,500만 원 허탕 리스크를 제어**하고, 해류 예보 오차로 떠내려가는 **고가 위성 스마트부이(개당 약 250만 원)를 이동 경로상에서 최적 회수**하도록 안내하는 조타실 광역 의사결정 AI 본선 프로젝트 및 초기 20개 후보 실증 아카이브입니다.

![원양 자유어군 탐색 및 통계적 예측 하한(85% 하한 신뢰구간) 지도](research-archive/figures/02_freeschool_tuna_conformal_map.png)

---

## 저장소 구성 (한눈에 보기)

이 워크스페이스는 **① 본선 프로젝트 설계·개발 전용 독립 저장소(`tuna-smartbuoy-ai/`)**, **② 초기 20개 후보 주제 선정 & GPU 실증 아카이브(`research-archive/`)**, **③ 공통 기준 문서(`AGENTS.md`, `COURSE_GUIDE.md`)**의 3단 구조로 운영됩니다.

### 1. 메인 프로젝트 전용 저장소 — 원양 참치 어선의 헛항해 손실 예방을 위한 실시간 해류 보정 어장 탐색 및 스마트부이 회수 AI ([`LEEJIHOON-PKNU/tuna-smartbuoy-ai`](https://github.com/LEEJIHOON-PKNU/tuna-smartbuoy-ai))

최종 선정된 본선 프로젝트(**원양 참치 어선의 헛항해 손실 예방을 위한 실시간 해류 보정 어장 탐색 및 스마트부이 회수 AI**)는 독립 프라이빗 GitHub 저장소([`https://github.com/LEEJIHOON-PKNU/tuna-smartbuoy-ai`](https://github.com/LEEJIHOON-PKNU/tuna-smartbuoy-ai), 로컬 경로 `tuna-smartbuoy-ai/`)로 분리하여 설계·학습·구현·검증을 단계적으로 진행합니다. (상위 저장소와의 중첩 Git 충돌을 막기 위해 `.gitignore`에 `/tuna-smartbuoy-ai/`가 등록되어 있습니다.)

- **핵심 차별화**: 스페인 해외 상용 부이 SW(`Satlink`, `Zunibal`, `Marine Instruments`)가 풀지 못하는 **① 어선 방문 편향 미보정, ② 통계적 예측 하한(85% 하한 신뢰구간) 및 예측 하한 기반 손실 브레이크 부재, ③ 실시간 주변 부이 해류 동화 부재**의 3대 한계를 해결하며, 동원산업 '다누리호' 어탐 드론(반경 30~50km 근거리 눈)을 목표 1도 해역(약 111km)에 데려다 놓는 상위 광역 내비게이션 역할을 맡습니다.
- **독립 저장소 내부 구성**:
  - `README.md` / `AGENTS.md` / `COURSE_GUIDE.md` — 프로젝트 방향성, 4대 사용 데이터 명세, 모델·시스템 및 4대 현장 실전 검증 설계 가이드라인
  - `data/` — 시계열 무누수(`학습 → 검증·보정 → 미래 평가`) 데이터 파이프라인 (구현 예정)
  - `models/` — 방문 편향 보정(`IPW`) + 2단계 분리 예측(`Hurdle`) + 통계적 예측 하한선(85% 하한 신뢰구간, `Split-Conformal`) 기반 손실 브레이크 및 주변 부이 실시간 해류 동화 + GPU 32,768 입자 표류·회수 모듈 (구현 예정)
  - `verification/` — 실시간 대양 라이브 채점 · 부산 연안 실물 비콘 실험 · 위성 선단 대조 · 조타실 오프라인 극한 검증 (구현 예정)
  - `api/` · `web/` · `notes/` — 조타실 엣지 추론 `FastAPI`, 통합 내비게이션 지도 UI, 직접 정리하는 학습·실험 노트 (구현 예정)

---

### 2. 초기 20개 후보 주제 선정 & GPU 실증 아카이브 — [`research-archive/`](research-archive/)

본선 주제를 확정하기 전, 수산·해양·조선 분야 초기 20개 후보 주제를 대상으로 **현장 경제성 · 데이터 무결성(누수·결측 감사) · 단일 GPU(`RTX 6000 Ada`) 병렬 연산 실효성**을 전수 실험해 최종 1위 주제(원양 자유어군 탐색 및 스마트부이 회수 경로 최적화, 95점)를 도출한 연구 기록 보관소입니다.

- [`research-archive/README.md`](research-archive/README.md): 전체 20개 후보 비교 요약 및 보류·탈락 사유 정리
- [`research-archive/FINAL_EVALUATION_AND_BEST_TOPIC.md`](research-archive/FINAL_EVALUATION_AND_BEST_TOPIC.md): 100점 정량 채점표 및 데이터 감사 상세 보고서
- [`research-archive/CAPSTONE_TOPICS.md`](research-archive/CAPSTONE_TOPICS.md): 초기 20개 후보 주제 원본 조사 및 데이터 무결성 점검 기록
- [`research-archive/topics/`](research-archive/topics/) · [`research-archive/figures/`](research-archive/figures/) · [`research-archive/checks/`](research-archive/checks/): 주제별 GPU 실험 코드, 측정 결과(`gpu_results.json`), 비교 시각화 도표

---

### 3. 공통 기준 문서

- [`AGENTS.md`](AGENTS.md): 공식 프로젝트 주제 정의, 기존 장비·상용 SW와의 차별화 경계, 4대 현장 실전 검증 원칙, 발표·문서화·실험 금지사항
- [`COURSE_GUIDE.md`](COURSE_GUIDE.md): 국립부경대학교 GPU 활용 수산·해양 고급캡스톤(15일 · 135시간) 운영 및 평가 기준
