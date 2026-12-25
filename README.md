# 부경대 해양·수산 AI 캡스톤 주제 평가 레포지토리

초기 후보 20개 주제를 학교 GPU 서버(RTX 6000 Ada)와 엣지 PC(RTX 5060)로 직접 실험하고, **기술성·경제성·데이터 무결성**을 검증해 최종 주제를 선정한 저장소입니다.

---

## 최종 선정 결과 (1위 · 95점)

### [원양 참치 자유어군 탐색 & 스마트부이 회수 AI (`FreeSchool-Drift OS`)](topics/00_flagship_freeschool_drift_os/)

- **해결하는 문제**: 참치 선망선이 허탕 확률(88.8%)이 높은 바다에서 **어군이 모이는 해역을 예측**하고, 이동 경로 위의 **고가 스마트부이(개당 250만 원)까지 함께 회수**하도록 최적 경로를 추천합니다.
- **핵심 수요처**: 부경대 부트캠프 참여기업인 **동원산업·신라교역** 등 원양 참치 선단 (허탕 하루당 연료비·입어료 약 3,500만 원 손실).
- **실험으로 확인한 성능**: 기존 방식 대비 **시간당 어획 효율 53.5% 향상**, 주변 기준 부이 결합 시 **표류 위치 포착률 95.3%** 달성, 선박 조타실 PC(RTX 5060)에서 **0.3초 이내** 실시간 작동.
- **기대 경제성**: 선박 1척당 연 구독료 5,400만 원 대비 **연 4.5~5.2억 원 비용 절감** (허탕 나흘만 줄여도 1년 구독료 회수).

> **참고**: 이전 유력 후보였던 선체 따개비 세척 시점 추천(`HullCarbon-ROI`)은 실제 운항 데이터를 검증한 결과 **세척 기록·날짜·위경도가 없고 시간 경과에 따른 연료 증가 추세도 나타나지 않아 최종 탈락(60점)** 처리했습니다.

---

## 종합 평가 그래프

![전 후보 평가 요약](figures/01_master_topic_evaluation_matrix.png)

<details>
<summary><b>실험 결과 그래프 4장 더 보기 (클릭)</b></summary>
<br>

| 참치 자유어군 탐색 지도 (`00`, `15`) | 표류 부이 추적 및 수색 (`00`, `10`) |
|---|---|
| ![참치 어군 탐색](figures/02_freeschool_tuna_conformal_map.png) | ![표류 추적](figures/03_active_drift_32k_kde_and_leeway.png) |

| 선박 기관실 배관 & 북극 유빙 제어 (`12`, `09`) | 기타 주제 GPU 검증 요약 (`01`, `02`, `05`, `16`, `17`, `19`) |
|---|---|
| ![배관 및 유빙](figures/04_gpu_3d_warppipe_and_arctic_ice_render.png) | ![기타 주제](figures/05_all_other_topics_gpu_audit.png) |

</details>

---

## 주제별 폴더 바로가기 (`topics/`)

제목을 누르면 각 주제의 요약 설명, 실험 코드, 측정 결과(`gpu_results.json`)로 이동합니다.

### 1. 상위 추천 후보 (Top 5)

| 순위 | 주제 | 핵심 실험 결과 | 한 줄 평가 |
|:---:|---|---|---|
| **1위** | **[참치 자유어군 탐색 & 부이 회수 통합](topics/00_flagship_freeschool_drift_os/)** | 어획 효율 **+53.5%**, 부이 포착 **95.3%** | **최종 선정 (95점)** · 동원·신라 수요 직결 |
| **2위** | **[참치 자유어군 해역 예측 단독](topics/15_freeschool_tuna_cpue/)** | 상위 5% 해역 어획 포착률 **38.0% → 51.1%** | **단독 코어 1위 (89점)** · 15일 개발 핵심 |
| **3위** | **[GPS 표류 비콘 기반 해상 수색](topics/10_active_drift_sar_buoy/)** | 6시간 수색 발견율 **74.2% → 95.3%** | **80점** · 표류 엔진을 최종 1위에 통합 |
| **4위** | **[선박 기관실 배관 설계변경 자동화](topics/12_warppipe_engine_room_eco/)** | 무충돌 완주 **2% → 100%**, 재작업 **-75.0%** | **71점** · 조선 특화 대회용으로 우수 |
| **5위** | **[선박 엔진 5분 자가보정 이상 경보](topics/03_engine_conformal_alarm/)** | 오경보율 **26.2% → 3.9%** 억제 | **69점** · 시험대 엔진 1대 데이터 한계 |

### 2. GPU 실험을 마쳤으나 사업성·데이터 한계를 확인한 주제

| 번호 | 주제 | GPU 실험 결과 | 보류·탈락 이유 |
|:---:|---|---|---|
| 01 | [위성 SAR 신호 없는 어선 탐지](topics/01_dark_ships_sar/) | 초저오경보 구간 소형선 탐지 **71.9% → 93.8%** | 해경 단독 수요 (민간 반복 매출처 부족) |
| 02 | [4K 드론 익수자 탐지 & 보트 오탐 제거](topics/02_drone_person_in_water/) | 보트 탑승자 오탐 **96.8%** 제거 | 대회 단골 중복 주제 · 해경 자체 개발 중 |
| 05 | [선박 연료 예측 & 따개비 추정 감사](topics/05_ship_fuel_and_hullcarbon_audit/) | 새 선박 연료 예측 오차 **-6.7%p** 단축 | **탈락 (60점)** · 따개비 증가 추세·정답 없음 |
| 09 | [북극 고밀도 유빙 사이 선박 조종](topics/09_arctic_broken_ice_mppi/) | 물리 연산 **367배** 가속, 도달률 **68.4% → 94.5%** | 민간 내빙선 고객 극소수 · 실선 검증 불가 |
| 11 | [조선소 블록 적치장 배치 최적화](topics/11_shipyard_block_scheduling/) | 탐색 속도 **2,027배** 가속 (지연일수는 열세) | 강제약 배치는 GPU 확률탐색보다 전용 솔버 유리 |
| 16 | [울산 해상풍력 단지 풍향 제어](topics/16_offshore_wind_robust_wake/) | 풍향 오차·마모 반영 시 순이득 **+0.44%** | 현실 수익성 미미 · 터빈 제어권 접근 불가 |
| 17 | [북극항로 구름 회피 위성 촬영](topics/17_arctic_cloud_satellite_tasking/) | 맑은 영상 확보량 **3.1배** 향상 | **61점** · 실제 해운사는 구름 뚫는 SAR 위성 사용 |
| 19 | [다항구 선박 화물 적재 재계획](topics/19_vessel_stowage_replanning/) | 연산 **1,475배** 가속, 재하역 비용 **-94.1%** | 공개된 실제 선사 화물 데이터 없음 |

<details>
<summary><b>3. 사전 보류 및 제외 주제 8개 보기 (클릭)</b></summary>
<br>

| 번호 | 주제 | 상태 및 사유 |
|:---:|---|---|
| 04 | [북극항로 야간 SAR 해빙 지도](topics/04_excluded_arctic_ice_map/) | 사전 제외 (원본 스크립트 보존) |
| 06 | [소형 선박 카메라 충돌·부표 경고](topics/06_small_boat_collision_camera/) | 보류 (데이터 신청 제약 및 국책과제 중복) |
| 07 | [휴대폰 촬영 선체 도장 불량 면적 측정](topics/07_hull_paint_defect_area/) | 보류 (2026 조선 해커톤 수상작 중복) |
| 08 | [해양안전심판원 사고 재결서 검색](topics/08_maritime_accident_rag/) | 보류 (단순 문서 검색 성격 · 시장 협소) |
| 13 | [선박 블록 자석발 등반 로봇 제어](topics/13_magnetic_climbing_robot/) | 보류 (실물 로봇 없음 · 기존 업체 상용화) |
| 14 | [AIS 데이터 기반 선박 충돌회피](topics/14_ais_colregs_avoidance/) | 보류 (논문·대회 과밀 주제 · 대기업 상용화) |
| 18 | [해기사 시험 풀이 및 법령 근거 AI](topics/18_excluded_officer_exam_ai/) | 사전 제외 (원본 스크립트 보존) |
| 20 | [강조류 해저케이블 추종 수중로봇](topics/20_underwater_cable_rov/) | 보류 (실물 수중로봇 및 수조 없음) |

</details>

---

## 상세 문서 및 폴더 안내

- **[FINAL_EVALUATION_AND_BEST_TOPIC.md](FINAL_EVALUATION_AND_BEST_TOPIC.md)**: 전체 후보 100점 채점 근거와 최종 1위 주제 상세 설계서
- **[CAPSTONE_TOPICS.md](CAPSTONE_TOPICS.md)**: 초기 후보 20개 조사 원본 및 데이터 누수 점검 기록
- **[COURSE_GUIDE.md](COURSE_GUIDE.md)**: 부경대 수산·해양 고급캡스톤(15일·135시간) 수업 기준
- **[TOP3_BUSINESS_PROPOSALS.md](TOP3_BUSINESS_PROPOSALS.md)** / **[RESEARCH_PROPOSAL_PLAYBOOK.md](RESEARCH_PROPOSAL_PLAYBOOK.md)**: 초기 사업화 초안 및 학회·대회 중복 조사 기록
- **[figures/](figures/)** · **[checks/](checks/)** · **[archive/](archive/)**: 결과 그래프 모음, 초기 검증 스크립트, 이전 문서 보관함
