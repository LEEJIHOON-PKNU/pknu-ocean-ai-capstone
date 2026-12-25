# PKNU Ocean-AI Capstone & GPU Research Repository

> **국립부경대학교(PKNU) AI 부트캠프 · GPU활용 수산·해양 고급캡스톤 · 공모전 · 사업화 연구 제안 통합 레포지토리**  
> 학교 GPU 서버(`pknu-gpu`, **NVIDIA RTX 6000 Ada 48GB**) 전수 병렬 실증 및 선박 엣지 PC(`pknu-win`, **NVIDIA GeForce RTX 5060 8GB**) 배포 검증 기반

---

## 핵심 문서 바로가기

1. **[FINAL_EVALUATION_AND_BEST_TOPIC.md](FINAL_EVALUATION_AND_BEST_TOPIC.md)** — **★ 필독: 전 후보 GPU 실증 종합 평가표(100점 루브릭) & 최종 선정 1위 주제(`FreeSchool-Drift OS`, 95점) 마스터 블루프린트**
2. **[CAPSTONE_TOPICS.md](CAPSTONE_TOPICS.md)** — 초기 20개 후보 주제 전수 조사 및 누수 제거 감사 원본 보존 (4번·18번 제외 표시 포함)
3. **[TOP3_BUSINESS_PROPOSALS.md](TOP3_BUSINESS_PROPOSALS.md)** — 1차 사업성 3선 초안 보존 및 `HullCarbon-ROI` 데이터 재감사 교차 안내
4. **[RESEARCH_PROPOSAL_PLAYBOOK.md](RESEARCH_PROPOSAL_PLAYBOOK.md)** — 4× RTX 6000 Ada 병렬 아키텍처 설계 및 학회·공모전 포화도 감사 매트릭스
5. **[COURSE_GUIDE.md](COURSE_GUIDE.md)** — 국립부경대 GPU활용 수산·해양 고급캡스톤(15일·135시간) 수업 및 평가 기준서

---

## `pknu-gpu` (RTX 6000 Ada) 렌더링 핵심 도표 미리보기

![전 후보 GPU 판별 및 100점 채점 매트릭스](figures/01_master_topic_evaluation_matrix.png)

- `figures/01_master_topic_evaluation_matrix.png`: 13개 실증 후보 GPU 기술 해자 × 사업성 사분면 및 100점 정량 채점표
- `figures/02_freeschool_tuna_conformal_map.png`: 최종 1위 코어(`FreeSchool-Tuna` / `FreeSchool-Drift OS`) 인도양 자유어군 배차 지도 및 `+53.5%` CPUE 실증
- `figures/03_active_drift_32k_kde_and_leeway.png`: CUDA 32,768 입자 연속 KDE 확률장·3km 부표 물리 동화(`95.3%`)·드론 $P_d(h)$ 재수색 실증
- `figures/04_gpu_3d_warppipe_and_arctic_ice_render.png`: 3D 선박 기관실 50배관 ECO 라우팅(`2%→100%`, 원가 `75%` 절감) 및 북극 유빙 1,024-MPPI(`366.7배` 가속)
- `figures/05_all_other_topics_gpu_audit.png`: 다크선박 SAR 초저오경보(`0.2% FPR`), 4K 드론 탑승자 문맥 분리, `HullCarbon-ROI` 파울링 비단조성 증명, 해상풍력·북극위성·선박적재 판별

---

## 주제별 디렉토리 구조 (`topics/`)

각 폴더에는 해당 주제의 **독창성·단위 경제성·`pknu-gpu` 실증 판별 `README.md`**, **검증/GPU 벤치마크 파이썬 코드**, **실측 결과(`gpu_results.json`)**가 주제별로 완전히 분리 저장되어 있습니다.

| 폴더 경로 | 주제 요약 | 최종 판정 |
|---|---|---|
| **[topics/00_flagship_freeschool_drift_os/](topics/00_flagship_freeschool_drift_os/)** | **원양 선망 자유어군(Free-School) IPW-Hurdle Conformal 배차 & GPU 전선·스마트부이 회수 OS** | **🏆 최종 선정 1위 (95점)** |
| **[topics/15_freeschool_tuna_cpue/](topics/15_freeschool_tuna_cpue/)** | 41년 인도양 자유어군 시공간 IPW-Hurdle 320-모델 딥 앙상블 (`+53.5%` 탐색 효율) | **🥈 단독 코어 1위 (89점)** |
| **[topics/10_active_drift_sar_buoy/](topics/10_active_drift_sar_buoy/)** | 저가 GPS 표류 비콘 물리 동화 & GPU 32,768 연속 KDE 확률장 수색 (`95.3%` 발견율) | **🥉 현장실증 대안 (80점 · 1위 통합)** |
| **[topics/12_warppipe_engine_room_eco/](topics/12_warppipe_engine_room_eco/)** | 조선소 기관실 50~80배관 설계변경(ECO) GPU 6,400-파동장 라우팅 (재작업 `75%` 절감) | **4위 (71점 · 조선 AX 특화)** |
| **[topics/03_engine_conformal_alarm/](topics/03_engine_conformal_alarm/)** | 5분 자가보정 5센서 선박 엔진 Conformal 이상 경보 (7,936 모델 · 오경보 `26%→3.9%`) | **5위 (69점)** |
| [topics/01_dark_ships_sar/](topics/01_dark_ships_sar/) | SAR 위성 다크선박 초저오경보(`0.2% FPR`) 16-멤버 딥 앙상블 (`71.9%→93.8%`) | 기술 상 / 해경 B2G 단독 |
| [topics/02_drone_person_in_water/](topics/02_drone_person_in_water/) | 4K 수색 드론 선박 탑승자 오탐 문맥 분리 & 고고도(`>=60m`) 탐지 보정 | 10번 보조 모듈 유효 |
| [topics/04_excluded_arctic_ice_map/](topics/04_excluded_arctic_ice_map/) | 북극항로 야간 SAR 해빙 지도 (297장 확인 코드 보존) | 제외 · 원본 보존 |
| [topics/05_ship_fuel_and_hullcarbon_audit/](topics/05_ship_fuel_and_hullcarbon_audit/) | 추진 3승 물리신경망 연료 예측 & `HullCarbon-ROI` 파울링 정답 부재 탈락 증명 | 탈락 (60점 · 데이터 결격) |
| [topics/06_small_boat_collision_camera/](topics/06_small_boat_collision_camera/) | 소형 선박 충돌·어망 부표 경고 카메라 도메인 일반화 분석 | 데이터 접근 제약·국책 중복 |
| [topics/07_hull_paint_defect_area/](topics/07_hull_paint_defect_area/) | 수리조선소 휴대폰 선체 도장 불량 면적 계측 분석 | 2026 해커톤 수상작 중복 |
| [topics/08_maritime_accident_rag/](topics/08_maritime_accident_rag/) | 해양안전심판원 재결서 유사 원인 검색 & 근거 인용 검증 | 시장 규모 협소 |
| [topics/09_arctic_broken_ice_mppi/](topics/09_arctic_broken_ice_mppi/) | 북극 고밀도(40~50%) 유빙 조종 GPU 1,024-롤아웃 MPPI (`366.7배` 가속, `9.2ms`) | 기술 최상 / 민간 시장 협소 |
| [topics/11_shipyard_block_scheduling/](topics/11_shipyard_block_scheduling/) | 조선소 블록 배치 순수 GPU SA 한계 규명 (강제약 패킹은 MIP/CP-SAT 필요) | 과학적 Negative 판별 |
| [topics/13_magnetic_climbing_robot/](topics/13_magnetic_climbing_robot/) | 선박 블록 자석발 등반 로봇 Sim-to-Real 한계 판별 | 실물 로봇 부재 |
| [topics/14_ais_colregs_avoidance/](topics/14_ais_colregs_avoidance/) | 실제 AIS 근접 조우 추출 & COLREGs 충돌회피 판별 | 대기업 상용화 레드오션 |
| [topics/16_offshore_wind_robust_wake/](topics/16_offshore_wind_robust_wake/) | 울산 해상풍력 풍향 오차(`±6°`)·마모 강건 후류 최적화 (현실 순이득 `+0.44%` 규명) | 현실 경제성 제한 판별 |
| [topics/17_arctic_cloud_satellite_tasking/](topics/17_arctic_cloud_satellite_tasking/) | 북극항로 구름 회피 위성 촬영 GPU 예보 스케줄링 (유효 영상 `3.1배` 향상 최초 실측) | SAR 대안 대비 상업성 열위 (61점) |
| [topics/18_excluded_officer_exam_ai/](topics/18_excluded_officer_exam_ai/) | 해기사 시험 풀이 및 법령 근거 제시 AI (고정 500문항 코드 보존) | 제외 · 원본 보존 |
| [topics/19_vessel_stowage_replanning/](topics/19_vessel_stowage_replanning/) | 다항구 선박 적재 GPU 4,096-체인 Parallel Tempering (`1,475배` 가속 · 재하역 `-94.1%`) | 기술 상 / 실화물 데이터 부재 |
| [topics/20_underwater_cable_rov/](topics/20_underwater_cable_rov/) | 강조류 해저케이블 추종 수중로봇 Sim-only 한계 판별 | 실물 ROV 부재 |
