# 실험 결과 그래프 모음 (`figures/`)

학교 GPU 서버(`pknu-gpu`, RTX 6000 Ada)에서 실측 결과(`topics/*/gpu_results.json`)를 바탕으로 렌더링한 고해상도 요약 도표입니다.

| 파일명 | 내용 |
|---|---|
| `01_master_topic_evaluation_matrix.png` | 전체 후보 GPU 기술성 × 사업성 사분면 및 100점 채점 요약 |
| `02_freeschool_tuna_conformal_map.png` | 최종 1위(`00`, `15`) 인도양 참치 자유어군 추천 지도 및 탐색 효율(`+53.5%`) |
| `03_active_drift_32k_kde_and_leeway.png` | 표류 수색·부이 회수(`00`, `10`) 32,768 입자 확률장 및 기준 부이 보정(`95.3%`) |
| `04_gpu_3d_warppipe_and_arctic_ice_render.png` | 선박 기관실 3D 배관 라우팅(`12`) 및 북극 고밀도 유빙 제어(`09`) |
| `05_all_other_topics_gpu_audit.png` | 위성 어선(`01`), 드론(`02`), 따개비 감사(`05`), 해상풍력(`16`), 북극 구름(`17`), 화물 적재(`19`) |
| `render_figures_pknu_gpu.py` | 위 도표 생성용 파이썬 렌더링 스크립트 |
