# CHANGELOG

형식: 날짜 — 요청(사용자) → 반영(커밋)

## 2026-12-09

- 저장소 생성: README, 설계 v0(docs/design.md), 원자료 2종(data/raw) 추가. 분석 코드 실행 없음.
  - OA-12051_sector_monthly.csv sha256 c5bceab4…0e96b
  - OA-12052_total_monthly.csv sha256 865eb2ac…0a40a

- 요청: 분야 대응은 추정치 사용, 정책 레지스트리 확정, 검증 가능한 정책별 train/val/test 분할 → 반영(S1)
  - src/registry.py, src/build_s1.py 추가, results/s1/ 산출물, docs/steps/S1.md
  - P2 2019-04-17, P5 2022-12-11, P6 2025-07-21 확정, P5b(2024-01-12 정당현수막 제한) 추가
  - 검증 가능 단위 5개: U_P1+P2+P3a+P3b, U_P1, U_P4, U_P5, U_P6 / 불가 4개: U_P2, U_P3a, U_P3b, U_P5b

- 요청: S2 진행, 계절성·자기상관·연도간 상관이 섞인 대조군 후보를 반드시 고려, 제안은 md로 → 반영(S2)
  - src/build_s2.py, results/s2/, docs/steps/S2.md
  - 노이즈 판정을 원계열 월 변화 표준편차에서 STL 잔차 분산 비율로 교체 (계절 진폭이 노이즈로 오판되는 문제 수정)
  - 제안: 대조군은 Δ12 log로만 투입, 합성 대조는 표준화 동일 가중, 모델 M0 / M1-A / M1-B / M2
