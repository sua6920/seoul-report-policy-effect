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

- 요청: S2.md에 원상관 허위와 세트 B 관계, 단위별 선정 과정 설명 추가 → 반영(docs/steps/S2.md 7절)
- 요청: S3 진행 → 반영(S3)
  - src/build_s3.py, results/s3/, docs/steps/S3.md
  - 통과: U_P1 묶음 M1-A, U_P4 M2(조건부), U_P5 전 모델 / 미달: U_P6 전 모델 → 검증 불가 제안
  - 발견: 2018-12(P1 앱 전면 개선) 전후 환경 −70%, 주택건축 −55% 등 대조 분야 이상 변동 → 분류 변경 가능성
  - 제안: 채택 규칙에 |편향| ≤ 10%, 최소 예측구간 폭 추가

- 요청: 용어 설명을 S3.md에 추가 → 반영(8절)
- 요청: (1) 규칙 B, (2) 블록 부트스트랩 사전 검증, (3) U_P6 교통 급감이 집계 개편으로 설명되는지, (4) 2018-12 분류 변경은 후속 제안 → 반영
  - build_s3.py: 규칙 B 자동 판정(adopted_ruleB), M2 이동 블록 부트스트랩 예측구간, M1-T(총계 기반 대조) 제안 모델 추가(판정 제외)
  - 채택: U_P1 묶음 M1-A, U_P4 M2, U_P5 M2, U_P6 없음
  - U_P6 분석: 교통+기타+격차와 총계도 −21~−32% 감소, 교통 비중 유지 → 분류 변경이 아닌 공통 충격, 검증 불가 권장 (S3.md 9-4)
  - docs/followups/F1_2018-12_reclassification.md 추가 (미실행)

- 요청: 용어 통일 → 반영 (검출 한계, 비검출 구간, 80% 검출 효과; S3.md 10절)
- 요청: 최소 측정 단위 3개월, U_P5는 M1-B 사용 → 반영
  - build_s3.py: USER_OVERRIDE = {U_P5: M1-B}, val_metrics.csv에 adopted_final 추가
  - docs/steps/S4_plan.md 추가 (S4 사전 등록: 채택 모델, 3/6/12개월 및 3개월 블록, 검출 한계 계산, 기간별 정책·사건 표기)
