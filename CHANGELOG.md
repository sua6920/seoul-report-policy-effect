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

## 2026-12-10

- 요청: U_P6 검증 불가로 제외, F1 실행 → 반영
  - src/followup_f1.py, results/f1/, F1 문서 6절
  - 결과: H1 기각 (구성 변화 백분위 9.1, 11개 범주 모두 placebo 범위 안, 2018-12는 전 기간 스캔 상위 창에 없음)
  - S3 4절 신호는 직전 3개월 비교의 착시(2018년 봄~가을 환경·주택건축 일시 급증)로 정정
  - U_P1 묶음 현행 유지 (M1-A, 세트 A)
- 요청: S3 보강 안 함, M1-T 미승인, S3 마감 후 S4 진행 → S4_plan.md 5·6절(추정 세부 규칙)을 테스트 구간 열기 전에 커밋
- S4 실행 (사전 등록 규칙 그대로): src/build_s4.py, results/s4/, docs/steps/S4.md
  - U_P5 증가 (3/6/12개월 +69.4/+68.2/+45.5%, 편향 보정 후에도 유지)
  - U_P1 묶음 감소(경계), U_P4 초기 감소·12개월 검출 안 됨 → 반사실 성장 과대 외삽, COVID 교란 의심, S5에서 확인
- 요청: U_P4 효과 그림도 S4.md에 추가 → 반영(S4.md 5절)
- 요청: S5 진행 → S5_plan.md(시간·공간 placebo, 하나씩 빼기, 최종 판정 C1~C4)를 실행 전에 커밋(`bfe1194`)
- **버그 수정:** statsmodels 0.15 `simulate`가 `np.random.seed`를 무시해 M1 시뮬레이션이 재현되지 않음 → `rng=default_rng(20261210)`으로 수정, S4 재실행
  - 효과 추정치 불변. M1 검출 한계·95% 구간 0.1~5.5%p (3개월 블록 포함; 누적 창은 0.1~2.7%p) 변동. 판정 변경: U_P1 묶음 6개월 검출 안 됨 → 감소. S4.md 수치 갱신
  - seed 20개 Monte Carlo 변동 확인(src/mc_seed_check.py): U_P1 묶음 6개월은 검출 비율 50%
- S5 실행: src/build_s5.py, results/s5/, docs/steps/S5.md
  - U_P5: 3/6/12개월 모두 효과 있음(증가). 시간 placebo p 0.017~0.020, 거짓 검출률 2~5%, 하나씩 빼기 전부 증가(12개월 +40.3~+51.8%), 공간 placebo 오염 없음
  - U_P1 묶음·U_P1: 판단 불가. 시간 placebo 중앙값 −5.2%(3개월), −10.2%(6개월, 6/6 음수) → 성장 과대 외삽 확인. 대조 분야 자체가 이 시기에 +87~152% / −63~−88% 변동
  - U_P4: 3·6개월 판단 불가(placebo p 0.30·0.47, 거짓 검출률 27·43%), 12개월 검출 안 됨
- 수치 정정: seed 정정 후 검출 한계 변동 폭은 누적 창 0.1~2.7%p, 3개월 블록 포함 0.1~5.5%p (S4.md, 이 문서)
- 요청: final paper(6쪽) + revised proposal 작성, 교수 피드백·peer review 반영, 저장소 전체 zip → 반영
  - 교수 피드백: 비교 기준을 2025 검증 최선 규칙(최근 3개월 평균, MR 0.0970)으로 고정 → src/eda_recap.py로 재현, src/build_s6.py에서 모든 단위의 고정 baseline으로 사용
  - MR 정의식·12개 분야 목록 본문 수록, README·LaTeX 소스 포함
  - peer review: 12개 분야 전체 그림(Fig. 1), Random Forest 비교(사전 고정 하이퍼파라미터, seed 5개), 대리 지표 한계·기타 재분류 논의
  - src/build_s6.py, results/s6/, docs/steps/S6.md: baseline·RF를 같은 분할·같은 가짜 시행일에서 비교, U_P5 효과의 MR 환산 (테스트 개방 후 추가한 비교, 판정 변경 없음)
  - src/eda_recap.py, src/explore_leadlag.py(탐색 단계 스크립트 이관), src/make_paper_figures.py, paper/(final.tex, proposal_rev.tex, figures)
  - README 영문 재작성(재현 순서, 버전, 데이터 출처), requirements 버전 고정
- 요청: 수혜자를 서울시 정책 소관 부서로 변경(안 a), final 결과와 관련 없는 내용(상담 시간·ARS·콜센터 연결, MR의 상담 시간 환산, 선후행 탐색, 재현 안 되는 Stage 2 세부 전처리 수치, 콜센터·311 참고문헌) 제거 → 반영
  - Stage 2와의 연결은 "같은 전처리 데이터를 쓰고 목적만 바꾼 이유"와 교수 피드백 요구(MR 정의식, baseline 고정)만 유지
  - src/build_s6.py에서 MR 환산 제거, src/explore_leadlag.py·results/eda/leadlag.txt 삭제, docs/steps/S6.md·README 갱신, proposal 재작성
- 요청: 루브릭 재확인, supp zip에 git 전체 포함 확인, AI disclosure에서 Sonnet 언급 제거 및 주제 전환 과정·S1~S5 토의 과정 상세 기록, 단계 명칭(Stage 1/2, S1~S6) 사전 정의, docx 내보내기 → 반영
  - final.tex: Stage 1(proposal)·Stage 2(EDA paper) 첫 언급에서 정의 후 "the EDA paper"로 통일, S1~S6을 Method의 Protocol에서 정의, 표 IV 주석의 미정의 용어(set-B) 수정
  - paper/make_docx.py: LaTeX → DOCX (인용 번호·그림/표 번호·참고문헌을 PDF와 같은 번호로 변환)
- 요청: 최신 루브릭 기준 final pdf·suppl 재확인, 제출 형식으로 전달 → 반영
  - src/paper_numbers.py 추가: 결과 CSV 칸에 없는 본문 수치(교통 연간 총계, 급증 배수, 총계 감소 폭, 허위 상관 쌍 수, 1개월 구간 폭, seed 정정 폭, 초과 신고, 30% 규칙 오경보율, 80% 검출 효과 등)를 계산해 results/paper_numbers.txt로 출력
  - 대조 중 발견한 본문 오류 정정: 경제/산업 평균 비중 0.006% → 0.002%, 1개월 구간 폭 ±25–59% → ±25–62%, 총계 감소 −21~−32%는 2025-04(가로정비 급증 달)를 제외한 범위임을 명시, seed 정정 폭 "0.1–5.5" → "최대 5.5"
