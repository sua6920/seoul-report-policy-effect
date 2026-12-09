# 서울 스마트 불편신고 — 정책 효과 검증 (반사실 예측)

머신러닝 수업 프로젝트. 서울 스마트 불편신고 분야별 월간 건수(OA-12051)로,
이미 시행된 정책의 효과를 "정책 이전 데이터로만 학습한 모델의 반사실 예측"으로 검증한다.

## 원칙

- 정책 시행일 d 이후 데이터는 학습에 쓰지 않는다. 효과 τ_t = y_t − ŷ_t (t ≥ d).
- 분석 단위는 건수(log). 비중은 합 제약으로 대조군이 오염되므로 쓰지 않는다.
- 제외 분야: 기타 불편사항, 경제/산업, 소방안전.
- 집계 레짐(R1 ~2022-09 / R2 2022-10~2024-12 / R3 2025-01~)을 넘는 구간은 레짐 더미로 처리한다.
- 모든 단계는 사용자 검토·승인 후 실행한다. 단계별 결과는 `docs/steps/`에 기록한다.

## 구조

```
data/raw/        원자료 (공공누리 1유형, 서울 열린데이터광장)
docs/            설계, 정책 레지스트리, 단계별 결과 기록
src/             분석 코드
notebooks/       단계별 노트북
results/         산출 표·그림
CHANGELOG.md     수정 이력 (사용자 요청 → 반영 내용)
docs/followups/  후속 검토 제안
```

## 단계

| 단계 | 산출물 | 결정 사항 | 상태 |
|---|---|---|---|
| S1 | 정책 레지스트리, 레짐 표, 분야 대응, 단위별 분할 | 정책 목록·날짜 확정 | 완료 → [docs/steps/S1.md](docs/steps/S1.md) |
| S2 | 대조군 후보 진단(계절·추세·노이즈, 사전백색화 상관), 세트 제안 | 대조군 구성 | 완료 → [docs/steps/S2.md](docs/steps/S2.md) |
| S3 | 사전 검증 (M0, M1-A/B, M2) | 채택 모델·기준값 | 완료 → [docs/steps/S3.md](docs/steps/S3.md) |
| S4 | 채택 단위(U_P1 묶음, U_P1, U_P4, U_P5) 효과 추정 | 해석 | 완료(1차 판정, seed 정정 재실행) → [docs/steps/S4.md](docs/steps/S4.md), 규칙 [S4_plan.md](docs/steps/S4_plan.md) |
| S5 | 시간·공간 placebo, 하나씩 빼기, 최종 판정 | 효과 주장 여부 | 완료 → [docs/steps/S5.md](docs/steps/S5.md), 규칙 [S5_plan.md](docs/steps/S5_plan.md). P5만 효과 있음(증가), P1 묶음·P4 판단 불가 |
| S6 | P1~P3, P5, P6 확장 | 범위 | 대기 |

설계 상세: [docs/design.md](docs/design.md)

실행: `pip install -r requirements.txt` 후 `python src/build_s1.py`, `python src/build_s2.py`, `python src/build_s3.py`, `python src/build_s4.py`, `python src/build_s5.py` (부속: `python src/mc_seed_check.py`)
