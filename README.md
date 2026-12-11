# Seoul Smart Complaint Reports — Policy-Effect Verification by Counterfactual Forecasting

EL 2006 Introduction to Machine Learning, final project (1-person team).
전수아 (Sua Jeon), 20250480, KENTECH.

The monthly report count of each complaint sector (OA-12051) is forecast as it would have been **without** a policy, using only
pre-policy data of the treated sector and same-month counts of unaffected sectors. The gap between actual and counterfactual
over 3/6/12-month windows is the policy effect; detection limits, placebo tests and leave-one-out checks decide whether the
city department that owns the regulation can report it as an effect of the policy.

- Final paper: `paper/final.pdf` (LaTeX source `paper/final.tex`, figures `paper/figures/`)
- Revised proposal: `paper/proposal_rev.pdf` (source `paper/proposal_rev.tex`)
- Word versions: `paper/final.docx`, `paper/proposal_rev.docx` (built from the LaTeX sources by `paper/make_docx.py`)
- Step-by-step records (Korean): `docs/steps/S1.md` … `S5.md`, rules fixed before running: `S4_plan.md`, `S5_plan.md`
- Change log (user request → change, Korean): `CHANGELOG.md`
- The git history (`.git`, included in the zip) shows that each pre-registration commit precedes the run it governs
  (e.g. `56ca66a` S4 rules → `7d1c123` S4 results; `bfe1194` S5 rules → `2728710` S5 results).

## Data sources

Both files are included in `data/raw/` (small CSVs, Korea Open Government License type 1). No API key is needed.

| File | Dataset | URL |
|---|---|---|
| `data/raw/OA-12051_sector_monthly.csv` | 서울시 스마트 불편신고 분야별 신고 현황 (OA-12051, SmartUncomfStatSector), 2012-08 to 2026-07, 12 sectors + total | https://data.seoul.go.kr/dataList/OA-12051/S/1/datasetView.do |
| `data/raw/OA-12052_total_monthly.csv` | 서울시 년도별/월별 불편신고건수 정보 (OA-12052, SmartUncomfStatMonth), 2012–2026 | https://data.seoul.go.kr/dataList/OA-12052/S/1/datasetView.do |

To re-download: open each URL, choose the CSV file download, and save it under the file name above (UTF-8; the loader also
accepts the same columns). sha256 of the files used:
- OA-12051: `c5bceab4d8d196a722b80acf003e4873a4c6db0de48d5acdadfa4dd8e2f0e96b`
- OA-12052: `865eb2ac6fe833394ebce510c0f3f8659a1289f95098bb25cf49fb4f7f70a40a`

The policy registry (dates, sectors, sources) is in `src/registry.py` and `results/s1/policy_registry.csv`.

## Environment

- Python 3.13.18
- pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, matplotlib 3.11.2
- Figures in `results/` use the font "Noto Sans CJK JP" for Korean labels; paper figures use DejaVu Sans.
- Paper: pdfLaTeX with `IEEEtran` and `kotex` (Ubuntu: `apt-get install texlive-publishers texlive-lang-korean`).
- No GPU needed. Total run time about 10 minutes on a laptop CPU (S5 and S6 take most of it).

```
pip install -r requirements.txt
```

## Reproduce every number and figure

Run from the repository root, in this order (each script writes to `results/<step>/` and prints a log):

| # | Command | Output | Used in paper |
|---|---|---|---|
| 1 | `python src/build_s1.py` | `results/s1/` registry, regimes, units and splits | Sec. III, Table III |
| 2 | `python src/build_s2.py` | `results/s2/` control diagnostics (STL strength, prewhitened correlation), control sets | Sec. IV |
| 3 | `python src/build_s3.py` | `results/s3/` validation of M0/M1/M2 (pre-policy year only) | Table IV |
| 4 | `python src/followup_f1.py` | `results/f1/` test of a 2018-12 reclassification | Sec. III |
| 5 | `python src/build_s4.py` | `results/s4/` effects, detection limits, monthly counterfactuals | Table V, Fig. 2 |
| 6 | `python src/build_s5.py` | `results/s5/` in-time/in-space placebo, leave-one-out, final verdicts | Table V, Sec. VI |
| 7 | `python src/mc_seed_check.py` | `results/s5/mc_seed_check.csv` (20 simulation seeds) | Sec. VI (variability) |
| 8 | `python src/eda_recap.py` | `results/eda/` Stage-2 baseline MR by split (fixes the baseline rule), 12-sector list | Sec. I, Table I, II |
| 9 | `python src/build_s6.py` | `results/s6/` baselines and random forest on the same splits and placebo dates | Tables IV, VI, Fig. 3, Sec. VII |
| 10 | `python src/make_paper_figures.py` | `paper/figures/*.pdf` | Figs. 1–3 |
| 11 | `python src/paper_numbers.py > results/paper_numbers.txt` | derived numbers quoted in the text that are not a cell of a result CSV (needs the git history for the seed-fix comparison) | Secs. I, III–V, VII |
| 12 | `cd paper && pdflatex final.tex && pdflatex final.tex` (same for `proposal_rev.tex`) | PDFs | – |
| 13 | `cd paper && python make_docx.py` (needs pandoc ≥ 3.1 and poppler `pdftoppm`) | DOCX | – |

Leakage guards: each unit cuts data at the end of validation in S3 (assert), masks the treated sector after the policy month in
S4–S6 (assert), and placebo runs use only months before the real policy date (assert). Random seeds: S3 `20261209`,
S4/S5 `20261210` (passed as `rng=` to statsmodels), RF seeds 0–4.

## Steps (단계)

| 단계 | 산출물 | 상태 |
|---|---|---|
| S1 | 정책 레지스트리, 레짐 표, 분야 대응, 단위별 분할 | 완료 → [docs/steps/S1.md](docs/steps/S1.md) |
| S2 | 대조군 후보 진단(계절·추세·노이즈, 사전백색화 상관), 세트 제안 | 완료 → [docs/steps/S2.md](docs/steps/S2.md) |
| S3 | 사전 검증 (M0, M1-A/B, M2), 채택 규칙 B | 완료 → [docs/steps/S3.md](docs/steps/S3.md) |
| F1 | 2018-12 분류 체계 변경 검정 | 완료(H1 기각) → [docs/followups/F1_2018-12_reclassification.md](docs/followups/F1_2018-12_reclassification.md) |
| S4 | 효과 추정 (U_P1 묶음, U_P1, U_P4, U_P5) | 완료(seed 정정 재실행) → [docs/steps/S4.md](docs/steps/S4.md) |
| S5 | 시간·공간 placebo, 하나씩 빼기, 최종 판정 | 완료 → [docs/steps/S5.md](docs/steps/S5.md). P5만 효과 있음(증가), P1 묶음·P4 판단 불가 |
| S6 | 논문용 비교: 고정 baseline(최근 3개월 평균)·전년 동월·직전 달·RF | 완료 → [docs/steps/S6.md](docs/steps/S6.md) |

## Structure

```
data/raw/        raw CSVs (Seoul Open Data Plaza)
src/             analysis code (registry.py = policy registry and fixed parameters)
results/         tables (CSV) and figures per step
docs/            design, step records, pre-registration plans, follow-ups
paper/           final paper and revised proposal (LaTeX + PDF + figures)
CHANGELOG.md     change history (user request → change)
```
