"""Final paper에 인용된 수치 중 단계별 결과 CSV에 그대로 있지 않은 파생 수치를 계산해 출력한다.
실행 (저장소 루트, S1~S6 실행 후): python src/paper_numbers.py > results/paper_numbers.txt
각 줄 앞의 [Sec.]는 논문 위치.
"""
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eda_recap as E  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = lambda p: pd.read_csv(ROOT / p, encoding="utf-8-sig")  # noqa: E731


def mi(s):
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def ym(i):
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


X = E.load12()
tot = pd.read_csv(ROOT / "data/raw/OA-12051_sector_monthly.csv", encoding="utf-8-sig")
tot.index = tot["년도"].astype(int) * 12 + tot["월"].astype(int) - 1
total = tot["총합계"].astype(float)

# [IV] 교통 연간 총계와 증가율
y = {yr: X.loc[yr * 12: yr * 12 + 11, "교통"].sum() for yr in (2016, 2017, 2018)}
print("[IV] transport yearly totals:", {k: int(v) for k, v in y.items()},
      f"growth 2017 {100 * (y[2017] / y[2016] - 1):+.0f}%, 2018 {100 * (y[2018] / y[2017] - 1):+.0f}%")

# [III] '기타'가 총계-12분야 격차로 이동한 달 수 (기타 < 총계의 1%, 2019 이후)
oth = (X["기타 불편사항"] / total).loc[mi("2019-01"):mi("2026-07")]
print("[III] months with Other < 1% of total (2019-01..2026-07):", int((oth < 0.01).sum()))
# [III] 소방안전 마지막 신고 달, 경제/산업 평균 비중
nz = X["소방안전"][X["소방안전"] > 0]
print("[III] fire safety last month with reports:", ym(nz.index.max()))
S = X.div(X.sum(axis=1), axis=0).loc[mi("2019-01"):mi("2024-12")]
print(f"[III] economy mean share 2019-2024: {100 * S['경제/산업'].mean():.3f}%")

# [IV] 가로정비 1개월 급증: 직전 12개월 중앙값 대비 배수
for m in ("2024-10", "2025-04", "2025-11"):
    i = mi(m)
    print(f"[IV] street maintenance {m}: {int(X.loc[i, '가로정비'])} = "
          f"{X.loc[i, '가로정비'] / X.loc[i - 12:i - 1, '가로정비'].median():.1f} x median of previous 12 months")
for m in ("2025-07", "2025-08"):
    print(f"[IV] {m}: housing {int(X.loc[mi(m), '주택건축'])}, street maintenance {int(X.loc[mi(m), '가로정비'])}")

# [IV] 2024-12~2025-05 총계 전년 대비 변화, 교통 비중
idx = [i for i in range(mi("2024-12"), mi("2025-05") + 1) if i != mi("2025-04")]  # 2025-04 = 가로정비 급증 달 제외
yoy = [100 * (total[i] / total[i - 12] - 1) for i in idx]
sh = [100 * X.loc[i, "교통"] / total[i] for i in idx]
print(f"[IV] total YoY 2024-12..2025-05 except 2025-04: {min(yoy):.0f}% .. {max(yoy):.0f}%; transport share of total {min(sh):.1f}..{max(sh):.1f}%")

# [IV] 허위 상관: 처치-대조 쌍 (처치 분야 제외, 검정 가능 단위 + U_P6)
d = R("results/s2/control_diagnostics.csv")
d = d[(d.role != "처치") & (d.unit != "U_P1")]  # U_P1 개별 단위는 묶음과 대조군이 같아 중복 제외
print(f"[IV] treated-control pairs: {len(d)}, median spurious gap {d.spurious_gap.median():.2f}, "
      f"pairs with prewhitened p<0.10: {(d.p_prewhitened < 0.10).sum()}")
h = d[(d.unit == "U_P4") & (d.sector == "주택건축")].iloc[0]
print(f"[IV] U_P4 housing vs transport: raw r {h.r_raw:+.2f}, prewhitened r {h.r_prewhitened:+.2f}")

# [V] 1개월 예측구간 반폭 (채택 모델, 사전 검증)
v = R("results/s3/val_metrics.csv")
ad = {"U_P1+P2+P3a+P3b": "M1-A", "U_P4": "M2", "U_P5": "M1-B"}
hw = [float(v[(v.unit == u) & (v.model == m)].mean_PI_halfwidth_pct.iloc[0]) for u, m in ad.items()]
print(f"[V] one-month 95% interval half-width of adopted models: {min(hw):.0f}..{max(hw):.0f}%")

# [V] seed 정정 전후 검출 한계 변화 (git 이력의 첫 실행 7d1c123과 비교)
try:
    old = pd.read_csv(StringIO(subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "7d1c123:results/s4/effects.csv"]).decode("utf-8-sig")))
    new = R("results/s4/effects.csv")
    m = old.merge(new, on=["unit", "kind", "window"], suffixes=("_o", "_n"))

    def lim(s):
        a, b = s.split("/")
        return float(a), float(b)
    dl = [abs(x - y) for o, n in zip(m.detection_limit_o, m.detection_limit_n) for x, y in zip(lim(o), lim(n))]
    ch = m[m.verdict_o != m.verdict_n]
    print(f"[V] seed fix: detection-limit change {min(dl):.1f}..{max(dl):.1f} points; verdicts changed: "
          + "; ".join(f"{r.unit} {r.window} {r.verdict_o}->{r.verdict_n}" for r in ch.itertuples()))
except Exception as e:  # git 이력이 없는 사본
    print("[V] seed fix comparison needs git history:", e)

# [VII] 초과 신고 (U_P5)
e = R("results/s4/effects.csv")
for H in (3, 6, 12):
    r = e[(e.unit == "U_P5") & (e.kind == "주: 누적") & (e.months == H)].iloc[0]
    print(f"[VII] U_P5 {H} months: actual {int(r.actual_sum)} - counterfactual {int(round(r.counterfactual_sum))} "
          f"= {int(round(r.actual_sum - r.counterfactual_sum))} excess reports")

# [VII] 30% 반응 규칙의 오경보율 (U_P5, 12개월 placebo)
p = R("results/s6/placebo_time.csv")
for meth in ("M1-B (adopted)", "mean3 (baseline)"):
    q = p[(p.unit == "U_P5") & (p.months == 12) & (p.method == meth)].effect_pct
    print(f"[VII] U_P5 12-month placebos with |effect| > 30% ({meth}): {100 * (q.abs() > 30).mean():.0f}% of {len(q)}")

# [VII] 80% 검출 효과 근사 (U_P4, 12개월): exp(±(1.96+0.84)·sd) − 1, sd = log(1+효과)/z
r = R("results/s5/real_reproduced.csv")
r = r[(r.unit == "U_P4") & (r.months == 12)].iloc[0]
sd = np.log1p(r.effect_pct / 100) / r.z
print(f"[VII] U_P4 12-month 80%-power effect: {100 * np.expm1(-2.8 * sd):+.0f}% / {100 * np.expm1(2.8 * sd):+.0f}% (log-sd {sd:.3f})")

# [VII] 교통 단위의 사전 구간 길이 (train + val)
u = R("results/s1/units.csv").set_index("unit")
for k in ("U_P1+P2+P3a+P3b", "U_P4"):
    a, b = u.loc[k, "train"].split("~")[0], u.loc[k, "val"].split("~")[1]
    print(f"[VII] {k} pre-policy months (train+val): {mi(b) - mi(a) + 1}")

# [I] 원래 과제의 큰 오차 달
mr = R("results/eda/baseline_mr_monthly.csv").set_index("ym")
print(f"[I] last-month rule MR: 2025-04 {mr.loc['2025-04', 'last month']:.3f}, 2025-08 {mr.loc['2025-08', 'last month']:.3f}")
