"""Stage 2 (EDA 보고서) 수치 중 final paper에 인용하는 것을 재현: 12개 분야 목록, 3개 규칙의 MR, 교통 비중.

MR (misallocation rate) = ½ Σ_s |ŝ_s − s_s| , 12개 분야 합 대비 비중, 월 평균.
실행: python src/eda_recap.py → results/eda/
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/eda"
OUT.mkdir(parents=True, exist_ok=True)
SECTORS12 = ["교통", "도로", "청소", "주택건축", "치수방재", "가로정비", "보건", "공원녹지", "환경",
             "경제/산업", "소방안전", "기타 불편사항"]
ENGLISH = {"교통": "Transport", "도로": "Road", "청소": "Cleaning", "주택건축": "Housing and building",
           "치수방재": "Flood control", "가로정비": "Street maintenance", "보건": "Public health",
           "공원녹지": "Parks and green space", "환경": "Environment", "경제/산업": "Economy and industry",
           "소방안전": "Fire safety", "기타 불편사항": "Other"}


def load12():
    d = pd.read_csv(ROOT / "data/raw/OA-12051_sector_monthly.csv", encoding="utf-8-sig")
    d["i"] = d["년도"].astype(int) * 12 + d["월"].astype(int) - 1
    d = d.set_index("i").sort_index()
    assert d.index.is_unique and (np.diff(d.index) == 1).all()
    return d[SECTORS12].astype(float)


def ym(i):
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def main():
    X = load12()
    S = X.div(X.sum(axis=1), axis=0)
    rules = {"last month": S.shift(1), "same month last year": S.shift(12),
             "mean of last 3 months": (S.shift(1) + S.shift(2) + S.shift(3)) / 3}
    mr = pd.DataFrame({k: 0.5 * (v - S).abs().sum(axis=1) for k, v in rules.items()})
    mr["ym"] = [ym(i) for i in mr.index]
    split = {"train 2019-2024": ("2019-01", "2024-12"), "val 2025": ("2025-01", "2025-12"),
             "test 2026-01..07": ("2026-01", "2026-07")}
    rows = []
    for nm, (a, b) in split.items():
        m = mr[(mr.ym >= a) & (mr.ym <= b)]
        rows.append(dict(split=nm, months=len(m), **{k: round(m[k].mean(), 4) for k in rules}))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "baseline_mr_by_split.csv", index=False, encoding="utf-8-sig")
    mr.to_csv(OUT / "baseline_mr_monthly.csv", encoding="utf-8-sig")
    tr = S[(S.index >= 2019 * 12) & (S.index <= 2024 * 12 + 11)]
    first = (X.loc[2019 * 12:].idxmax(axis=1) == "교통").mean()
    sect = pd.DataFrame({"sector_ko": SECTORS12, "sector_en": [ENGLISH[s] for s in SECTORS12],
                         "mean_share_train_pct": [round(100 * tr[s].mean(), 2) for s in SECTORS12]})
    sect.to_csv(OUT / "sectors12.csv", index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))
    print(sect.to_string(index=False))
    print(f"transport first in {first:.0%} of months 2019-01..2026-07")


if __name__ == "__main__":
    main()
