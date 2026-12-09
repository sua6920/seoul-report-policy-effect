"""F1: 2018-12 (P1 앱 전면 개편) 전후 비교통 분야 분류 체계 변경 검정.

교통(U_P1·U_P4·U_P6 처치)은 사용하지 않는다. 가로정비(U_P5 처치)는 U_P5 사전 검증 시작(2021-12) 이전 월만 사용.
비교통 범주: 8개 분야 + 기타 불편사항 + 경제/산업 + 소방안전 + 격차(OA-12052 총계 − OA-12051 12분야 합).

T1 구성 변화: 범주 구성비의 전년 같은 달 대비 Aitchison 거리, 3개월 평균. 대상 창 vs placebo 창 분포.
T2 분야별 단절: 분야별 Δ12 log의 3개월 평균, 대상 창의 placebo 분포 내 백분위.
T3 이동 쌍: 기대치(전년 같은 달 × 비교통 합계 증가율) 대비 초과 건수가 반대 부호이고 크기가 비슷한 분야 쌍.
T4 합계 연속성: 비교통 합계의 Δ12 log 3개월 평균, 대상 창의 placebo 분포 내 백분위.
T5 전 기간 스캔: T1 통계를 모든 3개월 창에 계산해 상위 창 나열.
실행: python src/followup_f1.py → results/f1/
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/f1"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = ("2018-12", "2019-02")
PLACEBO_START = ("2016-01", "2018-09")   # placebo 창 시작월 범위 (창 끝 ≤ 2018-11)
GARO_CUTOFF = "2021-11"                  # 가로정비 사용 한계 (U_P5 val 시작 직전)
SECTORS8 = ["도로", "청소", "주택건축", "치수방재", "가로정비", "보건", "공원녹지", "환경"]
PSEUDO = 0.5                             # 0건 대체


def load():
    r = pd.read_csv(ROOT / "data/raw/OA-12051_sector_monthly.csv", encoding="utf-8-sig") \
        .rename(columns={"년도": "y", "월": "m"})
    r["ym"] = r.y.astype(str) + "-" + r.m.astype(str).str.zfill(2)
    r = r.set_index("ym").sort_index()
    t = pd.read_csv(ROOT / "data/raw/OA-12052_total_monthly.csv", encoding="utf-8-sig")
    t = t.melt(id_vars="년도", value_vars=[f"{k}월" for k in range(1, 13)])
    t["ym"] = t["년도"].astype(str) + "-" + t["variable"].str[:-1].str.zfill(2)
    total = pd.to_numeric(t.set_index("ym")["value"], errors="coerce")
    all12 = SECTORS8 + ["교통", "경제/산업", "소방안전", "기타 불편사항"]
    df = r[SECTORS8].astype(float).copy()
    df["기타"] = r["기타 불편사항"].astype(float)
    df["경제·소방"] = (r["경제/산업"] + r["소방안전"]).astype(float)
    df["격차"] = (total.reindex(r.index) - r[all12].sum(axis=1)).clip(lower=0)
    return df[df.index >= "2015-01"]


def windows(index, start_lo, start_hi):
    idx = list(index)
    return [(idx[i], idx[i + 2]) for i in range(len(idx) - 2) if start_lo <= idx[i] <= start_hi]


def aitchison_yoy(df):
    x = df + PSEUDO
    clr = np.log(x).sub(np.log(x).mean(axis=1), axis=0)
    d = np.sqrt(((clr - clr.shift(12)) ** 2).sum(axis=1))
    return d


def pct_rank(obs, ref):
    ref = np.asarray(ref)
    return float((ref < obs).mean() * 100), float(((ref >= obs).sum() + 1) / (len(ref) + 1))


def main():
    df = load()
    pre = df[df.index <= "2019-11"]                       # T1~T4: 2015-01~2019-11 (가로정비 포함 가능 구간)
    cats = list(pre.columns)

    # T1
    dA = aitchison_yoy(pre)
    plc = windows(pre.index, *PLACEBO_START)
    ref = [dA.loc[a:b].mean() for a, b in plc]
    obs = dA.loc[TARGET[0]:TARGET[1]].mean()
    t1_pct, t1_p = pct_rank(obs, ref)
    t1 = dict(test="T1 구성 변화 (Aitchison, 전년 동월 대비)", target_value=round(obs, 3),
              placebo_median=round(float(np.median(ref)), 3), placebo_max=round(float(np.max(ref)), 3),
              percentile=round(t1_pct, 1), p_one_sided=round(t1_p, 3), n_placebo=len(ref))

    # T2
    L = np.log(pre + PSEUDO)
    D = L - L.shift(12)
    t2 = []
    for c in cats:
        r_ = [D[c].loc[a:b].mean() for a, b in plc]
        o = D[c].loc[TARGET[0]:TARGET[1]].mean()
        pc, _ = pct_rank(o, r_)
        p2 = min(1.0, 2 * min((np.sum(np.array(r_) >= o) + 1) / (len(r_) + 1), (np.sum(np.array(r_) <= o) + 1) / (len(r_) + 1)))
        t2.append(dict(category=c, target_dlog12=round(o, 3), target_pct_change=round(100 * (np.exp(o) - 1), 1),
                       placebo_median_dlog12=round(float(np.median(r_)), 3),
                       placebo_min=round(float(np.min(r_)), 3), placebo_max=round(float(np.max(r_)), 3),
                       percentile=round(pc, 1), p_two_sided=round(p2, 3),
                       outside_range=bool(o < np.min(r_) or o > np.max(r_))))
    t2 = pd.DataFrame(t2)

    # T3: 초과 건수 (기대치 = 전년 동월 × 비교통 합계 증가율)
    tot = pre.sum(axis=1)
    g = tot / tot.shift(12)
    exp_ = pre.shift(12).mul(g, axis=0)
    exc = (pre - exp_).loc[TARGET[0]:TARGET[1]].sum()
    pairs = []
    for i, a in enumerate(cats):
        for b in cats[i + 1:]:
            ea, eb = exc[a], exc[b]
            if np.sign(ea) != np.sign(eb) and min(abs(ea), abs(eb)) > 0:
                ratio = max(abs(ea), abs(eb)) / min(abs(ea), abs(eb))
                if ratio <= 2.0 and min(abs(ea), abs(eb)) >= 300:
                    pairs.append(dict(a=a, excess_a=int(round(ea)), b=b, excess_b=int(round(eb)),
                                      size_ratio=round(ratio, 2), net=int(round(ea + eb))))
    t3 = pd.DataFrame(pairs).sort_values("size_ratio") if pairs else pd.DataFrame(columns=["a", "b"])
    excess_tbl = pd.DataFrame({"category": exc.index, "excess_3m": exc.round(0).astype(int).values})

    # T4
    lt = np.log(tot)
    dt = lt - lt.shift(12)
    ref4 = [dt.loc[a:b].mean() for a, b in plc]
    o4 = dt.loc[TARGET[0]:TARGET[1]].mean()
    pc4, _ = pct_rank(o4, ref4)
    t4 = dict(test="T4 비교통 합계 Δ12 log", target_value=round(o4, 3), target_pct_change=round(100 * (np.exp(o4) - 1), 1),
              placebo_median=round(float(np.median(ref4)), 3), placebo_min=round(float(np.min(ref4)), 3),
              placebo_max=round(float(np.max(ref4)), 3), percentile=round(pc4, 1))

    # T5: 전 기간 스캔. 2021-12 이후는 가로정비 제외 구성으로 별도 계산
    dA_full_a = aitchison_yoy(df[df.index <= GARO_CUTOFF])
    dA_full_b = aitchison_yoy(df[[c for c in df.columns if c != "가로정비"]])
    scan = []
    for a, b in windows(df.index, "2016-01", "2026-05"):
        if b <= GARO_CUTOFF:
            scan.append(dict(window=f"{a}~{b}", composition="가로정비 포함", stat=dA_full_a.loc[a:b].mean()))
        scan.append(dict(window=f"{a}~{b}", composition="가로정비 제외", stat=dA_full_b.loc[a:b].mean()))
    scan = pd.DataFrame(scan)
    scan["rank_in_composition"] = scan.groupby("composition")["stat"].rank(ascending=False).astype(int)
    scan = scan.sort_values(["composition", "rank_in_composition"])

    pd.DataFrame([t1, t4]).to_csv(OUT / "t1_t4_summary.csv", index=False, encoding="utf-8-sig")
    t2.to_csv(OUT / "t2_category_breaks.csv", index=False, encoding="utf-8-sig")
    t3.to_csv(OUT / "t3_transfer_pairs.csv", index=False, encoding="utf-8-sig")
    excess_tbl.to_csv(OUT / "t3_excess_counts.csv", index=False, encoding="utf-8-sig")
    scan.to_csv(OUT / "t5_scan.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print(pd.DataFrame([t1]).to_string(index=False)); print()
    print(t2.to_string(index=False)); print()
    print(excess_tbl.to_string(index=False)); print()
    print(t3.to_string(index=False)); print()
    print(pd.DataFrame([t4]).to_string(index=False)); print()
    print(scan.groupby("composition").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
