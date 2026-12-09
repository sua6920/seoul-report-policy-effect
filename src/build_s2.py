"""S2: 검증 단위별 대조군 후보 진단 (사전 구간만 사용).

사전 구간 = history(2015-01~2015-12) + train. val/test는 보지 않는다.
진단 항목
  - 계절성 강도 F_S, 추세 강도 F_T (STL, period=12; Hyndman & Athanasopoulos 정의)
  - Δ12 log 자기상관 ac1 (계절 제거 후 지속성)
  - 연도간 계절 프로파일 평균 상관 (완전한 연도 ≥2개일 때)
  - 급증 횟수 (직전 12개월 중앙값의 3배 초과, 중앙값 ≥100)
  - 처치 분야와의 관계: 원계열 상관(raw), Δ12 상관, 사전백색화 Δ12 상관(+p값), 전·후반부 Δ12 상관
  - 계절 프로파일 상관 (공유 계절성)
실행: python src/build_s2.py  →  results/s2/
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "results" / "s1"
OUT = ROOT / "results" / "s2"
OUT.mkdir(parents=True, exist_ok=True)

# 분류 임계값 (S2 제안값, docs/steps/S2.md에서 검토)
FS_STRONG = 0.6      # 계절형
FT_STRONG = 0.6      # 추세형
RSHARE_NOISY = 0.15  # STL 잔차 분산 / 전체 분산이 이 이상이면 노이즈형
ROBUST_Z = 3.5       # STL 잔차 robust z 이상치 개수(참고용; 짧은 창에서 MAD 과소로 과다 검출되어 분류에는 미사용)
SURGE_RATIO, SURGE_MIN_MED = 3.0, 100
P_SELECT = 0.10
OBS_PER_PARAM = 10


def mi(s):
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def stl_strength(x):
    r = STL(x, period=12, robust=True).fit()
    var = np.var
    fs = max(0.0, 1 - var(r.resid) / var(r.seasonal + r.resid))
    ft = max(0.0, 1 - var(r.resid) / var(r.trend + r.resid))
    resid = np.asarray(r.resid)
    rshare = var(resid) / var(x)                      # 잔차가 전체 분산에서 차지하는 비율
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    n_out = int((np.abs(resid - np.median(resid)) > ROBUST_Z * mad).sum()) if mad > 0 else 0
    return fs, ft, rshare, n_out, ac1(resid)


def ac1(x):
    x = np.asarray(x) - np.mean(x)
    return float((x[1:] * x[:-1]).sum() / (x * x).sum())


def year_profile_corr(logx, yms):
    df = pd.DataFrame({"v": logx, "y": [s[:4] for s in yms], "m": [s[5:] for s in yms]})
    full = [g.sort_values("m")["v"].values for _, g in df.groupby("y") if len(g) == 12]
    if len(full) < 2:
        return np.nan, len(full)
    prof = [p - p.mean() for p in full]
    cs = [np.corrcoef(prof[a], prof[b])[0, 1] for a in range(len(prof)) for b in range(a + 1, len(prof))]
    return float(np.nanmean(cs)), len(full)


def surges(counts):
    n = 0
    for t in range(12, len(counts)):
        med = np.median(counts[t - 12:t])
        if med >= SURGE_MIN_MED and counts[t] > SURGE_RATIO * med:
            n += 1
    return n


def prewhitened_corr(x, y):
    """x(대조)에 AR(p) 적합(p≤3, AIC), 같은 필터를 y에 적용한 뒤 동시점 상관."""
    n = len(x)
    pmax = max(1, min(3, n // 8))
    p = int(np.argmin([AutoReg(x, lags=k).fit().aic for k in range(1, pmax + 1)]) + 1)
    f = AutoReg(x, lags=p).fit()
    phi, c = f.params[1:], f.params[0]

    def filt(s):
        return np.array([s[t] - c - np.dot(phi, s[t - p:t][::-1]) for t in range(p, len(s))])
    ex, ey = filt(x), filt(y)
    r, pv = stats.pearsonr(ex, ey)
    return float(r), float(pv), p, len(ex)


def classify(fs, ft, rshare, n_out):
    tags = []
    if fs >= FS_STRONG:
        tags.append("계절")
    if ft >= FT_STRONG:
        tags.append("추세")
    if rshare >= RSHARE_NOISY:
        tags.append("노이즈")
    return "+".join(tags) if tags else "안정"


def main():
    wide = pd.read_csv(S1 / "panel_wide.csv", encoding="utf-8-sig")
    wide["ym"] = wide.apply(lambda r: f"{int(r.year):04d}-{int(r.month):02d}", axis=1)
    raw_all = pd.read_csv(ROOT / "data/raw/OA-12051_sector_monthly.csv", encoding="utf-8-sig") \
        .rename(columns={"년도": "year", "월": "month"})
    raw_all["ym"] = raw_all.apply(lambda r: f"{int(r.year):04d}-{int(r.month):02d}", axis=1)
    raw_all = raw_all.sort_values("ym").reset_index(drop=True)

    units = pd.read_csv(S1 / "units.csv", encoding="utf-8-sig")
    units = units[units.testable]

    diag_rows, ctl_corr_rows, summary_rows = [], [], []
    for _, u in units.iterrows():
        tr_end = u.train.split("~")[1]
        w = wide[(wide.ym >= "2015-01") & (wide.ym <= tr_end)].reset_index(drop=True)
        yms = w.ym.tolist()
        n_pre = len(w)
        L = np.log1p(w[R.SECTORS].astype(float))
        D12 = (L - L.shift(12)).iloc[12:].reset_index(drop=True)
        n_d12 = len(D12)
        r_crit = stats.t.ppf(0.975, n_d12 - 2) / np.sqrt(n_d12 - 2 + stats.t.ppf(0.975, n_d12 - 2) ** 2)
        treated = u.sector
        controls = u.controls.split(",")
        half = n_d12 // 2
        mprof = L.groupby(w.month.values).mean()

        for s in [treated] + controls:
            x = L[s].values
            fs, ft, rshare, n_out, ac1_res = stl_strength(x)
            a1 = ac1(D12[s].values)
            ypc, nyears = year_profile_corr(x, yms)
            cnt_hist = raw_all[raw_all.ym <= tr_end][s].astype(float).values
            win_start = len(cnt_hist) - n_pre
            n_surge = surges(cnt_hist[max(0, win_start - 12):])  # 창 내부 급증 (직전 12개월 기준 포함)
            sd_d1 = float(np.std(np.diff(x)))
            row = dict(unit=u.unit, sector=s, role="처치" if s == treated else "대조후보",
                       n_pre=n_pre, n_d12=n_d12, mean_count=round(float(w[s].mean()), 1),
                       F_S=round(fs, 2), F_T=round(ft, 2), ac1_d12=round(a1, 2),
                       year_profile_corr=round(ypc, 2) if not np.isnan(ypc) else None, n_full_years=nyears,
                       resid_share=round(rshare, 2), resid_outliers=n_out, ac1_resid=round(ac1_res, 2),
                       surges_raw=n_surge, sd_dlog1=round(sd_d1, 3), type=classify(fs, ft, rshare, n_out))
            if s != treated:
                r_raw = np.corrcoef(L[treated], L[s])[0, 1]
                r_d12 = np.corrcoef(D12[treated], D12[s])[0, 1]
                r_pw, p_pw, p_ar, n_pw = prewhitened_corr(D12[s].values, D12[treated].values)
                r_h1 = np.corrcoef(D12[treated][:half], D12[s][:half])[0, 1]
                r_h2 = np.corrcoef(D12[treated][half:], D12[s][half:])[0, 1]
                r_seas = np.corrcoef(mprof[treated], mprof[s])[0, 1]
                row.update(r_raw=round(r_raw, 2), r_seasonal_profile=round(r_seas, 2), r_d12=round(r_d12, 2),
                           r_prewhitened=round(r_pw, 2), p_prewhitened=round(p_pw, 3), ar_order=p_ar,
                           r_d12_half1=round(r_h1, 2), r_d12_half2=round(r_h2, 2),
                           sign_stable=bool(np.sign(r_h1) == np.sign(r_h2)),
                           spurious_gap=round(r_raw - r_pw, 2))
            diag_rows.append(row)

        # 대조군 간 다중공선성 (Δ12)
        C = D12[controls]
        cm = C.corr()
        eig = np.linalg.eigvalsh(cm.values)
        cond = float(np.sqrt(eig.max() / max(eig.min(), 1e-12)))
        for a in controls:
            for b in controls:
                if a < b:
                    ctl_corr_rows.append(dict(unit=u.unit, a=a, b=b, r_d12=round(cm.loc[a, b], 2)))

        # 대조군 세트 제안 (사전 등록 규칙)
        d = pd.DataFrame([r for r in diag_rows if r["unit"] == u.unit and r["role"] == "대조후보"])
        k_max = max(1, n_d12 // OBS_PER_PARAM)
        cand = d[(d.p_prewhitened < P_SELECT) & d.sign_stable] \
            .assign(a=lambda z: z.r_prewhitened.abs()).sort_values("a", ascending=False)
        set_b = cand.sector.tolist()[:k_max]
        noisy = d[d.type.str.contains("노이즈")].sector.tolist()
        set_a = [c for c in controls if c not in noisy]
        summary_rows.append(dict(
            unit=u.unit, treated=treated, n_d12=n_d12, r_crit_5pct=round(float(r_crit), 2), k_max=k_max,
            condition_number=round(cond, 1),
            setA_composite=",".join(set_a), setA_excluded_noisy=",".join(noisy),
            setB_selected=",".join(set_b) if set_b else "(없음)",
            setB_candidates_over_kmax=",".join(cand.sector.tolist()[k_max:]),
            setC_loo="setA에서 1개씩 제외 (%d개)" % len(set_a)))

    diag = pd.DataFrame(diag_rows)
    diag.to_csv(OUT / "control_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ctl_corr_rows).to_csv(OUT / "control_pair_corr.csv", index=False, encoding="utf-8-sig")
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(OUT / "control_sets.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for unit in summ.unit:
        print(f"\n=== {unit}")
        print(diag[diag.unit == unit].drop(columns=["unit"]).to_string(index=False))
    print("\n=== 세트 제안")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
