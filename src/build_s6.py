"""S6 (논문용 비교): proposal의 baseline 규칙과 Random Forest를 채택 모델과 같은 분할에서 비교하고,
U_P5 효과를 proposal 지표 MR로 환산한다.

- Baseline (proposal 규칙, 수준 반사실): 최근 3개월 평균(고정 baseline; 2025 검증 최선, 교수 피드백),
  직전 달, 전년 같은 달(재귀). 학습 파라미터가 없으므로 val/test에서 고르지 않는다.
- RF: Δ12 log(처치) ~ Δ12 log(대조 세트) 회귀를 RandomForest로 대체. 하이퍼파라미터는 사전에 고정
  (n_estimators=500, min_samples_leaf=3, max_features=1.0), 튜닝하지 않음. seed 5개.
- 비교 지표 (모든 방법 공통):
  (1) val 12개월 MAPE·편향 (S3와 같은 정의)
  (2) 시간 placebo (S5와 같은 가짜 시행일·창·제외 규칙): placebo 효과의 중앙값, 평균 |효과|(잡음 바닥),
      경험적 2.5/97.5% 분위수(경험적 검출 한계), 실제 효과의 경험적 p (|log(1+효과)| 순위)
- MR 환산: U_P5 테스트 월에서 가로정비 실측을 반사실로 바꾼 12분야 비중과 실제 비중의 MR

실행: python src/build_s6.py → results/s6/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as R  # noqa: E402
import build_s3 as S3  # noqa: E402
import build_s4 as S4  # noqa: E402
import eda_recap as E  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/s6"
OUT.mkdir(parents=True, exist_ok=True)
mi, ym, wide, units = S3.mi, S3.ym, S3.wide, S3.units
HS, MIN_FIT = (3, 6, 12), 24
RF_SEEDS = [0, 1, 2, 3, 4]
RF_KW = dict(n_estimators=500, min_samples_leaf=3, max_features=1.0)
METHODS = ["mean3 (baseline)", "last month", "seasonal naive", "RF"]


def rule_cf(name, y, t_f, idx):
    """규칙 반사실 (수준). y: 처치 실측 (t_f 이후는 쓰지 않음)."""
    out = {}
    for t in idx:
        if name.startswith("mean3"):
            out[t] = y.loc[t_f - 3:t_f - 1].mean()
        elif name == "last month":
            out[t] = y.loc[t_f - 1]
        else:  # seasonal naive, 재귀
            out[t] = out[t - 12] if t - 12 >= t_f else y.loc[t - 12]
    return np.array([out[t] for t in idx])


def rf_cf(tgt, cols, fit_idx, idx, t_f, data, seed):
    L = np.log1p(data[R.SECTORS].astype(float))
    d12 = L - L.shift(12)
    m = RandomForestRegressor(random_state=seed, **RF_KW)
    m.fit(d12.loc[fit_idx, cols].values, d12.loc[fit_idx, tgt].values)
    pd_ = m.predict(d12.loc[idx, cols].values)
    y_log = L[tgt].where(L.index < t_f)
    return np.expm1(S4.recurse_levels(y_log, t_f, pd.Index(idx), pd_[None, :])[0])


def cf_method(meth, tgt, cols, tr0, t_f, idx, data, seed=0):
    if meth == "RF":
        return rf_cf(tgt, cols, pd.Index(range(tr0, t_f)), idx, t_f, data, seed)
    return rule_cf(meth, data[tgt].astype(float), t_f, idx)


def main():
    val_rows, real_rows, pl_rows = [], [], []
    for uid, plan in S4.PLAN.items():
        u = units.loc[uid]
        tgt = u.sector
        tr0 = mi(u.train.split("~")[0])
        v0, v1 = [mi(x) for x in u.val.split("~")]
        t0, t1 = [mi(x) for x in u.test.split("~")]
        cols = S4.controls_for(uid, plan["model"])
        exposure = float(S4.reg.loc[u.policies.split("+")[0], "first_month_exposure"])
        s_full = t0 + (1 if exposure < 1 else 0)

        # (1) val: train으로만 (S3와 같은 구간), val 이후 자료 사용 금지
        dv = wide.loc[:v1]
        vidx = list(range(v0, v1 + 1))
        yv = dv.loc[vidx, tgt].astype(float).values
        for meth in METHODS:
            seeds = RF_SEEDS if meth == "RF" else [0]
            for sd in seeds:
                # S3와 같이 train 구간만으로 적합: RF는 fit_idx = tr0..v0-1, 규칙은 v0 직전 실측만 사용
                p = cf_method(meth, tgt, cols, tr0, v0, vidx, dv, sd)
                ape = np.abs(p - yv) / yv
                val_rows.append(dict(unit=uid, method=meth, seed=sd, MAPE_pct=round(100 * ape.mean(), 1),
                                     bias_pct=round(100 * ((p - yv) / yv).mean(), 1)))

        # (2) 실제 효과 (test): 규칙은 t0 직전 실측, RF는 train+val로 재적합
        data = wide.loc[:t1]
        tidx = list(range(t0, t1 + 1))
        ya = data.loc[tidx, tgt].astype(float).values
        for meth in METHODS:
            seeds = RF_SEEDS if meth == "RF" else [0]
            for sd in seeds:
                p = cf_method(meth, tgt, cols, tr0, t0, tidx, data, sd)
                for H in HS:
                    if s_full + H - 1 > t1:
                        continue
                    ks = list(range(s_full - t0, s_full - t0 + H))
                    real_rows.append(dict(unit=uid, method=meth, seed=sd, months=H,
                                          effect_pct=round(100 * (ya[ks].sum() / p[ks].sum() - 1), 1)))

        # (3) 시간 placebo: S5와 같은 가짜 시행일·제외 규칙, t0 이전 자료만
        pre = wide.loc[: t0 - 1]
        starts = [mi(p["start"].isoformat()[:7]) for p in R.POLICIES if p["sector"] == tgt]
        for tf in range(tr0 + MIN_FIT, t0):
            hmax = min(12, t0 - tf)
            if hmax < 3:
                continue
            fidx = list(range(tf, tf + hmax))
            assert max(fidx) < t0
            yf = pre.loc[fidx, tgt].astype(float).values
            for meth in METHODS:
                p = cf_method(meth, tgt, cols, tr0, tf, fidx, pre, 0)
                for H in HS:
                    if H > hmax or any(tf <= s <= tf + H - 1 for s in starts):
                        continue
                    pl_rows.append(dict(unit=uid, method=meth, months=H, fake_start=ym(tf),
                                        effect_pct=round(100 * (yf[:H].sum() / p[:H].sum() - 1), 1)))
        print(f"{uid}: done", flush=True)

    val, real, pl = map(pd.DataFrame, (val_rows, real_rows, pl_rows))
    # 채택 모델 행 추가 (S3 val, S4 실제, S5 placebo)
    s3 = pd.read_csv(ROOT / "results/s3/val_metrics.csv", encoding="utf-8-sig")
    s4 = pd.read_csv(ROOT / "results/s4/effects.csv", encoding="utf-8-sig")
    s5 = pd.read_csv(ROOT / "results/s5/placebo_time.csv", encoding="utf-8-sig")
    for uid, plan in S4.PLAN.items():
        lab = f"{plan['model']} (adopted)"
        m = s3[(s3.unit == uid) & (s3.model == plan["model"])].iloc[0]
        val.loc[len(val)] = dict(unit=uid, method=lab, seed=0, MAPE_pct=m.MAPE_pct, bias_pct=m.bias_pct)
        for _, e in s4[(s4.unit == uid) & (s4.kind == "주: 누적")].iterrows():
            real.loc[len(real)] = dict(unit=uid, method=lab, seed=0, months=e.months, effect_pct=e.effect_pct)
        su = "U_P1" if uid.startswith("U_P1") else uid
        for _, q in s5[s5.unit == su].iterrows():
            pl.loc[len(pl)] = dict(unit=uid, method=lab, months=q.months, fake_start=q.fake_start,
                                   effect_pct=q.effect_pct)

    summ = []
    for (uid, meth, H), g in real.groupby(["unit", "method", "months"]):
        e = g.effect_pct.mean()
        q = pl[(pl.unit == uid) & (pl.method == meth) & (pl.months == H)].effect_pct.values
        v = val[(val.unit == uid) & (val.method == meth)]
        row = dict(unit=uid, method=meth, months=H, val_MAPE=round(v.MAPE_pct.mean(), 1),
                   val_bias=round(v.bias_pct.mean(), 1), effect_pct=round(e, 1),
                   effect_seed_range=f"{g.effect_pct.min():+.1f}~{g.effect_pct.max():+.1f}" if len(g) > 1 else "",
                   placebo_n=len(q))
        if len(q):
            lr, lq = np.log1p(e / 100), np.log1p(q / 100)
            lo, hi = np.quantile(q, [0.025, 0.975])
            row.update(placebo_median=round(float(np.median(q)), 1), placebo_mean_abs=round(float(np.abs(q).mean()), 1),
                       placebo_q025=round(lo, 1), placebo_q975=round(hi, 1),
                       p_emp=round((1 + (np.abs(lq) >= abs(lr)).sum()) / (1 + len(q)), 3),
                       outside_placebo_range=bool(e < q.min() or e > q.max()))
        summ.append(row)
    summ = pd.DataFrame(summ)

    mr = mr_bridge()
    for nm, df in [("val_metrics", val), ("real_effects", real), ("placebo_time", pl), ("comparison", summ),
                   ("mr_bridge_U_P5", mr)]:
        df.to_csv(OUT / f"{nm}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(summ.to_string(index=False))
    print(mr.to_string(index=False))


def mr_bridge():
    """U_P5: 가로정비 실측 → 반사실로 바꾼 12분야 비중 vs 실제 비중의 MR, 그리고 계획 규칙(최근 3개월 평균)의 MR 분해."""
    X = E.load12()
    mc = pd.read_csv(ROOT / "results/s4/monthly_counterfactual.csv", encoding="utf-8-sig")
    mc = mc[mc.unit == "U_P5"].copy()
    mc["i"] = mc.ym.map(mi)
    S = X.div(X.sum(axis=1), axis=0)
    rule = (S.shift(1) + S.shift(2) + S.shift(3)) / 3
    rows = []
    for _, r in mc.iterrows():
        i = r.i
        xc = X.loc[i].copy()
        assert xc["가로정비"] == r.actual
        xc["가로정비"] = r.counterfactual
        sc = xc / xc.sum()
        sa = S.loc[i]
        # 규칙 예측은 i-1..i-3의 실제 비중(정책 이후 달 포함 가능): 계획자가 실제로 쓰는 값
        rows.append(dict(ym=r.ym, actual=int(r.actual), counterfactual=round(r.counterfactual),
                         share_actual_pct=round(100 * sa["가로정비"], 2), share_cf_pct=round(100 * sc["가로정비"], 2),
                         MR_policy=round(0.5 * (sa - sc).abs().sum(), 4),
                         MR_rule_vs_actual=round(0.5 * (rule.loc[i] - sa).abs().sum(), 4),
                         MR_rule_vs_cf=round(0.5 * (rule.loc[i] - sc).abs().sum(), 4)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
