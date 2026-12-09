"""S4: 정책 효과 추정 (테스트 구간 최초 개방). 규칙은 docs/steps/S4_plan.md에 사전 등록.

- 채택 모델을 train+val로 재적합 (구조 고정), 테스트 구간 반사실 경로 시뮬레이션
- 처치 분야의 테스트 실측은 반사실 계산에 쓰지 않음 (효과 계산 단계에서만 사용)
실행: python src/build_s4.py  →  results/s4/
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as R  # noqa: E402
import build_s3 as S3  # noqa: E402  (데이터·유틸 재사용, main은 실행하지 않음)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/s4"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261210
N_SIM_M1, N_BOOT_M2 = 2000, 1000
plt.rcParams["font.family"] = "Noto Sans CJK JP"

mi, ym = S3.mi, S3.ym
wide, reg, units, sets = S3.wide, S3.reg, S3.units, S3.sets
val_met = pd.read_csv(ROOT / "results/s3/val_metrics.csv", encoding="utf-8-sig")

# S4_plan.md 5절 고정 구조
PLAN = {
    "U_P1+P2+P3a+P3b": dict(model="M1-A", order=(1, 0)),
    "U_P1":            dict(model="M1-A", order=(1, 0)),
    "U_P4":            dict(model="M2"),
    "U_P5":            dict(model="M1-B", order=(2, 2)),
}


def controls_for(uid, model):
    s = sets.loc[uid]
    col = {"M1-A": "setA_composite", "M2": "setA_composite", "M1-B": "setB_selected"}[model]
    return [c for c in str(s[col]).split(",") if c and c not in ("nan", "(없음)")]


def recurse_levels(y_log, d_m, test_idx, dpaths):
    """dpaths: (R, h) Δ12 경로 → (R, h) log 수준 경로. t-12 ≥ d_m이면 반사실 경로 값 사용."""
    R_, h = dpaths.shape
    lv = np.empty((R_, h))
    pos = {i: k for k, i in enumerate(test_idx)}
    for k, t in enumerate(test_idx):
        if t - 12 >= d_m:
            lv[:, k] = lv[:, pos[t - 12]] + dpaths[:, k]
        else:
            lv[:, k] = y_log.loc[t - 12] + dpaths[:, k]
    return lv


def run_m1(uid, u, plan, data, y_log, d12, fit_idx, test_idx, d_m):
    cols = controls_for(uid, plan["model"])
    comp = (d12[cols] - d12.loc[fit_idx, cols].mean()) / d12.loc[fit_idx, cols].std()
    comp = comp.mean(axis=1)
    m = SARIMAX(d12.loc[fit_idx, "_y"].values, exog=comp.loc[fit_idx].values.reshape(-1, 1),
                order=(plan["order"][0], 0, plan["order"][1]), trend="c").fit(disp=False)
    Xt = comp.loc[test_idx].values.reshape(-1, 1)
    point_d = np.asarray(m.get_forecast(len(test_idx), exog=Xt).predicted_mean)
    sims = m.simulate(nsimulations=len(test_idx), repetitions=N_SIM_M1, anchor="end", exog=Xt,
                      rng=np.random.default_rng(SEED))  # statsmodels 0.15는 np.random.seed를 무시함
    sims = np.asarray(sims).reshape(len(test_idx), -1).T
    info = dict(controls=",".join(cols), order=str(plan["order"]), beta=round(float(m.params[1]), 4),
                n_fit=len(fit_idx), aic=round(m.aic, 1))
    return point_d, sims, info


def run_m2(uid, u, plan, data, y_log, d12, fit_idx, test_idx, d_m):
    cols = controls_for(uid, "M2")
    Y = d12.loc[fit_idx, "_y"].values
    C = d12.loc[fit_idx, cols].values
    Ct = d12.loc[test_idx, cols].values
    a, w = S3._sc_weights(Y, C)
    fitted = a + C @ w
    resid = Y - fitted
    n, h = len(Y), len(test_idx)
    b = int(np.ceil(n ** (1 / 3)))
    rng = np.random.default_rng(SEED)

    def block(k):
        out = []
        while len(out) < k:
            st = rng.integers(0, n - b + 1)
            out.extend(resid[st:st + b])
        return np.array(out[:k])
    sims = np.empty((N_BOOT_M2, h))
    for r in range(N_BOOT_M2):
        a_s, w_s = S3._sc_weights(fitted + block(n), C)
        sims[r] = a_s + Ct @ w_s + block(h)
    point_d = a + Ct @ w
    info = dict(controls=",".join(cols), weights=", ".join(f"{c}:{x:.2f}" for c, x in zip(cols, w) if x > 0.005),
                block_len=b, n_fit=n)
    return point_d, sims, info


def windows_for(d_m, exposure, test_end):
    s_full = d_m + (1 if exposure < 1 else 0)
    out = []
    for H in (3, 6, 12):
        if s_full + H - 1 <= test_end:
            out.append(("주: 누적", H, s_full, s_full + H - 1))
    k = 0
    while s_full + 3 * k + 2 <= test_end:
        out.append(("주: 3개월 블록", 3, s_full + 3 * k, s_full + 3 * k + 2))
        k += 1
    if exposure < 1:
        for H in (3, 6, 12):
            if d_m + H - 1 <= test_end:
                out.append(("민감도: 첫 달 포함", H, d_m, d_m + H - 1))
    return out


def tags_for(sector, a, b):
    pols = [f"{p['id']}({p['start'].isoformat()[5:]})" for p in R.POLICIES
            if p["sector"] == sector and a <= mi(p["start"].isoformat()[:7]) <= b]
    evs = [e["id"] for e in R.EVENTS
           if (e["sectors"] is None or sector in e["sectors"]) and mi(f"{e['start'][0]}-{e['start'][1]:02d}") <= b
           and mi(f"{e['end'][0]}-{e['end'][1]:02d}") >= a]
    return ", ".join(pols) or "-", ", ".join(evs) or "-"


def main():
    eff_rows, mon_rows, spec_rows = [], [], []
    for uid, plan in PLAN.items():
        u = units.loc[uid]
        tr0 = mi(u.train.split("~")[0])
        v1 = mi(u.val.split("~")[1])
        t0, t1 = [mi(x) for x in u.test.split("~")]
        data = wide.loc[: t1]
        tgt = u.sector
        L = np.log1p(data[R.SECTORS].astype(float))
        d12 = L - L.shift(12)
        d12["_y"] = d12[tgt]
        # 반사실 계산용 처치 수준: 테스트 구간은 마스킹 (사용 금지)
        y_log_pre = L[tgt].where(L.index < t0)
        fit_idx = pd.Index(range(tr0, v1 + 1))
        test_idx = pd.Index(range(t0, t1 + 1))
        assert y_log_pre.loc[test_idx].isna().all()
        fit_d12_ok = d12.loc[fit_idx, "_y"].notna().all()
        assert fit_d12_ok

        fn = run_m2 if plan["model"] == "M2" else run_m1
        point_d, dsims, info = fn(uid, u, plan, data, y_log_pre, d12, fit_idx, test_idx, t0)
        point_lv = recurse_levels(y_log_pre, t0, test_idx, point_d[None, :])[0]
        sim_lv = recurse_levels(y_log_pre, t0, test_idx, dsims)
        assert not np.isnan(point_lv).any() and not np.isnan(sim_lv).any()
        cf_pt = np.expm1(point_lv)
        cf_sim = np.expm1(sim_lv)
        actual = data.loc[test_idx, tgt].astype(float).values   # 여기서 처음 사용
        bias = float(val_met[(val_met.unit == uid) & (val_met.model == plan["model"])].bias_pct.iloc[0]) / 100
        exposure = float(reg.loc[u.policies.split("+")[0], "first_month_exposure"])
        spec_rows.append(dict(unit=uid, model=plan["model"], sector=tgt, test=u.test, val_bias_pct=round(100 * bias, 1),
                              first_month_exposure=exposure, **info))

        for k, t in enumerate(test_idx):
            mon_rows.append(dict(unit=uid, ym=ym(t), actual=actual[k], counterfactual=round(cf_pt[k], 1),
                                 cf_lo95=round(float(np.quantile(cf_sim[:, k], 0.025)), 1),
                                 cf_hi95=round(float(np.quantile(cf_sim[:, k], 0.975)), 1),
                                 monthly_effect_pct=round(100 * (actual[k] / cf_pt[k] - 1), 1)))

        pos = {i: k for k, i in enumerate(test_idx)}
        for kind, H, a, b in windows_for(t0, exposure, t1):
            ks = [pos[i] for i in range(a, b + 1)]
            A = actual[ks].sum()
            S = cf_pt[ks].sum()
            Ss = cf_sim[:, ks].sum(axis=1)
            eff = A / S - 1
            ci = np.quantile(A / Ss - 1, [0.025, 0.975])
            det = np.quantile(Ss / S - 1, [0.025, 0.975])
            verdict = "증가 효과" if eff > det[1] else ("감소 효과" if eff < det[0] else "검출 안 됨")
            pols, evs = tags_for(tgt, a, b)
            eff_rows.append(dict(unit=uid, model=plan["model"], kind=kind, months=H, window=f"{ym(a)}~{ym(b)}",
                                 actual_sum=int(A), counterfactual_sum=int(round(S)), diff=int(round(A - S)),
                                 effect_pct=round(100 * eff, 1),
                                 effect_ci95=f"{100 * ci[0]:+.1f} ~ {100 * ci[1]:+.1f}",
                                 detection_limit=f"{100 * det[0]:+.1f} / {100 * det[1]:+.1f}",
                                 verdict=verdict,
                                 effect_bias_adj_pct=round(100 * (A / (S / (1 + bias)) - 1), 1),
                                 new_policies_in_window=pols, events_in_window=evs))
        plot_unit(uid, u, data, tgt, test_idx, t0, cf_pt, cf_sim, exposure,
                  [r for r in eff_rows if r["unit"] == uid and r["kind"] == "주: 누적"])

    eff = pd.DataFrame(eff_rows)
    eff.to_csv(OUT / "effects.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mon_rows).to_csv(OUT / "monthly_counterfactual.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(spec_rows).to_csv(OUT / "model_refit.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(spec_rows).to_string(index=False))
    print()
    print(eff.to_string(index=False))


def plot_unit(uid, u, data, tgt, test_idx, t0, cf_pt, cf_sim, exposure, cum_rows):
    show = pd.Index(range(t0 - 24, test_idx[-1] + 1))
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)
    lo = np.quantile(cf_sim, 0.025, axis=0)
    hi = np.quantile(cf_sim, 0.975, axis=0)
    ax.fill_between(test_idx, lo, hi, color="#257de0", alpha=0.15, lw=0, label="반사실 95% 예측구간")
    ax.plot(test_idx, cf_pt, color="#257de0", ls="--", lw=2, label="반사실 (정책이 없었다면)")
    ax.plot(show, data.loc[show, tgt], color="#1f1f1f", lw=2, label="실측")
    ax.axvline(t0 - 0.5, color="#9c9c9c", lw=1)
    ax.text(t0 - 0.3, ax.get_ylim()[1] * 0.98, f"{u.policies} 시행 ({ym(t0)}, 첫 달 노출 {exposure:.2f})",
            fontsize=9, va="top", color="#444")
    ticks = [i for i in show if i % 6 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([ym(i) for i in ticks], fontsize=9)
    ax.set_ylabel(f"{tgt} 월 신고 건수", fontsize=10)
    sub = " · ".join(f"{r['months']}개월 {r['effect_pct']:+.1f}% ({r['verdict']})" for r in cum_rows)
    ax.set_title(f"{uid}: 실측 vs 반사실\n{sub}", fontsize=10.5, loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.tight_layout()
    fig.savefig(OUT / f"fig_effect_{uid.replace('+', '_')}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
