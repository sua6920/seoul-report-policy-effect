"""S5: 시간 placebo, 공간 placebo, 하나씩 빼기, 최종 판정. 규칙은 docs/steps/S5_plan.md에 사전 등록.

실행: python src/build_s5.py  →  results/s5/
"""
import sys
import time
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
import build_s3 as S3  # noqa: E402
import build_s4 as S4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/s5"
OUT.mkdir(parents=True, exist_ok=True)
SEED = S4.SEED
N_SIM_M1, N_BOOT_M2 = S4.N_SIM_M1, S4.N_BOOT_M2
MIN_FIT = 24
HS = (3, 6, 12)
P_MAX, N_PLACEBO_MIN = 0.10, 9
plt.rcParams["font.family"] = "Noto Sans CJK JP"

mi, ym = S3.mi, S3.ym
wide, units = S3.wide, S3.units
COVID = (mi("2020-02"), mi("2022-04"))


def cf_paths(tgt, cols, plan, fit_idx, test_idx, t_f, data):
    """S4와 같은 절차의 반사실 (점예측 수준, 시뮬레이션 수준). 처치 분야는 t_f 이후 마스킹."""
    L = np.log1p(data[R.SECTORS].astype(float))
    d12 = L - L.shift(12)
    d12["_y"] = d12[tgt].where(d12.index < t_f)
    y_log_pre = L[tgt].where(L.index < t_f)
    assert y_log_pre.reindex(test_idx).isna().all() and d12.loc[fit_idx, "_y"].notna().all()
    if plan["model"] == "M2":
        Y, C, Ct = d12.loc[fit_idx, "_y"].values, d12.loc[fit_idx, cols].values, d12.loc[test_idx, cols].values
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
    else:
        comp = ((d12[cols] - d12.loc[fit_idx, cols].mean()) / d12.loc[fit_idx, cols].std()).mean(axis=1)
        m = SARIMAX(d12.loc[fit_idx, "_y"].values, exog=comp.loc[fit_idx].values.reshape(-1, 1),
                    order=(plan["order"][0], 0, plan["order"][1]), trend="c").fit(disp=False)
        Xt = comp.loc[test_idx].values.reshape(-1, 1)
        point_d = np.asarray(m.get_forecast(len(test_idx), exog=Xt).predicted_mean)
        sims = np.asarray(m.simulate(nsimulations=len(test_idx), repetitions=N_SIM_M1, anchor="end", exog=Xt,
                                     rng=np.random.default_rng(SEED))).reshape(len(test_idx), -1).T
    pt = np.expm1(S4.recurse_levels(y_log_pre, t_f, test_idx, point_d[None, :])[0])
    sim = np.expm1(S4.recurse_levels(y_log_pre, t_f, test_idx, sims))
    assert not np.isnan(pt).any() and not np.isnan(sim).any()
    return pt, sim


def evaluate(actual, pt, sim, ks):
    A, S, Ss = actual[ks].sum(), pt[ks].sum(), sim[:, ks].sum(axis=1)
    eff = A / S - 1
    det = np.quantile(Ss / S - 1, [0.025, 0.975])
    sd = np.log(Ss / S).std()
    z = np.log(A / S) / sd
    v = "증가" if eff > det[1] else ("감소" if eff < det[0] else "검출 안 됨")
    return dict(effect_pct=round(100 * eff, 1), det_lo=round(100 * det[0], 1), det_hi=round(100 * det[1], 1),
                z=round(float(z), 2), verdict=v)


def same_sector_starts(sector):
    return [mi(p["start"].isoformat()[:7]) for p in R.POLICIES if p["sector"] == sector]


def main():
    t_start = time.time()
    real_rows, time_rows, space_rows, loo_rows = [], [], [], []
    for uid, plan in S4.PLAN.items():
        u = units.loc[uid]
        tgt = u.sector
        tr0 = mi(u.train.split("~")[0])
        t0, t1 = [mi(x) for x in u.test.split("~")]
        exposure = float(S4.reg.loc[u.policies.split("+")[0], "first_month_exposure"])
        s_full = t0 + (1 if exposure < 1 else 0)
        cols = S4.controls_for(uid, plan["model"])
        fit_idx = pd.Index(range(tr0, t0))
        test_idx = pd.Index(range(t0, t1 + 1))
        wins = {H: [k for k in range(s_full - t0, s_full - t0 + H)] for H in HS if s_full + H - 1 <= t1}
        data = wide.loc[:t1]
        actual_t = data.loc[test_idx, tgt].astype(float).values

        # 실제 (S4 재현) + 공간 placebo + 하나씩 빼기: 같은 시행 월
        pt, sim = cf_paths(tgt, cols, plan, fit_idx, test_idx, t0, data)
        for H, ks in wins.items():
            real_rows.append(dict(unit=uid, months=H, window=f"{ym(s_full)}~{ym(s_full + H - 1)}",
                                  **evaluate(actual_t, pt, sim, ks)))
        for c in cols:
            rest = [x for x in cols if x != c]
            a_c = data.loc[test_idx, c].astype(float).values
            p_c, s_c = cf_paths(c, rest, plan, fit_idx, test_idx, t0, data)
            p_l, s_l = cf_paths(tgt, rest, plan, fit_idx, test_idx, t0, data)
            for H, ks in wins.items():
                space_rows.append(dict(unit=uid, months=H, pseudo_treated=c, controls=",".join(rest),
                                       **evaluate(a_c, p_c, s_c, ks)))
                loo_rows.append(dict(unit=uid, months=H, dropped=c, **evaluate(actual_t, p_l, s_l, ks)))

        # 시간 placebo: t0 이전 자료만
        pre = wide.loc[: t0 - 1]
        starts = same_sector_starts(tgt)
        for tf in range(tr0 + MIN_FIT, t0):
            hmax = min(12, t0 - tf)
            if hmax < 3:
                continue
            tidx = pd.Index(range(tf, tf + hmax))
            assert tidx.max() < t0
            p_f, s_f = cf_paths(tgt, cols, plan, pd.Index(range(tr0, tf)), tidx, tf, pre)
            a_f = pre.loc[tidx, tgt].astype(float).values
            for H in HS:
                if H > hmax:
                    continue
                a, b = tf, tf + H - 1
                contaminated = [ym(s) for s in starts if a <= s <= b]
                if contaminated:
                    continue
                time_rows.append(dict(unit=uid, months=H, fake_start=ym(tf), window=f"{ym(a)}~{ym(b)}",
                                      n_fit=tf - tr0, covid_overlap=(a <= COVID[1] and b >= COVID[0]),
                                      **evaluate(a_f, p_f, s_f, list(range(H)))))
        print(f"{uid}: done ({time.time() - t_start:.0f}s)", flush=True)

    real, tp, sp, loo = map(pd.DataFrame, (real_rows, time_rows, space_rows, loo_rows))
    final = judge(real, tp, sp, loo)
    for name, df in [("real_reproduced", real), ("placebo_time", tp), ("placebo_space", sp),
                     ("leave_one_out", loo), ("final_verdict", final)]:
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 80)
    print(final.to_string(index=False))
    plot(real, tp, sp)


def judge(real, tp, sp, loo):
    rows = []
    for _, r in real.iterrows():
        key = (tp.unit == r.unit) & (tp.months == r.months)
        pz = tp.loc[key, "z"].abs().values
        n = len(pz)
        p = (1 + (pz >= abs(r.z)).sum()) / (1 + n) if n else np.nan
        fdr = (tp.loc[key, "verdict"] != "검출 안 됨").mean() if n else np.nan
        med = tp.loc[key, "effect_pct"].median() if n else np.nan
        s = sp[(sp.unit == r.unit) & (sp.months == r.months)]
        lo = loo[(loo.unit == r.unit) & (loo.months == r.months)]
        c1 = r.verdict != "검출 안 됨"
        c2 = (n >= N_PLACEBO_MIN) and (p <= P_MAX)
        c3 = bool((lo.verdict == r.verdict).all()) and c1
        c4 = bool((s.z.abs() < abs(r.z)).all())
        if not c1:
            fv = "검출 안 됨"
        elif c2 and c3 and c4:
            fv = f"효과 있음 ({r.verdict})"
        else:
            fail = [nm for nm, ok in [("C2 시간 placebo" + (" 부족" if n < N_PLACEBO_MIN else ""), c2),
                                      ("C3 하나씩 빼기", c3), ("C4 공간 placebo", c4)] if not ok]
            fv = "판단 불가 (" + ", ".join(fail) + ")"
        rows.append(dict(unit=r.unit, months=r.months, window=r.window, effect_pct=r.effect_pct,
                         detection_limit=f"{r.det_lo:+.1f} / {r.det_hi:+.1f}", z=r.z,
                         C1_s4=r.verdict, placebo_n=n, placebo_p=round(p, 3) if n else np.nan,
                         placebo_false_detect=round(fdr, 2) if n else np.nan,
                         placebo_median_effect=med, C2=c2,
                         loo_effect_range=f"{lo.effect_pct.min():+.1f} ~ {lo.effect_pct.max():+.1f}",
                         loo_verdicts="/".join(lo.verdict), C3=c3,
                         space_max_abs_z=round(s.z.abs().max(), 2),
                         space_detected=", ".join(f"{a}:{v}" for a, v in zip(s.pseudo_treated, s.verdict)
                                                  if v != "검출 안 됨") or "-", C4=c4,
                         sensitive_model=bool(n and fdr > 0.20), final=fv))
    return pd.DataFrame(rows)


def plot(real, tp, sp):
    for uid in real.unit.unique():
        hs = real[real.unit == uid].months.tolist()
        fig, axes = plt.subplots(1, len(hs), figsize=(3.6 * len(hs) + 0.6, 4.2), dpi=150, squeeze=False)
        for ax, H in zip(axes[0], hs):
            r = real[(real.unit == uid) & (real.months == H)].iloc[0]
            t = tp[(tp.unit == uid) & (tp.months == H)]
            s = sp[(sp.unit == uid) & (sp.months == H)]
            rng = np.random.default_rng(0)
            ax.scatter(rng.uniform(-0.15, 0.15, len(t)), t.z, s=18, color="#9c9c9c", label="시간 placebo")
            ax.scatter(1 + rng.uniform(-0.1, 0.1, len(s)), s.z, s=26, marker="s", color="#257de0", label="공간 placebo")
            ys = s.sort_values("z")
            span = max(abs(ys.z).max(), abs(r.z), 1) * 2
            last = -np.inf
            for _, q in ys.iterrows():   # 라벨 겹침 방지: 최소 간격 확보
                y = max(q.z, last + 0.07 * span)
                ax.annotate(q.pseudo_treated, (1.13, y), fontsize=7, va="center", color="#257de0")
                last = y
            ax.axhline(r.z, color="#d03b3b", lw=2, label="실제")
            ax.text(1.65, r.z, f"실제 {r.effect_pct:+.1f}%", fontsize=8, color="#d03b3b", ha="right", va="bottom")
            ax.axhline(0, color="#cfcfcf", lw=0.8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["시간", "공간"], fontsize=9)
            ax.set_xlim(-0.5, 1.7)
            ax.set_title(f"{H}개월", fontsize=10)
            ax.set_ylabel("표준화 효과 z", fontsize=9)
            for sp_ in ["top", "right"]:
                ax.spines[sp_].set_visible(False)
            ax.text(0, ax.get_ylim()[0], f"N={len(t)}", fontsize=7, ha="center", va="bottom", color="#666")
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, ["시간 placebo (가짜 시행일)", "공간 placebo (대조 분야를 가짜 처치로)", "실제 효과"],
                   frameon=False, fontsize=8, loc="lower center", ncol=3)
        fig.suptitle(f"{uid}: 실제 효과 vs placebo 분포 (표준화 효과 z)", fontsize=11, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(OUT / f"fig_placebo_{uid.replace('+', '_')}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
