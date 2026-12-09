"""S3: 사전 검증 — 단위별 M0 / M1-A / M1-B / M2를 train으로 적합하고 val 12개월을 예측.

정책 이후(test) 구간은 읽지 않는다 (코드에서 val 끝 이후 행을 잘라낸 뒤 작업).
채택 규칙 B: val 95% 예측구간 포함률 ≥ 85%(11/12 이상) 그리고 |편향| ≤ 10%를 만족하는 모델 중 예측구간 폭 최소.
M2 예측구간: 이동 블록 부트스트랩. M1-T: 제안(미승인) 모델로 판정에서 제외.
실행: python src/build_s3.py  →  results/s3/
"""
import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S1, S2 = ROOT / "results/s1", ROOT / "results/s2"
OUT = ROOT / "results/s3"
OUT.mkdir(parents=True, exist_ok=True)

COVER_MIN = 0.85
BIAS_MAX = 10.0      # 규칙 B: |편향| ≤ 10%
N_BOOT, SEED = 1000, 20261209
# 사용자 결정으로 규칙 B 결과를 덮어쓰는 채택 (2026-12-09): U_P5는 M2의 낮은 편향이 2022-07 한 달 +92% 오차의 상쇄라서 M1-B 사용
USER_OVERRIDE = {"U_P5": "M1-B"}
Z95 = 1.959964
COLORS = {"M0": "#257de0", "M1-A": "#f47230", "M1-B": "#00b894", "M1-B'": "#00b894", "M2": "#f2a600", "M1-T": "#ee7fac"}
STYLES = {"M0": "-", "M1-A": "--", "M1-B": "-.", "M1-B'": ":", "M2": (0, (5, 1, 1, 1)), "M1-T": (0, (1, 1))}
plt.rcParams["font.family"] = "Noto Sans CJK JP"


def mi(s):
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def ym(i):
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


# ---------------- 공통 입력 ----------------
wide = pd.read_csv(S1 / "panel_wide.csv", encoding="utf-8-sig")
wide["ym"] = [f"{y:04d}-{m:02d}" for y, m in zip(wide.year, wide.month)]
wide["i"] = wide.ym.map(mi)
wide = wide.set_index("i").sort_index()
_t = pd.read_csv(ROOT / "data/raw/OA-12052_total_monthly.csv", encoding="utf-8-sig")
_t = _t.melt(id_vars="년도", value_vars=[f"{k}월" for k in range(1, 13)])
_t["i"] = _t["년도"].astype(int) * 12 + _t["variable"].str[:-1].astype(int) - 1
wide["total52"] = pd.to_numeric(_t.set_index("i")["value"], errors="coerce").reindex(wide.index).astype(float)
reg = pd.read_csv(S1 / "policy_registry.csv", encoding="utf-8-sig").set_index("id")
units = pd.read_csv(S1 / "units.csv", encoding="utf-8-sig")
units = units[units.testable].set_index("unit")
sets = pd.read_csv(S2 / "control_sets.csv", encoding="utf-8-sig").set_index("unit")

COVID = (mi("2020-02"), mi("2022-04"))


def step_dummy(index, pid_first):
    """이전 정책 계단 더미: 첫 달 = 노출 비율, 이후 1."""
    fm = mi(reg.loc[pid_first, "first_month"])
    ex = float(reg.loc[pid_first, "first_month_exposure"])
    return pd.Series([0.0 if i < fm else (ex if i == fm else 1.0) for i in index], index=index)


def prior_dummies(unit_row, index):
    out = {}
    txt = unit_row.prior_policies_as_dummies if isinstance(unit_row.prior_policies_as_dummies, str) else ""
    for part in [p.strip() for p in txt.split(";") if p.strip()]:
        ids = re.match(r"([A-Za-z0-9+]+)\(", part).group(1)
        out[f"D_{ids}"] = step_dummy(index, ids.split("+")[0])
    return pd.DataFrame(out, index=index)


def select_arma(y, exog, max_pq):
    best = None
    for p in range(max_pq + 1):
        for q in range(max_pq + 1):
            try:
                m = SARIMAX(y, exog=exog, order=(p, 0, q), trend="c",
                            enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)
            except Exception:
                continue
            if best is None or m.aic < best[0]:
                best = (m.aic, (p, q), m)
    return best


def drop_constant(df):
    keep = [c for c in df.columns if df[c].std() > 0]
    return df[keep]


# ---------------- 모델 ----------------
def fit_m0(y_log, idx_fit, idx_val, unit_row, n_fit):
    full = idx_fit.append(idx_val)
    X = pd.get_dummies(pd.Series([i % 12 for i in full], index=full), prefix="m", drop_first=True).astype(float)
    X["trend"] = (np.array(full) - full[0]) / 12.0
    X = X.join(prior_dummies(unit_row, full))
    cov = pd.Series([1.0 if COVID[0] <= i <= COVID[1] else 0.0 for i in full], index=full)
    if cov.loc[idx_fit].sum() >= 6:
        X["covid"] = cov
    Xf = drop_constant(X.loc[idx_fit])
    Xv = X.loc[idx_val, Xf.columns]
    _, pq, m = select_arma(y_log.loc[idx_fit].values, Xf.values, 1 if n_fit < 40 else 2)
    fc = m.get_forecast(steps=len(idx_val), exog=Xv.values)
    mu, se = fc.predicted_mean, np.sqrt(fc.var_pred_mean)
    return mu, se, dict(order=pq, exog=",".join(Xf.columns), aic=round(m.aic, 1))


def zcomposite(d12, cols, idx_fit):
    z = (d12[cols] - d12.loc[idx_fit, cols].mean()) / d12.loc[idx_fit, cols].std()
    return z.mean(axis=1)


def fit_m1(y_log, d12, comp, idx_fit, idx_val, unit_row):
    full = idx_fit.append(idx_val)
    X = pd.DataFrame({"comp": comp.loc[full]}, index=full)
    D = prior_dummies(unit_row, pd.Index(range(full[0] - 12, full[-1] + 1)))
    for c in D.columns:  # 계단 더미의 Δ12 = 시행 후 12개월 펄스
        X["d12_" + c] = (D[c] - D[c].shift(12)).loc[full]
    Xf = drop_constant(X.loc[idx_fit])
    Xv = X.loc[idx_val, Xf.columns]
    yd = d12.loc[idx_fit, "_y"].values
    _, pq, m = select_arma(yd, Xf.values, 1 if len(idx_fit) < 40 else 2)
    fc = m.get_forecast(steps=len(idx_val), exog=Xv.values)
    base = np.array([y_log.loc[i - 12] for i in idx_val])  # val에서는 t-12가 모두 정책 이전 실제값
    mu = base + fc.predicted_mean
    se = np.sqrt(fc.var_pred_mean)
    beta = dict(zip(["const"] + list(Xf.columns), m.params[:1 + Xf.shape[1]]))
    return mu, se, dict(order=pq, exog=",".join(Xf.columns), aic=round(m.aic, 1),
                        beta_comp=round(float(beta.get("comp", np.nan)), 4))


def _sc_weights(Y, C):
    k = C.shape[1]

    def loss(w):
        a = Y.mean() - C.mean(0) @ w
        return ((Y - a - C @ w) ** 2).sum()
    w = minimize(loss, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}]).x
    return Y.mean() - C.mean(0) @ w, w


def fit_m2(y_log, d12, cols, idx_fit, idx_val, n_boot=N_BOOT, seed=SEED):
    """합성통제 (Δ12 공간) + 이동 블록 부트스트랩 예측구간.

    부트스트랩: 학습 잔차를 블록(길이 b = ceil(n^(1/3)))으로 재표집해 학습 계열을 재생성 → 가중치 재추정
    (파라미터 불확실성) → val 12개월에 새 잔차 블록을 더해 예측 경로 생성 (잔차 자기상관 반영).
    """
    Y = d12.loc[idx_fit, "_y"].values
    C = d12.loc[idx_fit, cols].values
    Cv = d12.loc[idx_val, cols].values
    a, w = _sc_weights(Y, C)
    fitted = a + C @ w
    resid = Y - fitted
    n, h = len(Y), len(idx_val)
    b = int(np.ceil(n ** (1 / 3)))
    rng = np.random.default_rng(seed)

    def block_path(length):
        out = []
        while len(out) < length:
            st = rng.integers(0, n - b + 1)
            out.extend(resid[st:st + b])
        return np.array(out[:length])
    base = np.array([y_log.loc[i - 12] for i in idx_val])
    paths = np.empty((n_boot, h))
    for r in range(n_boot):
        Ystar = fitted + block_path(n)
        a_s, w_s = _sc_weights(Ystar, C)
        paths[r] = base + a_s + Cv @ w_s + block_path(h)
    mu = base + a + Cv @ w
    lo, hi = np.quantile(paths, 0.025, axis=0), np.quantile(paths, 0.975, axis=0)
    # 비교용: 기존 iid 정규 구간
    sd = resid.std(ddof=1) * np.sqrt(n / max(1, n - len(cols) - 1))
    return dict(mu=mu, lo=lo, hi=hi, lo_iid=mu - Z95 * sd, hi_iid=mu + Z95 * sd), \
        dict(weights=", ".join(f"{c}:{x:.2f}" for c, x in zip(cols, w) if x > 0.005),
             resid_ac1=round(float(np.corrcoef(resid[1:], resid[:-1])[0, 1]), 2), block_len=b, n_boot=n_boot,
             pi="moving block bootstrap")


def gauss(mu, se):
    mu, se = np.asarray(mu), np.asarray(se)
    return dict(mu=mu, lo=mu - Z95 * se, hi=mu + Z95 * se)


# ---------------- 실행 ----------------
def run_unit(uid, u):
    tr0, tr1 = [mi(x) for x in u.train.split("~")]
    v0, v1 = [mi(x) for x in u.val.split("~")]
    data = wide.loc[: v1]                       # val 끝 이후(test)는 잘라냄
    assert data.index.max() == v1
    tgt = u.sector
    L = np.log1p(data[R.SECTORS].astype(float))
    d12 = (L - L.shift(12))
    d12["_y"] = d12[tgt]
    y_log = L[tgt]
    idx_fit_lvl = pd.Index(range(mi("2015-01"), tr1 + 1))
    idx_fit_d12 = pd.Index(range(tr0, tr1 + 1))
    idx_val = pd.Index(range(v0, v1 + 1))
    s = sets.loc[uid]
    setA = [c for c in str(s.setA_composite).split(",") if c and c != "nan"]
    setB = [c for c in str(s.setB_selected).split(",") if c and c not in ("nan", "(없음)")]

    specs, fcs = [], {}
    mu, se, info = fit_m0(y_log, idx_fit_lvl, idx_val, u, len(idx_fit_lvl))
    fcs["M0"] = gauss(mu, se); specs.append(dict(model="M0", controls="-", pi="state-space", **info))
    if setA:
        mu, se, info = fit_m1(y_log, d12, zcomposite(d12, setA, idx_fit_d12), idx_fit_d12, idx_val, u)
        fcs["M1-A"] = gauss(mu, se); specs.append(dict(model="M1-A", controls=",".join(setA), pi="state-space", **info))
    if setB:
        mu, se, info = fit_m1(y_log, d12, zcomposite(d12, setB, idx_fit_d12), idx_fit_d12, idx_val, u)
        fcs["M1-B"] = gauss(mu, se); specs.append(dict(model="M1-B", controls=",".join(setB), pi="state-space", **info))
        noisyB = [c for c in setB if c in str(s.setA_excluded_noisy).split(",")]
        if noisyB and len(setB) > len(noisyB):
            setBp = [c for c in setB if c not in noisyB]
            mu, se, info = fit_m1(y_log, d12, zcomposite(d12, setBp, idx_fit_d12), idx_fit_d12, idx_val, u)
            fcs["M1-B'"] = gauss(mu, se); specs.append(dict(model="M1-B'", controls=",".join(setBp), pi="state-space", **info))
    if len(setA) >= 2:
        fc, info = fit_m2(y_log, d12, setA, idx_fit_d12, idx_val)
        fcs["M2"] = fc; specs.append(dict(model="M2", controls=",".join(setA), **info))

    # [제안·미승인] M1-T: 총계(OA-12052) − 처치 − S1 제외 분야 = 광역 공통충격 대조
    dropped = [x.split("[")[0].strip() for x in str(u.controls_dropped).split(";") if "[" in x]
    T = data["total52"] - data[tgt] - (data[dropped].sum(axis=1) if dropped else 0)
    d12["_T"] = np.log(T) - np.log(T.shift(12))
    compT = (d12["_T"] - d12.loc[idx_fit_d12, "_T"].mean()) / d12.loc[idx_fit_d12, "_T"].std()
    mu, se, info = fit_m1(y_log, d12, compT, idx_fit_d12, idx_val, u)
    fcs["M1-T"] = gauss(mu, se)
    specs.append(dict(model="M1-T", controls=f"총계−{tgt}" + ("".join("−" + d for d in dropped)), pi="state-space",
                      status="제안(미승인), 채택 판정에서 제외", **info))

    y = data.loc[idx_val, tgt].astype(float).values
    rows, mets = [], []
    for name, fc in fcs.items():
        mu, lo_l, hi_l = np.asarray(fc["mu"]), np.asarray(fc["lo"]), np.asarray(fc["hi"])
        yhat, lo, hi = np.expm1(mu), np.expm1(lo_l), np.expm1(hi_l)
        inside = (y >= lo) & (y <= hi)
        for k, i in enumerate(idx_val):
            rows.append(dict(unit=uid, model=name, ym=ym(i), y=y[k], yhat=round(yhat[k], 1),
                             lo95=round(lo[k], 1), hi95=round(hi[k], 1), inside=bool(inside[k])))
        ape = np.abs(yhat - y) / y
        bias = 100 * ((yhat - y) / y).mean()
        width = 100 * ((hi - lo) / yhat).mean()
        m = dict(unit=uid, model=name, n_val=len(y), MAPE_pct=round(100 * ape.mean(), 1),
                 max_APE_pct=round(100 * ape.max(), 1), bias_pct=round(bias, 1),
                 RMSE_log=round(float(np.sqrt(((mu - np.log1p(y)) ** 2).mean())), 3),
                 coverage=f"{int(inside.sum())}/{len(y)}", coverage_pct=round(100 * inside.mean(), 1),
                 mean_PI_width_pct=round(width, 1),
                 mean_PI_halfwidth_pct=round(width / 2, 1),
                 pass_coverage=bool(inside.mean() >= COVER_MIN),
                 pass_bias=bool(abs(bias) <= BIAS_MAX),
                 candidate=name != "M1-T")
        if "lo_iid" in fc:
            lo_i, hi_i = np.expm1(fc["lo_iid"]), np.expm1(fc["hi_iid"])
            ins_i = (y >= lo_i) & (y <= hi_i)
            m.update(coverage_iid=f"{int(ins_i.sum())}/{len(y)}", PI_width_iid_pct=round(100 * ((hi_i - lo_i) / yhat).mean(), 1))
        mets.append(m)
    # 규칙 B: 포함률 ≥ 11/12, |편향| ≤ 10% 통과 모델 중 예측구간 폭 최소
    ok = [m for m in mets if m["candidate"] and m["pass_coverage"] and m["pass_bias"]]
    best = min(ok, key=lambda m: m["mean_PI_width_pct"])["model"] if ok else None
    final = USER_OVERRIDE.get(uid, best)
    for m in mets:
        m["adopted_ruleB"] = m["model"] == best
        m["adopted_final"] = m["model"] == final
    for sp in specs:
        sp["unit"] = uid
    plot_unit(uid, u, data, tgt, idx_val, fcs, final)
    return rows, mets, specs


def plot_unit(uid, u, data, tgt, idx_val, fcs, best):
    idx_show = pd.Index(range(idx_val[0] - 24, idx_val[-1] + 1))
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    ax.axvspan(idx_val[0] - 0.5, idx_val[-1] + 0.5, color="#f2f2f2", zorder=0)
    ax.plot(idx_show, data.loc[idx_show, tgt], color="#1f1f1f", lw=2, label="실측", zorder=5)
    for name, fc in fcs.items():
        ax.plot(idx_val, np.expm1(fc["mu"]), color=COLORS[name], ls=STYLES[name], lw=2, label=name, zorder=4)
    nm = best or ("M1-A" if "M1-A" in fcs else "M0")
    ax.fill_between(idx_val, np.expm1(fcs[nm]["lo"]), np.expm1(fcs[nm]["hi"]), color=COLORS[nm], alpha=0.14,
                    lw=0, label=f"{nm} 95% 예측구간" + (" (채택)" if best else " (채택 없음)"))
    ticks = [i for i in idx_show if i % 6 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([ym(i) for i in ticks], fontsize=9)
    ax.set_ylabel(f"{tgt} 월 신고 건수", fontsize=10)
    ax.set_title(f"{uid} 사전 검증 ({u.val}, 회색 구간) — 학습 끝 {u.train.split('~')[1]}", fontsize=11, loc="left")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_val_{uid.replace('+', '_')}.png")
    plt.close(fig)


def main():
    all_rows, all_mets, all_specs = [], [], []
    done = {}
    for uid, u in units.iterrows():
        key = (u.sector, u.train, u.val)
        if key in done:  # U_P1은 묶음과 사전 구간이 같음 → 결과 공유
            src = done[key]
            for lst in (all_rows, all_mets, all_specs):
                lst.extend([dict(r, unit=uid, note=f"{src}와 동일") for r in lst if r["unit"] == src])
            continue
        rows, mets, specs = run_unit(uid, u)
        all_rows += rows; all_mets += mets; all_specs += specs
        done[key] = uid
    pd.DataFrame(all_rows).to_csv(OUT / "val_forecasts.csv", index=False, encoding="utf-8-sig")
    met = pd.DataFrame(all_mets)
    met.to_csv(OUT / "val_metrics.csv", index=False, encoding="utf-8-sig")
    spec = pd.DataFrame(all_specs)
    spec.to_csv(OUT / "model_specs.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(met.to_string(index=False))
    print()
    print(spec.to_string(index=False))


if __name__ == "__main__":
    main()
