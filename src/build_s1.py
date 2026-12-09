"""S1: 정제 패널, 정책 레지스트리, 검증 단위(unit)별 train/val/test 분할 생성.

실행: python src/build_s1.py
출력: results/s1/*.csv
"""
import calendar
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "s1"
OUT.mkdir(parents=True, exist_ok=True)


# ---------- 월 연산 ----------
def mi(y, m):            # (y, m) -> 월 인덱스
    return y * 12 + (m - 1)


def ym(i):               # 월 인덱스 -> "YYYY-MM"
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def regime_of(i):
    for r in R.REGIMES:
        if mi(*r["start"]) <= i <= mi(*r["end"]):
            return r
    raise ValueError(ym(i))


# ---------- 1. 정제 패널 ----------
def build_panel():
    raw = pd.read_csv(ROOT / "data/raw/OA-12051_sector_monthly.csv", encoding="utf-8-sig")
    raw = raw.rename(columns={"년도": "year", "월": "month"})
    assert raw.duplicated(["year", "month"]).sum() == 0
    raw["mi"] = raw.apply(lambda r: mi(int(r.year), int(r.month)), axis=1)
    raw = raw.sort_values("mi")
    span = raw["mi"].max() - raw["mi"].min() + 1
    assert span == len(raw) == 168, "월 누락/중복"
    assert (raw[R.SECTORS] >= 0).all().all()

    sub = raw[raw["mi"] >= mi(2015, 1)].copy()
    long = sub.melt(id_vars=["year", "month", "mi"], value_vars=R.SECTORS,
                    var_name="sector", value_name="count")
    long["log1p"] = (long["count"]).apply(lambda v: __import__("math").log1p(v))
    long["regime"] = long["mi"].apply(lambda i: regime_of(i)["id"])
    long["ym"] = long["mi"].apply(ym)

    def flags(row):
        f = []
        for e in R.EVENTS:
            if mi(*e["start"]) <= row.mi <= mi(*e["end"]) and (e["sectors"] is None or row.sector in e["sectors"]):
                f.append(e["id"])
        return ";".join(f)
    long["event_flags"] = long.apply(flags, axis=1)
    long = long.sort_values(["sector", "mi"])[["ym", "year", "month", "sector", "count", "log1p", "regime", "event_flags"]]
    long.to_csv(OUT / "panel_long.csv", index=False, encoding="utf-8-sig")
    sub[["year", "month"] + R.SECTORS].to_csv(OUT / "panel_wide.csv", index=False, encoding="utf-8-sig")
    return long


# ---------- 2. 정책 레지스트리 ----------
def build_registry():
    rows = []
    for p in R.POLICIES:
        d = p["start"]
        dim = calendar.monthrange(d.year, d.month)[1]
        rows.append(dict(id=p["id"], name=p["name"], sector=p["sector"], start=d.isoformat(),
                         first_month=ym(mi(d.year, d.month)),
                         first_month_exposure=round((dim - d.day + 1) / dim, 3),
                         regime=regime_of(mi(d.year, d.month))["id"], scope=p["scope"], source=p["source"]))
    reg = pd.DataFrame(rows)
    reg.to_csv(OUT / "policy_registry.csv", index=False, encoding="utf-8-sig")
    return reg


# ---------- 3. 묶음(cluster) ----------
def clusters_by_sector(reg):
    out = {}
    for s, g in reg.groupby("sector"):
        g = g.assign(m=g["first_month"].map(lambda x: mi(int(x[:4]), int(x[5:])))).sort_values("m")
        cl, cur = [], [g.iloc[0]]
        for _, r in list(g.iterrows())[1:]:
            if r.m - cur[-1].m < R.CLUSTER_GAP_MONTHS:
                cur.append(r)
            else:
                cl.append(cur)
                cur = [r]
        cl.append(cur)
        out[s] = cl
    return out


# ---------- 4. 검증 단위 ----------
def make_unit(uid, kind, members, sector, d_m, test_cap, reg, all_clusters):
    """d_m: 첫 반영 월 인덱스, test_cap: 테스트 상한 월 인덱스(포함)."""
    val_start, val_end = d_m - R.VAL_MONTHS, d_m - 1
    train_start, train_end = mi(*R.TRAIN_START), d_m - R.VAL_MONTHS - 1
    reg_d = regime_of(d_m)
    test_end = min(test_cap, mi(*reg_d["end"]), mi(*R.DATA_END))
    reasons, flags = [], []

    # (a) val 안에 같은 분야 정책 시작이 없어야 함
    for _, p in reg[reg.sector == sector].iterrows():
        pm = mi(int(p.first_month[:4]), int(p.first_month[5:]))
        if val_start <= pm <= val_end:
            reasons.append(f"val에 {p.id} 시작 포함")

    # (b) 이전 묶음은 학습 구간에서 최소 노출 개월 확보
    prior = []
    for c in all_clusters[sector]:
        cm = mi(int(c[0].first_month[:4]), int(c[0].first_month[5:]))
        if cm < d_m and c[0].id not in members:
            before = [x.id for x in c if mi(int(x.first_month[:4]), int(x.first_month[5:])) < d_m]
            label = "+".join(before)
            exp_train = max(0, train_end - cm + 1)
            prior.append(f"{label}(학습 노출 {exp_train}개월)")
            if cm <= val_end and exp_train < R.MIN_PRIOR_EXPOSURE_TRAIN:
                reasons.append(f"이전 정책 {label} 학습 노출 {exp_train}개월 < {R.MIN_PRIOR_EXPOSURE_TRAIN}")

    n_test = test_end - d_m + 1
    if n_test < R.MIN_TEST_MONTHS:
        reasons.append(f"test {n_test}개월 < {R.MIN_TEST_MONTHS}")

    # 플래그: 레짐 경계, 이벤트
    if regime_of(train_start)["id"] != regime_of(val_end)["id"]:
        flags.append(f"train~val 레짐 교차({regime_of(train_start)['id']}→{regime_of(val_end)['id']})")
    for e in R.EVENTS:
        es, ee = mi(*e["start"]), mi(*e["end"])
        if (e["sectors"] is None or sector in e["sectors"]) and es <= test_end and ee >= val_start:
            flags.append(f"{e['id']}({ym(es)}~{ym(ee)})")

    # 대조군: val~test 기간에 해당 분야 정책 시작·이벤트(재배분/급증)가 없는 분야
    controls, dropped = [], []
    for c in R.SECTORS:
        if c == sector:
            continue
        why = []
        for _, p in reg[reg.sector == c].iterrows():
            pm = mi(int(p.first_month[:4]), int(p.first_month[5:]))
            if val_start <= pm <= test_end:
                why.append(p.id)
        for e in R.EVENTS:
            if e["sectors"] and c in e["sectors"] and mi(*e["start"]) <= test_end and mi(*e["end"]) >= val_start:
                why.append(e["id"])
        (dropped.append(f"{c}[{','.join(why)}]") if why else controls.append(c))

    return dict(unit=uid, kind=kind, policies="+".join(members), sector=sector,
                train=f"{ym(train_start)}~{ym(train_end)}", n_train=train_end - train_start + 1,
                val=f"{ym(val_start)}~{ym(val_end)}", n_val=R.VAL_MONTHS,
                test=f"{ym(d_m)}~{ym(test_end)}", n_test=n_test,
                first_month_exposure=float(reg.set_index("id").loc[members[0], "first_month_exposure"]),
                testable=len(reasons) == 0, not_testable_reason="; ".join(reasons),
                prior_policies_as_dummies="; ".join(prior), flags="; ".join(flags),
                controls=",".join(controls), controls_dropped="; ".join(dropped),
                _train=(train_start, train_end), _val=(val_start, val_end), _test=(d_m, test_end))


def build_units(reg):
    cls = clusters_by_sector(reg)
    units = []
    for s, cl_list in cls.items():
        for k, c in enumerate(cl_list):
            first = c[0]
            d_m = mi(int(first.first_month[:4]), int(first.first_month[5:]))
            nxt = cl_list[k + 1][0] if k + 1 < len(cl_list) else None
            cap_cluster = (mi(int(nxt.first_month[:4]), int(nxt.first_month[5:])) - 1) if nxt is not None else 10**9
            ids = [x.id for x in c]
            if len(c) > 1:
                units.append(make_unit(f"U_{'+'.join(ids)}", "package", ids, s, d_m, cap_cluster, reg, cls))
                for j, mbr in enumerate(c):
                    m_m = mi(int(mbr.first_month[:4]), int(mbr.first_month[5:]))
                    cap = (mi(int(c[j + 1].first_month[:4]), int(c[j + 1].first_month[5:])) - 1) if j + 1 < len(c) else cap_cluster
                    units.append(make_unit(f"U_{mbr.id}", "individual", [mbr.id], s, m_m, cap, reg, cls))
            else:
                units.append(make_unit(f"U_{first.id}", "individual", ids, s, d_m, cap_cluster, reg, cls))
    return units


def write_units(units, long):
    cols = [k for k in units[0] if not k.startswith("_")]
    pd.DataFrame([{k: u[k] for k in cols} for u in units]).to_csv(OUT / "units.csv", index=False, encoding="utf-8-sig")

    # 단위 × 월 역할표 (history/train/val/test/out)
    months = sorted(long["ym"].unique())
    rows = []
    for u in units:
        for m in months:
            i = mi(int(m[:4]), int(m[5:]))
            role = "out"
            if u["_train"][0] - 12 <= i < u["_train"][0]:
                role = "history"
            elif u["_train"][0] <= i <= u["_train"][1]:
                role = "train"
            elif u["_val"][0] <= i <= u["_val"][1]:
                role = "val"
            elif u["_test"][0] <= i <= u["_test"][1]:
                role = "test"
            rows.append(dict(unit=u["unit"], ym=m, role=role))
    roles = pd.DataFrame(rows)
    roles.to_csv(OUT / "split_roles.csv", index=False, encoding="utf-8-sig")

    # 누수 점검: 각 단위에서 정책 첫 반영 월 이후 월은 train/val에 없어야 함
    for u in units:
        r = roles[roles.unit == u["unit"]]
        tv = r[r.role.isin(["train", "val"])]["ym"].map(lambda x: mi(int(x[:4]), int(x[5:])))
        assert tv.max() < u["_test"][0], f"누수: {u['unit']}"
        assert (r.role == "test").sum() == u["n_test"]
    return roles


if __name__ == "__main__":
    long = build_panel()
    reg = build_registry()
    units = build_units(reg)
    write_units(units, long)
    pd.DataFrame([dict(id=r["id"], start=ym(mi(*r["start"])), end=ym(mi(*r["end"])), note=r["note"]) for r in R.REGIMES]) \
        .to_csv(OUT / "regimes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(sector=k, **v) for k, v in R.SECTOR_MAPPING.items()]) \
        .to_csv(OUT / "sector_mapping.csv", index=False, encoding="utf-8-sig")
    print(f"panel rows={len(long)}  sectors={long.sector.nunique()}  months={long.ym.nunique()}")
    print(reg[["id", "sector", "start", "first_month", "first_month_exposure", "regime"]].to_string(index=False))
    print()
    for u in units:
        print(f"{u['unit']:<22} {u['kind']:<10} {u['sector']:<5} train {u['train']} val {u['val']} test {u['test']} "
              f"(n={u['n_test']}) testable={u['testable']}")
        if u["not_testable_reason"]:
            print("    사유:", u["not_testable_reason"])
        if u["flags"]:
            print("    플래그:", u["flags"])
        print("    대조군:", u["controls"], "| 제외:", u["controls_dropped"] or "-")
        if u["prior_policies_as_dummies"]:
            print("    이전 정책 더미:", u["prior_policies_as_dummies"])
