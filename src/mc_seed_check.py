"""S5 부속: M1 검출 한계의 Monte Carlo 변동 (seed 20개). 판정에는 쓰지 않음.
실행: python src/mc_seed_check.py → results/s5/mc_seed_check.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_s5 as S5  # noqa: E402

rows = []
for uid in ["U_P1+P2+P3a+P3b", "U_P5"]:
    plan = S5.S4.PLAN[uid]
    u = S5.units.loc[uid]
    tr0 = S5.mi(u.train.split("~")[0])
    t0, t1 = [S5.mi(x) for x in u.test.split("~")]
    exposure = float(S5.S4.reg.loc[u.policies.split("+")[0], "first_month_exposure"])
    s_full = t0 + (1 if exposure < 1 else 0)
    cols = S5.S4.controls_for(uid, plan["model"])
    data = S5.wide.loc[:t1]
    test_idx = pd.Index(range(t0, t1 + 1))
    actual = data.loc[test_idx, u.sector].astype(float).values
    for seed in range(20261210, 20261230):
        S5.SEED = seed
        pt, sim = S5.cf_paths(u.sector, cols, plan, pd.Index(range(tr0, t0)), test_idx, t0, data)
        for H in (3, 6, 12):
            ks = list(range(s_full - t0, s_full - t0 + H))
            rows.append(dict(unit=uid, months=H, seed=seed, **S5.evaluate(actual, pt, sim, ks)))
df = pd.DataFrame(rows)
df.to_csv(S5.OUT / "mc_seed_check.csv", index=False, encoding="utf-8-sig")
g = df.groupby(["unit", "months"]).agg(effect=("effect_pct", "first"), lo_min=("det_lo", "min"), lo_max=("det_lo", "max"),
                                        hi_min=("det_hi", "min"), hi_max=("det_hi", "max"),
                                        detected_share=("verdict", lambda v: (v != "검출 안 됨").mean()))
print(g.to_string())
