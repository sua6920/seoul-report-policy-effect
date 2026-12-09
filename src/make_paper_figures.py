"""Final paper 그림 (영문 라벨, PDF). 입력은 results/와 data/raw만 사용.
실행: python src/make_paper_figures.py → paper/figures/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eda_recap as E  # noqa: E402
import registry as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5,
                     "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, BLUE, RED, GREY, ORANGE = "#1f1f1f", "#2a6fdb", "#c8372d", "#8c8c8c", "#d98a1c"


def mi(s):
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def ym(i):
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def fig_overview():
    X = E.load12()
    X = X.loc[mi("2015-01"):]
    t = np.array([i / 12 for i in X.index])
    order = ["교통", "가로정비", "청소", "도로", "환경", "기타 불편사항", "주택건축", "공원녹지",
             "치수방재", "보건", "소방안전", "경제/산업"]
    tr = X.loc[mi("2019-01"):mi("2024-12")]
    share = (tr.div(tr.sum(axis=1), axis=0)).mean()
    fig, axes = plt.subplots(3, 4, figsize=(7.16, 3.6), sharex=True)
    pol = {}
    for p in R.POLICIES:
        pol.setdefault(p["sector"], []).append((p["id"], p["start"].year + (p["start"].month - 1) / 12))
    for ax, s in zip(axes.flat, order):
        ax.axvspan(2022 + 9 / 12, 2025, color="#efefef", lw=0)
        y = X[s].replace(0, np.nan)
        ax.plot(t, y, color=INK, lw=0.8)
        ax.set_yscale("log")
        role = "treated" if s in ("교통", "가로정비") else ("excluded" if s in R.EXCLUDED_SECTORS else "control")
        col = RED if role == "treated" else (GREY if role == "excluded" else INK)
        ax.set_title(f"{E.ENGLISH[s]}", loc="left", pad=2, color=col, fontweight="bold")
        ax.text(0.99, 0.03, f"{share[s] * 100:.1f}% · {role}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6, color=col,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for pid, x in pol.get(s, []):
            ax.axvline(x, color=RED, lw=0.6, ls="--")
        ax.grid(axis="y", color="#e6e6e6", lw=0.4, which="major")
        ax.set_xticks([2016, 2019, 2022, 2025])
    for ax in axes[:, 0]:
        ax.set_ylabel("reports / month")
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.4)
    fig.savefig(OUT / "fig1_overview.pdf")
    plt.close(fig)


def fig_p5():
    mc = pd.read_csv(ROOT / "results/s4/monthly_counterfactual.csv", encoding="utf-8-sig")
    mc = mc[mc.unit == "U_P5"]
    w = pd.read_csv(ROOT / "results/s1/panel_wide.csv", encoding="utf-8-sig")
    w["i"] = w.year * 12 + w.month - 1
    w = w.set_index("i")
    ti = mc.ym.map(mi).values
    show = np.arange(ti[0] - 24, ti[-1] + 1)
    t0 = ti[0]
    base = w.loc[t0 - 3:t0 - 1, "가로정비"].mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    ax.fill_between(ti, mc.cf_lo95, mc.cf_hi95, color=BLUE, alpha=0.15, lw=0, label="95% prediction interval")
    ax.plot(ti, mc.counterfactual, color=BLUE, ls="--", lw=1.2, label="counterfactual (M1-B)")
    ax.plot(ti, np.full(len(ti), base), color=ORANGE, ls=":", lw=1.2, label="baseline: mean of last 3 months")
    ax.plot(show, w.loc[show, "가로정비"], color=INK, lw=1.1, label="actual")
    ax.axvline(t0 - 0.5, color=GREY, lw=0.6)
    ax.text(t0 - 0.3, 11800, "P5 (2022-12-11)", fontsize=6.5, color="#444", va="top")
    ticks = [i for i in show if i % 6 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([ym(i) for i in ticks])
    ax.set_ylim(0, 12500)
    ax.set_ylabel("reports / month (street maint.)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.4)
    ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=2.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig2_p5_counterfactual.pdf")
    plt.close(fig)


def fig_placebo():
    pl = pd.read_csv(ROOT / "results/s6/placebo_time.csv", encoding="utf-8-sig")
    re_ = pd.read_csv(ROOT / "results/s6/comparison.csv", encoding="utf-8-sig")
    panels = [("U_P5", 12, "P5 -> street maint., 12 months"), ("U_P4", 3, "P4 -> transport, 3 months"),
              ("U_P1+P2+P3a+P3b", 3, "P1 bundle -> transport, 3 months")]
    meths = [("adopted", "adopted\nmodel"), ("mean3 (baseline)", "baseline\nmean-3"),
             ("seasonal naive", "seasonal\nnaive"), ("RF", "random\nforest")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=False)
    rng = np.random.default_rng(0)
    for ax, (u, H, title) in zip(axes, panels):
        for k, (m, lab) in enumerate(meths):
            sel = (pl.unit == u) & (pl.months == H) & (pl.method.str.contains(m, regex=False))
            q = pl.loc[sel, "effect_pct"].values
            r = re_[(re_.unit == u) & (re_.months == H) & (re_.method.str.contains(m, regex=False))].iloc[0]
            ax.scatter(k + rng.uniform(-0.18, 0.18, len(q)), q, s=5, color=GREY, lw=0, alpha=0.8)
            ax.scatter([k], [r.effect_pct], marker="D", s=22, color=RED, zorder=3)
            ax.text(k, 1.0, f"p={r.p_emp:.2f}", transform=ax.get_xaxis_transform(),
                    fontsize=6, color=RED, ha="center", va="bottom")
        ax.axhline(0, color="#bdbdbd", lw=0.5)
        ax.set_xticks(range(len(meths)))
        ax.set_xticklabels([lab for _, lab in meths], fontsize=6)
        ax.set_xlim(-0.5, len(meths) - 0.1)
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", color="#eeeeee", lw=0.4)
    axes[0].set_ylabel("effect (%)")
    h1 = axes[0].scatter([], [], s=8, color=GREY)
    h2 = axes[0].scatter([], [], marker="D", s=18, color=RED)
    fig.legend([h1, h2], ["placebo effect at a fake start date (pre-policy data only)",
                          "effect at the real policy date (p = empirical p-value)"],
               frameon=False, loc="lower center", ncol=2, fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig3_placebo_methods.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_overview()
    fig_p5()
    fig_placebo()
    print("saved", sorted(p.name for p in OUT.iterdir()))
