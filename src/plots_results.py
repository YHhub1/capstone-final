"""
plots_results.py — 결과 그림 R1~R3(PNG). 그림 제목은 보고서 캡션에 두고 그림 안에는 넣지 않는다.
R1: 예측 시점별 정보 효과(h=1) — Ridge(C1_t)와 LightGBM(C2_t)의 시점별 손실 차이, 파업 정답 월 예측 음영
R2: 주 비교 C1~C3의 추정치와 신뢰구간 — 주 분석과 민감도(h=1, 98.33%)
R3: W0 순차 운영 실험 — 사전 지정 z 5개에서 달성 충족률과 평균 보유재고(월수요 대비 개월분), 큰 빈 표시 = z 2.33
출력: results/figures/r1_info_effect_by_origin.png, r2_contrasts_sensitivity.png, r3_inventory_sequential.png
"""
import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plots_eda  # noqa: E402,F401  (한글 글꼴·공통 스타일 적용)
from common import RES, STRIKE_TARGET_MONTHS  # noqa: E402

FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
DPI = 300
BLUE, ORANGE, INK, MUTED, BAND, GRAY = "#257de0", "#f47230", "#3d3d3a", "#8a8984", "#eeede9", "#9c9b96"


def r1():
    po = pd.read_csv(os.path.join(RES, "eval_per_origin.csv"))
    w = po[po.h == 1].pivot(index="origin", columns="cond", values="L").sort_index()
    c1, c2 = w["Ridge-I0"] - w["Ridge-I2"], w["LGBM-I0"] - w["LGBM-I2"]
    x = np.arange(len(w))
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    strike = [i for i, o in enumerate(w.index) if (pd.Period(o, "M") + 1) in STRIKE_TARGET_MONTHS]
    if strike:
        ax.axvspan(min(strike) - 0.5, max(strike) + 0.5, color=BAND, lw=0, zorder=0)
        ax.text(max(strike) + 0.4, 0.95, "파업 월\n정답", transform=ax.get_xaxis_transform(), ha="right", va="top",
                fontsize=7, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.plot(x, c1, color=BLUE, lw=1.6, marker="o", ms=3, label="Ridge (C1)", zorder=3)
    ax.plot(x, c2, color=ORANGE, lw=1.6, marker="s", ms=3, label="LightGBM (C2)", zorder=3)
    ax.set_xticks([i for i, o in enumerate(w.index) if o.endswith("-01") or o.endswith("-07")])
    ax.set_xticklabels([o for o in w.index if o.endswith("-01") or o.endswith("-07")])
    ax.set_xlim(-0.8, len(w) - 0.2)
    ax.set_ylabel("손실 차이 L(I0) − L(I2)\n(양수 = 집계 추가가 오차 감소)")
    ax.set_xlabel("예측 시점 t (정답 월 = t+1)")
    ax.grid(axis="y", lw=0.5)
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "r1_info_effect_by_origin.png"), dpi=DPI)
    plt.close(fig)


def r2():
    c = pd.read_csv(os.path.join(RES, "eval_contrasts.csv"))
    c = c[c.h == 1]
    sets = [("주 비교", "주 분석(22개 계열, 43개 시점)"), ("민감도:블록3", "블록 길이 3"),
            ("민감도:파업월제외", "파업 정답 월 제외(41개 시점)"), ("민감도:짧은이력제외", "짧은 이력 4개 계열 제외(18개)"),
            ("민감도:파업월+짧은이력제외", "파업 월 + 짧은 이력 제외"), ("점검:쏘나타제외", "쏘나타 2개 계열 제외(20개)")]
    comps = [("C1 Ridge 정보효과 (I0−I2)", "C1  Ridge 정보 효과"), ("C2 LGBM 정보효과 (I0−I2)", "C2  LightGBM 정보 효과"),
             ("C3 상호작용 (C1−C2)", "C3  차이(C1 − C2)")]
    grid = c[c.set == "민감도:Ridge격자"].set_index("comparison")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True)
    ylab = [lab for _, lab in sets] + (["Ridge 격자 탐색"] if len(grid) else [])
    for ax, (cname, title) in zip(axes, comps):
        vals = []
        for s, _ in sets:
            r = c[(c.set == s) & (c.comparison == cname)].iloc[0]
            vals.append((r.mean_diff, r.ci_lo, r.ci_hi))
        if len(grid):
            key = {"C1 Ridge 정보효과 (I0−I2)": "C1g RidgeGrid 정보효과 (I0−I2)",
                   "C3 상호작용 (C1−C2)": "C3g 상호작용 (C1g−C2)"}.get(cname)
            if key:
                r = grid.loc[key]
                vals.append((r.mean_diff, r.ci_lo, r.ci_hi))
            else:
                vals.append((np.nan, np.nan, np.nan))
        y = np.arange(len(vals))[::-1]
        ax.axvline(0, color=MUTED, lw=0.8)
        for yi, (m, lo, hi) in zip(y, vals):
            if np.isnan(m):
                ax.text(0.62, yi, "해당 없음", ha="center", va="center", fontsize=6.5, color=MUTED,
                        transform=ax.get_yaxis_transform())
                continue
            main = yi == y[0]
            col = BLUE if main else INK
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(m, yi, "o", color=col, ms=5.5 if main else 4.5, mec="white", mew=0.8)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(axis="x", lw=0.5)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(ylab))[::-1])
    axes[0].set_yticklabels(ylab, fontsize=7.2)
    axes[1].set_xlabel("손실 차이(MASE 단위), 점 = 추정치, 선 = 98.33% 신뢰구간")
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(FIG, "r2_contrasts_sensitivity.png"), dpi=DPI)
    plt.close(fig)


def r3():
    s = pd.read_csv(os.path.join(RES, "inv_seq.csv"))
    s = s[s.period == "전체"]
    style = {"SNaive-I0": (GRAY, "-", "o", "SNaive"), "Ridge-I0": (BLUE, "--", "o", "Ridge-I0"),
             "Ridge-I2": (BLUE, "-", "o", "Ridge-I2"), "LGBM-I0": (ORANGE, "--", "s", "LightGBM-I0"),
             "LGBM-I2": (ORANGE, "-", "s", "LightGBM-I2")}
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for c, (col, ls, mk, lab) in style.items():
        g = s[s.cond == c].sort_values("z")
        ax.plot(g.avg_on_hand_months, g.fill_rate * 100, color=col, ls=ls, lw=1.5, marker=mk, ms=4, label=lab)
        z = g[np.isclose(g.z, 2.33)].iloc[0]
        ax.plot(z.avg_on_hand_months, z.fill_rate * 100, marker=mk, ms=8, mfc="none", mec=col, mew=1.2)
    ax.axhline(99, color=MUTED, lw=0.8, ls=":")
    ax.text(0.40, 98.97, "연구자 설정 목표 99%(참고선)", fontsize=6.8, color=MUTED, va="top", ha="left")
    ax.set_xlabel("평균 보유재고(월평균 수요 대비 개월분)")
    ax.set_ylabel("달성 충족률(%)")
    ax.grid(lw=0.5)
    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "r3_inventory_sequential.png"), dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    r1()
    r2()
    r3()
    print("그림 저장:", sorted(f for f in os.listdir(FIG) if f.startswith("r")))
