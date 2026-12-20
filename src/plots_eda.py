"""
plots_eda.py — 기술통계 그림 S1~S3(PNG, 1단계 보고서 그림 1~3과 동일).
그림 제목은 보고서 캡션에 표기하므로 그림 안에는 넣지 않는다.
S1: 국내 PC+RV 판매 월별 추이와 구조 변화 구간(음영: 반도체 수급난 2021~2022)
S2: 연도별 동력원 구성비(100% 누적 막대)
S3: 계절성 지수(2016~2022)
출력: results/figures/s1_domestic_total.png, s2_powertrain_share.png, s3_seasonality.png
"""
import sys
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, load_panel, P  # noqa: E402

# 한글 글꼴: 설치된 것 중 첫 번째 사용(리눅스 Noto Sans CJK, 윈도 맑은 고딕, 맥 AppleGothic, Colab 나눔고딕)
for f in font_manager.findSystemFonts():
    if any(k in f for k in ("NotoSansCJK", "malgun", "AppleGothic", "NanumGothic")):
        try:
            font_manager.fontManager.addfont(f)
        except Exception:
            pass
_avail = {f.name for f in font_manager.fontManager.ttflist}
_kr = [f for f in ["Noto Sans CJK KR", "Malgun Gothic", "AppleGothic", "NanumGothic"] if f in _avail] or ["DejaVu Sans"]
plt.rcParams.update({"font.family": _kr, "axes.unicode_minus": False, "font.size": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#3d3d3a", "xtick.color": "#3d3d3a", "ytick.color": "#3d3d3a",
                     "figure.facecolor": "white", "axes.facecolor": "white", "grid.color": "#e4e3df"})
C = {"ICE": "#2a78d6", "HEV": "#eb6834", "EV": "#1baf7a", "ink": "#3d3d3a", "muted": "#8a8984", "band": "#e4e3df"}
DPI = 300
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)


def s1():
    pnl, _ = load_panel()
    tot = pnl.fillna(0).sum(axis=1) / 1000
    x = tot.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    ax.axvspan(P("2021-01").to_timestamp(), P("2022-12").to_timestamp(), color=C["band"], alpha=0.8, lw=0)
    ax.plot(x, tot.values, color=C["ICE"], lw=1.5)
    ax.axvline(P("2023-02").to_timestamp(), color=C["muted"], lw=0.9, ls=(0, (4, 3)))
    ax.text(P("2021-02").to_timestamp(), 72, "반도체 수급난", fontsize=7.5, color=C["ink"])
    ax.text(P("2023-04").to_timestamp(), 72, "평가 시작(정답 월 2023-02) →", fontsize=7.5, color=C["ink"])
    for m, lab, dy in [("2020-02", "2020-02 공급 차질", -9), ("2026-08", "2026-08 파업", -8)]:
        v = tot.loc[P(m)]
        ax.annotate(lab, xy=(P(m).to_timestamp(), v), xytext=(P(m).to_timestamp(), v + dy),
                    fontsize=7.5, color=C["ink"], ha="center",
                    arrowprops=dict(arrowstyle="-", color=C["muted"], lw=0.8))
    ax.set_ylabel("천 대/월")
    ax.set_ylim(15, 76)
    ax.grid(axis="y", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s1_domestic_total.png"), dpi=DPI)
    plt.close(fig)


def s2():
    sh = pd.read_csv(os.path.join(RES, "eda_powertrain_share.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    bottom = None
    labels = [str(y) if y != 2026 else "2026\n(1~9월)" for y in sh.index]
    for pt in ["ICE", "HEV", "EV"]:
        ax.bar(labels, sh[pt], bottom=bottom, color=C[pt], width=0.7, edgecolor="white", linewidth=1.5, label=pt)
        bottom = sh[pt] if bottom is None else bottom + sh[pt]
    for i, y in enumerate(sh.index):
        if y in (2016, 2020, 2023, 2026):
            ax.text(i, 101.5, f"HEV {sh.loc[y,'HEV']:.0f}% · EV {sh.loc[y,'EV']:.0f}%", ha="center", fontsize=6.8,
                    color=C["ink"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("비중(%)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 0.9), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s2_powertrain_share.png"), dpi=DPI)
    plt.close(fig)


def s3():
    idx = pd.read_csv(os.path.join(RES, "eda_seasonality_index.csv"), index_col=0)["index"]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.bar([f"{m}월" for m in idx.index], idx.values - 100, bottom=100, color=C["ICE"], width=0.65)
    ax.set_axisbelow(True)
    ax.axhline(100, color=C["muted"], lw=0.9)
    for i, v in enumerate(idx.values):
        if v in (idx.max(), idx.min()):
            ax.text(i, v + (1.5 if v > 100 else -4.5), f"{v:.0f}", ha="center", fontsize=7.5, color=C["ink"])
    ax.set_ylim(75, 122)
    ax.set_ylabel("지수(연평균 = 100)")
    ax.grid(axis="y", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s3_seasonality.png"), dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    s1()
    s2()
    s3()
    print("saved", sorted(os.listdir(FIG)))
