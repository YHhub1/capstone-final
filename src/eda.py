"""
eda.py — 데이터 분석(기술통계와 예비 점검).

원칙: 설계 판단에 쓰이는 예비 점검(E6~E8)은 첫 평가 시점(2023-01) 공시까지의 자료만 사용한다.
      전 기간 자료(~2026-09)는 서술용 기술통계(E1~E5)에만 쓴다.
E1 연도별 국내 판매(PC+RV) 합계와 증감률
E2 월별 전년동월비 하위 월(구조 변화 확인)
E3 연도별 동력원(ICE/HEV/EV) 구성비
E4 계절성 지수(2016~2022)
E5 계열 수명주기(연도별 판매 계열 수, 출시·단종, 세대코드 통합 수)
E6 평가 대상 22개 계열 특성(선정 구간 2022-02~2023-01): 평균, 변동계수, 이력 길이, MASE 척도
E7 자기 계열의 집계 내 비중(선정 구간) — 자기 계열 차감의 필요성 정량화
E8 집계-계열 동행성 예비 점검(정답 월 2018-01~2023-01): 로그 전년동월비 기준
   (a) 자기 계열 지속성 corr(g_i(t+1), g_i(t))
   (b) 집계 선행 corr(g_i(t+1), a(t)),  (c) 자기 계열 g_i(t)를 통제한 편상관
출력: results/eda_*.csv
"""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_panel, aggregates, membership, RES, DATA, P, FIRST_ORIGIN, SEL_WINDOW  # noqa: E402

pd.set_option("display.width", 220)


def e1_e2(pnl):
    tot = pnl.fillna(0).sum(axis=1)
    yr = tot.groupby(tot.index.year).agg(["sum", "count"])
    yr["monthly_avg"] = yr["sum"] / yr["count"]
    yr["yoy_pct"] = np.nan
    for y in yr.index[1:]:
        cur = tot[tot.index.year == y]
        prev = tot[(tot.index.year == y - 1) & (tot.index.month <= cur.index.month.max())]
        yr.loc[y, "yoy_pct"] = (cur.sum() / prev.sum() - 1) * 100
    yr.to_csv(os.path.join(RES, "eda_annual_total.csv"))
    yoy = (tot / tot.shift(12) - 1) * 100
    low = yoy.dropna().sort_values().head(8)
    pd.DataFrame({"month": low.index.astype(str), "yoy_pct": low.values,
                  "total": tot[low.index].values}).to_csv(os.path.join(RES, "eda_low_yoy_months.csv"), index=False)
    return tot, yr, low


def e3(pnl, info):
    z = pnl.fillna(0)
    out = {}
    for pt in ["ICE", "HEV", "EV"]:
        cols = [s for s in z.columns if info.loc[s, "powertrain"] == pt]
        out[pt] = z[cols].sum(axis=1)
    df = pd.DataFrame(out)
    yr = df.groupby(df.index.year).sum()
    share = yr.div(yr.sum(axis=1), axis=0) * 100
    share.to_csv(os.path.join(RES, "eda_powertrain_share.csv"))
    return share


def e4(tot):
    t = tot[(tot.index >= P("2016-01")) & (tot.index <= P("2022-12"))]
    ratio = t / t.groupby(t.index.year).transform("mean")
    idx = ratio.groupby(ratio.index.month).mean() * 100
    idx.to_csv(os.path.join(RES, "eda_seasonality_index.csv"), header=["index"])
    return idx


def e5(pnl, info):
    z = pnl.fillna(0)
    smap = pd.read_csv(os.path.join(DATA, "series_map.csv"))
    rows = []
    for y in sorted(set(z.index.year)):
        zy = z[z.index.year == y]
        active = int((zy.sum() > 0).sum())
        launches = int(sum(1 for s in z.columns if P(info.loc[s, "first_sale"]).year == y)) if y > 2016 else None
        disc = int(sum(1 for s in z.columns if P(info.loc[s, "last_sale"]).year == y and P(info.loc[s, "last_sale"]) < P("2026-09")))
        rows.append(dict(year=y, active_series=active, launches=launches, discontinued=disc))
    lc = pd.DataFrame(rows)
    lc.to_csv(os.path.join(RES, "eda_lifecycle.csv"), index=False)
    gen = smap.groupby("series")["raw_name"].nunique().sort_values(ascending=False)
    gen.to_csv(os.path.join(RES, "eda_raw_names_per_series.csv"), header=["n_raw_names"])
    return lc, gen


def e6(pnl, info, targets):
    a, b = SEL_WINDOW
    scale = pd.read_csv(os.path.join(RES, "mase_scales.csv"), index_col=0)
    rows = []
    for s in targets:
        w = pnl.loc[a:b, s]
        hist = int(pnl.loc[:FIRST_ORIGIN, s].notna().sum())
        rows.append(dict(series=s, category=info.loc[s, "category"], powertrain=info.loc[s, "powertrain"],
                         first_sale=info.loc[s, "first_sale"], months_history_at_2023_01=hist,
                         sel_mean=w.mean(), sel_cv=w.std() / w.mean(),
                         mase_scale=scale.loc[s, "mae"], n_seasonal_diffs=int(scale.loc[s, "n_diff"])))
    df = pd.DataFrame(rows).sort_values("sel_mean", ascending=False)
    df.to_csv(os.path.join(RES, "eda_target_profile.csv"), index=False)
    tot = pnl.loc[a:b].fillna(0).sum().sum()
    share = pnl.loc[a:b, targets].fillna(0).sum().sum() / tot
    return df, share


def e7(pnl, info, targets):
    a, b = SEL_WINDOW
    agg = aggregates(pnl, info).loc[a:b]
    rows = []
    for s in targets:
        ys = pnl.loc[a:b, s].fillna(0).sum()
        for g in sorted(membership(info, s)):
            rows.append(dict(series=s, aggregate=g, share_pct=ys / agg[g].sum() * 100))
    df = pd.DataFrame(rows).sort_values("share_pct", ascending=False)
    df.to_csv(os.path.join(RES, "eda_own_share_in_aggregate.csv"), index=False)
    return df


def e8(pnl, info, targets):
    """정답 월 2018-01~2023-01(평가 시작 전)만 사용. 로그 전년동월비 g = log(y+1) − log(y_{−12}+1)."""
    z = pnl.loc[:FIRST_ORIGIN]
    agg = aggregates(pnl, info).loc[:FIRST_ORIGIN]
    rows = []
    for s in targets:
        y = z[s]
        g = np.log(y + 1) - np.log(y.shift(12) + 1)
        mem = membership(info, s)
        for A in ["PC", "RV", "EV", "HEV"]:
            av = agg[A] - (y.fillna(0) if A in mem else 0)
            ga = np.log(av + 1) - np.log(av.shift(12) + 1)
            d = pd.DataFrame({"g_next": g.shift(-1), "g_now": g, "a_now": ga}).dropna()
            d = d[(d.index + 1 >= P("2018-01")) & (d.index + 1 <= FIRST_ORIGIN)]
            # 출시 후 24개월 이전(t−12가 출시 직후 증가 구간)은 제외
            first = P(info.loc[s, "first_sale"])
            d = d[d.index - 12 >= first + 12]
            if len(d) < 24:
                continue
            r_own = d["g_next"].corr(d["g_now"])
            r_agg = d["g_next"].corr(d["a_now"])
            r_ga = d["g_now"].corr(d["a_now"])
            pc = (r_agg - r_own * r_ga) / np.sqrt(max((1 - r_own ** 2) * (1 - r_ga ** 2), 1e-12))
            rows.append(dict(series=s, aggregate=A, member=A in mem, n=len(d),
                             r_own_persistence=r_own, r_agg_lead=r_agg, partial_r_agg_given_own=pc))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "eda_comovement_pretest.csv"), index=False)
    return df


def main():
    pnl, info = load_panel()
    sel = pd.read_csv(os.path.join(RES, "target_selection.csv"))
    targets = sel[sel.selected].series.tolist()
    tot, yr, low = e1_e2(pnl)
    print("E1 연도별 PC+RV 국내 판매:\n", yr.round(1).to_string())
    print("E2 전년동월비 하위 월:\n", low.round(1).to_string())
    print("E3 동력원 구성비(%):\n", e3(pnl, info).round(1).to_string())
    idx = e4(tot)
    print("E4 계절성 지수(2016~2022):\n", idx.round(1).to_string())
    lc, gen = e5(pnl, info)
    print("E5 수명주기:\n", lc.to_string(index=False))
    print("   원표기 수 상위:", gen.head(6).to_dict(), "| 2개 이상 원표기를 합친 계열:", int((gen > 1).sum()), "/", len(gen))
    prof, share = e6(pnl, info, targets)
    print("E6 대상 계열 특성:\n", prof.round(3).to_string(index=False))
    print(f"   선정 구간 PC+RV 국내 판매 중 대상 22개 계열 비중: {share*100:.1f}%")
    own = e7(pnl, info, targets)
    print("E7 자기 계열의 집계 내 비중 상위:\n", own.head(8).round(1).to_string(index=False))
    print("   집계별 최대 비중:", own.groupby("aggregate").share_pct.max().round(1).to_dict())
    cm = e8(pnl, info, targets)
    print("E8 동행성 예비 점검: 대상 계열 수", cm.series.nunique(), "| 행", len(cm))
    s = cm.groupby("aggregate")[["r_own_persistence", "r_agg_lead", "partial_r_agg_given_own"]].median()
    print(s.round(3).to_string())
    print("   자기 계열 지속성 중앙값(계열 단위):", round(cm.drop_duplicates('series').r_own_persistence.median(), 3))
    print("   편상관 |r|≥0.2 비율:", round((cm.partial_r_agg_given_own.abs() >= 0.2).mean(), 3))


if __name__ == "__main__":
    main()
