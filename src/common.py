"""
common.py — 공통 설정, 자료 적재, 평가 대상 선정, 입력(피처) 생성.

모든 시점은 pandas Period('M')로 다룬다. 예측 시점 t는 「t월까지의 값만 입력에 쓰는 정보 기준 시점」이다.
값은 IR 연말 파일(2026년은 9월 파일)에서 가져오므로, t월 당시 실제로 공개된 판본·공개일과의 일치는
보장하지 않는다(시간 지표 통제에 의한 회고적 비교). 당시 발표치와의 대조는 press_check.py 참조.
단독 실행(python src/common.py) 시 평가 대상 22개 계열과 MASE 척도를 확정해 저장한다.
"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 패키지 최상위 폴더
DATA = os.path.join(BASE, "data")                                   # 정제 자료
RES = os.path.join(BASE, "results")                                 # 결과

P = lambda s: pd.Period(s, freq="M")

# ---------------- 실험 설정(3차 개선안, 결과 산출 전 확정) ----------------
DATA_START, DATA_END = P("2016-01"), P("2026-09")          # 자료 동결: 2026-09 실적까지(2026-10-01 게시 파일)
FIRST_ORIGIN, LAST_ORIGIN = P("2023-01"), P("2026-07")      # 43개 예측 시점(h=1·2 공통)
ORIGINS = list(pd.period_range(FIRST_ORIGIN, LAST_ORIGIN, freq="M"))
RETUNE_ORIGINS = [P("2023-01"), P("2024-01"), P("2025-01"), P("2026-01")]   # 매년 1월 재튜닝
HORIZONS = [1, 2]
N_LAGS = 12                      # 자기 계열 시차 1~12 (t, t-1, ..., t-11)
AGG_LAGS = [1, 2, 3, 12]         # 집계 시차 1·2·3·12 (t, t-1, t-2, t-11)
AGGS = ["PC", "RV", "EV", "HEV"]  # 현대차(제네시스 포함) 국내 집계 4종
N_TRIALS = 20                    # 모델 × 정보집합 × 예측기간 × 재튜닝 시점마다 무작위 탐색 20회
VAL_MONTHS = 12                  # 내부 검증: 학습 구간 마지막 12개월(정답 월 기준)
SEED = 2026

# 평가 대상 선정(첫 평가 시점 2023-01 공시까지의 자료만 사용)
LAUNCH_CUTOFF = P("2021-12")
SEL_WINDOW = (P("2022-02"), P("2023-01"))
SEL_THRESHOLD = 300.0

# 민감도 분석 기준(최종 피드백 반영, 결과 확인 전 지정)
# 1) 파업 월: 「예측 대상(정답) 월」이 2026-07(부분파업) 또는 2026-08(파업)인 예측을 제외한다.
#    → h=1은 예측 시점 2026-06·07, h=2는 예측 시점 2026-05·06이 빠짐(각 41개 시점). 입력에만 파업 월이 있는 예측은 유지.
STRIKE_TARGET_MONTHS = (P("2026-07"), P("2026-08"))
# 2) 짧은 이력 계열: 첫 평가 시점까지 MASE 척도의 계절 차분 수가 12개 미만인 계열(척도 불안정)을 평가에서 제외.
#    학습·예측은 22개 계열 그대로 두고 성능 집계에서만 뺀다. → GV60-EV(4), Casper-ICE(5), SantaFe-HEV(7), IONIQ5-EV(10)
MIN_SCALE_DIFFS = 12


def load_panel():
    pnl = pd.read_csv(os.path.join(DATA, "panel_domestic.csv"), index_col="ym")
    pnl.index = pd.PeriodIndex(pnl.index, freq="M")
    info = pd.read_csv(os.path.join(DATA, "series_info.csv")).set_index("series")
    return pnl, info


def select_targets(pnl, info):
    """첫 평가 시점(2023-01) 공시까지의 자료만으로 대상 계열을 확정한다."""
    visible = pnl.loc[:FIRST_ORIGIN]
    rows = []
    for s in pnl.columns:
        first = P(info.loc[s, "first_sale"])
        # first_sale은 전 기간 기준이므로, 2023-01 이후 출시 계열은 visible에서 판매가 없다.
        nz = visible.index[visible[s].fillna(0) > 0]
        first_vis = nz.min() if len(nz) else None
        avg = visible.loc[SEL_WINDOW[0]:SEL_WINDOW[1], s].fillna(0).mean()
        ok = (first_vis is not None) and (first_vis <= LAUNCH_CUTOFF) and (avg >= SEL_THRESHOLD)
        rows.append(dict(series=s, category=info.loc[s, "category"], powertrain=info.loc[s, "powertrain"],
                         first_sale_visible=str(first_vis) if first_vis is not None else "",
                         sel_window_avg=round(avg, 1), selected=ok))
    return pd.DataFrame(rows).sort_values(["selected", "sel_window_avg"], ascending=[False, False])


def mase_scales(pnl, targets):
    """MASE·RMSSE 척도: 첫 평가 시점까지의 자료로 계열별 계절 차분(12) 오차를 산출해 고정."""
    out = {}
    for s in targets:
        y = pnl.loc[:FIRST_ORIGIN, s]
        d = (y - y.shift(12)).dropna()
        out[s] = dict(mae=float(d.abs().mean()), mse=float((d ** 2).mean()), n_diff=int(len(d)))
    return pd.DataFrame(out).T


def aggregates(pnl, info):
    """집계 4종(PC, RV, EV, HEV)의 월별 합계. 출시 전 NaN은 0으로 취급."""
    z = pnl.fillna(0.0)
    cat, pt = info["category"], info["powertrain"]
    return pd.DataFrame({
        "PC": z[[s for s in z.columns if cat[s] == "PC"]].sum(axis=1),
        "RV": z[[s for s in z.columns if cat[s] == "RV"]].sum(axis=1),
        "EV": z[[s for s in z.columns if pt[s] == "EV"]].sum(axis=1),
        "HEV": z[[s for s in z.columns if pt[s] == "HEV"]].sum(axis=1),
    })


def membership(info, s):
    """계열 s가 실제로 포함된 집계(자기 계열 차감 대상)."""
    m = {info.loc[s, "category"]}
    if info.loc[s, "powertrain"] in ("EV", "HEV"):
        m.add(info.loc[s, "powertrain"])
    return m


def build_design(pnl, info, targets, h):
    """
    모든 (계열 i, 시점 t)에 대해 입력과 정답을 만든다.
    - 입력은 t-11..t 월의 값만 참조한다(참조 월 최댓값 = t, 감사 열 'ref_max').
    - 자기 계열 12개월 창이 출시 이후여야 표본으로 인정(출시 전 구간은 구조적 결측).
    - 척도 조정: 자기 계열·정답은 입력 창(직전 12개월) 평균으로, 집계는 각자의 직전 12개월 평균으로 나눈다.
      분모가 1 미만이면 1로 둔다(판매 0이 12개월 이어진 경우의 0 나눗셈 방지).
    반환: DataFrame(index=(series, t)) — 메타 열 + 'own_*', 'agg_*', 'm_*', 's_*', 정답 'y_ratio', 'y', 'scale_in'
    """
    agg = aggregates(pnl, info)
    months = pnl.index
    recs = []
    for s in targets:
        y = pnl[s]
        mem = membership(info, s)
        loo = {a: agg[a] - (y.fillna(0.0) if a in mem else 0.0) for a in AGGS}
        for k in range(N_LAGS - 1, len(months)):
            t = months[k]
            win = y.iloc[k - N_LAGS + 1:k + 1].values[::-1]      # [t, t-1, ..., t-11]
            if np.isnan(win).any():
                continue
            sc = max(float(np.mean(win)), 1.0)
            r = dict(series=s, t=t, target=t + h, ref_max=t, scale_in=sc)
            for j in range(N_LAGS):
                r[f"own_{j+1}"] = win[j] / sc
            for a in AGGS:
                aw = loo[a].iloc[k - N_LAGS + 1:k + 1].values[::-1]
                asc = max(float(np.mean(aw)), 1.0)
                for L in AGG_LAGS:
                    r[f"agg_{a}_{L}"] = aw[L - 1] / asc
            tgt = t + h
            if tgt <= DATA_END:
                yv = y.loc[tgt]
                r["y"] = yv
                r["y_ratio"] = yv / sc
            else:
                r["y"] = np.nan
                r["y_ratio"] = np.nan
            recs.append(r)
    df = pd.DataFrame(recs)
    for m in range(1, 13):                       # 정답 월(t+h)의 달력 월 원-핫
        df[f"m_{m}"] = (df["target"].map(lambda p: p.month) == m).astype(float)
    for s in targets:                            # 계열 ID 원-핫
        df[f"s_{s}"] = (df["series"] == s).astype(float)
    return df


def feature_cols(df, infoset):
    base = [c for c in df.columns if c.startswith(("own_", "m_", "s_"))]
    if infoset == "I0":
        return base
    if infoset == "I2":
        return base + [c for c in df.columns if c.startswith("agg_")]
    raise ValueError(infoset)


def split_rows(df, origin, h, kind):
    """
    origin 시점에서 쓸 수 있는 행.
    - 'train'  : 정답 월 ≤ origin (정답이 공시된 표본)
    - 'tune_tr': 정답 월 ≤ origin-12  /  'tune_va': origin-11 ≤ 정답 월 ≤ origin
    - 'pred'   : t = origin (입력은 origin까지의 값만 참조)
    """
    if kind == "train":
        return df[df["target"] <= origin]
    if kind == "tune_tr":
        return df[df["target"] <= origin - VAL_MONTHS]
    if kind == "tune_va":
        return df[(df["target"] > origin - VAL_MONTHS) & (df["target"] <= origin)]
    if kind == "pred":
        return df[df["t"] == origin]
    raise ValueError(kind)


if __name__ == "__main__":
    # 평가 대상 계열과 MASE 척도 확정(첫 평가 시점 2023-01 공시까지의 자료만 사용)
    os.makedirs(RES, exist_ok=True)
    _pnl, _info = load_panel()
    _sel = select_targets(_pnl, _info)
    _sel.to_csv(os.path.join(RES, "target_selection.csv"), index=False)
    _tg = _sel[_sel.selected].series.tolist()
    mase_scales(_pnl, _tg).to_csv(os.path.join(RES, "mase_scales.csv"))
    print(f"평가 대상 {len(_tg)}개 계열:", ", ".join(_tg))
