"""
inventory.py — W0 재고 보조 분석: 순차 운영 실험(가정 조건부, 실제 부품수요 검증 아님). 최종 피드백 4 반영.

수요지수  D_k = Σ_i y_i,k (22개 대상 계열 합, W0 = 동력원 가중 1/1/1)
예측지수  F_c(k | t, h) = Σ_i ŷ_c,i(t, h),  k = t + h
정책: 주기검토 1개월, 리드타임 1개월, 기준재고(order-up-to), 미충족 수요 이월(backorder)

보정(calibration)과 평가(evaluation)의 구분
- 보정: 결정월 k(예측 시점 t = k−1)마다 과거 자료만으로 기준재고를 정한다.
    S_k = F(k | k−1, 1) + F(k+1 | k−1, 2) + z · σ_k
    σ_k = 두 달 실적이 모두 확인된 예측(예측 시점 s ≤ k−3)의 2개월 누적오차
          E_s = (D_s+1 + D_s+2) − (F(s+1|s,1) + F(s+2|s,2)) 중 최근 12개의 표본표준편차
    z  = 연구자가 사전에 정한 상수. 주 설정 z = 2.33(정규 근사에서 주기 서비스 수준 99%에 해당하는 목표값).
         보조로 사전 지정 z ∈ {0.84, 1.28, 1.64, 2.05}(목표 80~98%)를 함께 계산. 평가기간 결과로 z를 고르지 않는다.
- 평가: 위 규칙으로 정한 재고를 실제 수요지수에 적용해, 사후에 달성된 충족률·평균 재고를 보고한다.
  (1단계 계획의 「평가기간 전체로 목표 충족률을 맞추는 재고의 사후 계산」은 수행하지 않음)

월 k 처리 순서
  1) k−1월 초 발주분 입고 → 이월분 먼저 충당, 나머지 보유재고 편입
  2) 재고포지션 = 보유 − 이월 (직전 발주분이 막 입고되어 미입고 0)
  3) 발주량 = max(0, S_k − 재고포지션), k+1월 초 입고
  4) k월 수요 발생 → 보유재고로 충족, 부족분 이월
  5) 월말 보유·이월 기록
초기 상태: 2024-03 시작 시 보유 = S_2024-03, 미입고·이월 = 0.  결정월 2024-03 ~ 2026-08.
지표(2024-05 ~ 2026-08, 28개월, 초기 2개월 제외)
  충족률(fill rate) = 1 − Σ 당월 미충족 수요 / Σ 당월 수요
      (당월 미충족 수요 = 그달 수요 중 그달 보유재고로 바로 내주지 못한 양. 이월 후 나중에 충당돼도 미충족으로 셈)
  월 무결품률 = 미충족 수요가 0인 월의 비율, 평균 보유재고 = 월말 보유재고 평균(월평균 수요 대비 개월분으로도 표기)
참고 집계: 파업 월(2026-07·08) 수요를 뺀 26개월.  단일 경로(28개월)이므로 통계 판정은 하지 않는다.
출력: results/inv_index_error.csv, inv_seq.csv, inv_paths.csv, inv_sigma.csv, inv_limits.csv
"""
import sys
import os
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, ORIGINS, P, STRIKE_TARGET_MONTHS  # noqa: E402
from evaluate import load_forecasts  # noqa: E402

Z_MAIN = 2.33
Z_ALL = [0.84, 1.28, 1.64, 2.05, 2.33]
CONDS = ["SNaive-I0", "Ridge-I0", "Ridge-I2", "LGBM-I0", "LGBM-I2"]
DEC_START, DEC_END = P("2024-03"), P("2026-08")
MET_START = P("2024-05")
N_ERR = 12


def index_series(fc):
    F = fc.groupby(["cond", "origin", "h"])["yhat"].sum()
    # 실제 수요지수(조건 무관): 같은 정답 월이 h=1·h=2 행에 중복되므로 (정답 월, 계열) 단위로 1회만 집계
    act = fc[fc.cond == "SNaive-I0"].drop_duplicates(["target", "series"])
    assert act.groupby("target").size().max() == act["series"].nunique() == 22
    D = act.groupby("target")["y"].sum()
    D.index = pd.PeriodIndex(D.index, freq="M")
    return F, D


def cum_errors(F, D, cond):
    return {s: (D[s + 1] + D[s + 2]) - (F[(cond, str(s), 1)] + F[(cond, str(s), 2)]) for s in ORIGINS}


def simulate(F, D, cond, z):
    def f(t, h):
        return F[(cond, str(t), h)]
    errs = cum_errors(F, D, cond)
    on_hand, backlog, pipeline = None, 0.0, 0.0
    rec = []
    for k in pd.period_range(DEC_START, DEC_END, freq="M"):
        t = k - 1
        prev = [s for s in ORIGINS if s <= k - 3][-N_ERR:]
        assert len(prev) == N_ERR and max(prev) <= k - 3          # 보정에는 과거(완전 관측) 오차만 사용
        sigma = float(np.std([errs[s] for s in prev], ddof=1))
        S = f(t, 1) + f(t, 2) + z * sigma
        if on_hand is None:
            on_hand = S
        arr = pipeline                       # 1) 입고
        fill = min(backlog, arr)
        backlog -= fill
        on_hand += arr - fill
        ip = on_hand - backlog               # 2)~3) 발주
        q = max(0.0, S - ip)
        pipeline = q
        d = float(D[k])                      # 4) 수요
        served = min(on_hand, d)
        short = d - served
        on_hand -= served
        backlog += short
        rec.append(dict(cond=cond, z=z, month=str(k), S=S, sigma=sigma, err_origins=f"{prev[0]}~{prev[-1]}",
                        order=q, demand=d, short=short, on_hand=on_hand, backlog=backlog))
    return pd.DataFrame(rec)


def metrics(r, label):
    m = r[pd.PeriodIndex(r["month"], freq="M") >= MET_START]
    if label == "파업월제외":
        m = m[~pd.PeriodIndex(m["month"], freq="M").isin(list(STRIKE_TARGET_MONTHS))]
    return dict(period=label, months=len(m), fill_rate=1 - m["short"].sum() / m["demand"].sum(),
                stockout_months=int((m["short"] > 1e-9).sum()), month_no_stockout=float((m["short"] <= 1e-9).mean()),
                avg_on_hand=m["on_hand"].mean(), avg_on_hand_months=m["on_hand"].mean() / m["demand"].mean(),
                avg_backlog=m["backlog"].mean(), avg_demand=m["demand"].mean())


def limits():
    """현재 표본으로 99% 꼬리를 검증하기 어려운 정도(독립·정규 가정의 낙관적 계산)."""
    n, T = N_ERR, 28
    lo, hi = np.sqrt((n - 1) / stats.chi2.ppf([0.975, 0.025], n - 1))
    cover = stats.t.cdf(Z_MAIN / np.sqrt(1 + 1 / n), n - 1)          # 추정 σ(12개)로 z=2.33을 쓸 때의 기대 포함확률
    z_needed = stats.t.ppf(0.99, n - 1) * np.sqrt(1 + 1 / n)          # 같은 조건에서 99%에 필요한 배수
    rows = [dict(item="σ 추정(오차 12개) 95% 구간의 배율", value=f"{lo:.2f} ~ {hi:.2f}"),
            dict(item="z=2.33 + 추정 σ(12개)의 기대 포함확률(정규·독립 가정)", value=f"{cover:.3f}"),
            dict(item="같은 조건에서 99%에 필요한 배수", value=f"{z_needed:.2f}"),
            dict(item="28개월 중 결품 월 기대 수(월 무결품률 99%일 때)", value=f"{T * 0.01:.2f}")]
    for p in (0.99, 0.95, 0.90):
        rows.append(dict(item=f"월 무결품률 {p:.0%}일 때 28개월 무결품 확률(독립 가정)", value=f"{p ** T:.3f}"))
    return pd.DataFrame(rows)


def main():
    fc = load_forecasts(models=("baselines", "Ridge", "LGBM"))
    F, D = index_series(fc)
    ie, seq, paths, sig = [], [], [], []
    for c in CONDS:
        E = np.array(list(cum_errors(F, D, c).values()))
        dem = np.array([D[s + 1] + D[s + 2] for s in ORIGINS])
        ie.append(dict(cond=c, n=len(E), MAE_rel_2m=np.abs(E).mean() / dem.mean(), bias_rel_2m=E.mean() / dem.mean(),
                       sd_rel_2m=E.std(ddof=1) / dem.mean(), lag1_autocorr=float(pd.Series(E).autocorr(1)),
                       share_positive=float((E > 0).mean())))
        for z in Z_ALL:
            r = simulate(F, D, c, z)
            for lab in ("전체", "파업월제외"):
                seq.append(dict(cond=c, z=z, **metrics(r, lab)))
            if z == Z_MAIN:
                paths.append(r)
                s = r.assign(sigma_rel=r["sigma"] / (2 * D.mean()))
                sig.append(dict(cond=c, sigma_rel_min=s.sigma_rel.min(), sigma_rel_max=s.sigma_rel.max(),
                                sigma_rel_first=s.sigma_rel.iloc[0], safety_rel_mean=(Z_MAIN * s.sigma_rel).mean()))
    pd.DataFrame(ie).to_csv(os.path.join(RES, "inv_index_error.csv"), index=False)
    pd.DataFrame(seq).to_csv(os.path.join(RES, "inv_seq.csv"), index=False)
    pd.concat(paths).to_csv(os.path.join(RES, "inv_paths.csv"), index=False)
    pd.DataFrame(sig).to_csv(os.path.join(RES, "inv_sigma.csv"), index=False)
    lim = limits()
    lim.to_csv(os.path.join(RES, "inv_limits.csv"), index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(ie).round(4).to_string(index=False))
    sq = pd.DataFrame(seq)
    print(sq[sq.period == "전체"].round(4).to_string(index=False))
    print(sq[(sq.period == "파업월제외") & (sq.z == Z_MAIN)].round(4).to_string(index=False))
    print(pd.DataFrame(sig).round(4).to_string(index=False))
    print(lim.to_string(index=False))


if __name__ == "__main__":
    main()
