"""
run_baselines.py — 기준선 SNaive, ETS 예측(43개 예측 시점 2023-01~2026-07 × h=1·2 × 22개 대상 계열).

- SNaive: ŷ(t+h) = y(t+h-12)
- ETS   : 계열별 statsmodels ETSModel, 가법 오차. 후보 = 추세{없음, 가법, 감쇠 가법} × 계절{없음, 가법(관측 24개월 이상일 때)}
          AICc 최소 모형 자동 선택(튜닝 예산 대상 아님). 학습 구간 = 첫 판매월(또는 2016-01) ~ 예측 시점 t.
- 모든 예측값은 0 미만이면 0으로 절단(판매량 비음수, 전 모델 공통 규칙).
출력: results/fc_baselines.csv
"""
import sys
import os
import time
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (load_panel, ORIGINS, HORIZONS, RES)  # noqa: E402
from statsmodels.tsa.exponential_smoothing.ets import ETSModel  # noqa: E402

warnings.filterwarnings("ignore")

ETS_CANDIDATES = [(None, False), ("add", False), ("add", True)]  # (trend, damped)


def ets_forecast(y, steps=2):
    y = y.dropna().astype(float)
    best = None
    seasonal_opts = [None, "add"] if len(y) >= 24 else [None]
    for trend, damped in ETS_CANDIDATES:
        for seas in seasonal_opts:
            try:
                mod = ETSModel(y.values, error="add", trend=trend, damped_trend=damped,
                               seasonal=seas, seasonal_periods=12 if seas else None)
                res = mod.fit(disp=False, maxiter=2000)
                aicc = res.aicc
                if not np.isfinite(aicc):
                    continue
                if best is None or aicc < best[0]:
                    best = (aicc, res, f"A,{'N' if trend is None else ('Ad' if damped else 'A')},{'N' if seas is None else 'A'}")
            except Exception:
                continue
    if best is None:
        return np.repeat(y.iloc[-1], steps), "fallback_naive"
    return best[1].forecast(steps), best[2]


def main():
    pnl, _ = load_panel()
    targets = pd.read_csv(os.path.join(RES, "target_selection.csv"))
    targets = targets[targets.selected].series.tolist()
    rows = []
    t0 = time.time()
    for T in ORIGINS:
        for s in targets:
            hist = pnl.loc[:T, s]
            fc, spec = ets_forecast(hist, steps=max(HORIZONS))
            for h in HORIZONS:
                tgt = T + h
                y = pnl.loc[tgt, s]
                rows.append(dict(model="SNaive", infoset="I0", h=h, origin=str(T), target=str(tgt), series=s,
                                 y=y, yhat=max(float(pnl.loc[tgt - 12, s]), 0.0), spec="seasonal_naive"))
                rows.append(dict(model="ETS", infoset="I0", h=h, origin=str(T), target=str(tgt), series=s,
                                 y=y, yhat=max(float(fc[h - 1]), 0.0), spec=spec))
        print(f"origin {T} done ({time.time()-t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "fc_baselines.csv"), index=False)
    print("rows", len(out), "elapsed", round(time.time() - t0, 1), "s")
    print(out[out.model == "ETS"].spec.value_counts())


if __name__ == "__main__":
    main()
