"""
date_table.py — 날짜표(최종 보고서 4장). 최종 피드백 반영: 「결정일·정답 확인일」 대신 정보 기준 월로 표기.

- 예측 시점 t = 입력에 쓰는 마지막 월. 값은 IR 연말 파일 값(시간 지표 통제)이며, t월 당시 공개 판본·공개일과의
  일치는 보장하지 않는다. 참고로 t월 국내 합계·차종별 실적은 익월 첫 영업일 보도자료로 처음 발표된다(press_check.py).
- 대표 시점: 첫 시점(2023-01), 재튜닝 시점(2024-01, 2025-01, 2026-01), 마지막 시점(2026-07).
- 파업 월 민감도: 예측 대상(정답) 월이 2026-07·08인 예측 제외 → 제외되는 예측 시점을 예측기간별로 표기.
- 재고 보조 분석의 결정월·오차 사용 범위도 함께 기록.
출력: results/date_table.csv, results/date_strike_exclusion.csv, results/date_inventory.csv
"""
import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RES, ORIGINS, RETUNE_ORIGINS, HORIZONS, DATA_START, STRIKE_TARGET_MONTHS, P,  # noqa: E402
                    load_panel, build_design, split_rows)

SHOW = [P("2023-01"), P("2024-01"), P("2025-01"), P("2026-01"), P("2026-07")]


def main():
    pnl, info = load_panel()
    sel = pd.read_csv(os.path.join(RES, "target_selection.csv"))
    tg = sel[sel.selected].series.tolist()
    rows, strike = [], []
    for h in HORIZONS:
        D = build_design(pnl, info, tg, h)
        for T in ORIGINS:
            full = split_rows(D, T, h, "train")
            r = max(x for x in RETUNE_ORIGINS if x <= T)
            tr, va = split_rows(D, r, h, "tune_tr"), split_rows(D, r, h, "tune_va")
            rec = dict(origin=str(T), h=h, info_cutoff=str(T), data_used=f"{DATA_START} ~ {T}",
                       train_targets=f"{full.target.min()} ~ {full.target.max()}",
                       train_months=full.target.nunique(), train_rows=len(full),
                       train_inputs=f"m-{h + 11} ~ m-{h}", tuned_at=str(r),
                       tune_train=f"~ {tr.target.max()} ({len(tr)}행)",
                       tune_val=f"{va.target.min()} ~ {va.target.max()} ({len(va)}행)",
                       pred_inputs=f"{T - 11} ~ {T}", target=str(T + h),
                       strike_target=(T + h) in STRIKE_TARGET_MONTHS,
                       strike_in_inputs=any(s <= T for s in STRIKE_TARGET_MONTHS))
            rows.append(rec)
            if rec["strike_target"]:
                strike.append(dict(h=h, origin=str(T), target=str(T + h)))
    dt = pd.DataFrame(rows)
    dt.to_csv(os.path.join(RES, "date_table.csv"), index=False)
    pd.DataFrame(strike).to_csv(os.path.join(RES, "date_strike_exclusion.csv"), index=False)
    inv = [dict(item="첫 재고 결정월 k", value="2024-03 (예측 시점 t = k−1 = 2024-02)"),
           dict(item="첫 결정의 오차 표본", value="예측 시점 2023-01~2023-12의 2개월 누적오차 12개(t−2 이하, 두 달 실적 확인분)"),
           dict(item="오차 표본 규칙", value="결정마다 직전 12개(이동 창). 결정월 k에는 예측 시점 ≤ k−3 중 최근 12개"),
           dict(item="마지막 결정월", value="2026-08 (예측 시점 2026-07)"),
           dict(item="성과 집계 기간", value="2024-05 ~ 2026-08 (28개월, 초기 2개월 제외)")]
    pd.DataFrame(inv).to_csv(os.path.join(RES, "date_inventory.csv"), index=False)
    pd.set_option("display.width", 250)
    print(dt[dt.origin.isin([str(s) for s in SHOW])].to_string(index=False))
    print("파업 월 민감도 제외 예측:", strike)
    print("시점 수(h별):", dt.groupby("h").size().to_dict(),
          "| 파업 제외 후:", (dt[~dt.strike_target].groupby("h").size()).to_dict())


if __name__ == "__main__":
    main()
