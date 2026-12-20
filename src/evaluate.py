"""
evaluate.py — 예측 성능 집계와 통계 판정(이동 블록 부트스트랩), 최종 피드백의 민감도 포함.

손실
- 시점별 손실 L(c,h,t) = (1/N) Σ_i |y_i,t+h − ŷ_i,t+h| / s_i   (s_i = 고정 MASE 척도, N = 평가 계열 수)
- MASE(c,h) = 시점 평균.  RMSSE = 계열별 sqrt(mean e² / 계절차분 MSE)의 계열 평균.
- 척도 조정 편향 = mean (y − ŷ)/s_i (양수 = 과소예측).  WAPE = Σ|e| / Σy (척도 무관 보조 지표).

주 비교(h=1, 사전 지정): C1 = L(Ridge,I0)−L(Ridge,I2), C2 = L(LGBM,I0)−L(LGBM,I2), C3 = C1−C2
- 양수 = I2(집계 추가)가 오차를 줄임. C3 양수 = Ridge의 정보 효과가 LightGBM보다 큼.
- 이동 블록 부트스트랩(블록 6, 반복 2,000, 시점 블록을 모든 조건에 공통 재표집),
  Bonferroni 보정 98.33% 백분위 신뢰구간. h=2와 보조 비교는 95%이며 탐색적 결과로 표기.
민감도(C1~C3 재산출)
- 블록 길이 3
- 파업 월: 예측 대상(정답) 월이 2026-07·08인 예측 제외(각 예측기간 41개 시점)        ← 최종 피드백 2
- 짧은 이력 4개 계열 제외(18개 계열로 평가, 학습·예측은 그대로)                        ← 최종 피드백 3
- 파업 월 + 짧은 이력 동시 제외
- WAPE 기준
- Ridge α 로그 격자 탐색(10^-2~10^4, 20점; 1단계 보고서에서 사전 선언)
- (자료 점검) 쏘나타 2개 계열 제외(20개 계열) — 보도자료와 IR 파일의 정의 차이(택시) 영향 확인 ← 최종 피드백 1
출력: results/eval_summary.csv, eval_contrasts.csv, eval_per_origin.csv, eval_series.csv, eval_short_share.csv
"""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, ORIGINS, STRIKE_TARGET_MONTHS, MIN_SCALE_DIFFS, SEED  # noqa: E402

B, BLOCK, BLOCK_SENS = 2000, 6, 3
ALPHA_PRIMARY = 0.05 / 3
ALPHA_SECONDARY = 0.05
MAIN = ["SNaive-I0", "ETS-I0", "Ridge-I0", "Ridge-I2", "LGBM-I0", "LGBM-I2"]
SONATA = ["Sonata-ICE", "Sonata-HEV"]


def load_forecasts(models=("baselines", "Ridge", "LGBM", "RidgeGrid")):
    fs = []
    for m in models:
        p = os.path.join(RES, f"fc_{m}.csv")
        if os.path.exists(p):
            fs.append(pd.read_csv(p, usecols=["model", "infoset", "h", "origin", "target", "series", "y", "yhat"]))
    fc = pd.concat(fs, ignore_index=True)
    fc["cond"] = fc["model"] + "-" + fc["infoset"]
    return fc


def mbb_indices(n, block, reps, seed):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]


def per_origin(fc, scale):
    fc = fc.copy()
    s = fc["series"].map(scale["mae"])
    fc["ae_s"] = (fc["y"] - fc["yhat"]).abs() / s
    fc["e_s"] = (fc["y"] - fc["yhat"]) / s
    fc["ae"] = (fc["y"] - fc["yhat"]).abs()
    g = fc.groupby(["cond", "h", "origin"])
    return pd.DataFrame({"L": g["ae_s"].mean(), "bias": g["e_s"].mean(), "sum_ae": g["ae"].sum(),
                         "sum_y": g["y"].sum(), "n": g.size()}).reset_index()


def summary_table(fc, po, scale, label):
    rows = []
    for (c, h), x in po.groupby(["cond", "h"]):
        f = fc[(fc.cond == c) & (fc.h == h)]
        e2 = ((f["y"] - f["yhat"]) ** 2).groupby(f["series"]).mean()
        rows.append(dict(set=label, cond=c, h=h, n_origins=len(x), n_series=f["series"].nunique(),
                         MASE=x["L"].mean(), MASE_median_origin=x["L"].median(),
                         RMSSE=np.sqrt(e2 / scale.loc[e2.index, "mse"]).mean(), scaled_bias=x["bias"].mean(),
                         WAPE=x["sum_ae"].sum() / x["sum_y"].sum()))
    return pd.DataFrame(rows)


def wide(po, h, col="L", exclude_targets=()):
    w = po[po.h == h].pivot(index="origin", columns="cond", values=col).sort_index()
    if exclude_targets:
        w = w.loc[[o for o in w.index if (pd.Period(o, "M") + h) not in exclude_targets]]
    return w


def ci(d, idx, alpha):
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def verdict(kind, a, b, lo, hi):
    """diff: L(a)−L(b) 양수면 b 우위. int: (a쌍 정보효과)−(b쌍 정보효과) 양수면 a 모델의 정보효과가 큼."""
    if kind == "diff":
        pos, neg = f"{b} 우위", f"{a} 우위"
    else:
        ma, mb = a[0].split("-")[0], b[0].split("-")[0]
        pos, neg = f"{ma} 정보효과가 더 큼", f"{mb} 정보효과가 더 큼"
    return pos if lo > 0 else (neg if hi < 0 else "판별 불가")


def contrast_rows(Lw, specs, idx, alpha, label, h, n_series, note=""):
    out = []
    for name, kind, a, b in specs:
        if kind == "diff":       # L(a) − L(b), 양수 = b가 우수
            d = (Lw[a] - Lw[b]).values
            base = Lw[a].values.mean()
        else:                    # 상호작용: (L(a0)−L(a2)) − (L(b0)−L(b2))
            (a0, a2), (b0, b2) = a, b
            d = ((Lw[a0] - Lw[a2]) - (Lw[b0] - Lw[b2])).values
            base = np.nan
        m, lo, hi = ci(d, idx, alpha)
        out.append(dict(set=label, h=h, comparison=name, mean_diff=m, ci_lo=lo, ci_hi=hi, ci_level=1 - alpha,
                        rel_pct=(m / base * 100 if np.isfinite(base) else np.nan),
                        share_origins_positive=float((d > 0).mean()), n_origins=len(d), n_series=n_series,
                        verdict=verdict(kind, a, b, lo, hi), note=note))
    return out


PRIMARY = [("C1 Ridge 정보효과 (I0−I2)", "diff", "Ridge-I0", "Ridge-I2"),
           ("C2 LGBM 정보효과 (I0−I2)", "diff", "LGBM-I0", "LGBM-I2"),
           ("C3 상호작용 (C1−C2)", "int", ("Ridge-I0", "Ridge-I2"), ("LGBM-I0", "LGBM-I2"))]
GRID = [("C1g RidgeGrid 정보효과 (I0−I2)", "diff", "RidgeGrid-I0", "RidgeGrid-I2"),
        ("C3g 상호작용 (C1g−C2)", "int", ("RidgeGrid-I0", "RidgeGrid-I2"), ("LGBM-I0", "LGBM-I2")),
        ("Ridge 탐색 방식 I0 (무작위−격자)", "diff", "Ridge-I0", "RidgeGrid-I0"),
        ("Ridge 탐색 방식 I2 (무작위−격자)", "diff", "Ridge-I2", "RidgeGrid-I2")]
SECONDARY = [("모델효과 I0 (Ridge−LGBM)", "diff", "Ridge-I0", "LGBM-I0"),
             ("모델효과 I2 (Ridge−LGBM)", "diff", "Ridge-I2", "LGBM-I2")] + \
            [(f"SNaive−{c}", "diff", "SNaive-I0", c) for c in MAIN[2:]] + \
            [(f"ETS−{c}", "diff", "ETS-I0", c) for c in MAIN[2:]] + \
            [("SNaive−ETS", "diff", "SNaive-I0", "ETS-I0")]


def wape_rows(po, h, idx, alpha, n_series):
    A, Y = wide(po, h, "sum_ae"), wide(po, h, "sum_y")
    n = len(A)
    full = np.arange(n)[None, :]

    def wape(cond, ix):
        return A[cond].values[ix].sum(axis=-1) / Y[cond].values[ix].sum(axis=-1)
    out = []
    for name, kind, a, b in PRIMARY:
        if kind == "diff":
            d_full = (wape(a, full) - wape(b, full))[0]
            boots = wape(a, idx) - wape(b, idx)
        else:
            (a0, a2), (b0, b2) = a, b
            d_full = ((wape(a0, full) - wape(a2, full)) - (wape(b0, full) - wape(b2, full)))[0]
            boots = (wape(a0, idx) - wape(a2, idx)) - (wape(b0, idx) - wape(b2, idx))
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
        out.append(dict(set="민감도:WAPE", h=h, comparison=name, mean_diff=float(d_full), ci_lo=float(lo),
                        ci_hi=float(hi), ci_level=1 - alpha, rel_pct=np.nan, share_origins_positive=np.nan,
                        n_origins=n, n_series=n_series, verdict=verdict(kind, a, b, lo, hi), note="WAPE 차이(비율)"))
    return out


def main():
    scale = pd.read_csv(os.path.join(RES, "mase_scales.csv"), index_col=0)
    fc = load_forecasts()
    allser = sorted(fc["series"].unique())
    short = sorted(scale.index[scale["n_diff"] < MIN_SCALE_DIFFS])
    print("짧은 이력 계열(계절 차분 < 12):", short, "| 조건별 예측 건수:", fc.groupby(["cond", "h"]).size().unique())
    sets = {"전체": allser, "짧은이력제외": [s for s in allser if s not in short],
            "쏘나타제외": [s for s in allser if s not in SONATA]}
    po = {k: per_origin(fc[fc.series.isin(v)], scale) for k, v in sets.items()}
    po["전체"].to_csv(os.path.join(RES, "eval_per_origin.csv"), index=False)
    summ = pd.concat([summary_table(fc[fc.series.isin(sets[k])], po[k], scale, k) for k in ("전체", "짧은이력제외")])
    summ.to_csv(os.path.join(RES, "eval_summary.csv"), index=False)

    # 계열별 MASE와 짧은 이력 계열의 기여 비중
    f = fc.copy()
    f["ae_s"] = (f["y"] - f["yhat"]).abs() / f["series"].map(scale["mae"])
    ser = f.groupby(["cond", "h", "series"])["ae_s"].mean().rename("MASE").reset_index()
    ser.to_csv(os.path.join(RES, "eval_series.csv"), index=False)
    share = (ser.assign(short=ser.series.isin(short)).groupby(["cond", "h"])
             .apply(lambda g: g.loc[g.short, "MASE"].sum() / g["MASE"].sum(), include_groups=False)
             .rename("short_share").reset_index())
    share.to_csv(os.path.join(RES, "eval_short_share.csv"), index=False)

    n = len(ORIGINS)
    idx6 = mbb_indices(n, BLOCK, B, SEED)
    idx3 = mbb_indices(n, BLOCK_SENS, B, SEED + 1)
    rows = []
    has_grid = "RidgeGrid-I0" in set(fc["cond"])
    for h in (1, 2):
        al = ALPHA_PRIMARY if h == 1 else ALPHA_SECONDARY
        Lw = wide(po["전체"], h)
        assert len(Lw) == n and not Lw[MAIN].isna().any().any()
        rows += contrast_rows(Lw, PRIMARY, idx6, al, "주 비교" if h == 1 else "보조(h=2)", h, 22)
        rows += contrast_rows(Lw, SECONDARY, idx6, ALPHA_SECONDARY, "보조", h, 22)
        rows += contrast_rows(Lw, PRIMARY, idx3, al, "민감도:블록3", h, 22)
        Lx = wide(po["전체"], h, exclude_targets=STRIKE_TARGET_MONTHS)
        idx_x = mbb_indices(len(Lx), BLOCK, B, SEED + 3)
        rows += contrast_rows(Lx, PRIMARY, idx_x, al, "민감도:파업월제외", h, 22, note=f"정답 월 2026-07·08 제외, n={len(Lx)}")
        Ls = wide(po["짧은이력제외"], h)
        rows += contrast_rows(Ls, PRIMARY, idx6, al, "민감도:짧은이력제외", h, 18, note="평가 18개 계열")
        rows += contrast_rows(Ls, SECONDARY[:2], idx6, ALPHA_SECONDARY, "민감도:짧은이력제외(보조)", h, 18)
        Lsx = wide(po["짧은이력제외"], h, exclude_targets=STRIKE_TARGET_MONTHS)
        rows += contrast_rows(Lsx, PRIMARY, idx_x, al, "민감도:파업월+짧은이력제외", h, 18, note=f"n={len(Lsx)}")
        rows += wape_rows(po["전체"], h, idx6, al, 22)
        if has_grid:
            rows += contrast_rows(Lw, GRID, idx6, al, "민감도:Ridge격자", h, 22)
        Lq = wide(po["쏘나타제외"], h)
        rows += contrast_rows(Lq, PRIMARY, idx6, al, "점검:쏘나타제외", h, 20, note="평가 20개 계열")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RES, "eval_contrasts.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(summ.round(4).to_string(index=False))
    print(res.drop(columns=["note"]).round(4).to_string(index=False))
    print(share[share.cond.isin(MAIN)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
