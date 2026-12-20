"""
run_models.py — 공변량 모델(Ridge, LightGBM) × 정보집합(I0, I2) × 예측기간(h=1·2), 43개 예측 시점.

사용: python src/run_models.py <Ridge|LGBM>       주 분석(무작위 탐색 20회)
      python src/run_models.py RidgeGrid            민감도: Ridge α 로그 격자 20점(10^-2 ~ 10^4), 1단계 보고서에서 사전 선언

튜닝(동일 예산)
- 재튜닝 시점 T_r ∈ {2023-01, 2024-01, 2025-01, 2026-01}마다 조합(모델 × 정보집합 × 예측기간)별 후보 20개 평가.
- 학습 = 정답 월 ≤ T_r−12, 검증 = 정답 월 T_r−11 ~ T_r(12개월). 선택 기준 = 검증 MASE(원 단위 절대오차 / 고정 척도).
- LightGBM은 검증 MSE 기준 조기 종료로 반복 수를 함께 정하고, 재적합 시 그 반복 수로 고정.
- 탐색 후보 20개는 모델별로 1회 추출해 정보집합·예측기간·재튜닝 시점에 공통 적용(공통 난수).
재적합·예측
- 예측 시점 T(2023-01~2026-07)마다 정답 월 ≤ T인 전 표본으로 재적합하고, t = T 행으로 예측(입력 참조 월 ≤ T).
- 예측 비율 × 입력 창 평균 = 판매량 예측, 0 미만 절단.
누출 감사: 시점마다 학습 정답 월의 최댓값과 예측 입력의 최종 참조 월이 T 이하인지 기록.
출력: results/fc_<model>.csv, tuning_<model>.csv, selected_<model>.csv, audit_<model>.csv
"""
import sys
import os
import time
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (load_panel, build_design, feature_cols, split_rows, ORIGINS, RETUNE_ORIGINS,  # noqa: E402
                    HORIZONS, N_TRIALS, SEED, RES)
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402


# ------------------------------------------------------------------ 모델 정의
class RidgeModel:
    name, iterative = "Ridge", False

    @staticmethod
    def sample(rng):
        return {"alpha": float(10 ** rng.uniform(-3, 3))}

    def __init__(self, p, seed=SEED):
        self.p = p

    def fit(self, X, y, Xva=None, yva=None, n_iter=None):
        self.sc = StandardScaler().fit(X)
        self.m = Ridge(alpha=self.p["alpha"]).fit(self.sc.transform(X), y)
        return None

    def predict(self, X):
        return self.m.predict(self.sc.transform(X))


class LGBMModel:
    name, iterative = "LGBM", True
    MAX_ITER, PATIENCE = 2000, 100

    @staticmethod
    def sample(rng):
        return {"num_leaves": int(rng.choice([7, 15, 31, 63])),
                "learning_rate": float(10 ** rng.uniform(-2, -1)),
                "min_child_samples": int(rng.choice([5, 10, 20, 40])),
                "subsample": float(rng.uniform(0.6, 1.0)),
                "colsample_bytree": float(rng.uniform(0.5, 1.0)),
                "reg_lambda": float(10 ** rng.uniform(-3, 1))}

    def __init__(self, p, seed=SEED):
        self.p, self.seed = p, seed

    def _make(self, n):
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="regression", n_estimators=n, subsample_freq=1,
                                 random_state=self.seed, n_jobs=2, deterministic=True,
                                 force_row_wise=True, verbose=-1, **self.p)

    def fit(self, X, y, Xva=None, yva=None, n_iter=None):
        import lightgbm as lgb
        if n_iter is None:   # 튜닝: 검증 MSE 조기 종료
            self.m = self._make(self.MAX_ITER)
            self.m.fit(X, y, eval_set=[(Xva, yva)], eval_metric="l2",
                       callbacks=[lgb.early_stopping(self.PATIENCE, verbose=False)])
            return int(self.m.best_iteration_ or self.MAX_ITER)
        self.m = self._make(int(n_iter))
        self.m.fit(X, y)
        return int(n_iter)

    def predict(self, X):
        return self.m.predict(X)


MODELS = {"Ridge": (RidgeModel, 1), "LGBM": (LGBMModel, 2)}   # 숫자 = 후보 추출 난수 구분값
GRID_ALPHAS = np.logspace(-2, 4, N_TRIALS)                     # 민감도: Ridge α 로그 격자 20점(같은 예산)


# ------------------------------------------------------------------ 평가 보조
def mase_rows(rows, pred_ratio, scale):
    yhat = np.clip(pred_ratio * rows["scale_in"].values, 0, None)
    return float(np.mean(np.abs(rows["y"].values - yhat) / scale.loc[rows["series"]].values))


def run(model_name, infosets, horizons=HORIZONS):
    grid = model_name == "RidgeGrid"
    Model, mid = MODELS["Ridge" if grid else model_name]
    pnl, info = load_panel()
    targets = pd.read_csv(os.path.join(RES, "target_selection.csv"))
    targets = targets[targets.selected].series.tolist()
    scale = pd.read_csv(os.path.join(RES, "mase_scales.csv"), index_col=0)["mae"]
    if grid:
        cands = [{"alpha": float(a)} for a in GRID_ALPHAS]      # 격자 후보 20개
    else:
        rng = np.random.default_rng([SEED, mid])
        cands = [Model.sample(rng) for _ in range(N_TRIALS)]   # 공통 후보 20개
    fc, tun, sel, aud = [], [], [], []
    t_start = time.time()
    for h in horizons:
        D = build_design(pnl, info, targets, h)
        for iset in infosets:
            cols = feature_cols(D, iset)
            for r_i, Tr in enumerate(RETUNE_ORIGINS):
                t0 = time.time()
                tr, va = split_rows(D, Tr, h, "tune_tr"), split_rows(D, Tr, h, "tune_va")
                assert tr["target"].max() <= Tr - 12 and va["target"].max() <= Tr
                best = None
                for k, p in enumerate(cands):
                    m = Model(p)
                    it = m.fit(tr[cols].values, tr["y_ratio"].values, va[cols].values, va["y_ratio"].values)
                    sc = mase_rows(va, m.predict(va[cols].values), scale)
                    tun.append(dict(model=model_name, infoset=iset, h=h, retune=str(Tr), trial=k,
                                    params=json.dumps(p), n_iter=it, val_mase=sc))
                    if best is None or sc < best[0]:
                        best = (sc, p, it, k)
                t_tune = time.time() - t0
                sel.append(dict(model=model_name, infoset=iset, h=h, retune=str(Tr), trial=best[3],
                                params=json.dumps(best[1]), n_iter=best[2], val_mase=best[0],
                                n_tune_train=len(tr), n_val=len(va), tune_sec=round(t_tune, 2)))
                nxt = RETUNE_ORIGINS[r_i + 1] if r_i + 1 < len(RETUNE_ORIGINS) else None
                for T in [o for o in ORIGINS if o >= Tr and (nxt is None or o < nxt)]:
                    trn, prd = split_rows(D, T, h, "train"), split_rows(D, T, h, "pred")
                    # 누출 감사: 학습 정답 월 ≤ T, 예측 입력 참조 월 = T
                    aud.append(dict(model=model_name, infoset=iset, h=h, origin=str(T), n_train=len(trn),
                                    max_train_target=str(trn["target"].max()),
                                    pred_ref_max=str(prd["ref_max"].max()), n_pred=len(prd),
                                    violation=bool(trn["target"].max() > T or prd["ref_max"].max() > T)))
                    m = Model(best[1])
                    m.fit(trn[cols].values, trn["y_ratio"].values, n_iter=best[2] if Model.iterative else None)
                    yhat = np.clip(m.predict(prd[cols].values) * prd["scale_in"].values, 0, None)
                    for (_, r), yh in zip(prd.iterrows(), yhat):
                        fc.append(dict(model=model_name, infoset=iset, h=h, origin=str(T), target=str(r["target"]),
                                       series=r["series"], y=r["y"], yhat=float(yh)))
                print(f"{model_name} {iset} h={h} retune {Tr}: best trial {best[3]} val_mase={best[0]:.4f} "
                      f"iter={best[2]} ({time.time()-t_start:.0f}s)", flush=True)
    sfx = model_name
    pd.DataFrame(fc).to_csv(os.path.join(RES, f"fc_{sfx}.csv"), index=False)
    pd.DataFrame(tun).to_csv(os.path.join(RES, f"tuning_{sfx}.csv"), index=False)
    pd.DataFrame(sel).to_csv(os.path.join(RES, f"selected_{sfx}.csv"), index=False)
    a = pd.DataFrame(aud)
    a.to_csv(os.path.join(RES, f"audit_{sfx}.csv"), index=False)
    print(f"done {model_name}: forecasts={len(fc)} audit_violations={int(a.violation.sum())} "
          f"elapsed={time.time()-t_start:.0f}s")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in (*MODELS, "RidgeGrid"):
        raise SystemExit("사용법: python src/run_models.py <Ridge|LGBM|RidgeGrid>")
    run(sys.argv[1], ["I0", "I2"], HORIZONS)
