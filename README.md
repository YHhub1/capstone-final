# 최종 보고서 코드·데이터 — 재현용

정요한, 산업공학종합설계(지도교수 이우기)
「자동차 차종별 판매 예측에서 공개 집계정보의 추가 효과와 모델 변경 효과 비교」 최종 보고서의 모든 수치·표·그림을 만드는 코드와 데이터.

## 0. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 범위 | 데이터 정제, 자료 시점 점검, 날짜표, 43개 예측 시점 실행, C1~C3 판정, 민감도, W0 재고 보조 분석 |
| 데이터 | 현대차 IR 「Unit Sales by Model」 엑셀 11개(raw/hyundai/, 포함) |
| 실행 | `python run.py` 한 줄(2코어 CPU 약 4분) |
| 결과 | `data/` 정제 자료, `results/` 결과 표·그림(압축본에 실행 결과 포함) |
| 필요 환경 | Python 3.11 이상(검증 3.13), 일반 노트북 CPU(GPU 불필요) |

```
capstone_final/
├── README.md           이 문서
├── run.py              실행기(스크립트를 순서대로 실행)
├── requirements.txt    필요 패키지와 버전
├── raw/hyundai/        원자료 엑셀 11개 (hmc_2016_12.xlsx ~ hmc_2025_12.xlsx, hmc_2026_09.xlsx)
├── src/                분석 스크립트 12개
├── data/               정제 자료(실행 시 생성)
└── results/            결과 표·그림(실행 시 생성)
```

## 1. 설치(처음 한 번만)

**Windows (PowerShell)**
```powershell
cd C:\capstone_final
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
- `스크립트를 실행할 수 없으므로` 오류가 나면 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 실행 후 다시 활성화

**Mac (터미널)**
```bash
cd ~/capstone_final
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
brew install libomp        # LightGBM용
```

**Google Colab(설치 없이)**
```python
!unzip -q capstone_final.zip
%cd capstone_final
!pip install -q -r requirements.txt
!apt-get -qq install fonts-nanum > /dev/null   # 그림 한글 글꼴
!python run.py
```

## 2. 실행

```bash
python run.py
```

| 순서 | 명령 | 하는 일 | 시간(2코어) |
|---|---|---|---|
| 1 | `python src/parse_hyundai.py .` | 엑셀 11개에서 국내 블록 추출, 소계 정합 점검 | 9초 |
| 2 | `python src/build_panel.py .` | 원표기 84개 → 39개 계열, 월별 패널 | 1초 |
| 3 | `python src/common.py` | 2023-01 공시 자료만으로 평가 대상 22개 계열, MASE 척도 확정 | 1초 |
| 4 | `python src/eda.py` | 기술통계 E1~E8(1단계 보고서 3장) | 1초 |
| 5 | `python src/plots_eda.py` | 기술통계 그림 S1~S3 | 2초 |
| 6 | `python src/press_check.py` | 자료 시점 점검: 보도자료 첫 발표치 vs IR 파일 | 1초 |
| 7 | `python src/date_table.py` | 날짜표, 파업 월 제외 대상, 재고 결정 일정 | 3초 |
| 8 | `python src/run_baselines.py` | 기준선 SNaive, ETS(43개 시점) | 2분 |
| 9 | `python src/run_models.py Ridge` | Ridge 튜닝(무작위 20회 × 재튜닝 4회) → 예측 → 누출 감사 | 5초 |
| 10 | `python src/run_models.py LGBM` | LightGBM 튜닝 → 예측 → 누출 감사 | 1분 |
| 11 | `python src/run_models.py RidgeGrid` | 민감도: Ridge α 로그 격자 20점 | 5초 |
| 12 | `python src/evaluate.py` | 성능표, C1~C3 블록 부트스트랩 판정, 민감도 | 3초 |
| 13 | `python src/inventory.py` | W0 순차 운영 실험(z 사전 지정) | 2초 |
| 14 | `python src/plots_results.py` | 결과 그림 R1~R3 | 3초 |

- 난수 시드 고정(2026). 같은 환경에서 여러 번 실행해도 결과가 같음(`tune_sec` 실행 시간 열만 다름)
- ETS(statsmodels)는 수치 최적화 특성상 CPU·라이브러리 빌드가 다르면 일부 예측이 달라질 수 있음(평균 MASE 차이 약 0.006 이하 확인). Ridge·LightGBM은 환경이 달라도 동일함을 확인

## 3. 보고서 항목과 결과 파일

| 보고서 | 내용 | 결과 파일(results/) | 스크립트 |
|---|---|---|---|
| 3장 | 보도자료 대조(24개월, 차종 215건, 동력원 5건) | `press_check.csv`, `press_check_powertrain.csv` | press_check.py |
| 3장 | 소계 정합, 계열 매핑 | `qc_subtotal_check.csv`, `data/series_map.csv` | parse_hyundai.py, build_panel.py |
| 4장 | 날짜표, 파업 월 제외 예측, 재고 일정 | `date_table.csv`, `date_strike_exclusion.csv`, `date_inventory.csv` | date_table.py |
| 5장 | 성능표(MASE·WAPE·편향·RMSSE) | `eval_summary.csv`, `eval_series.csv` | evaluate.py |
| 5장 | C1~C3, 모델 효과, 기준선 비교 | `eval_contrasts.csv`(set = 주 비교, 보조, 보조(h=2)) | evaluate.py |
| 5장, 그림 1 | 시점별 정보 효과 | `eval_per_origin.csv`, `figures/r1_info_effect_by_origin.png` | evaluate.py, plots_results.py |
| 6장, 그림 2 | 민감도(파업 월, 짧은 이력, 블록 3, WAPE, Ridge 격자, 쏘나타 제외) | `eval_contrasts.csv`(set = 민감도:*, 점검:*), `eval_short_share.csv`, `selected_RidgeGrid.csv`, `figures/r2_contrasts_sensitivity.png` | evaluate.py, run_models.py |
| 7장, 그림 3 | W0 순차 운영 실험, 99% 한계 계산 | `inv_seq.csv`, `inv_index_error.csv`, `inv_sigma.csv`, `inv_limits.csv`, `inv_paths.csv`, `figures/r3_inventory_sequential.png` | inventory.py |
| 부록 | 튜닝 기록·선택값·누출 감사 | `tuning_*.csv`, `selected_*.csv`, `audit_*.csv` | run_models.py |
| 참고 | 기술통계(1단계 보고서 3장) | `eda_*.csv`, `figures/s1~s3` | eda.py, plots_eda.py |

## 4. 주요 설정값(결과 산출 전 확정)

| 항목 | 값 | 위치 |
|---|---|---|
| 자료 | 2016-01 ~ 2026-09, 네임플레이트 × 동력원 39개 계열 | build_panel.py |
| 평가 대상 | 2021-12 이전 첫 판매 + 2022-02~2023-01 월평균 300대 이상 → 22개 계열 | common.py `select_targets()` |
| 예측 시점 | 2023-01 ~ 2026-07(43개), h = 1·2 직접 예측 | common.py |
| 예측 시점의 의미 | t월까지의 값만 입력에 사용(값은 IR 연말 파일, 당시 공개 판본 아님) | common.py |
| 입력 I0 / I2 | 자기 계열 시차 1~12 + 정답 월 + 계열 구분 / I0 + 현대차 국내 PC·RV·EV·HEV 합계 시차 1·2·3·12(자기 계열이 속한 집계에서만 자기 계열 차감) | common.py `build_design()` |
| 튜닝 | 매년 1월 재튜닝, 후보 20개(모델별 공통 난수), 검증 = 최근 12개월, 기준 = 검증 MASE | run_models.py |
| Ridge | 표준화 후 Ridge, α ~ log-uniform[10⁻³, 10³] (민감도: 로그 격자 10⁻²~10⁴, 20점) | run_models.py |
| LightGBM | num_leaves {7,15,31,63}, learning_rate log-U[0.01,0.1], min_child_samples {5,10,20,40}, subsample U[0.6,1], colsample_bytree U[0.5,1], reg_lambda log-U[10⁻³,10], 조기 종료(최대 2,000, 인내 100) | run_models.py |
| 판정 | 이동 블록 부트스트랩(블록 6, 2,000회), C1~C3 Bonferroni 98.33%, 그 외 95% | evaluate.py |
| 파업 월 민감도 | 예측 대상(정답) 월 2026-07·08인 예측 제외 | common.py `STRIKE_TARGET_MONTHS` |
| 짧은 이력 민감도 | MASE 척도 계절 차분 12개 미만 4개 계열을 평가에서 제외 | common.py `MIN_SCALE_DIFFS` |
| 재고(W0) | 기준재고 정책, 리드타임 1개월, σ = 최근 12개 완전 관측 2개월 누적오차, z 사전 지정(주 2.33) | inventory.py |

## 5. 출처와 재현 확인
- 데이터: 현대자동차 IR(Sales Results > Sales Data) 「Unit Sales by Model」 엑셀 11개(공개 자료). 보도자료·기사 수치는 자료 시점 점검(press_check.py)에만 사용. 기업 내부 자료와 기아 자료는 사용하지 않음
- 코드: 본 연구용 Python 스크립트 12개와 실행기. 작성 과정에서 AI 코딩 도구(Claude)를 활용함. 모델은 공개 라이브러리 사용(scikit-learn 1.9.1, lightgbm 4.7.0, statsmodels 0.15.0), 외부 연구 코드 재사용 없음
- 재현 확인: 빈 폴더에 풀어 `python run.py`를 실행한 결과가 보고서의 수치·표·그림과 일치함을 확인함(실행 시간 기록 열 제외)
