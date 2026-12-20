"""
run.py: 최종 보고서 분석 실행기. 이 파일이 있는 폴더에서 실행한다.

  python run.py

src/의 스크립트를 순서대로 실행해 data/(정제 자료)와 results/(결과·그림)를 만든다.
2코어 CPU 기준 약 4분(ETS 약 2분, LightGBM 약 1분).
"""
import os
import sys
import time
import subprocess
import importlib.util

BASE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("엑셀 국내 블록 추출, 소계 정합 점검", "parse_hyundai.py", "."),
    ("원표기 -> 계열 매핑, 월별 패널", "build_panel.py", "."),
    ("평가 대상 22개 계열, MASE 척도 확정", "common.py"),
    ("기술통계 E1~E8", "eda.py"),
    ("기술통계 그림 S1~S3", "plots_eda.py"),
    ("자료 시점 점검(보도자료 첫 발표치 대조)", "press_check.py"),
    ("날짜표", "date_table.py"),
    ("기준선 SNaive, ETS (43개 시점)", "run_baselines.py"),
    ("Ridge 튜닝, 예측, 누출 감사", "run_models.py", "Ridge"),
    ("LightGBM 튜닝, 예측, 누출 감사", "run_models.py", "LGBM"),
    ("민감도: Ridge 로그 격자 탐색", "run_models.py", "RidgeGrid"),
    ("성능 집계, C1~C3 판정, 민감도", "evaluate.py"),
    ("W0 재고 보조 분석(순차 운영 실험)", "inventory.py"),
    ("결과 그림 R1~R3", "plots_results.py"),
]
PACKAGES = ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "statsmodels", "matplotlib", "openpyxl"]


def main():
    if sys.version_info < (3, 11):
        sys.exit(f"[중단] Python 3.11 이상이 필요합니다. 현재 {sys.version.split()[0]}")
    missing = [m for m in PACKAGES if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit(f"[중단] 설치되지 않은 패키지: {', '.join(missing)}\n"
                 f"        가상환경을 켠 상태에서 pip install -r requirements.txt 를 실행하세요.")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    t_all = time.time()
    for k, (label, script, *args) in enumerate(STEPS, 1):
        print(f"\n[{k}/{len(STEPS)}] {label}  (src/{script} {' '.join(args)})", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(BASE, "src", script), *args],
                           cwd=BASE, env=env)
        if r.returncode != 0:
            sys.exit(f"[오류] src/{script} 실행 실패(종료 코드 {r.returncode}). 바로 위 메시지를 확인하세요.")
        print(f"  완료 {time.time() - t0:.0f}초", flush=True)
    print(f"\n완료: 총 {time.time() - t_all:.0f}초. 결과는 data/, results/ 폴더에 있습니다.")


if __name__ == "__main__":
    main()
