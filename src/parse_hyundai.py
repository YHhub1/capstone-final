"""
parse_hyundai.py
현대차 IR 'Unit Sales by Model' 엑셀(연도별 1개 파일)에서 국내(Domestic) 블록을 추출한다.

출력
- data/hmc_domestic_raw_long.csv : 연도·차급·원표기 모델명·월·값·셀유형(num/blank)
- results/qc_subtotal_check.csv  : 차급별 소계 정합(모델 행 합계 vs Sub-total), 블록 Total 정합

규칙
- 숫자 0은 IR 파일에서 '-' 서식으로 표시되는 값이다(openpyxl data_only 기준 숫자 0).
- 공백(None)은 소계 정합 검사에서 0으로 두었을 때 소계와 일치하면 '판매 0'으로 확정한다.
  (단, 출시 전 구간은 build_panel.py에서 구조적 결측으로 별도 처리한다.)
- 당해 연도의 미공개 월(예: 2026년 10~12월)은 공백이며 결측으로 둔다.
"""
import sys
import os
import glob
import openpyxl
import pandas as pd

MONTH_COLS = list(range(3, 15))  # D..O = Jan..Dec
CATS = {"PC", "RV", "CV"}


def _kind(v):
    if v is None:
        return "blank"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str) and v.strip() == "-":
        return "dash"
    if isinstance(v, str) and v.strip() == "":
        return "blank"
    return "text"


def parse_file(path):
    fname = os.path.basename(path)
    year = int(fname.split("_")[1])
    last_month = int(fname.split("_")[2].split(".")[0])  # 12 또는 9(2026)
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    start = next(i for i, r in enumerate(rows)
                 if isinstance(r[1], str) and r[1].strip() == "Domestic")
    end = next(i for i, r in enumerate(rows)
               if i > start and isinstance(r[1], str) and r[1].strip() == "Total")
    records, subtotals = [], []
    cat = None
    for r in rows[start + 1:end]:
        b = r[1].strip() if isinstance(r[1], str) else None
        c = r[2].strip() if isinstance(r[2], str) else None
        if b in CATS:
            cat = b
        if c is None:
            continue
        for j, col in enumerate(MONTH_COLS, start=1):
            v = r[col]
            k = _kind(v)
            if k == "text":
                raise ValueError(f"{fname}: unexpected text {v!r} at {c} m{j}")
            val = float(v) if k == "num" else (0.0 if k == "dash" else None)
            rec = dict(year=year, month=j, category=cat, raw_name=" ".join(c.split()),
                       value=val, kind=k, published=(j <= last_month))
            (subtotals if c == "Sub-total" else records).append(rec)
    total_row = rows[end]
    totals = [dict(year=year, month=j, value=(float(total_row[col]) if total_row[col] is not None else None))
              for j, col in enumerate(MONTH_COLS, start=1)]
    return records, subtotals, totals


def main(raw_dir, out_data, out_results):
    all_rec, checks = [], []
    for p in sorted(glob.glob(os.path.join(raw_dir, "hmc_*.xlsx"))):
        rec, sub, tot = parse_file(p)
        all_rec += rec
        df = pd.DataFrame(rec)
        sdf = pd.DataFrame(sub)
        for (y, m, cat), g in df.groupby(["year", "month", "category"]):
            if not g["published"].iloc[0]:
                continue
            st = sdf[(sdf.year == y) & (sdf.month == m) & (sdf.category == cat)]["value"]
            st = st.iloc[0] if len(st) else None
            s_blank0 = g["value"].fillna(0).sum()
            n_blank = int((g["kind"] == "blank").sum())
            checks.append(dict(year=y, month=m, level=cat, model_sum=s_blank0, reported=st,
                               n_blank_cells=n_blank, match=(st is not None and abs(s_blank0 - st) < 0.5)))
        for t in tot:
            m = t["month"]
            st_sum = sdf[(sdf.year == rec[0]["year"]) & (sdf.month == m)]["value"]
            if t["value"] is None:
                continue
            checks.append(dict(year=rec[0]["year"], month=m, level="TOTAL",
                               model_sum=st_sum.fillna(0).sum(), reported=t["value"],
                               n_blank_cells=int(st_sum.isna().sum()),
                               match=abs(st_sum.fillna(0).sum() - t["value"]) < 0.5))
    long = pd.DataFrame(all_rec)
    long.to_csv(os.path.join(out_data, "hmc_domestic_raw_long.csv"), index=False)
    chk = pd.DataFrame(checks)
    chk.to_csv(os.path.join(out_results, "qc_subtotal_check.csv"), index=False)
    print("records", len(long), "| subtotal checks", len(chk), "| mismatches", int((~chk["match"]).sum()))
    print(chk.groupby("level")["match"].agg(["size", "sum"]))
    if (~chk["match"]).any():
        print(chk[~chk["match"]].to_string())


if __name__ == "__main__":
    base = sys.argv[1]
    res = os.path.join(base, "results")
    for d in (os.path.join(base, "data"), res):
        os.makedirs(d, exist_ok=True)
    main(os.path.join(base, "raw", "hyundai"), os.path.join(base, "data"), res)
