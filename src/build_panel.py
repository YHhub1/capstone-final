"""
build_panel.py
원표기 모델명 → 계열(네임플레이트 × 동력원) 매핑, 월별 국내 판매 패널 생성.

계열 규칙(3차 개선안 3장, 분석 전 확정)
- 계열 단위: 네임플레이트 × 동력원(ICE / HEV / EV)
- 세대코드 합산(예: Avante AD + CN7 + CN8 = Avante-ICE), 명칭 변경 합산(EQ900 → G90, Equus(VI) → G90)
- 소량 변형 합산: N·S/B·Coupe는 모 계열, PHEV는 HEV, FCEV(NEXO, Tucson LMFC)는 EV
- 상용(CV: LCV·HCV) 제외. 제네시스는 IR 분류대로 현대차 PC·RV 블록에 포함
- 출시 전 구간: 구조적 결측(NaN). 출시(첫 판매월) 이후의 0은 실제 판매 0

출력
- data/series_map.csv   : 원표기 → 계열 매핑표
- data/panel_domestic.csv : 월(YYYY-MM) × 계열 판매량(출시 전 NaN)
- data/series_info.csv  : 계열별 차급(PC/RV), 동력원, 첫 판매월, 마지막 판매월
"""
import sys
import os
import pandas as pd

# 원표기(공백 정규화 후) → (네임플레이트, 동력원). CV는 별도 제외.
MAP = {
    # ---------------- PC ----------------
    "Accent (RB)": ("Accent", "ICE"),
    "Aslan": ("Aslan", "ICE"),
    "Avante (AD)": ("Avante", "ICE"), "Avante (CN7)": ("Avante", "ICE"),
    "Avante (CN7 N)": ("Avante", "ICE"), "Avante (CN8)": ("Avante", "ICE"),
    "Avante (CN7 HEV)": ("Avante", "HEV"), "Avante (CN8 HEV)": ("Avante", "HEV"),
    "Coupe (BK)": ("GenesisCoupe", "ICE"),
    "EQ900": ("G90", "ICE"), "Equus (VI)": ("G90", "ICE"), "G90": ("G90", "ICE"),
    "G90 (HI)": ("G90", "ICE"), "G90 (RS4)": ("G90", "ICE"),
    "G70": ("G70", "ICE"), "G70 (IK)": ("G70", "ICE"), "G70 S/B (IK S/B)": ("G70", "ICE"),
    "G80": ("G80", "ICE"), "G80 (RG3)": ("G80", "ICE"), "G80 (RG3 EV)": ("G80", "EV"),
    "Grandeur (HG)": ("Grandeur", "ICE"), "Grandeur (IG)": ("Grandeur", "ICE"),
    "Grandeur (GN7)": ("Grandeur", "ICE"),
    "Grandeur (HEV)": ("Grandeur", "HEV"), "Grandeur (IG HEV)": ("Grandeur", "HEV"),
    "Grandeur (GN7 HEV)": ("Grandeur", "HEV"),
    "IONIQ (AE HEV)": ("IONIQ", "HEV"), "IONIQ (AE PHEV)": ("IONIQ", "HEV"),
    "IONIQ (AE EV)": ("IONIQ", "EV"),
    "IONIQ 6 (CE)": ("IONIQ6", "EV"), "IONIQ 6 N (CE N)": ("IONIQ6", "EV"),
    "Sonata (YF)": ("Sonata", "ICE"), "Sonata (LF)": ("Sonata", "ICE"), "Sonata (DN8)": ("Sonata", "ICE"),
    "Sonata (HEV)": ("Sonata", "HEV"), "Sonata (PHEV)": ("Sonata", "HEV"),
    "Sonata (DN8 HEV)": ("Sonata", "HEV"),
    "Veloster (FS)": ("Veloster", "ICE"), "Veloster (JS)": ("Veloster", "ICE"),
    "Veloster (JS N)": ("Veloster", "ICE"),
    "i30 (GD)": ("i30", "ICE"), "i30 (PD)": ("i30", "ICE"),
    "i40 (VF)": ("i40", "ICE"),
    # ---------------- RV ----------------
    "Casper (AX)": ("Casper", "ICE"), "Casper (AX EV)": ("Casper", "EV"),
    "GV60 (JW)": ("GV60", "EV"), "GV60 (JW EV)": ("GV60", "EV"),
    "GV70 (JK)": ("GV70", "ICE"), "GV70 (JK EV)": ("GV70", "EV"),
    "GV80 (JX)": ("GV80", "ICE"), "GV80 Coupe (JX Coupe)": ("GV80", "ICE"),
    "IONIQ 5 (NE)": ("IONIQ5", "EV"), "IONIQ 5 N (NE N)": ("IONIQ5", "EV"),
    "IONIQ 9 (ME EV)": ("IONIQ9", "EV"),
    "Kona": ("Kona", "ICE"), "Kona (OS)": ("Kona", "ICE"), "Kona (OS N)": ("Kona", "ICE"),
    "Kona (SX2)": ("Kona", "ICE"),
    "Kona (HEV)": ("Kona", "HEV"), "Kona (OS HEV)": ("Kona", "HEV"), "Kona (SX2 HEV)": ("Kona", "HEV"),
    "Kona (EV)": ("Kona", "EV"), "Kona (OS EV)": ("Kona", "EV"), "Kona (SX2 EV)": ("Kona", "EV"),
    "NEXO(FE)": ("NEXO", "EV"), "NEXO (FE)": ("NEXO", "EV"), "NEXO (NH2)": ("NEXO", "EV"),
    "Palisade (LX2)": ("Palisade", "ICE"), "Palisade (LX3)": ("Palisade", "ICE"),
    "Palisade (LX3 HEV)": ("Palisade", "HEV"),
    "Santa-Fe (DM)": ("SantaFe", "ICE"), "Santa-Fe (Long)": ("SantaFe", "ICE"),
    "Santa-Fe (NC)": ("SantaFe", "ICE"), "Santa-Fe (TM)": ("SantaFe", "ICE"),
    "Santa-Fe (MX5)": ("SantaFe", "ICE"),
    "Santa-Fe (TM HEV)": ("SantaFe", "HEV"), "Santa-Fe (MX5 HEV)": ("SantaFe", "HEV"),
    "SantaFe PHEV (MX5 PHEV)": ("SantaFe", "HEV"),
    "Tucson (TL)": ("Tucson", "ICE"), "Tucson (NX4)": ("Tucson", "ICE"),
    "Tucson (NX4 HEV)": ("Tucson", "HEV"), "Tucson (LMFC)": ("Tucson", "EV"),
    "Venue": ("Venue", "ICE"), "Venue (QX)": ("Venue", "ICE"),
}
CV_NAMES = {"LCV", "HCV"}


def main(base):
    long = pd.read_csv(os.path.join(base, "data", "hmc_domestic_raw_long.csv"))
    long = long[long["published"]].copy()
    names = set(long["raw_name"]) - CV_NAMES
    unmapped = sorted(names - set(MAP))
    if unmapped:
        raise SystemExit(f"unmapped raw names: {unmapped}")
    long = long[~long["raw_name"].isin(CV_NAMES)].copy()
    long["nameplate"] = long["raw_name"].map(lambda n: MAP[n][0])
    long["powertrain"] = long["raw_name"].map(lambda n: MAP[n][1])
    long["series"] = long["nameplate"] + "-" + long["powertrain"]
    long["value"] = long["value"].fillna(0.0)  # 공백 = 0 (소계 정합 515/516 일치로 확정)
    long["ym"] = pd.PeriodIndex.from_fields(year=long["year"], month=long["month"], freq="M")

    # 계열의 차급은 원표기 행의 IR 차급(PC/RV)에서 가져온다(계열 내 차급 일관성 검사).
    cat = long.groupby("series")["category"].agg(lambda s: sorted(set(s)))
    bad = cat[cat.map(len) > 1]
    if len(bad):
        raise SystemExit(f"series with mixed category: {bad.to_dict()}")

    smap = (long[["raw_name", "category", "nameplate", "powertrain", "series"]]
            .drop_duplicates().sort_values(["series", "raw_name"]))
    smap.to_csv(os.path.join(base, "data", "series_map.csv"), index=False)

    panel = long.groupby(["ym", "series"])["value"].sum().unstack("series").sort_index()
    full_idx = pd.period_range("2016-01", "2026-09", freq="M")
    panel = panel.reindex(full_idx).fillna(0.0)

    info = []
    for s in panel.columns:
        nz = panel.index[panel[s] > 0]
        first, last = nz.min(), nz.max()
        info.append(dict(series=s, category=cat[s][0], nameplate=s.split("-")[0],
                         powertrain=s.split("-")[1], first_sale=str(first), last_sale=str(last),
                         total=int(panel[s].sum())))
        panel.loc[panel.index < first, s] = float("nan")  # 출시 전 = 구조적 결측
    info = pd.DataFrame(info).sort_values(["category", "series"])
    info.to_csv(os.path.join(base, "data", "series_info.csv"), index=False)
    out = panel.copy()
    out.index = out.index.astype(str)
    out.index.name = "ym"
    out.to_csv(os.path.join(base, "data", "panel_domestic.csv"))

    # 패널 합계 = 원자료 PC+RV 소계 합계 검증
    chk = pd.read_csv(os.path.join(base, "results", "qc_subtotal_check.csv"))
    rep = chk[chk.level.isin(["PC", "RV"])].groupby(["year", "month"])["reported"].sum()
    tot = panel.sum(axis=1, min_count=1)
    diff = [(str(p), tot[p] - rep[(p.year, p.month)]) for p in panel.index]
    nz = [(p, d) for p, d in diff if abs(d) > 0.5]
    print(f"series: {panel.shape[1]}, months: {panel.shape[0]}, panel-vs-subtotal mismatches: {nz}")
    print(info.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
