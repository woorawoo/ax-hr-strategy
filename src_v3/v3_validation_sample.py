"""리뷰 정리 + 사람 검증용 무작위 60건 추출 (코드북 6절).  ※ 비공개 자료만 다룸
실행: python src_v3/v3_validation_sample.py
입력: data_v3/reviews_private/reviews_input.xlsx (reviews 시트)
출력: data_v3/reviews_private/reviews_clean.csv   (review_id 부여, 기간·형식 점검)
      data_v3/reviews_private/human_coding.xlsx   (무작위 60건, AI 결과 없이 빈칸)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data_v3" / "reviews_private"
SEED = 20261210
ASPECTS = ["comp", "wlb", "mgmt", "culture", "growth"]

r = pd.read_excel(P / "reviews_input.xlsx", sheet_name="reviews", dtype=str).iloc[1:]  # 2행은 설명
r = r.dropna(how="all")
r = r[r.company_id.notna()].copy()
r["company_id"] = r.company_id.str.strip().str.upper()
r["review_ym"] = r.review_ym.astype(str).str.strip().str[:7]
r["employee_status"] = r.employee_status.str.strip()
for c in ["pros", "cons"]:
    r[c] = r[c].fillna("").str.strip()

problems = []
bad_ym = ~r.review_ym.between("2024-01", "2025-12")
if bad_ym.any():
    problems.append(f"기간 밖 리뷰 {bad_ym.sum()}건 제외: {r.loc[bad_ym, 'company_id'].unique().tolist()}")
r = r[~bad_ym]
bad_st = ~r.employee_status.isin(["현직", "전직"])
if bad_st.any():
    problems.append(f"현직/전직 누락 {bad_st.sum()}건 (분석은 하되 현직만 분석에서 빠짐)")
empty = (r.pros == "") & (r.cons == "")
if empty.any():
    problems.append(f"장점·단점 모두 빈 리뷰 {empty.sum()}건 제외")
r = r[~empty]

r = r.sort_values(["company_id", "review_ym"], ascending=[True, False])
r["review_id"] = r.company_id + "_" + (r.groupby("company_id").cumcount() + 1).astype(str).str.zfill(2)
r.to_csv(P / "reviews_clean.csv", index=False, encoding="utf-8-sig")

n_firm = r.groupby("company_id").size()
print(f"리뷰 {len(r)}건, 회사 {len(n_firm)}곳, 회사당 리뷰 중앙값 {n_firm.median():.0f}")
print(f"리뷰 10건 미만 회사: {(n_firm < 10).sum()}곳 {n_firm[n_firm < 10].index.tolist()}")
for p in problems:
    print("점검:", p)

# 회사별로 고르게: 회사마다 1건씩 돌아가며 뽑아 60건
rng = np.random.default_rng(SEED)
pools = {c: list(rng.permutation(g.review_id.values)) for c, g in r.groupby("company_id")}
order = list(rng.permutation(list(pools)))
pick = []
while len(pick) < min(60, len(r)):
    for c in order:
        if pools[c] and len(pick) < 60:
            pick.append(pools[c].pop())
s = r.set_index("review_id").loc[pick, ["pros", "cons"]].reset_index()
for a in ASPECTS:
    s[f"{a}_pos"] = ""
    s[f"{a}_neg"] = ""
s["note"] = ""
out = P / "human_coding.xlsx"
s.to_excel(out, index=False)
wb = load_workbook(out)
ws = wb.active
dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"D2:M{len(s) + 1}")
ws.column_dimensions["B"].width = 50
ws.column_dimensions["C"].width = 50
ws.freeze_panes = "D2"
wb.save(out)
print("사람 검증 시트:", out, len(s), "건")
