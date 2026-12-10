"""IT·소프트웨어 업종, 가입자 30~299명 법인 사업장 후보 목록.  ※ 실데이터(국민연금 가입 사업장 내역)
실행: python src_v3/v3_candidates.py → data_v3/candidates_it.xlsx
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_v3" / "raw_nps" / "nps_20261123.csv"
IT_CODES = {"722000", "722001", "722002", "722003", "722004", "722005",  # 소프트웨어 개발·공급, 프로그래밍
            "721000",  # 컴퓨터 시스템 통합 자문·구축·관리(SI)
            "723000", "724000", "724002", "642004"}  # 자료 처리, DB·온라인 정보, 포털

cols = ["ym", "name", "bizno6", "status", "zip", "addr_jibun", "addr_road", "bjd", "hjd", "sido", "sigungu", "emd",
        "form", "ind_code", "ind_name", "apply_dt", "rereg_dt", "exit_dt", "members", "billed", "new", "lost"]
d = pd.read_csv(RAW, encoding="cp949", dtype=str, header=0, names=cols)
for c in ["members", "new", "lost"]:
    d[c] = pd.to_numeric(d[c])
c = d[(d.status == "1") & (d.form == "1") & d.ind_code.isin(IT_CODES) & d.members.between(30, 299)].copy()
c["region"] = c.addr_road.fillna(c.addr_jibun).str.split().str[:2].str.join(" ")
c["lost_rate_month"] = (c.lost / c.members).round(4)
c = c.sort_values("members", ascending=False).reset_index(drop=True)
c.insert(0, "company_id", [f"C{i:04d}" for i in range(1, len(c) + 1)])
out = c[["company_id", "name", "bizno6", "region", "ind_name", "members", "new", "lost", "lost_rate_month", "apply_dt"]]
out = out.assign(review_count="", include="", note="")
out.to_excel(ROOT / "data_v3" / "candidates_it.xlsx", index=False)
print(len(out), out.ind_name.value_counts().to_dict())
print(pd.cut(out.members, [29, 49, 99, 199, 299]).value_counts().sort_index().to_dict())
print(out.head(5)[["company_id", "name", "region", "members"]].to_string())
