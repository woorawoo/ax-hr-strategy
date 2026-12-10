"""IT·소프트웨어 사업장 월별 자료 → 회사별 월·분기 상실률 패널.  ※ 실데이터(국민연금 가입 사업장 내역)
실행: python src_v3/v3_panel.py → data_v3/panel_monthly.csv, panel_quarterly.csv, panel_report.json

회사 식별: 사업장명 + 사업자등록번호 앞 6자리 (전체 번호는 비공개).
같은 달에 같은 키가 여러 행이면(지점 등) 그 키는 '중복'으로 표시하고 분석에서 뺀다.
상실률(분기) = 분기 3개월 상실가입자수 합 ÷ 분기 평균 가입자수.  ※ 자발적 퇴사율과 다름(정년·납부예외 등 포함)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data_v3" / "nps_it_monthly"
OUT = ROOT / "data_v3"


def pick(cols, *keys, exclude=()):
    for c in cols:
        if all(k in c for k in keys) and not any(e in c for e in exclude):
            return c
    raise KeyError(keys)


frames = []
for f in sorted(SRC.glob("nps_it_*.csv")):
    d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    c = d.columns
    m = pd.DataFrame({
        "ym": d[pick(c, "자료생성년월")].str[:7],
        "name": d[pick(c, "사업장명")].str.strip(),
        "bizno6": d[pick(c, "사업자등록번호")].str.strip(),
        "status": d[pick(c, "가입상태")],
        "form": d[pick(c, "형태구분")],
        "ind_code": d[pick(c, "업종코드", exclude=("명",))],
        "ind_name": d[pick(c, "업종코드명")],
        "sido": d[pick(c, "광역시도코드")],
        "members": pd.to_numeric(d[pick(c, "가입자수", exclude=("신규", "상실"))]),
        "new": pd.to_numeric(d[pick(c, "신규취득자수")]),
        "lost": pd.to_numeric(d[pick(c, "상실가입자수")]),
        "release": f.stem.split("_")[-1],
    })
    frames.append(m)
mon = pd.concat(frames, ignore_index=True)
mon = mon[(mon.status == "1") & (mon.form == "1")]
# 같은 자료월이 두 파일에 있으면 늦게 공개된 파일을 쓴다
mon = mon.sort_values("release").drop_duplicates(["ym", "name", "bizno6", "members", "new", "lost"], keep="last")
mon["key"] = mon.name + "|" + mon.bizno6
dup = mon.groupby(["ym", "key"]).size()
dup_keys = set(dup[dup > 1].index.get_level_values("key"))
mon["dup_key"] = mon.key.isin(dup_keys)
mon = mon[~mon.dup_key].copy()

mon["date"] = pd.PeriodIndex(mon.ym, freq="M")
mon["q"] = mon.date.dt.asfreq("Q").astype(str)
mon = mon.sort_values(["key", "date"])
mon.drop(columns=["status", "form", "date"]).to_csv(OUT / "panel_monthly.csv", index=False, encoding="utf-8-sig")

q = mon.groupby(["key", "q"]).agg(name=("name", "first"), ind_name=("ind_name", "last"), sido=("sido", "last"),
                                  months=("ym", "nunique"), members_mean=("members", "mean"),
                                  new_sum=("new", "sum"), lost_sum=("lost", "sum")).reset_index()
q = q[q.months == 3].copy()
q["lost_rate_q"] = q.lost_sum / q.members_mean
q["new_rate_q"] = q.new_sum / q.members_mean
q.to_csv(OUT / "panel_quarterly.csv", index=False, encoding="utf-8-sig")

firm_q = q.groupby("key").q.nunique()
rep = {
    "months": sorted(mon.ym.unique().tolist()),
    "firm_month_rows": int(len(mon)),
    "dup_keys_dropped": len(dup_keys),
    "firms": int(mon.key.nunique()),
    "firms_all_quarters": int((firm_q == firm_q.max()).sum()),
    "quarters": sorted(q.q.unique().tolist()),
    "lost_rate_q_30_299": q[q.members_mean.between(30, 299)].lost_rate_q.describe().round(4).to_dict(),
}
(OUT / "panel_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=1))
