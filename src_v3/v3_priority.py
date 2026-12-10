"""리뷰 붙여넣기 우선순위: 11개 분기 자료가 있는 후보에서 규모 구간별 무작위 추출(시드 고정).
리뷰가 많을 가능성이 큰 큰 회사 쪽에 비중을 두되, 4개 구간을 모두 포함한다(선택 편향은 사전 해석 틀 3.2대로 보고).
실행: python src_v3/v3_priority.py → data_v3/priority_list.xlsx, data_v3/reviews_private/pages/*.txt
"""
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261211
PLAN = {"200~299": (14, 6), "100~199": (14, 8), "50~99": (12, 8), "30~49": (10, 8)}  # (우선, 예비)

c = pd.read_excel(ROOT / "data_v3" / "candidates_it.xlsx", dtype={"bizno6": str})
c = c[(c.quarters == 11) & ~c.name.str.contains("지점|지사|분사무소|출장소", na=False)].copy()
c["band"] = pd.cut(c.members, [29, 49, 99, 199, 299], labels=["30~49", "50~99", "100~199", "200~299"]).astype(str)
rng = np.random.default_rng(SEED)
parts = []
for band, (k1, k2) in PLAN.items():
    g = c[c.band == band]
    take = g.iloc[rng.permutation(len(g))[: k1 + k2]].copy()
    take["tier"] = ["우선"] * k1 + ["예비"] * k2
    parts.append(take)
p = pd.concat(parts)
p["tier_rank"] = p.tier.map({"우선": 0, "예비": 1})
p = p.sort_values(["tier_rank", "members"], ascending=[True, False]).reset_index(drop=True)
p.insert(0, "order", range(1, len(p) + 1))
p["search_url"] = "https://www.jobplanet.co.kr/search?query=" + p.name.str.replace(r"[(（]주[)）]|주식회사|[(（]유[)）]|유한회사", "", regex=True).str.strip().map(quote)
p["pasted"] = ""
p["reviews_2024_2025"] = ""
out = p[["order", "tier", "company_id", "name", "region", "ind_name", "members", "band", "search_url", "pasted", "reviews_2024_2025"]]
out.to_excel(ROOT / "data_v3" / "priority_list.xlsx", index=False)

pages = ROOT / "data_v3" / "reviews_private" / "pages"
pages.mkdir(parents=True, exist_ok=True)
for _, r in p.iterrows():
    f = pages / f"{r.order:02d}_{r.company_id}.txt"
    if not f.exists():
        f.write_text(f"# {r.company_id} {r['name']} ({r.region}, {r['members']}명)\n# 아래에 잡플래닛 리뷰 페이지 전체(Ctrl+A → Ctrl+C)를 붙여넣고 저장. 여러 페이지면 이어서 붙여넣기.\n\n", encoding="utf-8")
print(out.groupby(["tier", "band"]).size().unstack().to_string())
print(out.head(12)[["order", "tier", "company_id", "name", "members"]].to_string())
