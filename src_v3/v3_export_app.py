"""시뮬레이터 수치: 모집단(IT 30~299명 2,224곳) 이탈 예측 모형 + 리뷰 감성 효과(35곳).  ※ 실데이터
실행: python src_v3/v3_export_app.py → app/params_v3.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs_v3" / "v3_results.json").read_text(encoding="utf-8"))
cand = pd.read_excel(ROOT / "data_v3" / "candidates_it.xlsx", dtype={"bizno6": str})
cand["key"] = cand.name.str.strip() + "|" + cand.bizno6
pop = cand[cand.quarters == 11].set_index("key")
q = pd.read_csv(ROOT / "data_v3" / "panel_quarterly.csv", encoding="utf-8-sig")
q = q[q.key.isin(pop.index)]
q["r"] = q.lost_rate_q.clip(upper=1)
P24 = [f"{y}Q{k}" for y in (2024, 2025) for k in (1, 2, 3, 4)]
d = pd.DataFrame({
    "y": q[q.q.str.startswith("2026")].groupby("key").r.mean() * 4,
    "prior_loss": q[q.q.isin(P24)].groupby("key").r.mean() * 4,
    "prior_new": q[q.q.isin(P24)].groupby("key").new_rate_q.mean() * 4,
    "log_size": np.log(q[q.q.isin(P24)].groupby("key").members_mean.mean()),
})
d["seoul"] = pop.region.fillna("").str.startswith("서울").astype(int)
d["sw_dev"] = pop.ind_name.str.contains("응용 소프트웨어").astype(int)
d = d.dropna()
cap = float(d.y.quantile(.99))
d["y"] = d.y.clip(upper=cap)
d["prior_loss"] = d.prior_loss.clip(upper=float(d.prior_loss.quantile(.99)))
X = ["prior_loss", "prior_new", "log_size", "seoul", "sw_dev"]
m = sm.OLS(d.y, sm.add_constant(d[X])).fit(cov_type="HC3")
h1 = R["H1"]
out = {
    "pop_model": {"n": int(m.nobs), "r2": round(m.rsquared, 3), "params": m.params.round(5).to_dict(),
                  "resid_sd": float(np.sqrt(m.scale)), "y_cap": cap},
    "pop_pct": d.y.quantile([.1, .25, .5, .75, .9]).round(3).to_dict(),
    "pop_prior_pct": d.prior_loss.quantile([.1, .25, .5, .75, .9]).round(3).to_dict(),
    "sent": {"b_pp_per_sd": round(h1["b_pp"], 2), "lo": round(h1["lo"], 2), "hi": round(h1["hi"], 2), "n": h1["n"],
             "neg_sd": R["sim_model"]["neg_sd"], "neg_mean": R["sim_model"]["neg_mean"],
             "neg_q": R["sim_model"]["neg_quantiles"]},
    "note": "실데이터: 국민연금 가입 사업장 내역(IT·SW 30~299명 법인) + 잡플래닛 리뷰 35곳. 예측이며 인과 아님.",
}
(ROOT / "app" / "params_v3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False))
