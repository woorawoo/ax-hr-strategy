"""진단기(app/diagnosis.html)에 넣을 수치를 분석 결과에서 뽑는다.  ※ 가상데이터
실행: python src/export_app_params.py  → app/params.json (진단기 HTML에 그대로 붙여 넣음)
"""
import json
import numpy as np
import pandas as pd
from analyze import DATA, ROOT, STRATS, Z, CELLS, prep, eb_weights, aipw_scores

obs = pd.read_csv(DATA / "obs_theory.csv")
d_all = prep(obs)
# 1) 흡수역량 지수 근사: 사용자가 입력할 수 있는 값(디지털 성숙도, IT 인력 비율)으로 회귀
X = np.column_stack([np.ones(len(d_all)), d_all.digital_maturity, np.log1p(d_all.it_ratio)])
beta, *_ = np.linalg.lstsq(X, d_all.absorptive_pre.to_numpy(), rcond=None)
pred = X @ beta
r2 = 1 - ((d_all.absorptive_pre - pred) ** 2).sum() / ((d_all.absorptive_pre - d_all.absorptive_pre.mean()) ** 2).sum()
q25 = float(np.quantile(d_all.absorptive_pre, 0.25))
# 예측값 기준으로 하위 25%를 맞히는 정도
low_true = d_all.absorptive_pre <= q25
low_pred = pred <= np.quantile(pred, 0.25)
agree = float((low_true == low_pred).mean())

# 2) 대표 데이터(rep 0) 구간별 전략 수준 추정 (이중강건·엔트로피 균형)
d = prep(obs[obs.rep == 0]); w = eb_weights(d)
phi = aipw_scores(d, None, d.time_saving_pct.to_numpy(), w=w)
cells = {}
for cell in ["H1", "H2", "H3", "ALL"]:
    m = CELLS[cell](d).to_numpy()
    cells[cell] = {s: {"est": round(float(phi[m, j].mean()), 1),
                       "lo": round(float(phi[m, j].mean() - Z * phi[m, j].std(ddof=1) / np.sqrt(m.sum())), 1),
                       "hi": round(float(phi[m, j].mean() + Z * phi[m, j].std(ddof=1) / np.sqrt(m.sum())), 1)}
                   for j, s in enumerate(STRATS)} | {"n": int(m.sum())}
low = (d.absorptive_pre <= d.absorptive_pre.quantile(0.25)).to_numpy()
cells["LOW_AC"] = {s: {"est": round(float(phi[low, j].mean()), 1),
                       "lo": round(float(phi[low, j].mean() - Z * phi[low, j].std(ddof=1) / np.sqrt(low.sum())), 1),
                       "hi": round(float(phi[low, j].mean() + Z * phi[low, j].std(ddof=1) / np.sqrt(low.sum())), 1)}
                   for j, s in enumerate(STRATS)} | {"n": int(low.sum())}
out = {"ac_model": {"b0": float(beta[0]), "b_dm": float(beta[1]), "b_logit_ratio": float(beta[2]),
                    "r2": round(float(r2), 3), "q25": q25, "q25_pred": float(np.quantile(pred, 0.25)),
                    "low_quartile_agreement": round(agree, 3)},
       "cells": cells, "sesoi": 5.0,
       "note": "가상데이터(이론 시나리오, 반복 0번) 추정치. 현실 예측 아님."}
(ROOT / "app").mkdir(exist_ok=True)
(ROOT / "app" / "params.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
