"""v2.1 진단기(app/diagnosis.html)에 넣을 수치를 분석 결과에서 뽑는다.  ※ 가상데이터
실행: python src/v2_export_app_params.py → app/params_v2.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from v2_analyze import ROOT, STRATS, Z, aipw_scores, cells, eb_weights, prep  # noqa: E402

DATA = ROOT / "data_v2"
obs = pd.read_csv(DATA / "obs_theory.csv")
d_all = prep(obs)

# 1) 판정 경계 (반복 100회 전체 표본 기준)
budget_q13 = float(d_all.budget_ratio.quantile(1 / 3))

# 2) 팀 AI 역량 근사: 사용자가 넣을 수 있는 값(디지털 성숙도, 담당 인원)으로 회귀
X = np.column_stack([np.ones(len(d_all)), d_all.digital_maturity, np.log(d_all.team_size)])
y = d_all.team_ai_skill.to_numpy()
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ beta
r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
low_true = y <= np.quantile(y, 0.25)
low_pred = pred <= np.quantile(pred, 0.25)
agree = float((low_true == low_pred).mean())
sens = float((low_true & low_pred).sum() / low_true.sum())

# 3) 대표 데이터(rep 0) 조건별 방식 수준
d = prep(obs[obs.rep == 0])
w = eb_weights(d)
M = cells(d)
phi_y = aipw_scores(d, d.time_saving_pct.to_numpy(), w)
phi_ce = aipw_scores(d, d.cost_effectiveness.to_numpy(), w)


def summ(phi, m):
    out = {}
    for j, s in enumerate(STRATS):
        v = phi[m, j]
        mu, se = v.mean(), v.std(ddof=1) / np.sqrt(m.sum())
        out[s] = {"est": round(float(mu), 1), "lo": round(float(mu - Z * se), 1), "hi": round(float(mu + Z * se), 1)}
    out["n"] = int(m.sum())
    return out


res = {"SPEC_HI": summ(phi_y, M["SPEC_HI"]), "VALUE_HI_SPEC_LO": summ(phi_y, M["VALUE_HI_SPEC_LO"]),
       "SKILL_LO": summ(phi_y, M["SKILL_LO"]), "ALL": summ(phi_y, M["ALL"]),
       "BUDGET_LO_CE": summ(phi_ce, M["BUDGET_LO"])}
out = {"budget_ratio_q13": round(budget_q13, 3),
       "skill_model": {"b0": float(beta[0]), "b_dm": float(beta[1]), "b_logteam": float(beta[2]),
                       "q25_pred": float(np.quantile(pred, 0.25)), "r2": round(float(r2), 3),
                       "low_quartile_agreement": round(agree, 3), "low_quartile_sensitivity": round(sens, 3)},
       "cost_default": {"buy": 60, "build_fixed": 12, "build_per_head": 8, "borrow_per_piece": 0.15},
       "cells": res, "sesoi": 10.0,
       "note": "가상데이터(v2.1 이론 시나리오, 반복 0번, 800곳) 추정치. 현실 예측 아님."}
(ROOT / "app" / "params_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False))
