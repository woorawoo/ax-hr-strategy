"""v2 시나리오 검증: 3종 × 반복 전체를 같은 절차로 분석 (사전 해석 틀 v2 8절)

실행: python src/v2_robustness.py [데이터 폴더] [출력 폴더]
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import v2_analyze as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = ["SPEC_HI_Build-Buy", "SPEC_HI_Build-Borrow", "VALUE_HI_SPEC_LO_Build-Buy", "VALUE_HI_SPEC_LO_Buy-Borrow", "ALL_Build-Buy", "ALL_Buy-Borrow"]


def _run(args):
    sc, rep, obs, tr = args
    R = A.analyze_dataset(obs, with_sem=True, seed=rep)
    T = A.truth_for(obs, tr)
    row = {"scenario": sc, "rep": rep}
    for k in ["H1", "H2", "H3", "H4", "H5", "H6", "NO_HIRE_general", "NH2_attrition_flag", "NH3_lowbudget_buy_not_superior",
              "balance_ok", "max_abs_smd_weighted", "eb_ess_min", "H2_inter_est", "H4_inter_est", "H4_inter_se",
              "H5_ind_build", "buy_superior_cells", "smallteam_buy_attr_gap",
              "cmp_naive_Build-Buy", "cmp_ols_Build-Buy", "cmp_ipw_Build-Buy", "cmp_dr_eb_Build-Buy"]:
        row[k] = R.get(k)
    for c in CONTRASTS:
        row[f"{c}_est"], row[f"{c}_lo"], row[f"{c}_hi"], row[f"{c}_judge"] = R[f"{c}_est"], R[f"{c}_lo"], R[f"{c}_hi"], R[f"{c}_judge"]
        row[f"{c}_truth"] = T[c]
    for b in ["Build", "Buy"]:
        k = f"H3_CE_Borrow-{b}"
        row[f"{k}_est"], row[f"{k}_lo"], row[f"{k}_hi"], row[f"{k}_truth"] = R[f"{k}_est"], R[f"{k}_lo"], R[f"{k}_hi"], T[k]
    return row


def main(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True)
    jobs = []
    for sc in ["theory", "null", "reverse"]:
        obs = pd.read_csv(data_dir / f"obs_{sc}.csv")
        tr = pd.read_csv(data_dir / f"truth_{sc}.csv")
        for rep, g in obs.groupby("rep"):
            jobs.append((sc, rep, g, tr[tr.rep == rep]))
    with Pool(8) as p:  # OpenBLAS 메모리 오류 방지: 프로세스 8개, 스레드 1개
        rows = p.map(_run, jobs, chunksize=4)
    V = pd.DataFrame(rows)
    for sc in ["theory", "null", "reverse"]:
        V[V.scenario == sc].to_csv(out_dir / f"validation_{sc}.csv", index=False, encoding="utf-8-sig")

    summ = []
    for sc, g in V.groupby("scenario"):
        r = {"scenario": sc, "reps": len(g)}
        for h in ["H1", "H2", "H3", "H4", "H5", "H6"]:
            r[f"{h}_support"] = float((g[h] == "지지").mean())
        r["NO_HIRE"] = float(g.NO_HIRE_general.mean())
        r["NH2_flag"] = float(g.NH2_attrition_flag.mean())
        r["balance_ok"] = float(g.balance_ok.mean())
        for c in CONTRASTS:
            r[f"{c}_coverage"] = float(((g[f"{c}_lo"] <= g[f"{c}_truth"]) & (g[f"{c}_truth"] <= g[f"{c}_hi"])).mean())
            r[f"{c}_bias"] = float((g[f"{c}_est"] - g[f"{c}_truth"]).mean())
        for b in ["Build", "Buy"]:
            k = f"H3_CE_Borrow-{b}"
            r[f"{k}_coverage"] = float(((g[f"{k}_lo"] <= g[f"{k}_truth"]) & (g[f"{k}_truth"] <= g[f"{k}_hi"])).mean())
        tb = g["ALL_Build-Buy_truth"]
        for m in ["naive", "ols", "ipw", "dr_eb"]:
            r[f"bias_{m}"] = float((g[f"cmp_{m}_Build-Buy"] - tb).mean())
        r["H4_inter_mean"], r["H4_inter_se_mean"] = float(g.H4_inter_est.mean()), float(g.H4_inter_se.mean())
        summ.append(r)
    S = pd.DataFrame(summ)
    S.round(4).to_csv(out_dir / "t7_validation_summary.csv", index=False, encoding="utf-8-sig")

    th, nu, rv = (S.set_index("scenario").loc[x] for x in ["theory", "null", "reverse"])
    crit = {
        "theory_H1>=0.8": bool(th.H1_support >= 0.8), "theory_H2>=0.8": bool(th.H2_support >= 0.8),
        "theory_H3>=0.8": bool(th.H3_support >= 0.8), "theory_H4>=0.8": bool(th.H4_support >= 0.8),
        "theory_H6>=0.8 (v2.1)": bool(th.H6_support >= 0.8),
        "null_false_support_each<=0.1": {h: float(nu[f"{h}_support"]) for h in ["H1", "H2", "H3", "H4", "H6"]},
        "null_pass": bool(all(nu[f"{h}_support"] <= 0.1 for h in ["H1", "H2", "H3", "H4", "H6"])),
        "reverse_NO_HIRE>=0.8": bool(rv.NO_HIRE >= 0.8),
    }
    (out_dir / "t8_prereg_pass.json").write_text(json.dumps(crit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(S.round(3).T.to_string())
    print(json.dumps(crit, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    dd = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data_v2")
    oo = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "outputs_v2")
    main(dd, oo)
