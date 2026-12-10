"""시나리오 검증: 같은 분석 절차를 시나리오 3종 × 100회에 적용해 참값을 복원하는지 확인  ※ 가상데이터

판정 통과선은 report/00_pre_registration.md 6절.
실행: python src/robustness.py   (결과: outputs/validation_*.csv, outputs/t7_validation_summary.csv)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analyze import DATA, OUT, analyze_dataset, truth_for

KEYS = ["H1_Build-Buy", "H1_Build-Borrow", "H2_Build-Buy", "H2_Buy-Borrow", "H3_CE_Borrow-Build",
        "H3_CE_Borrow-Buy", "H4_low", "ALL_Build-Buy"]
COMPARE = ["naive", "ols", "ipw", "aipw_ipw", "dr_eb"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    summary = []
    for sc in ["theory", "null", "reverse"]:
        obs, tr = pd.read_csv(DATA / f"obs_{sc}.csv"), pd.read_csv(DATA / f"truth_{sc}.csv")
        rows = []
        for rep in range(obs.rep.max() + 1):
            raw = obs[obs.rep == rep]
            R = analyze_dataset(raw, n_boot=0, seed=rep)
            T = truth_for(raw, tr[tr.rep == rep])
            row = {"rep": rep}
            row.update({k: v for k, v in R.items() if not isinstance(v, (list, dict))})
            row.update({f"truth_{k}": v for k, v in T.items()})
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"validation_{sc}.csv", index=False, encoding="utf-8-sig")

        s = {"scenario": sc, "reps": len(df)}
        for h in ["H1", "H2", "H3", "H4", "H5"]:
            vc = df[h].value_counts(normalize=True)
            for lab in ["지지", "기각", "판정불가"]:
                s[f"{h}_{lab}"] = float(vc.get(lab, 0))
            s[f"{h}_기타"] = float(1 - sum(vc.get(l, 0) for l in ["지지", "기각", "판정불가"]))
        s["NO_HIRE_general"] = float(df.NO_HIRE_general.mean())
        s["NH3_attrition_flag"] = float(df.NH3_attrition_flag.mean())
        s["NH4_lowAC_buy_not_superior"] = float(df.NH4_lowAC_buy_not_superior.mean())
        # 무효과 시나리오 거짓 양성: 어떤 구간·쌍이든 '우위' 또는 '열위' 판정이 하나라도 나온 비율
        judge_cols = [c for c in df.columns if c.endswith("_judge") and c[:3] in ("H1_", "H2_", "H3_", "ALL")]
        s["any_superiority_call"] = float(df[judge_cols].isin(["우위", "열위"]).any(axis=1).mean())
        s["balance_ok_rate"] = float(df.balance_ok.mean())
        s["H5_fit_ok_rate"] = float(df.get("H5_fit_ok", pd.Series(dtype=bool)).mean())
        # 편향·CI 포함률 (주 추정법)
        for k in KEYS:
            est = df[f"{k}_est"] if f"{k}_est" in df else None
            if est is None:
                continue
            t = df[f"truth_{k}"]
            s[f"bias_{k}"] = float((est - t).mean())
            s[f"rmse_{k}"] = float(np.sqrt(((est - t) ** 2).mean()))
            s[f"coverage_{k}"] = float(((df[f"{k}_lo"] <= t) & (t <= df[f"{k}_hi"])).mean())
        # 추정법 비교 (전체 표본 Build−Buy)
        for m in COMPARE:
            s[f"cmp_bias_{m}"] = float((df[f"cmp_{m}_Build-Buy"] - df["truth_ALL_Build-Buy"]).mean())
            s[f"cmp_rmse_{m}"] = float(np.sqrt(((df[f"cmp_{m}_Build-Buy"] - df["truth_ALL_Build-Buy"]) ** 2).mean()))
        summary.append(s)
        print(f"[{sc}] done")

    sm = pd.DataFrame(summary).set_index("scenario").T
    sm.to_csv(OUT / "t7_validation_summary.csv", encoding="utf-8-sig")

    # 사전 해석 틀 6절 통과 판정
    th, nu, rv = (sm[c] for c in ["theory", "null", "reverse"])
    verdict = {
        "theory_H1_support>=0.8": th["H1_지지"] >= 0.8, "theory_H2_support>=0.8": th["H2_지지"] >= 0.8,
        "theory_H3_support>=0.8": th["H3_지지"] >= 0.8, "theory_H4_support>=0.8": th["H4_지지"] >= 0.8,
        "null_any_superiority<=0.1": nu["any_superiority_call"] <= 0.1,
        "reverse_no_hire>=0.8": rv["NO_HIRE_general"] >= 0.8,
    }
    vals = {"theory_H1_support": th["H1_지지"], "theory_H2_support": th["H2_지지"], "theory_H3_support": th["H3_지지"],
            "theory_H4_support": th["H4_지지"], "theory_H5_support(참고)": th["H5_지지"],
            "null_any_superiority": nu["any_superiority_call"], "reverse_no_hire": rv["NO_HIRE_general"]}
    (OUT / "t8_prereg_pass.json").write_text(json.dumps({"pass": verdict, "values": vals}, ensure_ascii=False, indent=1,
                                                        default=float), encoding="utf-8")
    print(json.dumps({"pass": verdict, "values": vals}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
