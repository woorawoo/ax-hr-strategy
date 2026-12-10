"""v2 기업 수 결정 (사전 해석 틀 v2 3절)

이론 시나리오를 기업 200·400·800곳으로 각각 100회 생성해 H1~H3 지지율을 구하고,
H1~H3 모두 80% 이상인 가장 작은 기업 수를 고른다. 판정 기준은 바꾸지 않는다.
참고로 무효과 시나리오의 거짓 지지율도 함께 기록한다 (기업 수 결정에는 쓰지 않음).

실행: python src/v2_samplesize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import v2_analyze as A  # noqa: E402
import v2_generate as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2"
REPS = 100


def one(n: int, rep: int, sc: str) -> dict:
    si = list(G.SCENARIOS).index(sc)
    rf = np.random.default_rng([G.BASE_SEED, n, rep])
    f = G.draw_firms(rf, n)
    strat = G.choose_strategy(rf, f)
    ro = np.random.default_rng([G.BASE_SEED, n, rep, si])
    po = G.potential_outcomes(ro, f, G.SCENARIOS[sc])
    obs = G.realize(ro, f, po, strat)
    obs.insert(0, "firm_id", np.arange(n))
    obs.insert(0, "rep", rep)
    R = A.analyze_dataset(obs, with_sem=False)
    return {k: R[k] for k in ["H1", "H2", "H3", "H4", "balance_ok"]}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = []
    for n in [200, 400, 800]:
        for sc in ["theory", "null"]:
            res = pd.DataFrame([one(n, r, sc) for r in range(REPS)])
            row = {"n_firms": n, "scenario": sc, **{f"{h}_support": float((res[h] == "지지").mean()) for h in ["H1", "H2", "H3", "H4"]},
                   "balance_ok": float(res.balance_ok.mean())}
            rows.append(row)
            print(row, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "t0_sample_size.csv", index=False, encoding="utf-8-sig")
    th = t[t.scenario == "theory"]
    ok = th[(th[["H1_support", "H2_support", "H3_support"]] >= 0.8).all(axis=1)]
    chosen = int(ok.n_firms.min()) if len(ok) else None
    (OUT / "t0_sample_size_choice.json").write_text(json.dumps({"chosen_n_firms": chosen, "rule": "H1~H3 지지율 모두 ≥ 80% 인 최소 기업 수"}, ensure_ascii=False), encoding="utf-8")
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
