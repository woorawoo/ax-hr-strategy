"""가상데이터 생성: 중소기업 AX 인력전략 (Build / Buy / Borrow)

※ 모든 데이터는 가상데이터다. 실제 기업 데이터가 아니다.
※ 공개 통계로 보정한 모수는 [KLI] 로, 연구자 가정은 [가정] 으로 표시한다.
   KLI = 김기민(2026), KLI 패널브리프 제36호, 한국노동연구원.

설계 원칙
- 각 기업에 대해 세 전략의 잠재결과(potential outcomes)를 모두 만든 뒤, 비무작위 선택으로 하나만 관측한다.
  → 참값(true effect)을 정확히 알 수 있어 분석 절차가 참값을 복원하는지 검증할 수 있다.
- 시나리오 3종(theory / null / reverse) × 반복 100회, 시드 고정.
- 관측 파일(data/obs_<scenario>.csv)과 참값 파일(data/truth_<scenario>.csv)을 분리한다.
  분석 코드는 관측 파일만 읽는다.

실행: python src/generate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

N_FIRMS = 400
N_REPS = 100
BASE_SEED = 20261210
STRATEGIES = ["Build", "Buy", "Borrow"]

# ── 보정 수치 [KLI] ───────────────────────────────────────────
KLI_TECH_SHORTAGE = 0.498  # 장애요인 'AI 도입 및 활용에 관한 기술 부족' 49.8% (p11)
KLI_COST_BURDEN = 0.487    # 장애요인 '과도한 비용' 48.7% (p11)

# ── 시나리오별 효과 모수 [가정] ────────────────────────────────
# v = 전략적 가치 - 3, h = 기업 고유성 - 3  (각 -2 ~ +2)
# direct = a + bv*v + bh*h  (Borrow 는 + bac*max(흡수역량,0) : H4 '흡수역량 높을 때만')
# ac_gain = 전략이 흡수역량을 올리는 정도 (H5 매개 경로)
SCENARIOS: dict[str, dict] = {
    "theory": {  # 이론대로: H1~H5 방향 효과
        "direct": {
            "Build":  {"a": 1.0, "bv": 2.0, "bh": 5.0},
            "Buy":    {"a": 1.0, "bv": 5.0, "bh": -3.0},
            "Borrow": {"a": 2.5, "bv": 0.0, "bh": 0.0, "bac": 4.0},
        },
        "ac_gain": {"Build": 0.6, "Buy": 0.4, "Borrow": 0.1},
        "attrition": {"Build": 0.10, "Buy": 0.18, "Borrow": 0.12},
        "acceptance": {"Build": 0.3, "Buy": -0.2, "Borrow": 0.0},
        "cost": {"Build": (40, 8), "Buy": (70, 10), "Borrow": (30, 10)},
    },
    "null": {  # 전략 간 성과 차이 없음 (비용 구조는 현실적으로 유지)
        "direct": {s: {"a": 2.0, "bv": 0.0, "bh": 0.0} for s in STRATEGIES},
        "ac_gain": {s: 0.3 for s in STRATEGIES},
        "attrition": {s: 0.13 for s in STRATEGIES},
        "acceptance": {s: 0.0 for s in STRATEGIES},
        "cost": {"Build": (40, 8), "Buy": (70, 10), "Borrow": (30, 10)},
    },
    "reverse": {  # 채용이 오히려 불리: 성과 우위 없음 + 이탈·비용 큼
        "direct": {
            "Build":  {"a": 1.0, "bv": 2.0, "bh": 5.0},
            "Buy":    {"a": -1.0, "bv": 1.0, "bh": -1.0},
            "Borrow": {"a": 2.5, "bv": 0.0, "bh": 0.0, "bac": 4.0},
        },
        "ac_gain": {"Build": 0.6, "Buy": 0.4, "Borrow": 0.1},
        "attrition": {"Build": 0.10, "Buy": 0.35, "Borrow": 0.12},
        "acceptance": {"Build": 0.3, "Buy": -0.5, "Borrow": 0.0},
        "cost": {"Build": (40, 8), "Buy": (90, 10), "Borrow": (30, 10)},
    },
}

Y_BASE = 15.0       # [가정] 처리시간 절감률 기본 수준(%)
Y_NOISE_SD = 6.0    # [가정] 기업별 잔차
LAMBDA_AC = 3.0     # [가정] 사후 흡수역량 1SD 당 절감률 증가(%p) — H5 매개
U_ON_Y = 0.8        # [가정] 관측되지 않는 경영진 의지가 성과에 주는 영향 (누락변수)
AC_POST_NOISE_SD = 0.5  # [가정] 도입 후 흡수역량 변화의 기업별 차이


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def draw_firms(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """기업 특성 (시나리오와 무관하게 동일 규칙)."""
    # 규모: 10~299인, 로그균등 [가정]
    n_emp = np.clip(np.round(np.exp(rng.uniform(np.log(10), np.log(300), n))), 10, 299).astype(int)
    size_z = zscore(np.log(n_emp))
    # 업종 [가정]
    industry = rng.choice(["manufacturing", "service", "ict"], n, p=[0.45, 0.35, 0.20])
    ict = (industry == "ict").astype(float)
    # 디지털 성숙도 (1~5) [가정]
    dm_latent = 0.3 * size_z + 0.6 * ict + rng.normal(0, 1, n)
    digital_maturity = np.clip(np.round(3 + zscore(dm_latent)), 1, 5).astype(int)
    # 기존 IT·데이터 인력 수 [가정]
    rate = 0.02 * np.exp(0.4 * zscore(dm_latent) + 0.6 * ict)
    it_staff = rng.poisson(n_emp * rate)
    # 사전 흡수역량 (잠재) → 관측 지수는 측정오차 포함
    it_ratio_z = zscore(np.log1p(it_staff / n_emp * 100))
    ac_pre = zscore(0.6 * zscore(dm_latent) + 0.5 * it_ratio_z + rng.normal(0, 0.6, n))
    absorptive_pre = np.round(zscore(ac_pre + rng.normal(0, 0.4, n)), 3)
    # [KLI] 흡수역량 하위 49.8% = '기술 부족' 기업
    tech_shortage = (ac_pre < np.quantile(ac_pre, KLI_TECH_SHORTAGE)).astype(int)
    # 재무 여력 [가정] + [KLI] 하위 48.7% = '비용 부담' 기업
    slack = zscore(0.3 * size_z + rng.normal(0, 1, n))
    cost_burden = (slack < np.quantile(slack, KLI_COST_BURDEN)).astype(int)
    # 필요한 AI 역량의 특성 (1~5) [가정]
    p15 = [0.15, 0.20, 0.25, 0.20, 0.20]
    strategic_value = rng.choice(np.arange(1, 6), n, p=p15)
    specificity = rng.choice(np.arange(1, 6), n, p=p15)
    # 관측되지 않는 교란: 경영진 의지 [가정]
    ceo_will = rng.normal(0, 1, n)
    return pd.DataFrame({
        "n_emp": n_emp, "industry": industry, "digital_maturity": digital_maturity,
        "it_staff": it_staff, "absorptive_pre": absorptive_pre,
        "tech_shortage": tech_shortage, "fin_slack": np.round(slack, 3), "cost_burden": cost_burden,
        "strategic_value": strategic_value, "specificity": specificity,
        # 이하 잠재변수 (관측 파일에서 제외)
        "_ac_pre": ac_pre, "_size_z": size_z, "_dm_z": zscore(dm_latent), "_ict": ict, "_ceo_will": ceo_will,
    })


def choose_strategy(rng: np.random.Generator, f: pd.DataFrame) -> np.ndarray:
    """비무작위 선택 (다항 로짓) [가정]. 선택편향을 일부러 넣는다."""
    v = f["strategic_value"].to_numpy() - 3
    h = f["specificity"].to_numpy() - 3
    u = np.column_stack([
        -0.3 + 0.6 * f["_ac_pre"] + 0.5 * h + 0.2 * v - 0.2 * f["fin_slack"] + 0.3 * f["_ceo_will"],  # Build
        -0.4 + 0.7 * f["fin_slack"] + 0.4 * f["_size_z"] + 0.4 * v - 0.3 * h + 0.4 * f["_ceo_will"],   # Buy (역인과: 여력 큰 회사가 채용)
        np.zeros(len(f)),                                                                               # Borrow (기준)
    ])
    p = np.exp(u - u.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    idx = np.array([rng.choice(3, p=row) for row in p])
    return np.array(STRATEGIES)[idx]


def potential_outcomes(rng: np.random.Generator, f: pd.DataFrame, prm: dict) -> pd.DataFrame:
    n = len(f)
    v = f["strategic_value"].to_numpy() - 3
    h = f["specificity"].to_numpy() - 3
    ac_pre = f["_ac_pre"].to_numpy()
    eps = rng.normal(0, Y_NOISE_SD, n)  # 같은 기업의 잔차는 전략과 무관하게 공유
    common = (Y_BASE + 1.5 * f["_dm_z"] + 1.0 * f["fin_slack"] + 1.0 * f["_ict"]
              + U_ON_Y * f["_ceo_will"]).to_numpy() + eps
    # 도입 후 학습 속도의 기업별 차이 [가정]. 없으면 사후 흡수역량이 사전값+전략으로 완전히 결정되어 매개경로(H5)를 식별할 수 없다
    ac_noise = rng.normal(0, AC_POST_NOISE_SD, n)
    out = {}
    for s in STRATEGIES:
        d = prm["direct"][s]
        direct = d["a"] + d["bv"] * v + d["bh"] * h + d.get("bac", 0.0) * np.maximum(ac_pre, 0)
        ac_post = ac_pre + prm["ac_gain"][s] + ac_noise
        out[f"Y_{s}"] = common + direct + LAMBDA_AC * ac_post
        out[f"acpost_{s}"] = ac_post
        a, b = prm["cost"][s]
        out[f"cost_{s}"] = np.clip(a + b * v + rng.normal(0, 8, n), 10, None)  # 하한 1천만 원 [가정]
        out[f"pattr_{s}"] = np.full(n, prm["attrition"][s])
        out[f"accept_{s}"] = 3.2 + prm["acceptance"][s] + 0.2 * f["_ceo_will"].to_numpy()
    return pd.DataFrame(out)


def realize(rng: np.random.Generator, f: pd.DataFrame, po: pd.DataFrame, strat: np.ndarray) -> pd.DataFrame:
    n = len(f)
    pick = lambda prefix: po[[f"{prefix}_{s}" for s in STRATEGIES]].to_numpy()[np.arange(n), [STRATEGIES.index(s) for s in strat]]
    y = pick("Y")
    cost = pick("cost")
    ac_post = pick("acpost")
    obs = f[[c for c in f.columns if not c.startswith("_")]].copy()
    obs["strategy"] = strat
    obs["time_saving_pct"] = np.round(y, 2)
    obs["cost_1y_mkrw"] = np.round(cost, 1)
    obs["cost_effectiveness"] = np.round(y / (cost / 100), 2)  # 절감률 %p / 1억 원
    acc = pick("accept") + rng.normal(0, 0.6, n)
    obs["acceptance"] = np.round(np.clip(acc, 1, 5), 2)
    obs["key_attrition"] = rng.binomial(1, pick("pattr"))
    # 사후 흡수역량 지표 3개 (SEM 측정모형용)
    for k, lam in enumerate([0.85, 0.75, 0.70], start=1):
        obs[f"ac_post_{k}"] = np.round(lam * ac_post + rng.normal(0, np.sqrt(1 - lam**2), n), 3)
    return obs


def main() -> None:
    DATA.mkdir(exist_ok=True)
    meta = {"n_firms": N_FIRMS, "n_reps": N_REPS, "base_seed": BASE_SEED, "scenarios": SCENARIOS,
            "y_base": Y_BASE, "y_noise_sd": Y_NOISE_SD, "lambda_ac": LAMBDA_AC, "u_on_y": U_ON_Y, "ac_post_noise_sd": AC_POST_NOISE_SD,
            "kli_tech_shortage": KLI_TECH_SHORTAGE, "kli_cost_burden": KLI_COST_BURDEN,
            "note": "가상데이터. 실제 기업 데이터 아님."}
    (DATA / "generation_params.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for si, (name, prm) in enumerate(SCENARIOS.items()):
        obs_all, truth_all = [], []
        for rep in range(N_REPS):
            # 같은 rep 번호면 세 시나리오가 같은 기업·같은 선택을 공유 → 시나리오 차이는 효과 구조뿐
            rng_firm = np.random.default_rng([BASE_SEED, rep])
            f = draw_firms(rng_firm, N_FIRMS)
            strat = choose_strategy(rng_firm, f)
            rng_out = np.random.default_rng([BASE_SEED, rep, si])
            po = potential_outcomes(rng_out, f, prm)
            obs = realize(rng_out, f, po, strat)
            obs.insert(0, "firm_id", np.arange(N_FIRMS))
            obs.insert(0, "rep", rep)
            obs_all.append(obs)
            t = po.copy()
            t.insert(0, "firm_id", np.arange(N_FIRMS))
            t.insert(0, "rep", rep)
            t["ceo_will"] = f["_ceo_will"].to_numpy()
            truth_all.append(t)
        pd.concat(obs_all).to_csv(DATA / f"obs_{name}.csv", index=False, encoding="utf-8-sig")
        pd.concat(truth_all).round(4).to_csv(DATA / f"truth_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"[{name}] saved {N_REPS} reps x {N_FIRMS} firms")


if __name__ == "__main__":
    main()
