"""v2 가상데이터 생성: 마케팅 콘텐츠 직무의 AI 역량 확보 (Build / Buy / Borrow)

※ 모든 데이터는 가상데이터다. 실제 기업 데이터가 아니다.
※ 공개 통계로 보정한 모수는 [KLI], 연구자 가정은 [가정] 으로 표시한다.
   KLI = 김기민(2026), KLI 패널브리프 제36호, 한국노동연구원.
※ 기준 문서: report/00_pre_registration_v2.md (확정 2026-12-10)

설계
- 단위: 한 회사의 마케팅 콘텐츠 업무(팀). 회사마다 세 방식의 잠재결과를 모두 만들고 하나만 관측한다.
- 비용 구조(세 시나리오 공통): 채용 = 고정비(1명), 위탁 = 건당 변동비, 육성 = 초기 교육비 + 팀 인원만큼의 업무시간 손실.
- 예산 제약: 가용 예산이 비용보다 작으면 예산만큼만 쓰고, 효과는 방식의 '쪼갤 수 있는 정도'에 따라 줄어든다.
  채용은 쪼갤 수 없고(예산이 부족하면 경력이 낮은 사람을 뽑게 됨), 위탁은 맡기는 건수만 줄이면 된다. [가정]
- 시나리오 3종(theory / null / reverse) × 반복, 시드 고정. 같은 rep 이면 세 시나리오가 같은 기업·같은 선택을 공유.

실행: python src/v2_generate.py [기업 수] [반복 수] [출력 폴더]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_SEED = 20261211
STRATEGIES = ["Build", "Buy", "Borrow"]

# ── [KLI] 30인 이상 사업체 규모 분포 (표 3, 2023년): 30~99인 53,651곳, 100~299인 11,899곳 ──
KLI_SHARE_30_99 = 53651 / (53651 + 11899)   # 약 0.818
# ── [KLI] 장애요인 (p11): 기술 부족 49.8%, 비용 부담 48.7% — 팀 AI 역량·예산 여유의 하위 비율 정의에 사용
KLI_TECH_SHORTAGE = 0.498
KLI_COST_BURDEN = 0.487

# ── 시나리오별 성과 효과 [가정] ───────────────────────────
# h = 브랜드 고유성 − 3, v = 전략적 가치 − 3 (각 −2~+2), s = 기존 팀 AI 역량(표준화), lv = 월 업무량(로그, 표준화)
# 방식 효과(절감률 %p) = a + bh*h + bv*v + bl*lv + bs_pos*max(s − s25, 0) + bk*min(slack, 0)
#   (s25 = 팀 역량 하위 25% 경계, slack = 예산 여유. bk: 여유가 없으면 업무 중 학습 시간을 못 내 육성 효과가 줄어듦 — 여유자원 논리)
# 'divis' = 예산 부족 시 효과 감소의 지수 (1에 가까울수록 쪼개기 어려움)
SCENARIOS: dict[str, dict] = {
    "theory": {
        "effect": {
            "Build":  {"a": 8.0, "bh": 9.0, "bv": 1.0, "bl": 2.0, "bs_pos": 0.0, "bk": 15.0},
            "Buy":    {"a": 9.0, "bh": -2.0, "bv": 3.0, "bl": 2.0, "bs_pos": 0.0, "bvh": 11.0},  # v2.1: bvh 추가 (H6)
            "Borrow": {"a": 0.0, "bh": -3.0, "bv": 0.0, "bl": 0.0, "bs_pos": 9.0},
        },
        "divis": {"Build": 0.8, "Buy": 1.5, "Borrow": 0.3},
        "skill_gain": {"Build": 0.8, "Buy": 0.4, "Borrow": 0.1},
        "attrition": {"Build": 0.10, "Buy": 0.20, "Borrow": 0.12},
        "acceptance": {"Build": 0.4, "Buy": -0.2, "Borrow": 0.0},
    },
    "null": {
        "effect": {s: {"a": 5.0, "bh": 0.0, "bv": 0.0, "bl": 0.0, "bs_pos": 0.0} for s in STRATEGIES},
        "divis": {s: 1.0 for s in STRATEGIES},
        "skill_gain": {s: 0.4 for s in STRATEGIES},
        "attrition": {s: 0.14 for s in STRATEGIES},
        "acceptance": {s: 0.0 for s in STRATEGIES},
    },
    "reverse": {  # 채용이 불리: 성과 우위 없음 + 이탈·수용도 나쁨
        "effect": {
            "Build":  {"a": 8.0, "bh": 9.0, "bv": 1.0, "bl": 2.0, "bs_pos": 0.0, "bk": 15.0},
            "Buy":    {"a": 0.0, "bh": -2.0, "bv": 0.5, "bl": 0.0, "bs_pos": 0.0},
            "Borrow": {"a": 0.0, "bh": -3.0, "bv": 0.0, "bl": 0.0, "bs_pos": 9.0},
        },
        "divis": {"Build": 0.8, "Buy": 1.5, "Borrow": 0.3},
        "skill_gain": {"Build": 0.8, "Buy": 0.4, "Borrow": 0.1},
        "attrition": {"Build": 0.10, "Buy": 0.35, "Borrow": 0.12},
        "acceptance": {"Build": 0.4, "Buy": -0.6, "Borrow": 0.0},
    },
}

# ── 공통 [가정] ──────────────────────────────────────────
Y_BASE = 25.0            # 건당 제작시간 절감률 기본 수준(%). 글쓰기 과제 40% 감소(Noy & Zhang, 2023)보다 보수적으로
Y_NOISE_SD = 9.0
LAMBDA_SKILL = 4.0       # 사후 팀 AI 역량 1SD 당 절감률(%p) — H5 매개
U_ON_Y = 1.5             # 관측되지 않는 경영진 의지 → 성과
SKILL_POST_NOISE_SD = 0.5
ATTR_LOSS = 12.0         # 핵심 인력 이탈 시 절감률 손실(%p) × (2 / (팀 인원 + 1)) : 작은 팀일수록 충격 큼
# 비용 (백만 원/년)
COST_BUY = (60.0, 8.0)          # 연봉·4대보험·채용비 평균, SD
COST_BUILD_FIXED = (12.0, 3.0)  # 교육·도구
COST_BUILD_PER_HEAD = 8.0       # 교육 기간 업무시간 손실 / 인 (연봉 약 4천만 원 × 약 20%)
COST_BORROW_PER_PIECE = 0.15    # 건당 15만 원
COST_FLOOR = 5.0


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def draw_firms(rng: np.random.Generator, n: int) -> pd.DataFrame:
    # 규모 [KLI 구간 비율] + 구간 안에서는 로그균등 [가정]
    small = rng.random(n) < KLI_SHARE_30_99
    lo, hi = np.where(small, 30, 100), np.where(small, 99, 299)
    n_emp = np.round(np.exp(rng.uniform(np.log(lo), np.log(hi + 1)))).clip(lo, hi).astype(int)
    size_z = zscore(np.log(n_emp))
    # 업종 [가정]: 자사 콘텐츠를 정기 제작하는 기업이라 유통·소비재 비중을 높게
    industry = rng.choice(["manufacturing", "retail", "service"], n, p=[0.35, 0.40, 0.25])
    retail = (industry == "retail").astype(float)
    # 매출 (억 원): 1인당 매출 로그정규, 중앙값 2.5억 [가정]
    rev_per_emp = np.exp(rng.normal(np.log(2.5), 0.5, n)) * np.where(retail == 1, 1.3, 1.0)
    revenue = n_emp * rev_per_emp
    # 디지털 성숙도 1~5 [가정]
    dm_latent = 0.3 * size_z + 0.4 * retail + rng.normal(0, 1, n)
    digital_maturity = np.clip(np.round(3 + zscore(dm_latent)), 1, 5).astype(int)
    # 마케팅 콘텐츠 담당 인원 [가정]: 규모에 비례, 최소 1명
    team_size = np.clip(rng.poisson(np.exp(0.2 + 0.45 * size_z + 0.3 * retail)), 1, 12).astype(int)
    # 월 콘텐츠 제작 건수 [가정]: 팀 인원·업종에 비례
    content_volume = np.clip(np.round(np.exp(np.log(12) + 0.5 * np.log(team_size) + 0.5 * retail + rng.normal(0, 0.5, n))), 3, 400).astype(int)
    # 콘텐츠의 전략적 가치·브랜드 고유성 1~5 [가정]
    p15 = [0.12, 0.20, 0.28, 0.22, 0.18]
    strategic_value = rng.choice(np.arange(1, 6), n, p=p15)
    brand_specificity = rng.choice(np.arange(1, 6), n, p=p15)
    # 기존 팀 AI 역량 (잠재 s) → 관측 지수는 자기보고 오차 포함 [가정]
    s = zscore(0.5 * zscore(dm_latent) + 0.2 * np.log(team_size) + rng.normal(0, 0.8, n))
    team_ai_skill = np.round(zscore(s + rng.normal(0, 0.4, n)), 3)
    tech_shortage = (s < np.quantile(s, KLI_TECH_SHORTAGE)).astype(int)   # [KLI] 하위 49.8%
    # 예산 여유 (잠재) → 가용 예산 비율(% of 매출) [가정]
    slack = zscore(0.3 * size_z + rng.normal(0, 1, n))
    budget_ratio = np.round(np.exp(np.log(0.35) + 0.55 * slack), 3)        # 중앙값 0.35%
    budget_mkrw = np.round(revenue * budget_ratio, 1)                       # 억 원 × % = 백만 원
    cost_burden = (slack < np.quantile(slack, KLI_COST_BURDEN)).astype(int)  # [KLI] 하위 48.7%
    ceo_will = rng.normal(0, 1, n)
    return pd.DataFrame({
        "n_emp": n_emp, "industry": industry, "revenue_100m": np.round(revenue, 1),
        "digital_maturity": digital_maturity, "team_size": team_size, "content_volume": content_volume,
        "strategic_value": strategic_value, "brand_specificity": brand_specificity,
        "team_ai_skill": team_ai_skill, "tech_shortage": tech_shortage,
        "budget_ratio": budget_ratio, "budget_mkrw": budget_mkrw, "cost_burden": cost_burden,
        # 잠재변수 (관측 파일에서 제외)
        "_s": s, "_slack": slack, "_size_z": size_z, "_dm_z": zscore(dm_latent), "_retail": retail, "_ceo_will": ceo_will,
    })


def choose_strategy(rng: np.random.Generator, f: pd.DataFrame) -> np.ndarray:
    """비무작위 선택 (다항 로짓) [가정]. 예산 큰 회사가 채용(역인과), 고유성·팀 역량 높으면 육성."""
    h = f["brand_specificity"].to_numpy() - 3
    v = f["strategic_value"].to_numpy() - 3
    lb = zscore(np.log(f["budget_mkrw"].to_numpy()))
    u = np.column_stack([
        -0.2 + 0.5 * f["_s"] + 0.5 * h + 0.3 * np.log(f["team_size"]) + 0.3 * f["_ceo_will"],   # Build
        -0.6 + 0.9 * lb + 0.3 * v - 0.2 * h + 0.4 * f["_ceo_will"],                                # Buy
        np.zeros(len(f)),                                                                          # Borrow
    ])
    p = np.exp(u - u.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return np.array(STRATEGIES)[[rng.choice(3, p=row) for row in p]]


def potential_outcomes(rng: np.random.Generator, f: pd.DataFrame, prm: dict) -> pd.DataFrame:
    n = len(f)
    h = f["brand_specificity"].to_numpy() - 3
    v = f["strategic_value"].to_numpy() - 3
    s = f["_s"].to_numpy()
    s25 = np.quantile(s, 0.25)
    slack = f["_slack"].to_numpy()
    vol = f["content_volume"].to_numpy()
    lv = zscore(np.log(vol))
    ts = f["team_size"].to_numpy()
    budget = f["budget_mkrw"].to_numpy()
    eps = rng.normal(0, Y_NOISE_SD, n)
    common = Y_BASE + 2.0 * f["_dm_z"].to_numpy() + U_ON_Y * f["_ceo_will"].to_numpy() + eps
    skill_noise = rng.normal(0, SKILL_POST_NOISE_SD, n)
    # 비용 (시나리오 공통 구조, 난수는 시나리오별)
    cost_full = {
        "Buy": rng.normal(*COST_BUY, n),
        "Build": rng.normal(*COST_BUILD_FIXED, n) + COST_BUILD_PER_HEAD * ts,
        "Borrow": COST_BORROW_PER_PIECE * vol * 12 * rng.normal(1, 0.15, n),
    }
    out = {}
    for st in STRATEGIES:
        e = prm["effect"][st]
        eff = (e["a"] + e["bh"] * h + e["bv"] * v + e["bl"] * lv + e["bs_pos"] * np.maximum(s - s25, 0)
               + e.get("bk", 0.0) * np.minimum(slack, 0)
               + e.get("bvh", 0.0) * np.maximum(v, 0) * np.maximum(-h, 0))   # v2.1: 가치↑·고유성↓ 에서 외부 확보 우위 (H6)
        c = np.maximum(cost_full[st], COST_FLOOR)
        funded = np.minimum(1.0, budget / c)                     # 예산 충족률
        eff = eff * funded ** prm["divis"][st]
        skill_post = s + prm["skill_gain"][st] * funded + skill_noise
        attr = rng.binomial(1, prm["attrition"][st], n)
        loss = attr * ATTR_LOSS * (2 / (ts + 1)) * (1.0 if st == "Buy" else 0.5)
        out[f"Y_{st}"] = common + eff + LAMBDA_SKILL * skill_post - loss
        out[f"skillpost_{st}"] = skill_post
        out[f"cost_{st}"] = np.minimum(c, np.maximum(budget, COST_FLOOR))  # 실제 지출 = min(필요 비용, 예산)
        out[f"funded_{st}"] = funded
        out[f"attr_{st}"] = attr
        out[f"accept_{st}"] = 3.2 + prm["acceptance"][st] + 0.2 * f["_ceo_will"].to_numpy()
    return pd.DataFrame(out)


def realize(rng: np.random.Generator, f: pd.DataFrame, po: pd.DataFrame, strat: np.ndarray) -> pd.DataFrame:
    n = len(f)
    idx = np.array([STRATEGIES.index(x) for x in strat])
    pick = lambda pre: po[[f"{pre}_{x}" for x in STRATEGIES]].to_numpy()[np.arange(n), idx]
    obs = f[[c for c in f.columns if not c.startswith("_")]].copy()
    obs["strategy"] = strat
    y = pick("Y")
    cost = pick("cost")
    obs["time_saving_pct"] = np.round(y, 2)
    obs["cost_1y_mkrw"] = np.round(cost, 1)
    obs["cost_effectiveness"] = np.round(y / (cost / 10), 3)   # 절감률 %p / 비용 1천만 원
    obs["acceptance"] = np.round(np.clip(pick("accept") + rng.normal(0, 0.6, n), 1, 5), 2)
    obs["key_attrition"] = pick("attr").astype(int)
    sp = pick("skillpost")
    for k, lam in enumerate([0.85, 0.75, 0.70], start=1):
        obs[f"skill_post_{k}"] = np.round(lam * sp + rng.normal(0, np.sqrt(1 - lam**2), n), 3)
    return obs


def main() -> None:
    n_firms = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    out = ROOT / (sys.argv[3] if len(sys.argv) > 3 else "data_v2")
    out.mkdir(exist_ok=True)
    meta = {"n_firms": n_firms, "n_reps": n_reps, "base_seed": BASE_SEED, "scenarios": SCENARIOS,
            "y_base": Y_BASE, "y_noise_sd": Y_NOISE_SD, "lambda_skill": LAMBDA_SKILL, "u_on_y": U_ON_Y,
            "skill_post_noise_sd": SKILL_POST_NOISE_SD, "attr_loss": ATTR_LOSS,
            "cost_buy": COST_BUY, "cost_build_fixed": COST_BUILD_FIXED, "cost_build_per_head": COST_BUILD_PER_HEAD,
            "cost_borrow_per_piece": COST_BORROW_PER_PIECE, "kli_share_30_99": KLI_SHARE_30_99,
            "kli_tech_shortage": KLI_TECH_SHORTAGE, "kli_cost_burden": KLI_COST_BURDEN,
            "note": "가상데이터. 실제 기업 데이터 아님."}
    (out / "generation_params.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for si, (name, prm) in enumerate(SCENARIOS.items()):
        obs_all, truth_all = [], []
        for rep in range(n_reps):
            rf = np.random.default_rng([BASE_SEED, n_firms, rep])
            f = draw_firms(rf, n_firms)
            strat = choose_strategy(rf, f)
            ro = np.random.default_rng([BASE_SEED, n_firms, rep, si])
            po = potential_outcomes(ro, f, prm)
            obs = realize(ro, f, po, strat)
            obs.insert(0, "firm_id", np.arange(n_firms))
            obs.insert(0, "rep", rep)
            obs_all.append(obs)
            t = po.copy()
            t.insert(0, "firm_id", np.arange(n_firms))
            t.insert(0, "rep", rep)
            t["ceo_will"] = f["_ceo_will"].to_numpy()
            t["s_latent"] = f["_s"].to_numpy()
            truth_all.append(t)
        pd.concat(obs_all).to_csv(out / f"obs_{name}.csv", index=False, encoding="utf-8-sig")
        pd.concat(truth_all).round(4).to_csv(out / f"truth_{name}.csv", index=False, encoding="utf-8-sig")
        print(f"[{name}] {n_reps} reps x {n_firms} firms -> {out.name}")


if __name__ == "__main__":
    main()
