"""v2 분석: 마케팅 콘텐츠 직무의 AI 역량 확보 (Build / Buy / Borrow)  ※ 가상데이터

판정 기준은 report/00_pre_registration_v2.md (확정 2026-12-10)를 그대로 구현한다.
- analyze_dataset(d): 데이터셋 1개를 분석해 추정치·판정을 dict 로 반환 (v2_robustness.py 가 재사용)
- main(data_dir, out_dir): 시나리오별 rep 0 을 상세 분석해 표·그림 저장

실행: python src/v2_analyze.py [데이터 폴더] [출력 폴더]
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
STRATS = ["Build", "Buy", "Borrow"]
SESOI = 10.0          # 사전 해석 틀 v2 6절 (본인 확정 10%p)
CE_SESOI_SHARE = 0.20 # 비용 대비 성과 SESOI = 표본 평균 비용 대비 성과의 20% (운영 정의, 변경 기록 참조)
ATTR_GAP = 0.10       # 7절 NH2
Z = stats.norm.ppf(0.975)

COVS = ["log_emp", "log_rev", "retail", "service", "digital_maturity", "team_size", "log_volume",
        "strategic_value", "brand_specificity", "team_ai_skill", "log_budget_ratio"]


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy().reset_index(drop=True)
    d["log_emp"] = np.log(d.n_emp)
    d["log_rev"] = np.log(d.revenue_100m)
    d["retail"] = (d.industry == "retail").astype(float)
    d["service"] = (d.industry == "service").astype(float)
    d["log_volume"] = np.log(d.content_volume)
    d["log_budget_ratio"] = np.log(d.budget_ratio)
    for s in STRATS:
        d[s.lower()] = (d.strategy == s).astype(float)
    d["internal"] = d.build + d.buy
    return d


def cells(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """사전 해석 틀 5절의 조건 구간. 구간 경계는 표본 분위수로 정한다."""
    q_b = d.budget_ratio.quantile(1 / 3)
    q_b_hi = d.budget_ratio.quantile(2 / 3)
    q_s = d.team_ai_skill.quantile(0.25)
    return {
        "SPEC_HI": (d.brand_specificity >= 4).to_numpy(),      # H1
        "SPEC_LO": (d.brand_specificity <= 2).to_numpy(),
        "VALUE_HI_SPEC_LO": ((d.strategic_value >= 4) & (d.brand_specificity <= 2)).to_numpy(),  # H6 (v2.1)
        "BUDGET_LO": (d.budget_ratio <= q_b).to_numpy(),       # H3
        "BUDGET_HI": (d.budget_ratio >= q_b_hi).to_numpy(),
        "SKILL_LO": (d.team_ai_skill <= q_s).to_numpy(),       # H4
        "ALL": np.ones(len(d), bool),
    }


def design(d: pd.DataFrame, flexible: bool = False) -> np.ndarray:
    X = d[COVS].to_numpy(float)
    if flexible:  # 결과모형: 2차항·상호작용 (참값 구조를 모른다고 가정한 범용 형태)
        h, sk, lb, lv = (d[c].to_numpy(float) for c in ["brand_specificity", "team_ai_skill", "log_budget_ratio", "log_volume"])
        X = np.column_stack([X, h**2, sk**2, lb**2, lv**2, h * sk, h * lb, sk * lb, lv * lb, np.maximum(sk - np.quantile(sk, 0.25), 0)])
    return np.column_stack([np.ones(len(d)), X])


def propensity(d: pd.DataFrame) -> np.ndarray:
    X = d[COVS].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    m = LogisticRegression(C=1e6, max_iter=5000)
    m.fit(X, d.strategy.map({s: i for i, s in enumerate(STRATS)}))
    return m.predict_proba(X)


def ipw_weights(d: pd.DataFrame, e: np.ndarray, trim: bool = True) -> np.ndarray:
    idx = d.strategy.map({s: i for i, s in enumerate(STRATS)}).to_numpy()
    w = 1 / e[np.arange(len(d)), idx]
    if trim:
        lo, hi = np.percentile(w, [1, 99])
        w = np.clip(w, lo, hi)
    return w


def eb_weights(d: pd.DataFrame) -> np.ndarray:
    """엔트로피 균형 (Hainmueller, 2012): 방식 집단마다 공변량 평균을 전체 평균에 맞춘다."""
    from scipy.optimize import minimize
    X = d[COVS].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    w = np.zeros(len(d))
    for s in STRATS:
        m = (d.strategy == s).to_numpy()
        Xs = X[m]
        f = lambda lam: np.log(np.exp(Xs @ lam).sum())
        g = lambda lam: (np.exp(Xs @ lam)[:, None] * Xs).sum(0) / np.exp(Xs @ lam).sum()
        lam = minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS", options={"gtol": 1e-10, "maxiter": 3000}).x
        ws = np.exp(Xs @ lam)
        w[m] = ws / ws.sum() * len(d)
    return w


def aipw_scores(d: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    X = design(d, flexible=True)
    phi = np.zeros((len(d), 3))
    for j, s in enumerate(STRATS):
        m = (d.strategy == s).to_numpy()
        beta, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        mu = X @ beta
        phi[:, j] = mu + m * w * (y - mu)
    return phi


def contrast(phi: np.ndarray, mask: np.ndarray, a: str, b: str | None) -> dict:
    ia = STRATS.index(a)
    if b is None:
        others = [j for j in range(3) if j != ia]
        diff = phi[mask, ia] - phi[mask][:, others].mean(1)
    else:
        diff = phi[mask, ia] - phi[mask, STRATS.index(b)]
    est, se = diff.mean(), diff.std(ddof=1) / np.sqrt(mask.sum())
    p = 2 * (1 - stats.norm.cdf(abs(est / se)))
    return {"est": est, "se": se, "lo": est - Z * se, "hi": est + Z * se, "p": p, "n": int(mask.sum())}


def judge(c: dict, sesoi: float = SESOI) -> str:
    if c["lo"] > 0 and c["est"] >= sesoi:
        return "우위"
    if c["hi"] < 0 and c["est"] <= -sesoi:
        return "열위"
    if c["lo"] > -sesoi and c["hi"] < sesoi:
        return "동등"
    return "판정불가"


def flip(j: str) -> str:
    return {"우위": "열위", "열위": "우위"}.get(j, j)


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def smd_balance(d: pd.DataFrame, w: np.ndarray | None) -> pd.DataFrame:
    rows = []
    for c in COVS:
        x, sd = d[c].to_numpy(float), d[c].std()
        for s in STRATS:
            m = (d.strategy == s).to_numpy()
            ww = np.ones(m.sum()) if w is None else w[m]
            rows.append({"covariate": c, "strategy": s, "smd": (np.average(x[m], weights=ww) - x.mean()) / sd})
    return pd.DataFrame(rows)


def wls_interaction(d: pd.DataFrame, w: np.ndarray, yname: str, main: list[str], inter: str, a: str, b: str) -> dict:
    import statsmodels.api as sm
    X = d[COVS].copy()
    for m in main:
        X[m] = d[m]
    X[inter] = d[a] * (d[b] - d[b].mean())
    fit = sm.WLS(d[yname], sm.add_constant(X), weights=w).fit(cov_type="HC3")
    est, se = fit.params[inter], fit.bse[inter]
    return {"est": est, "se": se, "lo": est - Z * se, "hi": est + Z * se, "p": fit.pvalues[inter]}


SEM_DESC = """
SkillPost =~ skill_post_1 + skill_post_2 + skill_post_3
SkillPost ~ build + buy + team_ai_skill + digital_maturity + log_budget_ratio + log_emp
y10 ~ SkillPost + build + buy + team_ai_skill + digital_maturity + log_budget_ratio + log_emp + retail + brand_specificity + log_volume
"""


def _srmr(model) -> float:
    sigma = model.calc_sigma()[0]
    s = model.mx_cov
    sd = np.sqrt(np.diag(s))
    r = (s - sigma) / np.outer(sd, sd)
    li = np.tril_indices_from(r)
    return float(np.sqrt(np.mean(r[li] ** 2)))


def h5_sem(d: pd.DataFrame, n_boot: int = 0, seed: int = 0) -> dict:
    """방식 → 사후 팀 AI 역량(잠재) → 절감률. n_boot>0 부트스트랩, 0 이면 몬테카를로 CI."""
    import semopy
    dd = d.assign(y10=d.time_saving_pct / 10)

    def fit(df):
        m = semopy.Model(SEM_DESC)
        m.fit(df)
        est = m.inspect()
        g = lambda l, r: est[(est.lval == l) & (est.rval == r) & (est.op == "~")].iloc[0]
        return m, g("SkillPost", "build"), g("SkillPost", "buy"), g("y10", "SkillPost"), g("y10", "build"), g("y10", "buy")

    m, a_bu, a_by, b, c_bu, c_by = fit(dd)
    st = semopy.calc_stats(m).T["Value"]
    out = {"a_build": a_bu.Estimate, "a_buy": a_by.Estimate, "b": b.Estimate * 10,
           "direct_build": c_bu.Estimate * 10, "direct_buy": c_by.Estimate * 10,
           "ind_build": a_bu.Estimate * b.Estimate * 10, "ind_buy": a_by.Estimate * b.Estimate * 10,
           "cfi": float(st["CFI"]), "rmsea": float(st["RMSEA"]), "srmr": _srmr(m), "chi2": float(st["chi2"]), "dof": float(st["DoF"])}
    rng = np.random.default_rng(seed)
    if n_boot > 0:
        draws = []
        for _ in range(n_boot):
            bs = dd.sample(len(dd), replace=True, random_state=rng.integers(1e9))
            try:
                _, a1, a2, bb, *_ = fit(bs)
                draws.append((a1.Estimate * bb.Estimate * 10, a2.Estimate * bb.Estimate * 10))
            except Exception:
                continue
        draws = np.array(draws)
        out["boot_ok"] = len(draws)
    else:
        f = lambda r: float(r["Std. Err"])
        na, ny, nb = (rng.normal(x.Estimate, f(x), 20000) for x in (a_bu, a_by, b))
        draws = np.column_stack([na * nb * 10, ny * nb * 10])
    out["ind_build_lo"], out["ind_build_hi"] = np.percentile(draws[:, 0], [2.5, 97.5])
    out["ind_buy_lo"], out["ind_buy_hi"] = np.percentile(draws[:, 1], [2.5, 97.5])
    return out


def analyze_dataset(raw: pd.DataFrame, n_boot: int = 0, seed: int = 0, with_sem: bool = True) -> dict:
    d = prep(raw)
    y = d.time_saving_pct.to_numpy()
    e = propensity(d)
    w_ipw = ipw_weights(d, e)
    w = eb_weights(d)
    phi = aipw_scores(d, y, w)
    phi_ce = aipw_scores(d, d.cost_effectiveness.to_numpy(), w)
    phi_attr = aipw_scores(d, d.key_attrition.to_numpy(float), w)
    phi_acc = aipw_scores(d, d.acceptance.to_numpy(), w)
    ce_sesoi = CE_SESOI_SHARE * d.cost_effectiveness.mean()
    M = cells(d)
    R: dict = {"ce_sesoi": ce_sesoi}

    R["overlap_extreme_share"] = float(((e < 0.05) | (e > 0.95)).any(1).mean())
    R["max_abs_smd_raw"] = float(smd_balance(d, None).smd.abs().max())
    R["max_abs_smd_ipw_trim"] = float(smd_balance(d, w_ipw).smd.abs().max())
    R["max_abs_smd_weighted"] = float(smd_balance(d, w).smd.abs().max())
    R["balance_ok"] = R["max_abs_smd_weighted"] < 0.1
    R["eb_ess_min"] = float(min(w[(d.strategy == s).to_numpy()].sum() ** 2 / (w[(d.strategy == s).to_numpy()] ** 2).sum() for s in STRATS))

    pairs = [("Build", "Buy"), ("Build", "Borrow"), ("Buy", "Borrow")]
    for cell, m in M.items():
        for a, b in pairs:
            c = contrast(phi, m, a, b)
            R.update({f"{cell}_{a}-{b}_{k}": v for k, v in c.items()})
            R[f"{cell}_{a}-{b}_judge"] = judge(c)

    # H1: 고유성 높음 → Build 가 Buy·Borrow 모두에 우위
    j1 = [R["SPEC_HI_Build-Buy_judge"], R["SPEC_HI_Build-Borrow_judge"]]
    R["H1"] = "지지" if all(j == "우위" for j in j1) else ("기각" if any(j == "열위" for j in j1) else "판정불가")
    R["H1_holm_p"] = holm([R["SPEC_HI_Build-Buy_p"], R["SPEC_HI_Build-Borrow_p"]])

    # H6 (v2.1): 가치 높음·고유성 낮음 → Buy 가 Build·Borrow 모두에 우위
    j6 = [flip(R["VALUE_HI_SPEC_LO_Build-Buy_judge"]), R["VALUE_HI_SPEC_LO_Buy-Borrow_judge"]]
    R["H6"] = "지지" if all(j == "우위" for j in j6) else ("기각" if any(j == "열위" for j in j6) else "판정불가")

    # H2: 업무량 × 내부화 → 비용 대비 성과 (상호작용 > 0)
    h2 = wls_interaction(d, w, "cost_effectiveness", ["build", "buy"], "internal_x_lvol", "internal", "log_volume")
    R.update({f"H2_inter_{k}": v for k, v in h2.items()})
    R["H2"] = "지지" if h2["lo"] > 0 else ("기각" if h2["hi"] < 0 else "판정불가")

    # H3: 예산 비율 하위 1/3 → 비용 대비 성과에서 Borrow 가 Build·Buy 모두에 우위
    c3 = {b: contrast(phi_ce, M["BUDGET_LO"], "Borrow", b) for b in ["Build", "Buy"]}
    for b, c in c3.items():
        R.update({f"H3_CE_Borrow-{b}_{k}": v for k, v in c.items()})
        R[f"H3_CE_Borrow-{b}_judge"] = judge(c, ce_sesoi)
    j3 = [R["H3_CE_Borrow-Build_judge"], R["H3_CE_Borrow-Buy_judge"]]
    R["H3"] = "지지" if all(j == "우위" for j in j3) else ("기각" if any(j == "열위" for j in j3) else "판정불가")

    # H4: 위탁 × 팀 AI 역량 상호작용 > 0 이고, 역량 하위 25% 에서 위탁이 우위가 아님(CI 하한 ≤ 0)
    h4 = wls_interaction(d, w, "time_saving_pct", ["build", "buy"], "borrow_x_skill", "borrow", "team_ai_skill")
    R.update({f"H4_inter_{k}": v for k, v in h4.items()})
    cl = contrast(phi, M["SKILL_LO"], "Borrow", None)
    R.update({f"H4_low_{k}": v for k, v in cl.items()})
    R["H4_low_judge"] = judge(cl)
    if h4["lo"] > 0 and cl["lo"] <= 0:
        R["H4"] = "지지"
    elif h4["hi"] < 0 or R["H4_low_judge"] == "우위":
        R["H4"] = "기각"
    else:
        R["H4"] = "판정불가"

    if with_sem:
        try:
            s = h5_sem(d, n_boot=n_boot, seed=seed)
            R.update({f"H5_{k}": v for k, v in s.items()})
            fit_ok = s["cfi"] >= 0.95 and s["rmsea"] <= 0.06 and s["srmr"] <= 0.08
            R["H5_fit_ok"] = fit_ok
            excl0 = s["ind_build_lo"] > 0
            R["H5"] = ("지지" if excl0 else "기각") if fit_ok else "해석불가(적합 미달)"
        except Exception as ex:
            R["H5"] = f"추정실패: {type(ex).__name__}"

    # 7절: 채용 불필요 기준
    buy_sup = {}
    for cell in M:
        buy_sup[cell] = flip(R[f"{cell}_Build-Buy_judge"]) == "우위" and R[f"{cell}_Buy-Borrow_judge"] == "우위"
    R["buy_superior_cells"] = ",".join(k for k, v in buy_sup.items() if v)
    R["NH1_buy_never_superior"] = not any(buy_sup.values())
    ca = {b: contrast(phi_attr, M["ALL"], "Buy", b) for b in ["Build", "Borrow"]}
    for b, c in ca.items():
        R.update({f"attr_Buy-{b}_{k}": c[k] for k in ["est", "lo", "hi"]})
    R["NH2_attrition_flag"] = all(c["est"] >= ATTR_GAP and c["lo"] > 0 for c in ca.values())
    R["NH3_lowbudget_buy_not_superior"] = not buy_sup["BUDGET_LO"]
    R["NO_HIRE_general"] = R["NH1_buy_never_superior"]
    # 직원 영향 (보고 의무): 수용도·이탈 방식 간 차이, 작은 팀(≤2명)의 채용 이탈 손실
    for b in ["Build", "Borrow"]:
        c = contrast(phi_acc, M["ALL"], "Buy", b)
        R.update({f"accept_Buy-{b}_{k}": c[k] for k in ["est", "lo", "hi"]})
    small = (d.team_size <= 2) & (d.strategy == "Buy")
    R["smallteam_buy_attr_gap"] = float(d.loc[small & (d.key_attrition == 1), "time_saving_pct"].mean()
                                        - d.loc[small & (d.key_attrition == 0), "time_saving_pct"].mean()) if small.sum() > 5 else np.nan

    # 추정법 비교 (전체 Build−Buy)
    nv = d.groupby("strategy").time_saving_pct.mean()
    R["cmp_naive_Build-Buy"] = nv["Build"] - nv["Buy"]
    X = np.column_stack([design(d), d.build, d.buy])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    R["cmp_ols_Build-Buy"] = beta[-2] - beta[-1]
    ip = [np.average(y[(d.strategy == s).to_numpy()], weights=w_ipw[(d.strategy == s).to_numpy()]) for s in STRATS]
    R["cmp_ipw_Build-Buy"] = ip[0] - ip[1]
    R["cmp_dr_eb_Build-Buy"] = R["ALL_Build-Buy_est"]
    return R


def truth_for(raw: pd.DataFrame, tr: pd.DataFrame) -> dict:
    d = prep(raw).merge(tr, on=["rep", "firm_id"])
    M = cells(d)
    T = {}
    for cell, m in M.items():
        for a, b in [("Build", "Buy"), ("Build", "Borrow"), ("Buy", "Borrow")]:
            T[f"{cell}_{a}-{b}"] = float((d.loc[m, f"Y_{a}"] - d.loc[m, f"Y_{b}"]).mean())
    ce = {s: d[f"Y_{s}"] / (d[f"cost_{s}"] / 10) for s in STRATS}
    for b in ["Build", "Buy"]:
        T[f"H3_CE_Borrow-{b}"] = float((ce["Borrow"] - ce[b])[M["BUDGET_LO"]].mean())
    lo = M["SKILL_LO"]
    T["H4_low"] = float((d.Y_Borrow - (d.Y_Build + d.Y_Buy) / 2)[lo].mean())
    return T


def main(data_dir: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    out_dir.mkdir(exist_ok=True)
    CAP = "※ 가상데이터(규모 분포·장애요인 비율은 공개 통계로 보정). 실제 기업 데이터 아님."

    summary = {}
    for sc in ["theory", "null", "reverse"]:
        raw = pd.read_csv(data_dir / f"obs_{sc}.csv").query("rep == 0")
        R = analyze_dataset(raw, n_boot=5000 if sc == "theory" else 1000, seed=1)
        T = truth_for(raw, pd.read_csv(data_dir / f"truth_{sc}.csv").query("rep == 0"))
        summary[sc] = {"result": R, "truth": T}
        print(f"[{sc}] H1={R['H1']} H2={R['H2']} H3={R['H3']} H4={R['H4']} H5={R.get('H5')} H6={R['H6']} NO_HIRE={R['NO_HIRE_general']}")
    (out_dir / "rep0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    raw = pd.read_csv(data_dir / "obs_theory.csv").query("rep == 0")
    d = prep(raw)
    e = propensity(d)
    w = eb_weights(d)
    w_ipw = ipw_weights(d, e)
    R, T = summary["theory"]["result"], summary["theory"]["truth"]
    M = cells(d)

    # (1) 선택 모형
    Xs = sm.add_constant(d[COVS])
    mn = sm.MNLogit(d.strategy.map({"Borrow": 0, "Build": 1, "Buy": 2}), Xs).fit(disp=0)
    ci = mn.conf_int()
    rows = []
    for j, s in enumerate(["Build", "Buy"]):
        cij = ci.xs(str(j + 1), level=0) if str(j + 1) in ci.index.get_level_values(0) else ci.xs(j + 1, level=0)
        for v in Xs.columns:
            rows.append({"vs_Borrow": s, "variable": v, "coef": mn.params.iloc[:, j][v], "odds_ratio": np.exp(mn.params.iloc[:, j][v]),
                         "ci_lo": cij.loc[v].iloc[0], "ci_hi": cij.loc[v].iloc[1], "p": mn.pvalues.iloc[:, j][v]})
    pd.DataFrame(rows).round(4).to_csv(out_dir / "t1_choice_mnlogit.csv", index=False, encoding="utf-8-sig")

    # (2) 균형
    b0, b1, b2 = smd_balance(d, None), smd_balance(d, w), smd_balance(d, w_ipw).rename(columns={"smd": "smd_ipw_trim"})
    bal = b0.merge(b1, on=["covariate", "strategy"], suffixes=("_raw", "_weighted")).merge(b2, on=["covariate", "strategy"])
    bal.round(3).to_csv(out_dir / "t2_balance_smd.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for s, mk in zip(STRATS, "os^"):
        q = bal[bal.strategy == s]
        ax.scatter(q.smd_raw.abs(), q.covariate, marker=mk, facecolors="none", edgecolors="gray", label=f"{s} 가중 전")
        ax.scatter(q.smd_ipw_trim.abs(), q.covariate, marker=mk, c="lightcoral", s=14, label=f"{s} 역확률가중")
        ax.scatter(q.smd_weighted.abs(), q.covariate, marker=mk, label=f"{s} 엔트로피 균형")
    ax.axvline(0.1, ls="--", c="k", lw=1)
    ax.set_xlabel("|표준화 평균차|  (기준선 0.1)")
    ax.set_title("그림 1. 가중 방법별 공변량 균형")
    ax.legend(fontsize=7, ncol=2)
    fig.text(0.01, 0.005, CAP, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / "f1_balance.png", dpi=150)
    plt.close(fig)

    # (3) 판정표
    rows = []
    for cell in ["SPEC_HI", "SPEC_LO", "VALUE_HI_SPEC_LO", "BUDGET_LO", "BUDGET_HI", "SKILL_LO", "ALL"]:
        for pr in ["Build-Buy", "Build-Borrow", "Buy-Borrow"]:
            k = f"{cell}_{pr}"
            rows.append({"구간": cell, "대비": pr, "n": R[f"{k}_n"], "추정(%p)": R[f"{k}_est"], "CI하한": R[f"{k}_lo"],
                         "CI상한": R[f"{k}_hi"], "판정": R[f"{k}_judge"], "참값": T[k]})
    for b in ["Build", "Buy"]:
        k = f"H3_CE_Borrow-{b}"
        rows.append({"구간": "BUDGET_LO(비용대비)", "대비": f"Borrow-{b}", "n": R[f"{k}_n"], "추정(%p)": R[f"{k}_est"],
                     "CI하한": R[f"{k}_lo"], "CI상한": R[f"{k}_hi"], "판정": R[f"{k}_judge"], "참값": T[k]})
    rows.append({"구간": "SKILL_LO", "대비": "Borrow-나머지", "n": R["H4_low_n"], "추정(%p)": R["H4_low_est"],
                 "CI하한": R["H4_low_lo"], "CI상한": R["H4_low_hi"], "판정": R["H4_low_judge"], "참값": T["H4_low"]})
    pd.DataFrame(rows).round(2).to_csv(out_dir / "t3_contrasts_theory_rep0.csv", index=False, encoding="utf-8-sig")

    # (4) 그림 2: 조건별 방식 성과
    phi = aipw_scores(d, d.time_saving_pct.to_numpy(), w)
    phi_ce = aipw_scores(d, d.cost_effectiveness.to_numpy(), w)
    tr = pd.read_csv(data_dir / "truth_theory.csv").query("rep == 0").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    panels = [("SPEC_HI", "브랜드 고유성 높음 (H1)", phi, "Y", "건당 제작시간 절감률(%)"),
              ("VALUE_HI_SPEC_LO", "가치 높음·고유성 낮음 (H6)", phi, "Y", None),
              ("BUDGET_LO", "예산 비율 하위 1/3 (H3)", phi_ce, "CE", "비용 1천만 원당 절감률(%p)")]
    for ax, (cell, title, P, kind, ylab) in zip(axes, panels):
        m = M[cell]
        for j, s in enumerate(STRATS):
            v = P[m, j]
            mu, se = v.mean(), v.std(ddof=1) / np.sqrt(m.sum())
            ax.errorbar(j, mu, yerr=Z * se, fmt="o", capsize=4)
            tv = tr.loc[m, f"Y_{s}"] if kind == "Y" else tr.loc[m, f"Y_{s}"] / (tr.loc[m, f"cost_{s}"] / 10)
            ax.scatter(j, tv.mean(), marker="x", c="k", zorder=3)
        ax.set_xticks(range(3), STRATS)
        ax.set_title(title, fontsize=10)
        if ylab:
            ax.set_ylabel(ylab + "  ●추정 ×참값")
    fig.suptitle("그림 2. 조건별 방식 성과 (이중강건·엔트로피 균형, 95% CI)", fontsize=11)
    fig.text(0.01, 0.005, CAP, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_dir / "f2_condition_effects.png", dpi=150)
    plt.close(fig)

    # (5) 그림 3: H2 업무량 사분위별 내부화 − 위탁 (비용 대비 성과), H4 팀 역량 사분위별 위탁 − 나머지
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    qv = pd.qcut(d.log_volume.rank(method="first"), 4, labels=["Q1(적음)", "Q2", "Q3", "Q4(많음)"])
    for i, lab in enumerate(qv.cat.categories):
        m = (qv == lab).to_numpy()
        diff = (phi_ce[m, 0] + phi_ce[m, 1]) / 2 - phi_ce[m, 2]
        axes[0].errorbar(i, diff.mean(), yerr=Z * diff.std(ddof=1) / np.sqrt(m.sum()), fmt="o", capsize=4, c="C0")
    axes[0].axhline(0, c="k", lw=1)
    axes[0].set_xticks(range(4), qv.cat.categories)
    axes[0].set_ylabel("내부화 - 위탁 (비용 1천만 원당 %p)")
    axes[0].set_title("H2: 월 콘텐츠 업무량별", fontsize=10)
    qs = pd.qcut(d.team_ai_skill, 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
    for i, lab in enumerate(qs.cat.categories):
        c = contrast(phi, (qs == lab).to_numpy(), "Borrow", None)
        axes[1].errorbar(i, c["est"], yerr=Z * c["se"], fmt="o", capsize=4, c="C2")
    axes[1].axhline(0, c="k", lw=1)
    axes[1].axhspan(-SESOI, SESOI, color="gray", alpha=0.12, label="±최소 의미 효과(10%p)")
    axes[1].set_xticks(range(4), qs.cat.categories)
    axes[1].set_ylabel("위탁 - 나머지 평균 (%p)")
    axes[1].set_title("H4: 기존 팀 AI 역량별", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.suptitle("그림 3. 업무량과 팀 역량에 따른 방식 간 차이 (95% CI)", fontsize=11)
    fig.text(0.01, 0.005, CAP, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_dir / "f3_volume_skill.png", dpi=150)
    plt.close(fig)

    # (6) 가정 점검
    Xv = sm.add_constant(d[COVS])
    vif = pd.DataFrame({"variable": COVS, "VIF": [variance_inflation_factor(Xv.values, i + 1) for i in range(len(COVS))]})
    vif.round(2).to_csv(out_dir / "t4_vif.csv", index=False, encoding="utf-8-sig")
    Xo = sm.add_constant(pd.concat([d[COVS], d[["build", "buy"]]], axis=1))
    ols = sm.OLS(d.time_saving_pct, Xo).fit()
    bp = het_breuschpagan(ols.resid, Xo)
    jb = stats.jarque_bera(ols.resid)
    sw = stats.shapiro(ols.resid)
    checks = {"breusch_pagan_LM": bp[0], "breusch_pagan_p": bp[1], "jarque_bera": jb.statistic, "jarque_bera_p": jb.pvalue,
              "shapiro_W": sw.statistic, "shapiro_p": sw.pvalue, "max_VIF": vif.VIF.max(),
              "overlap_extreme_share": R["overlap_extreme_share"], "max_smd_raw": R["max_abs_smd_raw"],
              "max_smd_ipw_trim": R["max_abs_smd_ipw_trim"], "max_smd_eb": R["max_abs_smd_weighted"], "eb_ess_min": R["eb_ess_min"]}
    (out_dir / "t5_assumption_checks.json").write_text(json.dumps(checks, indent=1, default=float), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(4, 4))
    stats.probplot(ols.resid, plot=ax)
    ax.set_title("그림 A1. OLS 잔차 Q-Q")
    fig.text(0.01, 0.005, CAP, fontsize=5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "fA1_qq.png", dpi=150)
    plt.close(fig)

    # (7) E-value (표준화 차이 → 근사 위험비 exp(0.91 d), VanderWeele & Ding 2017) [원문 확인 필요]
    sd_y = d.time_saving_pct.std()
    ev = []
    for k in ["SPEC_HI_Build-Buy", "SPEC_HI_Build-Borrow", "VALUE_HI_SPEC_LO_Build-Buy", "VALUE_HI_SPEC_LO_Buy-Borrow"]:
        for part in (["est", "lo"] if R[f"{k}_est"] > 0 else ["est", "hi"]):
            dv = abs(R[f"{k}_{part}"]) / sd_y
            rr = np.exp(0.91 * dv)
            ev.append({"contrast": k, "part": part, "d": dv, "RR_approx": rr, "E_value": rr + np.sqrt(rr * (rr - 1))})
    pd.DataFrame(ev).round(3).to_csv(out_dir / "t6_evalue.csv", index=False, encoding="utf-8-sig")
    print("outputs:", sorted(p.name for p in out_dir.iterdir()))


if __name__ == "__main__":
    dd = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data_v2")
    oo = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "outputs_v2")
    main(dd, oo)
