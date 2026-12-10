"""분석: 중소기업 AX 인력전략 (Build / Buy / Borrow)  ※ 가상데이터

판정 기준은 report/00_pre_registration.md 를 그대로 구현한다.
- analyze_dataset(d): 데이터셋 1개(반복 1회)를 분석해 추정치·판정을 dict 로 반환 (robustness.py 가 재사용)
- main(): 대표 데이터(이론 시나리오 rep 0 + 다른 시나리오 rep 0)를 상세 분석해 outputs/ 에 표·그림 저장

실행: python src/analyze.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
STRATS = ["Build", "Buy", "Borrow"]
SESOI = 5.0          # 사전 해석 틀 4.1 (본인 확정)
ATTR_GAP = 0.10      # 사전 해석 틀 5절 (본인 확정)
Z = stats.norm.ppf(0.975)

# 조건 구간 (사전 해석 틀 4.2에서 고정)
CELLS = {
    "H1": lambda d: (d.strategic_value >= 4) & (d.specificity >= 4),
    "H2": lambda d: (d.strategic_value >= 4) & (d.specificity <= 2),
    "H3": lambda d: d.strategic_value <= 2,
    "ALL": lambda d: pd.Series(True, index=d.index),
}
COVS = ["log_emp", "ict", "service", "digital_maturity", "it_ratio", "absorptive_pre",
        "fin_slack", "strategic_value", "specificity"]


# ── 전처리 ─────────────────────────────────────────────
def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy().reset_index(drop=True)
    d["log_emp"] = np.log(d.n_emp)
    d["ict"] = (d.industry == "ict").astype(float)
    d["service"] = (d.industry == "service").astype(float)
    d["it_ratio"] = d.it_staff / d.n_emp * 100
    for s in STRATS:
        d[s.lower()] = (d.strategy == s).astype(float)
    return d


def design(d: pd.DataFrame, flexible: bool = False) -> np.ndarray:
    X = d[COVS].to_numpy(float)
    if flexible:  # 결과모형: 2차항·역량 특성 상호작용 (참값 구조를 모른다고 가정한 범용 형태)
        sv, sp, ac = d.strategic_value.to_numpy(float), d.specificity.to_numpy(float), d.absorptive_pre.to_numpy(float)
        X = np.column_stack([X, sv**2, sp**2, ac**2, sv * sp, sv * ac, sp * ac])
    return np.column_stack([np.ones(len(d)), X])


# ── 성향점수·AIPW ─────────────────────────────────────────
def propensity(d: pd.DataFrame) -> np.ndarray:
    X = d[COVS].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    m = LogisticRegression(C=1e6, max_iter=5000)
    m.fit(X, d.strategy.map({s: i for i, s in enumerate(STRATS)}))
    return m.predict_proba(X)  # 열 순서 = STRATS


def ipw_weights(d: pd.DataFrame, e: np.ndarray, trim: bool = True) -> np.ndarray:
    """관측된 전략의 역확률 가중치. 사전 해석 틀 4.1: 1·99 백분위 절단."""
    idx = d.strategy.map({s: i for i, s in enumerate(STRATS)}).to_numpy()
    w = 1 / e[np.arange(len(d)), idx]
    if trim:
        lo, hi = np.percentile(w, [1, 99])
        w = np.clip(w, lo, hi)
    return w


def eb_weights(d: pd.DataFrame) -> np.ndarray:
    """엔트로피 균형 가중치 (Hainmueller, 2012): 전략 집단마다 공변량 평균을 전체 표본 평균에 정확히 맞춘다.
    반환값은 기업별 가중치(자기 집단 안에서 합 = n), 즉 1/성향점수와 같은 척도."""
    from scipy.optimize import minimize
    X = d[COVS].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)   # 전체 평균 = 0 이 목표
    w = np.zeros(len(d))
    for s in STRATS:
        m = (d.strategy == s).to_numpy()
        Xs = X[m]
        f = lambda lam: np.log(np.exp(Xs @ lam).sum())
        g = lambda lam: (np.exp(Xs @ lam)[:, None] * Xs).sum(0) / np.exp(Xs @ lam).sum()
        lam = minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000}).x
        ws = np.exp(Xs @ lam)
        w[m] = ws / ws.sum() * len(d)
    return w


def aipw_scores(d: pd.DataFrame, e: np.ndarray | None, y: np.ndarray, trim: bool = True,
                w: np.ndarray | None = None) -> np.ndarray:
    """기업별 이중강건 의사결과 (n × 3). 구간 평균의 차이가 구간 평균처리효과 추정치.
    w 를 주면 그 가중치(엔트로피 균형)를, 아니면 역확률가중치(성향점수 e)를 쓴다."""
    X = design(d, flexible=True)
    if w is None:
        w = ipw_weights(d, e, trim)
    phi = np.zeros((len(d), 3))
    for j, s in enumerate(STRATS):
        m = (d.strategy == s).to_numpy()
        beta, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        mu = X @ beta
        phi[:, j] = mu + m * w * (y - mu)
    return phi


def contrast(phi: np.ndarray, mask: np.ndarray, a: str, b: str | None) -> dict:
    """a − b (b=None 이면 a − 나머지 둘의 평균)."""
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
    """사전 해석 틀 4.1"""
    if c["lo"] > 0 and c["est"] >= sesoi:
        return "우위"
    if c["hi"] < 0 and c["est"] <= -sesoi:
        return "열위"
    if c["lo"] > -sesoi and c["hi"] < sesoi:
        return "동등"
    return "판정불가"


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def smd_balance(d: pd.DataFrame, w: np.ndarray | None) -> pd.DataFrame:
    """각 전략 집단의 (가중) 평균과 전체 평균의 표준화 차이."""
    rows = []
    for c in COVS:
        x, sd = d[c].to_numpy(float), d[c].std()
        for s in STRATS:
            m = (d.strategy == s).to_numpy()
            ww = np.ones(m.sum()) if w is None else w[m]
            rows.append({"covariate": c, "strategy": s, "smd": (np.average(x[m], weights=ww) - x.mean()) / sd})
    return pd.DataFrame(rows)


# ── 가설별 분석 ───────────────────────────────────────────
def h4_moderation(d: pd.DataFrame, w: np.ndarray) -> dict:
    import statsmodels.api as sm
    X = d[COVS].copy()
    X["borrow"] = d.borrow
    X["borrow_x_ac"] = d.borrow * d.absorptive_pre
    fit = sm.WLS(d.time_saving_pct, sm.add_constant(X), weights=w).fit(cov_type="HC3")
    b, se = fit.params["borrow_x_ac"], fit.bse["borrow_x_ac"]
    return {"est": b, "se": se, "lo": b - Z * se, "hi": b + Z * se, "p": fit.pvalues["borrow_x_ac"]}


SEM_DESC = """
ACpost =~ ac_post_1 + ac_post_2 + ac_post_3
ACpost ~ build + buy + absorptive_pre + digital_maturity + fin_slack + log_emp
y10 ~ ACpost + build + buy + absorptive_pre + digital_maturity + fin_slack + log_emp + ict + strategic_value + specificity
"""


def _srmr(model) -> float:
    sigma = model.calc_sigma()[0]
    s = model.mx_cov
    sd = np.sqrt(np.diag(s))
    r = (s - sigma) / np.outer(sd, sd)
    li = np.tril_indices_from(r)
    return float(np.sqrt(np.mean(r[li] ** 2)))


def h5_sem(d: pd.DataFrame, n_boot: int = 0, seed: int = 0) -> dict:
    """전략 → 사후 흡수역량(잠재) → 절감률. 간접효과 = a(전략→AC) × b(AC→Y).
    n_boot>0 이면 부트스트랩 백분위 CI, 0이면 몬테카를로 CI(반복 검증용, 사전 해석 틀 변경 기록 참조)."""
    import semopy
    dd = d.assign(y10=d.time_saving_pct / 10)  # 수치 안정용 척도 변환, 결과는 %p로 환산

    def fit(df):
        m = semopy.Model(SEM_DESC)
        m.fit(df)
        est = m.inspect()
        g = lambda l, r: est[(est.lval == l) & (est.rval == r) & (est.op == "~")].iloc[0]
        return m, g("ACpost", "build"), g("ACpost", "buy"), g("y10", "ACpost"), g("y10", "build"), g("y10", "buy")

    m, a_bu, a_by, b, c_bu, c_by = fit(dd)
    st = semopy.calc_stats(m).T["Value"]
    out = {"a_build": a_bu.Estimate, "a_buy": a_by.Estimate, "b": b.Estimate * 10,
           "direct_build": c_bu.Estimate * 10, "direct_buy": c_by.Estimate * 10,
           "ind_build": a_bu.Estimate * b.Estimate * 10, "ind_buy": a_by.Estimate * b.Estimate * 10,
           "cfi": float(st["CFI"]), "rmsea": float(st["RMSEA"]), "srmr": _srmr(m), "chi2": float(st["chi2"]),
           "dof": float(st["DoF"])}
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
        na = rng.normal(a_bu.Estimate, f(a_bu), 20000)
        ny = rng.normal(a_by.Estimate, f(a_by), 20000)
        nb = rng.normal(b.Estimate, f(b), 20000)
        draws = np.column_stack([na * nb * 10, ny * nb * 10])
    out["ind_build_lo"], out["ind_build_hi"] = np.percentile(draws[:, 0], [2.5, 97.5])
    out["ind_buy_lo"], out["ind_buy_hi"] = np.percentile(draws[:, 1], [2.5, 97.5])
    return out


# ── 데이터셋 1개 전체 분석 ─────────────────────────────────
def analyze_dataset(raw: pd.DataFrame, n_boot: int = 0, seed: int = 0, with_sem: bool = True) -> dict:
    d = prep(raw)
    y = d.time_saving_pct.to_numpy()
    e = propensity(d)
    w_ipw = ipw_weights(d, e)
    w = eb_weights(d)  # 주 가중치: 엔트로피 균형 (사전 해석 틀 변경 기록 2 참조)
    phi = aipw_scores(d, None, y, w=w)
    phi_ce = aipw_scores(d, None, d.cost_effectiveness.to_numpy(), w=w)
    phi_attr = aipw_scores(d, None, d.key_attrition.to_numpy(float), w=w)
    phi_cost = aipw_scores(d, None, d.cost_1y_mkrw.to_numpy(), w=w)
    R: dict = {}

    # 겹침·균형
    R["overlap_extreme_share"] = float(((e < 0.05) | (e > 0.95)).any(1).mean())
    R["max_abs_smd_raw"] = float(smd_balance(d, None).smd.abs().max())
    R["max_abs_smd_ipw_trim"] = float(smd_balance(d, w_ipw).smd.abs().max())
    R["max_abs_smd_weighted"] = float(smd_balance(d, w).smd.abs().max())
    R["balance_ok"] = R["max_abs_smd_weighted"] < 0.1
    R["eb_max_weight"] = float(w.max())
    R["eb_ess_min"] = float(min(w[(d.strategy == s).to_numpy()].sum() ** 2 / (w[(d.strategy == s).to_numpy()] ** 2).sum() for s in STRATS))

    masks = {k: f(d).to_numpy() for k, f in CELLS.items()}
    # 쌍별 대비 (구간 × 전략쌍)
    pairs = [("Build", "Buy"), ("Build", "Borrow"), ("Buy", "Borrow")]
    for cell, m in masks.items():
        for a, b in pairs:
            c = contrast(phi, m, a, b)
            for k, v in c.items():
                R[f"{cell}_{a}-{b}_{k}"] = v
            R[f"{cell}_{a}-{b}_judge"] = judge(c)

    # H1: H1 구간에서 Build 가 Buy·Borrow 모두에 우위
    j1 = [R["H1_Build-Buy_judge"], R["H1_Build-Borrow_judge"]]
    R["H1"] = "지지" if all(j == "우위" for j in j1) else ("기각" if any(j == "열위" for j in j1) else "판정불가")
    R["H1_holm_p"] = holm([R["H1_Build-Buy_p"], R["H1_Build-Borrow_p"], R["H1_Buy-Borrow_p"]])
    # H2: H2 구간에서 Buy 가 Build·Borrow 모두에 우위 (Build−Buy 는 부호 반대)
    j2 = [{"우위": "열위", "열위": "우위"}.get(R["H2_Build-Buy_judge"], R["H2_Build-Buy_judge"]), R["H2_Buy-Borrow_judge"]]
    R["H2"] = "지지" if all(j == "우위" for j in j2) else ("기각" if any(j == "열위" for j in j2) else "판정불가")
    R["H2_holm_p"] = holm([R["H2_Build-Buy_p"], R["H2_Build-Borrow_p"], R["H2_Buy-Borrow_p"]])
    # H3: H3 구간 비용 대비 성과에서 Borrow 가 둘 다보다 높고 차이 CI 하한 > 0
    m3 = masks["H3"]
    c3 = {b: contrast(phi_ce, m3, "Borrow", b) for b in ["Build", "Buy"]}
    for b, c in c3.items():
        for k, v in c.items():
            R[f"H3_CE_Borrow-{b}_{k}"] = v
    if all(c["lo"] > 0 for c in c3.values()):
        R["H3"] = "지지"
    elif any(c["hi"] < 0 for c in c3.values()):
        R["H3"] = "기각"
    else:
        R["H3"] = "판정불가"
    # H4: 조절 회귀 + 흡수역량 하위 25% 에서 Borrow 효과
    h4 = h4_moderation(d, w)
    for k, v in h4.items():
        R[f"H4_inter_{k}"] = v
    low = (d.absorptive_pre <= d.absorptive_pre.quantile(0.25)).to_numpy()
    cl = contrast(phi, low, "Borrow", None)
    for k, v in cl.items():
        R[f"H4_low_{k}"] = v
    R["H4_low_judge"] = judge(cl)
    low_incl0 = cl["lo"] <= 0 <= cl["hi"]
    if h4["lo"] > 0 and low_incl0:
        R["H4"] = "지지"
    elif (h4["lo"] <= 0 <= h4["hi"]) and R["H4_low_judge"] == "우위":
        R["H4"] = "기각"
    else:
        R["H4"] = "판정불가"
    # H5: SEM 매개
    if with_sem:
        try:
            s = h5_sem(d, n_boot=n_boot, seed=seed)
            R.update({f"H5_{k}": v for k, v in s.items()})
            fit_ok = s["cfi"] >= 0.95 and s["rmsea"] <= 0.06 and s["srmr"] <= 0.08
            R["H5_fit_ok"] = fit_ok
            excl0 = not (s["ind_build_lo"] <= 0 <= s["ind_build_hi"])
            R["H5"] = ("지지" if excl0 else "기각") if fit_ok else "해석불가(적합 미달)"
        except Exception as ex:  # 수렴 실패 기록
            R["H5"] = f"추정실패: {type(ex).__name__}"

    # 5절: 채용(Buy) 불필요 기준
    buy_best = []
    for cell in ["H1", "H2", "H3", "ALL"]:
        vs_build = {"우위": "열위", "열위": "우위"}.get(R[f"{cell}_Build-Buy_judge"], R[f"{cell}_Build-Buy_judge"])
        buy_best.append(vs_build == "우위" and R[f"{cell}_Buy-Borrow_judge"] == "우위")
    R["NH1_buy_never_superior"] = not any(buy_best)
    nh2 = []
    for cell, m in masks.items():
        eq = [R[f"{cell}_Build-Buy_judge"] == "동등", R[f"{cell}_Buy-Borrow_judge"] == "동등"]
        cost_hi = all(contrast(phi_cost, m, "Buy", b)["lo"] > 0 for b in ["Build", "Borrow"])
        if any(eq) and cost_hi:
            nh2.append(cell)
    R["NH2_equal_but_costlier_cells"] = ",".join(nh2)
    allm = masks["ALL"]
    ca = {b: contrast(phi_attr, allm, "Buy", b) for b in ["Build", "Borrow"]}
    for b, c in ca.items():
        R[f"attr_Buy-{b}_est"], R[f"attr_Buy-{b}_lo"], R[f"attr_Buy-{b}_hi"] = c["est"], c["lo"], c["hi"]
    R["NH3_attrition_flag"] = all(c["est"] >= ATTR_GAP and c["lo"] > 0 for c in ca.values())
    cbl = [contrast(phi, low, "Buy", b) for b in ["Build", "Borrow"]]
    R["NH4_lowAC_buy_not_superior"] = all(judge(c) in ("판정불가", "동등", "열위") for c in cbl)
    R["NO_HIRE_general"] = R["NH1_buy_never_superior"]

    # 비교 추정법 (전체 표본 Build−Buy): 단순 비교 / OLS / IPW / AIPW
    nv = d.groupby("strategy").time_saving_pct.mean()
    R["cmp_naive_Build-Buy"] = nv["Build"] - nv["Buy"]
    X = np.column_stack([design(d), d.build, d.buy])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    R["cmp_ols_Build-Buy"] = beta[-2] - beta[-1]
    ip = [np.average(y[(d.strategy == s).to_numpy()], weights=w_ipw[(d.strategy == s).to_numpy()]) for s in STRATS]
    R["cmp_ipw_Build-Buy"] = ip[0] - ip[1]
    R["cmp_aipw_ipw_Build-Buy"] = contrast(aipw_scores(d, e, y), masks["ALL"], "Build", "Buy")["est"]
    R["cmp_dr_eb_Build-Buy"] = R["ALL_Build-Buy_est"]
    return R


# ── 참값 (검증용) ─────────────────────────────────────────
def truth_for(raw: pd.DataFrame, tr: pd.DataFrame) -> dict:
    d = prep(raw).merge(tr, on=["rep", "firm_id"])
    T = {}
    for cell, f in CELLS.items():
        m = f(d)
        for a, b in [("Build", "Buy"), ("Build", "Borrow"), ("Buy", "Borrow")]:
            T[f"{cell}_{a}-{b}"] = (d.loc[m, f"Y_{a}"] - d.loc[m, f"Y_{b}"]).mean()
    m3 = CELLS["H3"](d)
    ce = {s: d[f"Y_{s}"] / (d[f"cost_{s}"] / 100) for s in STRATS}
    for b in ["Build", "Buy"]:
        T[f"H3_CE_Borrow-{b}"] = (ce["Borrow"][m3] - ce[b][m3]).mean()
    low = d.absorptive_pre <= d.absorptive_pre.quantile(0.25)
    T["H4_low"] = (d.loc[low, "Y_Borrow"] - (d.loc[low, "Y_Build"] + d.loc[low, "Y_Buy"]) / 2).mean()
    return T


# ── 대표 데이터 상세 분석 ─────────────────────────────────
def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(exist_ok=True)
    CAP = "※ 가상데이터(공개 통계로 일부 모수 보정). 실제 기업 데이터 아님."

    summary = {}
    for sc in ["theory", "null", "reverse"]:
        raw = pd.read_csv(DATA / f"obs_{sc}.csv")
        raw = raw[raw.rep == 0]
        R = analyze_dataset(raw, n_boot=5000 if sc == "theory" else 1000, seed=1)
        T = truth_for(raw, pd.read_csv(DATA / f"truth_{sc}.csv").query("rep == 0"))
        summary[sc] = {"result": R, "truth": T}
        print(f"[{sc}] H1={R['H1']} H2={R['H2']} H3={R['H3']} H4={R['H4']} H5={R.get('H5')} NO_HIRE={R['NO_HIRE_general']}")
    (OUT / "rep0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # ---- 이론 시나리오 rep 0 상세 ----
    raw = pd.read_csv(DATA / "obs_theory.csv").query("rep == 0")
    d = prep(raw)
    e = propensity(d)
    w = eb_weights(d)
    w_ipw = ipw_weights(d, e)

    # (1) 선택 모형: 다항 로짓 (Borrow 기준)
    Xs = sm.add_constant(d[COVS])
    mn = sm.MNLogit(d.strategy.map({"Borrow": 0, "Build": 1, "Buy": 2}), Xs).fit(disp=0)
    rows = []
    for j, s in enumerate(["Build", "Buy"]):
        ci = mn.conf_int().loc[str(j + 1)] if str(j + 1) in mn.conf_int().index.get_level_values(0) else mn.conf_int().xs(j + 1, level=0)
        for v in Xs.columns:
            rows.append({"vs_Borrow": s, "variable": v, "coef": mn.params.iloc[:, j][v],
                         "odds_ratio": np.exp(mn.params.iloc[:, j][v]),
                         "ci_lo": ci.loc[v].iloc[0], "ci_hi": ci.loc[v].iloc[1], "p": mn.pvalues.iloc[:, j][v]})
    pd.DataFrame(rows).round(4).to_csv(OUT / "t1_choice_mnlogit.csv", index=False, encoding="utf-8-sig")

    # (2) 균형표
    b0, b1, b2 = smd_balance(d, None), smd_balance(d, w), smd_balance(d, w_ipw).rename(columns={"smd": "smd_ipw_trim"})
    bal = b0.merge(b1, on=["covariate", "strategy"], suffixes=("_raw", "_weighted")).merge(b2, on=["covariate", "strategy"])
    bal.round(3).to_csv(OUT / "t2_balance_smd.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 5))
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
    fig.savefig(OUT / "f1_balance.png", dpi=150)
    plt.close(fig)

    # (3) 가설 판정표 (이론 시나리오 rep 0)
    R, T = summary["theory"]["result"], summary["theory"]["truth"]
    rows = []
    for cell in ["H1", "H2", "ALL"]:
        for pr in ["Build-Buy", "Build-Borrow", "Buy-Borrow"]:
            k = f"{cell}_{pr}"
            rows.append({"구간": cell, "대비": pr, "n": R[f"{k}_n"], "추정(%p)": R[f"{k}_est"], "CI하한": R[f"{k}_lo"],
                         "CI상한": R[f"{k}_hi"], "판정": R[f"{k}_judge"], "참값": T[k]})
    for b in ["Build", "Buy"]:
        k = f"H3_CE_Borrow-{b}"
        rows.append({"구간": "H3(비용대비)", "대비": f"Borrow-{b}", "n": R[f"{k}_n"], "추정(%p)": R[f"{k}_est"],
                     "CI하한": R[f"{k}_lo"], "CI상한": R[f"{k}_hi"], "판정": "", "참값": T[k]})
    rows.append({"구간": "H4 흡수역량 하위25%", "대비": "Borrow-나머지", "n": R["H4_low_n"], "추정(%p)": R["H4_low_est"],
                 "CI하한": R["H4_low_lo"], "CI상한": R["H4_low_hi"], "판정": R["H4_low_judge"], "참값": T["H4_low"]})
    pd.DataFrame(rows).round(2).to_csv(OUT / "t3_contrasts_theory_rep0.csv", index=False, encoding="utf-8-sig")

    # (4) 그림: 구간별 전략 효과 (AIPW 추정 + 95% CI, 참값 표시)
    phi = aipw_scores(d, None, d.time_saving_pct.to_numpy(), w=w)
    tr = pd.read_csv(DATA / "truth_theory.csv").query("rep == 0").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for ax, (cell, title) in zip(axes, [("H1", "전략가치↑·고유성↑"), ("H2", "전략가치↑·고유성↓"), ("H3", "전략가치↓")]):
        m = CELLS[cell](d).to_numpy()
        for j, s in enumerate(STRATS):
            v = phi[m, j]
            mu, se = v.mean(), v.std(ddof=1) / np.sqrt(m.sum())
            ax.errorbar(j, mu, yerr=Z * se, fmt="o", capsize=4)
            ax.scatter(j, tr.loc[m, f"Y_{s}"].mean(), marker="x", c="k", zorder=3)
        ax.set_xticks(range(3), STRATS)
        ax.set_title(f"{cell}: {title}", fontsize=10)
    axes[0].set_ylabel("처리시간 절감률(%)  ●추정 ×참값")
    fig.suptitle("그림 2. 역량 특성 구간별 전략 성과 (이중강건·엔트로피 균형, 95% CI)", fontsize=11)
    fig.text(0.01, 0.005, CAP, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "f2_cell_effects.png", dpi=150)
    plt.close(fig)

    # (5) 그림: H4 조절 — 사전 흡수역량 사분위별 Borrow − 나머지
    q = pd.qcut(d.absorptive_pre, 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, lab in enumerate(q.cat.categories):
        c = contrast(phi, (q == lab).to_numpy(), "Borrow", None)
        ax.errorbar(i, c["est"], yerr=Z * c["se"], fmt="o", capsize=4, c="C2")
    ax.axhline(0, c="k", lw=1)
    ax.axhspan(-SESOI, SESOI, color="gray", alpha=0.12, label="±최소 의미 효과(5%p)")
    ax.set_xticks(range(4), q.cat.categories)
    ax.set_ylabel("Borrow - 나머지 평균 (%p)")
    ax.set_title("그림 3. 흡수역량 수준별 외부 위탁 효과 (H4)")
    ax.legend(fontsize=8)
    fig.text(0.01, 0.005, CAP, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "f3_h4_moderation.png", dpi=150)
    plt.close(fig)

    # (6) 가정 점검: VIF, 잔차(OLS)
    Xv = sm.add_constant(d[COVS])
    vif = pd.DataFrame({"variable": COVS, "VIF": [variance_inflation_factor(Xv.values, i + 1) for i in range(len(COVS))]})
    vif.round(2).to_csv(OUT / "t4_vif.csv", index=False, encoding="utf-8-sig")
    Xo = sm.add_constant(pd.concat([d[COVS], d[["build", "buy"]]], axis=1))
    ols = sm.OLS(d.time_saving_pct, Xo).fit()
    bp = het_breuschpagan(ols.resid, Xo)
    jb = stats.jarque_bera(ols.resid)
    sw = stats.shapiro(ols.resid)
    checks = {"breusch_pagan_LM": bp[0], "breusch_pagan_p": bp[1], "jarque_bera": jb.statistic, "jarque_bera_p": jb.pvalue,
              "shapiro_W": sw.statistic, "shapiro_p": sw.pvalue, "max_VIF": vif.VIF.max(),
              "overlap_extreme_share": R["overlap_extreme_share"], "max_smd_raw": R["max_abs_smd_raw"],
              "max_smd_ipw_trim": R["max_abs_smd_ipw_trim"], "max_smd_eb": R["max_abs_smd_weighted"], "eb_max_weight": R["eb_max_weight"], "eb_ess_min": R["eb_ess_min"]}
    (OUT / "t5_assumption_checks.json").write_text(json.dumps(checks, indent=1, default=float), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(4, 4))
    stats.probplot(ols.resid, plot=ax)
    ax.set_title("그림 A1. OLS 잔차 Q-Q")
    fig.text(0.01, 0.005, CAP, fontsize=6)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fA1_qq.png", dpi=150)
    plt.close(fig)

    # (7) 민감도: E-value (표준화 평균차 → 근사 위험비, VanderWeele & Ding 2017 방식) [인용 전 원문 확인 필요]
    sd_y = d.time_saving_pct.std()
    ev = []
    for k in ["H1_Build-Buy", "H1_Build-Borrow", "H2_Build-Buy", "H2_Buy-Borrow"]:
        for part in ["est", "lo"] if R[f"{k}_est"] > 0 else ["est", "hi"]:
            dval = abs(R[f"{k}_{part}"]) / sd_y
            rr = np.exp(0.91 * dval)
            ev.append({"contrast": k, "part": part, "d": dval, "RR_approx": rr, "E_value": rr + np.sqrt(rr * (rr - 1))})
    pd.DataFrame(ev).round(3).to_csv(OUT / "t6_evalue.csv", index=False, encoding="utf-8-sig")
    print("outputs saved:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
