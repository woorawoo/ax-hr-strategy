"""v3 주 분석 (변경 기록 2026-12-11 반영): 리뷰 부정 감성 → 이후 이탈(국민연금 자격 상실률).
감성: Codex가 리뷰마다 매긴 장점·단점 감성(−2~+2). 리뷰 순감성 = 장점 + 단점. 회사 부정 감성 = −평균(경험적 베이즈 축소).
실행: python src_v3/v3_analyze_codex.py → outputs_v3/ (집계값만, 회사는 가명)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
PRIV = ROOT / "data_v3" / "reviews_private"
OUT = ROOT / "outputs_v3"
OUT.mkdir(exist_ok=True)
SEED = 20261211
MIN_REV = 5
Y_Q = ["2026Q1", "2026Q2", "2026Q3"]
PRIOR_Q = [f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
EARLY_Q = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
CTRL = ["prior_loss", "log_size", "age", "seoul", "gyeonggi", "sw_dev", "prior_new"]
rng = np.random.default_rng(SEED)

# ---------------- 1. 리뷰 → 회사 부정 감성
rv = pd.read_csv(PRIV / "reviews_sentiment.csv", encoding="utf-8-sig")
rv = rv.dropna(subset=["pros_sentiment", "cons_sentiment"]).copy()
rv["net"] = rv.pros_sentiment + rv.cons_sentiment
R = {"reviews_scored": int(len(rv)), "reviews_unscored": int(pd.read_csv(PRIV / "reviews_sentiment.csv").shape[0] - len(rv))}
# 측정 타당도: 리뷰 단위 상관
R["validity"] = {
    "net_vs_rating_spearman": float(stats.spearmanr(rv.net, rv.rating_overall, nan_policy="omit").statistic),
    "net_vs_recommend_pointbiserial": float(stats.pointbiserialr(rv.recommend.fillna(0), rv.net).statistic),
}


def firm_neg(df):
    g = df.groupby("company_id")
    n = g.size()
    raw = -g.net.mean()
    within = g.net.var(ddof=1).fillna(df.net.var()).mean()
    tau2 = max(raw.var(ddof=1) - (within / n).mean(), 1e-6)
    w = tau2 / (tau2 + within / n)
    return pd.DataFrame({"n_reviews": n, "neg": w * raw + (1 - w) * raw.mean(), "neg_raw": raw,
                         "rating": g.rating_overall.mean(), "recommend": g.recommend.mean(),
                         "share_former": g.employee_status.apply(lambda s: (s == "전직").mean())})


F = firm_neg(rv)
F_cur = firm_neg(rv[rv.employee_status == "현직"])

# ---------------- 2. 이탈 패널
cand = pd.read_excel(ROOT / "data_v3" / "candidates_it.xlsx", dtype={"bizno6": str})
cand["key"] = cand.name.str.strip() + "|" + cand.bizno6
q = pd.read_csv(ROOT / "data_v3" / "panel_quarterly.csv", encoding="utf-8-sig")
q["r"] = q.lost_rate_q.clip(upper=1)
pop = cand[cand.quarters == 11].set_index("company_id")


def per(qs, col):
    s = q[q.key.isin(pop.key) & q.q.isin(qs)]
    return s.groupby("key")[col].mean() * 4


y_all = per(Y_Q, "r")
CAP = float(y_all.quantile(0.99))
first = q[q.q == "2024Q1"].set_index("key").members_mean
last = q[q.q == "2026Q3"].set_index("key").members_mean
D = pd.DataFrame(index=pop.index)
D["y"] = pop.key.map(y_all).clip(upper=CAP)
D["y_early"] = pop.key.map(per(EARLY_Q, "r")).clip(upper=CAP)
D["prior_loss"] = pop.key.map(per(PRIOR_Q, "r"))
D["prior_new"] = pop.key.map(per(PRIOR_Q, "new_rate_q"))
D["log_size"] = np.log(pop.key.map(q[q.q.isin(PRIOR_Q)].groupby("key").members_mean.mean()))
D["age"] = (2026 - pd.to_datetime(pop.apply_dt, errors="coerce").dt.year).clip(lower=0)
D["seoul"] = pop.region.fillna("").str.startswith("서울").astype(int)
D["gyeonggi"] = pop.region.fillna("").str.startswith("경기").astype(int)
D["sw_dev"] = pop.ind_name.str.contains("응용 소프트웨어").astype(int)
D["size_change"] = pop.key.map(last / first) - 1
D["members"] = np.exp(D.log_size)
POP = D.dropna(subset=["y", "prior_loss", "log_size", "age"])
ALL = POP.join(F, how="inner")
S = ALL[ALL.n_reviews >= MIN_REV].copy()
alias = {c: f"F{i:02d}" for i, c in enumerate(sorted(S.index), 1)}
R |= {"firms_with_reviews": int(len(ALL)), "firms_analyzed": int(len(S)), "reviews_in_analysis": int(S.n_reviews.sum()),
      "y_cap_annual": CAP, "population_firms": int(len(POP))}


def zs(x):
    return (x - x.mean()) / x.std(ddof=1)


DROPPED = set()


def full_rank(df, xs):
    keep = []
    for c in xs:
        X = sm.add_constant(df[keep + [c]].astype(float), has_constant="add")
        if np.linalg.matrix_rank(X.to_numpy()) == X.shape[1]:
            keep.append(c)
        else:
            DROPPED.add(c)
    return keep


def fit(df, xs, y="y", robust=True):
    xs = full_rank(df, list(xs))
    m = sm.OLS(df[y].astype(float), sm.add_constant(df[xs].astype(float), has_constant="add"))
    return m.fit(cov_type="HC3") if robust else m.fit()


def loocv(df, xs, y="y"):
    xs = full_rank(df, list(xs))
    X = sm.add_constant(df[xs].astype(float), has_constant="add").to_numpy()
    yy = df[y].astype(float).to_numpy()
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    e = (yy - H @ yy) / (1 - np.diag(H))
    return float(np.sqrt(np.mean(e ** 2)))


def eff(df, var="neg", y="y", ctrl=CTRL, extra=()):
    d = df.copy()
    d["_x"] = zs(d[var])
    m = fit(d, ["_x"] + list(ctrl) + list(extra), y)
    ci = m.conf_int().loc["_x"]
    return {"b_pp": m.params["_x"] * 100, "lo": ci[0] * 100, "hi": ci[1] * 100, "p": float(m.pvalues["_x"]),
            "r2": m.rsquared, "n": int(m.nobs)}


# ---------------- 3. 가설
m0 = fit(S, CTRL)
S["_x"] = zs(S.neg)
h1 = eff(S)
rm0, rm1 = loocv(S, CTRL), loocv(S, ["_x"] + CTRL)
h1 |= {"ctrl_r2": m0.rsquared, "delta_r2": h1["r2"] - m0.rsquared, "loocv_ctrl": rm0, "loocv_full": rm1,
       "loocv_gain_pct": (rm0 - rm1) / rm0 * 100}
h1["partial_r"] = float(np.sign(h1["b_pp"]) * np.sqrt(max(h1["delta_r2"], 0) / (1 - m0.rsquared)))
h1["judge"] = "지지" if (h1["lo"] > 0 and rm1 < rm0) else ("반대 방향" if h1["hi"] < 0 else "판정불가")
R["H1"] = h1
R["H2"] = {"judge": "검증하지 않음(항목별 감성 자료 없음)"}

S3 = S.dropna(subset=["rating"]).copy()
a = fit(S3, ["rating"] + CTRL, robust=False)
b = fit(S3, ["_x", "rating"] + CTRL, robust=False)
f, p, _ = b.compare_f_test(a)
r0, r1 = loocv(S3, ["rating"] + CTRL), loocv(S3, ["_x", "rating"] + CTRL)
R["H3"] = {"n": len(S3), "delta_r2": b.rsquared - a.rsquared, "F": f, "p": p, "loocv_rating": r0, "loocv_rating_text": r1,
           "corr_neg_rating": float(np.corrcoef(S3.neg, S3.rating)[0, 1]),
           "judge": "지지" if (p < .05 and r1 < r0) else "판정불가"}
# 별점만의 효과도 참고로
R["rating_alone"] = eff(S3.assign(neg_rating=-S3.rating), "neg_rating")

R["controls_dropped_rank"] = sorted(DROPPED)
# ---------------- 4. 가정 점검
full = fit(S, ["_x"] + CTRL)
Xv = sm.add_constant(S[full_rank(S, ["_x"] + CTRL)].astype(float))
R["checks"] = {"shapiro_p": float(stats.shapiro(full.resid).pvalue),
               "breusch_pagan_p": float(het_breuschpagan(full.resid, Xv)[1]),
               "max_vif": float(max(variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1]))),
               "cooks_over_4n": int((fit(S, ["_x"] + CTRL, robust=False).get_influence().cooks_distance[0] > 4 / len(S)).sum())}

# ---------------- 5. 강건성
rob = {}
Sc = POP.join(F_cur, how="inner")
Sc = Sc[Sc.n_reviews >= 3]
rob["1_current_only_3plus"] = eff(Sc)
perm = [eff(S.assign(neg=rng.permutation(S.neg.values)))["b_pp"] for _ in range(2000)]
rob["2_permutation_p"] = float((np.abs(perm) >= abs(h1["b_pp"])).mean())
ctrl_np = [c for c in CTRL if c != "prior_loss"]
rob["3_reverse_lag"] = {"later_2026": eff(S, ctrl=ctrl_np), "earlier_2024": eff(S, y="y_early", ctrl=ctrl_np)}
rob["4_log_y"] = eff(S.assign(y=np.log1p(S.y)))
St = S[S.size_change.abs() <= 0.3]
rob["5_stable_size"] = eff(St) | {"excluded": int(len(S) - len(St))}
rob["6_unshrunk_score"] = eff(S, "neg_raw")
S10 = ALL[ALL.n_reviews >= 10]
rob["7_10plus_reviews"] = eff(S10)
rob["8_all_firms_1plus"] = eff(ALL)
rob["9_control_former_share"] = eff(S, extra=["share_former"])
R["robustness"] = rob
R["selection"] = {g: d[["y", "prior_loss", "members"]].agg(["mean", "median"]).round(3).to_dict()
                  for g, d in {"sample": S, "population": POP}.items()}
R["selection"]["ttest_y_p"] = float(stats.ttest_ind(S.y, POP.drop(S.index, errors="ignore").y, equal_var=False).pvalue)

# 시뮬레이터 계수 (주 모형, 원척도)
sim = fit(S, ["neg"] + CTRL)
R["sim_model"] = {"params": sim.params.to_dict(), "cov": sim.cov_params().to_dict(), "resid_sd": float(np.sqrt(sim.scale)),
                  "neg_mean": float(S.neg.mean()), "neg_sd": float(S.neg.std()), "ctrl_means": S[CTRL].mean().to_dict(), "ctrl_used": full_rank(S, ["neg"] + CTRL),
                  "neg_quantiles": S.neg.quantile([.1, .25, .5, .75, .9]).to_dict(), "y_median": float(S.y.median())}

# ---------------- 6. 저장
agg = S[["n_reviews", "neg", "rating", "recommend", "y", "prior_loss", "members"]].rename(index=alias).round(4)
agg.to_csv(OUT / "t1_firm_scores_pseudonym.csv", encoding="utf-8-sig")
(OUT / "v3_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# 그림 1: 부정 감성 vs 이후 이탈(통제 후 부분회귀)
ex = sm.add_constant(S[full_rank(S, CTRL)].astype(float))
ry = sm.OLS(S.y, ex).fit().resid
rx = sm.OLS(S._x, ex).fit().resid
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].scatter(S.neg, S.y * 100, s=18 + S.n_reviews * 2, alpha=.6, color="#3D4DB0")
ax[0].set(xlabel="리뷰 부정 감성 (회사 점수, 높을수록 부정)", ylabel="2026년 연환산 자격 상실률 (%)", title="원자료")
ax[1].scatter(rx, ry * 100, alpha=.6, color="#13716A")
bb = np.polyfit(rx, ry * 100, 1)
xx = np.linspace(rx.min(), rx.max(), 20)
ax[1].plot(xx, np.polyval(bb, xx), color="#16212C")
ax[1].set(xlabel="부정 감성 (표준화, 통제변수 제거 후)", ylabel="상실률 잔차 (%p)",
          title=f"통제 후: 1SD당 {h1['b_pp']:.1f}%p [{h1['lo']:.1f}, {h1['hi']:.1f}]")
fig.suptitle(f"IT 중소기업 {len(S)}곳 · 실데이터(국민연금 + 리뷰)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "f1_sentiment_turnover.png", dpi=160)

# 그림 2: 강건성 계수 비교
rows = [("주 분석 (5건 이상)", h1)] + [(k, v) for k, v in [
    ("현직자 리뷰만", rob["1_current_only_3plus"]), ("log(1+Y)", rob["4_log_y"]), ("인원 변동 30% 이내", rob["5_stable_size"]),
    ("축소 안 한 점수", rob["6_unshrunk_score"]), ("10건 이상", rob["7_10plus_reviews"]), ("1건 이상 전체", rob["8_all_firms_1plus"]),
    ("전직자 비율 통제", rob["9_control_former_share"])]]
fig, ax = plt.subplots(figsize=(7.5, 4))
for i, (lab, e) in enumerate(rows[::-1]):
    scale = 100 if lab == "log(1+Y)" else 1
    ax.errorbar(e["b_pp"], i, xerr=[[e["b_pp"] - e["lo"]], [e["hi"] - e["b_pp"]]], fmt="o", color="#3D4DB0", capsize=3)
    ax.text(ax.get_xlim()[1] if False else e["hi"] + 0.3, i, f"n={e['n']}", va="center", fontsize=8, color="#5B6672")
ax.axvline(0, color="#888", lw=1)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows[::-1]])
ax.set_xlabel("부정 감성 1SD당 이후 연환산 상실률 변화 (%p, 95% CI)\n※ log(1+Y)는 로그 단위×100")
fig.tight_layout()
fig.savefig(OUT / "f2_robustness.png", dpi=160)

# 그림 A1: Q-Q
fig = sm.qqplot(full.resid, line="s")
fig.savefig(OUT / "fA1_qq.png", dpi=120)

print(json.dumps({k: R[k] for k in ["firms_with_reviews", "firms_analyzed", "reviews_in_analysis", "validity", "H1", "H3", "rating_alone", "checks"]},
                 ensure_ascii=False, indent=1, default=lambda x: round(float(x), 4)))
print(json.dumps(rob, ensure_ascii=False, default=lambda x: round(float(x), 3)))
print(json.dumps(R["selection"], ensure_ascii=False))
