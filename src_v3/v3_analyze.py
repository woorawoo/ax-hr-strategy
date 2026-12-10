"""v3 주 분석: 리뷰 항목별 감성 → 이후 이탈(국민연금 자격 상실률).  사전 해석 틀 v3 그대로.
실행: python src_v3/v3_analyze.py [private_dir] [out_dir]
  private_dir 기본 data_v3/reviews_private  (reviews_clean.csv, ai_labels.csv, 선택: human_coding_done.xlsx)
  out_dir     기본 outputs_v3
출력은 집계값만(회사는 가명 F01…). 리뷰 원문은 출력하지 않는다.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
PRIV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data_v3" / "reviews_private"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs_v3"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261210
ASP = ["comp", "wlb", "mgmt", "culture", "growth"]
ASP_KO = {"comp": "보상·복리후생", "wlb": "워라밸", "mgmt": "경영진", "culture": "조직문화", "growth": "성장·커리어"}
Y_Q = ["2026Q1", "2026Q2", "2026Q3"]
PRIOR_Q = [f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
EARLY_Q = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
CTRL = ["prior_loss", "log_size", "age", "seoul", "gyeonggi", "sw_dev", "prior_new"]

# ---------------------------------------------------------------- 1. 리뷰 → 회사 감성 점수
rev = pd.read_csv(PRIV / "reviews_clean.csv", dtype=str, encoding="utf-8-sig")
lab = pd.read_csv(PRIV / "ai_labels.csv", dtype=str, encoding="utf-8-sig")
for c in [f"{a}_{s}" for a in ASP for s in ("pos", "neg")]:
    lab[c] = pd.to_numeric(lab[c]).fillna(0).astype(int)
rv = rev.merge(lab.drop(columns=[c for c in ["pros", "cons", "note"] if c in lab.columns]), on="review_id", how="inner")
missing = set(rev.review_id) - set(rv.review_id)
rv["rating"] = pd.to_numeric(rv.get("rating_overall"), errors="coerce")

# 규칙 기반 감성 사전 (코드북 7절) — 강건성 6번
KW = {"comp": "연봉|급여|월급|인상|성과급|인센티브|보너스|스톡옵션|복지|식대|처우",
      "wlb": "야근|칼퇴|퇴근|근무시간|업무량|주말|휴가|연차|재택|유연|워라밸",
      "mgmt": "대표|사장|임원|경영|비전|방향|투자|재무|구조조정|권고사직|안정",
      "culture": "동료|분위기|팀장|상사|소통|수평|수직|꼰대|정치|텃세|갑질|회식",
      "growth": "성장|배울|기술|스택|교육|커리어|경력|승진|역량|포트폴리오"}
POS = "좋|괜찮|만족|높|보장|자유|많이 배|훌륭|최고|편하"
NEG = "낮|없|안 됨|안됨|부족|아쉽|심하|불안|최악|힘들"


def lexicon(text):
    out = {f"{a}_{s}": 0 for a in ASP for s in ("pos", "neg")}
    for sent in re.split(r"[.\n,!?·]", str(text)):
        for a, kw in KW.items():
            if not re.search(kw, sent):
                continue
            p, n = bool(re.search(POS, sent)), bool(re.search(NEG, sent))
            if re.search(r"(안|못)\s*(" + POS + ")", sent):
                p, n = False, True
            if a == "wlb" and re.search("야근|업무량|주말", sent) and re.search("많", sent):
                n = True
            out[f"{a}_pos"] |= int(p)
            out[f"{a}_neg"] |= int(n)
    return out


lex = pd.DataFrame([lexicon(f"{p}\n{c}") for p, c in zip(rv.pros.fillna(""), rv.cons.fillna(""))], index=rv.index)


def firm_scores(df, labels):
    """항목별 순부정 비율 = (neg − pos) / 리뷰 수, 경험적 베이즈 축소."""
    g = pd.concat([df[["company_id"]], labels], axis=1).groupby("company_id")
    n = g.size()
    res = pd.DataFrame({"n_reviews": n})
    for a in ASP:
        raw = (g[f"{a}_neg"].sum() - g[f"{a}_pos"].sum()) / n
        # 리뷰 점수(−1/0/+1)의 리뷰 간 분산으로 표본오차, 회사 간 분산으로 신호 분산 추정
        score = labels[f"{a}_neg"] - labels[f"{a}_pos"]
        within = pd.concat([df.company_id, score.rename("s")], axis=1).groupby("company_id").s.var(ddof=1).fillna(0).mean()
        tau2 = max(raw.var(ddof=1) - (within / n).mean(), 1e-6)
        w = tau2 / (tau2 + within / n)
        res[a] = w * raw + (1 - w) * raw.mean()
        res[f"{a}_raw"] = raw
    res["overall"] = res[ASP].mean(axis=1)
    res["rating"] = df.assign(r=df.rating).groupby("company_id").r.mean()
    return res


labels_ai = rv[[f"{a}_{s}" for a in ASP for s in ("pos", "neg")]]
F = firm_scores(rv, labels_ai)
F_cur = firm_scores(rv[rv.employee_status == "현직"], labels_ai[rv.employee_status == "현직"])
F_lex = firm_scores(rv, lex)

# ---------------------------------------------------------------- 2. 이탈 패널 결합
cand = pd.read_excel(ROOT / "data_v3" / "candidates_it.xlsx", dtype={"bizno6": str})
cand["key"] = cand.name.str.strip() + "|" + cand.bizno6
q = pd.read_csv(ROOT / "data_v3" / "panel_quarterly.csv", encoding="utf-8-sig")
q["r"] = q.lost_rate_q.clip(upper=1)
pop_keys = set(cand.loc[cand.quarters == 11, "key"])


def per(keys, qs, col):
    s = q[q.key.isin(keys) & q.q.isin(qs)]
    return s.groupby("key")[col].mean() * 4


y_all = per(pop_keys, Y_Q, "r")
CAP = float(y_all.quantile(0.99))
size_first = q[q.q == "2024Q1"].set_index("key").members_mean
size_last = q[q.q == "2026Q3"].set_index("key").members_mean

base = cand.set_index("company_id")
base = base[base.key.isin(pop_keys)]
D = pd.DataFrame(index=base.index)
D["key"] = base.key
D["y"] = D.key.map(y_all).clip(upper=CAP)
D["y_early"] = D.key.map(per(pop_keys, EARLY_Q, "r")).clip(upper=CAP)
D["prior_loss"] = D.key.map(per(pop_keys, PRIOR_Q, "r"))
D["prior_new"] = D.key.map(per(pop_keys, PRIOR_Q, "new_rate_q"))
D["log_size"] = np.log(D.key.map(q[q.q.isin(PRIOR_Q)].groupby("key").members_mean.mean()))
D["age"] = (2026 - pd.to_datetime(base.apply_dt, errors="coerce").dt.year).clip(lower=0)
D["seoul"] = base.region.fillna("").str.startswith("서울").astype(int)
D["gyeonggi"] = base.region.fillna("").str.startswith("경기").astype(int)
D["sw_dev"] = base.ind_name.str.contains("응용 소프트웨어").astype(int)
D["size_change"] = D.key.map(size_last / size_first) - 1
POP = D.dropna(subset=["y", "prior_loss", "log_size"]).copy()

S = POP.join(F, how="inner")
n_firms = len(S)
alias = {cid: f"F{i:02d}" for i, cid in enumerate(sorted(S.index), 1)}


def zs(x):
    return (x - x.mean()) / x.std(ddof=1)


def ols(df, xs, y="y"):
    X = sm.add_constant(df[xs].astype(float))
    return sm.OLS(df[y].astype(float), X).fit(cov_type="HC3")


def loocv_rmse(df, xs, y="y"):
    X = sm.add_constant(df[xs].astype(float)).to_numpy()
    yy = df[y].astype(float).to_numpy()
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    e = yy - H @ yy
    return float(np.sqrt(np.mean((e / (1 - np.diag(H))) ** 2)))


def eff(df, var, extra=(), y="y"):
    d = df.copy()
    d["_x"] = zs(d[var])
    m = ols(d, ["_x"] + CTRL + list(extra), y)
    b, se = m.params["_x"], m.bse["_x"]
    return {"b": b * 100, "lo": (b - 1.96 * se) * 100, "hi": (b + 1.96 * se) * 100, "p": m.pvalues["_x"],
            "r2": m.rsquared, "n": int(m.nobs)}


R = {"n_firms": n_firms, "n_reviews": int(len(rv)), "reviews_unlabeled": len(missing), "y_cap": CAP,
     "n_population": int(len(POP))}

# ---------------------------------------------------------------- 3. 가설
base_m = ols(S, CTRL)
R["ctrl_r2"] = base_m.rsquared
rm_base = loocv_rmse(S, CTRL)
S["_ov"] = zs(S.overall)
rm_h1 = loocv_rmse(S, ["_ov"] + CTRL)
h1 = eff(S, "overall")
h1["loocv_rmse_ctrl"], h1["loocv_rmse_full"] = rm_base, rm_h1
h1["delta_r2"] = h1["r2"] - base_m.rsquared
h1["judge"] = "지지" if (h1["lo"] > 0 and rm_h1 < rm_base) else ("판정불가" if h1["lo"] <= 0 <= h1["hi"] else "기각")
R["H1"] = h1

asp_rows = []
for a in ASP:
    e = eff(S, a)
    e["aspect"] = a
    asp_rows.append(e)
A = pd.DataFrame(asp_rows)
A["p_holm"] = multipletests(A.p, method="holm")[1]
A["aspect_ko"] = A.aspect.map(ASP_KO)
A["rank"] = A.b.rank(ascending=False).astype(int)

# H2: (culture − comp), (mgmt − comp) 계수 차이, 부트스트랩 5,000
rng = np.random.default_rng(SEED)


def coef_all(df):
    d = df.copy()
    for a in ASP:
        d[f"z_{a}"] = zs(d[a])
    out = {}
    for a in ASP:
        m = sm.OLS(d.y.astype(float), sm.add_constant(d[[f"z_{a}"] + CTRL].astype(float))).fit()
        out[a] = m.params[f"z_{a}"] * 100
    return out


boots = []
idx = np.arange(len(S))
for _ in range(5000):
    bs = S.iloc[rng.choice(idx, len(idx))]
    if bs[ASP].std().min() == 0:
        continue
    boots.append(coef_all(bs))
B = pd.DataFrame(boots)
pt = coef_all(S)
h2 = {}
for a in ["culture", "mgmt"]:
    dlt = B[a] - B["comp"]
    h2[f"{a}-comp"] = {"est": pt[a] - pt["comp"], "lo": float(dlt.quantile(.025)), "hi": float(dlt.quantile(.975))}
ok = [h2[k]["lo"] > 0 for k in h2]
R["H2"] = h2 | {"judge": "지지" if all(ok) else ("부분 지지" if any(ok) else "판정불가")}

# H3: 별점 통제 후 텍스트 감성 추가 정보
S3 = S.dropna(subset=["rating"]).copy()
if len(S3) >= 20 and S3.rating.std() > 0:
    S3["_ov"] = zs(S3.overall)
    m0 = sm.OLS(S3.y, sm.add_constant(S3[["rating"] + CTRL].astype(float))).fit()
    m1 = sm.OLS(S3.y, sm.add_constant(S3[["_ov", "rating"] + CTRL].astype(float))).fit()
    f, p, _ = m1.compare_f_test(m0)
    r0, r1 = loocv_rmse(S3, ["rating"] + CTRL), loocv_rmse(S3, ["_ov", "rating"] + CTRL)
    R["H3"] = {"n": len(S3), "delta_r2": m1.rsquared - m0.rsquared, "F": f, "p": p, "loocv_rating": r0,
               "loocv_rating_text": r1, "judge": "지지" if (p < .05 and r1 < r0) else "판정불가"}
else:
    R["H3"] = {"n": len(S3), "judge": "판정불가(별점 자료 부족)"}

# ---------------------------------------------------------------- 4. 가정 점검
full = ols(S, ["_ov"] + CTRL)
resid = full.resid
Xv = sm.add_constant(S[["_ov"] + CTRL].astype(float))
R["checks"] = {
    "shapiro_p": float(stats.shapiro(resid).pvalue),
    "breusch_pagan_p": float(het_breuschpagan(resid, Xv)[1]),
    "max_vif": float(max(variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1]))),
    "cooks_over_4n": int((full.get_influence().cooks_distance[0] > 4 / len(S)).sum()),
}

# ---------------------------------------------------------------- 5. 강건성
rob = {}
Sc = POP.join(F_cur, how="inner")
Sc = Sc[Sc.n_reviews >= 5]
rob["1_current_only"] = eff(Sc, "overall") if len(Sc) >= 15 else {"n": len(Sc), "note": "회사 부족"}
perm = []
for _ in range(1000):
    d = S.copy()
    d["overall"] = rng.permutation(d.overall.values)
    perm.append(eff(d, "overall")["b"])
rob["2_permutation_p"] = float((np.abs(perm) >= abs(h1["b"])).mean())
ctrl_np = [c for c in CTRL if c != "prior_loss"]


def eff_np(df, y):
    d = df.copy()
    d["_x"] = zs(d.overall)
    m = ols(d, ["_x"] + ctrl_np, y)
    return {"b": m.params["_x"] * 100, "lo": m.conf_int().loc["_x", 0] * 100, "hi": m.conf_int().loc["_x", 1] * 100}


rob["3_reverse_lag"] = {"later_2026": eff_np(S, "y"), "earlier_2024": eff_np(S, "y_early")}
Sl = S.copy()
Sl["y"] = np.log1p(Sl.y)
rob["4_log_y"] = eff(Sl, "overall")
Ss = S[S.size_change.abs() <= 0.3]
rob["5_stable_size"] = eff(Ss, "overall") | {"excluded": int(len(S) - len(Ss))}
Sx = POP.join(F_lex, how="inner")
rob["6_lexicon"] = eff(Sx, "overall")
rob["6_lexicon_vs_ai_r"] = float(np.corrcoef(F_lex.loc[S.index, "overall"], S.overall)[0, 1])
S10 = POP.join(F_cur, how="inner")
S10 = S10[S10.n_reviews >= 10]
rob["7_current_10plus"] = eff(S10, "overall") if len(S10) >= 15 else {"n": len(S10), "note": "회사 부족"}
R["robustness"] = rob

# 표본 vs 모집단 (선택 편향)
R["selection"] = {"sample": S[["y", "prior_loss", "log_size"]].describe().loc[["mean", "50%"]].round(3).to_dict(),
                  "population": POP[["y", "prior_loss", "log_size"]].describe().loc[["mean", "50%"]].round(3).to_dict()}

# ---------------------------------------------------------------- 6. 사람 검증 (있으면)
hc = PRIV / "human_coding_done.xlsx"
if hc.exists():
    H = pd.read_excel(hc, dtype=str)
    H = H.merge(rv[["review_id"] + list(labels_ai.columns)], on="review_id", suffixes=("_h", ""))
    kap = {}
    for a in ASP:
        h = pd.to_numeric(H[f"{a}_neg_h"]).fillna(0) - pd.to_numeric(H[f"{a}_pos_h"]).fillna(0)
        m = H[f"{a}_neg"].astype(int) - H[f"{a}_pos"].astype(int)
        po = (h == m).mean()
        cats = [-1, 0, 1]
        pe = sum((h == c).mean() * (m == c).mean() for c in cats)
        kap[a] = (po - pe) / (1 - pe) if pe < 1 else np.nan
    R["kappa"] = kap

# ---------------------------------------------------------------- 7. 저장 (집계값만)
A.to_csv(OUT / "t2_aspect_effects.csv", index=False, encoding="utf-8-sig")
agg = S[["n_reviews"] + ASP + ["overall", "rating", "y", "prior_loss"]].rename(index=alias).round(4)
agg.to_csv(OUT / "t1_firm_scores_pseudonym.csv", encoding="utf-8-sig")
(OUT / "v3_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: R[k] for k in ["n_firms", "n_reviews", "H1", "H2", "H3", "checks"]}, ensure_ascii=False, default=lambda x: round(float(x), 4), indent=1))
print(A[["aspect_ko", "b", "lo", "hi", "p_holm", "rank"]].round(3).to_string())
print(json.dumps(rob, ensure_ascii=False, default=lambda x: round(float(x), 4)))
