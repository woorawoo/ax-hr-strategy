# -*- coding: utf-8 -*-
"""
피플애널리틱스 HR 진단·벤치마크 시뮬레이터
==================================================================
국민대학교 경영대학원 「피플애널리틱스」 기말 프로젝트 (2026 가을학기)

- 입력 자료(앱 내 포함): assets/model_params.json (기업 단위 통계 요약치·회귀/SEM 계수·
  업종 벤치마크·경고), assets/benchmark_population_sizes.json (모집단 업종×규모 3×3 벤치마크,
  analysis_results_v2.md 표 4-1과 전 셀 대조 확인), assets/fig1~4.png (익명화된 집계 그림)
- 리뷰 원문, 기업 실명 매핑 CSV, 개별 기업 행 자료는 이 폴더에 포함하지 않는다.
- 이 앱의 수치는 모두 run_analysis.py(seed=20261210)의 출력에서 가져왔다.
  앱은 어떤 수치도 새로 추정하지 않는다(임의 계수·임의 단가 없음).

실행:  streamlit run app.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# ----------------------------------------------------------------------------
# 0. 기본 설정
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"

st.set_page_config(
    page_title="피플애널리틱스 HR 진단·벤치마크",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#1F4E79"
BLUE = "#2E75B6"
RED = "#C0392B"
AMBER = "#B7791F"
GREEN = "#1E7B4F"
GRAY = "#5A6472"


@st.cache_data(show_spinner=False)
def load_params() -> dict:
    with open(ASSETS / "model_params.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_size_bench() -> dict:
    """모집단 업종×규모(3구간) 벤치마크 — analysis_results_v2.md 표 4-1과 전 셀 대조 확인된 값."""
    with open(ASSETS / "benchmark_population_sizes.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def setup_font() -> str:
    """한글 폰트 등록(차트 글자 깨짐 방지). 폰트가 없으면 기본 폰트로 동작."""
    font_path = ASSETS / "NotoSansKR.ttf"
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        name = font_manager.FontProperties(fname=str(font_path)).get_name()
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False
    return plt.rcParams["font.family"][0] if isinstance(plt.rcParams["font.family"], list) else str(
        plt.rcParams["font.family"]
    )


P = load_params()
BENCH_SIZE = load_size_bench()           # 업종×규모(30인 미만/30~99인/100인 이상) 벤치마크
setup_font()

FR = P["feature_reference"]          # 변수별 표본 평균·표준편차
OUT = P["outcome"]                    # 결과변수 요약
SIM = P["simulator"]                  # 선택 모형(M3) 계수
SEM = P["sem"]                        # 구조방정식 경로
VAL = P["validity"]                   # 타당도·경고
BENCH = P["benchmark_population"]     # 국민연금 1,680개사 업종 벤치마크
SAMPLE_BENCH = P["sample_benchmark"]  # 45개사 표본 업종 요약
COST = P["cost_model"]

ND = NormalDist()

# 5대 HR 요인 (잡플래닛 5축)
FACTORS = [
    ("score_promotion", "승진 기회"),
    ("score_benefit", "복지·급여"),
    ("score_worklife", "워라밸"),
    ("score_culture", "사내문화"),
    ("score_management", "경영진"),
]

# --- SEM 측정모형 부하량(표준화)과 경로 신뢰구간 -----------------------------
# 출처: analysis_results.md 7-2 (측정모형: 추천율 1.000 / CEO지지율 0.820 / 사내문화 0.755)
#       analysis_results.md 7-3 (부트스트래핑 B=400: X→ATTR 95% CI 0.085~0.603)
ATTR_LOADING = {"recommend_pct": 1.000, "ceo_support_pct": 0.820, "score_culture": 0.755}
A_PATH_CI = (0.085, 0.603)

# 사전 감성극성의 표본 분포(analysis_results.md 1-5 기술통계: 평균 -0.03, SD 0.21)
POL_MEAN, POL_SD = -0.032, 0.210

INDUSTRIES = ["항공", "여행", "호텔·숙박·관광"]
SIZE_ALL = "전체(모집단)"
SIZE_OPTIONS = [SIZE_ALL] + [s for s in BENCH_SIZE["size_bins"] if s not in SIZE_ALL]
INDUSTRY_LABEL = {
    "항공": "항공 (n=143)",
    "여행": "여행·OTA (n=827)",
    "호텔·숙박·관광": "호텔·숙박·관광 (n=710)",
}

# ----------------------------------------------------------------------------
# 1. 스타일
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px; }}
      h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.02em; }}
      .hero {{
        background: linear-gradient(135deg, {NAVY} 0%, {BLUE} 100%);
        color: #fff; border-radius: 14px; padding: 22px 26px 18px 26px; margin-bottom: 14px;
      }}
      .hero .kicker {{ font-size: 0.82rem; letter-spacing: 0.14em; opacity: .85; text-transform: uppercase; }}
      .hero h1 {{ color: #fff; font-size: 1.85rem; margin: 6px 0 6px 0; }}
      .hero p {{ color: #EAF1F8; margin: 0; font-size: 0.95rem; line-height: 1.5; }}
      .card {{
        border-radius: 12px; padding: 16px 18px; height: 100%;
        background: #F7F9FC; border: 1px solid #E1E7EF; border-left: 6px solid {BLUE};
      }}
      .card h4 {{ margin: 0 0 6px 0; font-size: 1.0rem; color: {NAVY}; }}
      .card p {{ margin: 0; font-size: 0.88rem; color: #2C3440; line-height: 1.55; }}
      .card .tag {{ display:inline-block; font-size:0.72rem; font-weight:700; color:#fff;
                    background:{BLUE}; border-radius: 999px; padding: 1px 9px; margin-bottom: 8px; }}
      .card.c1 {{ border-left-color: {GREEN}; }} .card.c1 .tag {{ background: {GREEN}; }}
      .card.c2 {{ border-left-color: {RED}; }}   .card.c2 .tag {{ background: {RED}; }}
      .card.c3 {{ border-left-color: {NAVY}; }}  .card.c3 .tag {{ background: {NAVY}; }}
      .verdict {{
        background: #FBFCFE; border: 1px solid #DDE4EE; border-radius: 12px;
        padding: 14px 18px; margin: 4px 0 16px 0; font-size: 0.95rem; line-height: 1.6; color: #1A2430;
      }}
      .verdict b {{ color: {NAVY}; }}
      .warn {{
        background: #FFF8E6; border: 1px solid #F0D48A; border-left: 6px solid {AMBER};
        border-radius: 10px; padding: 13px 16px; font-size: 0.88rem; line-height: 1.6; color: #4A3A12;
        margin-bottom: 12px;
      }}
      .danger {{
        background: #FDF0EE; border: 1px solid #F0B7AE; border-left: 6px solid {RED};
        border-radius: 10px; padding: 13px 16px; font-size: 0.88rem; line-height: 1.6; color: #5E1A12;
        margin-bottom: 12px;
      }}
      .note {{ font-size: 0.82rem; color: {GRAY}; line-height: 1.6; }}
      .kpi-note {{ font-size: 0.8rem; color: {GRAY}; margin-top: -6px; }}
      [data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
      [data-testid="stSidebar"] {{ background: #F7F9FC; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def pct_from_z(z: float) -> float:
    """정규분포 가정 하 백분위(0~100)."""
    return 100.0 * ND.cdf(z)


def fmt_signed(value: float, digits: int = 2, unit: str = "") -> str:
    """-0.00 대신 +0.00 으로 보이는 부호 표기."""
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0.0
    return f"{value:+.{digits}f}{unit}"


def quantile_percentile(value: float, q: dict) -> float:
    """공표된 분위수(p10·p25·중앙값·p75·p90) 사이를 선형 보간해 백분위를 근사한다."""
    anchors = [(q["p10"], 10.0), (q["p25"], 25.0), (q["median"], 50.0), (q["p75"], 75.0), (q["p90"], 90.0)]
    xs = [a[0] for a in anchors]
    ps = [a[1] for a in anchors]
    if value <= xs[0]:
        lo = max(0.0, xs[0] - (xs[1] - xs[0]))
        if xs[0] - lo < 1e-9:
            return 10.0 if value >= xs[0] else 5.0
        return max(0.0, 10.0 * (value - lo) / (xs[0] - lo))
    if value >= xs[-1]:
        hi = xs[-1] + (xs[-1] - xs[-2])
        if hi - xs[-1] < 1e-9:
            return 90.0 if value <= xs[-1] else 95.0
        return min(100.0, 90.0 + 10.0 * (value - xs[-1]) / (hi - xs[-1]))
    return float(np.interp(value, xs, ps))


def fig_industry_bench(user_value: float, user_industry: str, stats_map: dict | None = None, show_n: bool = False):
    """업종 3집단 사분위 요약 + 사용자 값 표시.

    stats_map 을 주면 그 비교군(예: 특정 규모층의 3개 업종)으로 그린다. 키는 업종명,
    값은 p10·p25·median·p75·p90·n 을 담은 dict(모집단 전체 분포와 규모층 분포 모두 같은 형태).
    """
    bench = stats_map if stats_map is not None else BENCH["by_industry"]
    order = INDUSTRIES
    stats, labels = [], []
    for name in order:
        d = bench[name]
        stats.append(
            {
                "label": name,
                "whislo": d["p10"],
                "q1": d["p25"],
                "med": d["median"],
                "q3": d["p75"],
                "whishi": d["p90"],
                "fliers": [],
            }
        )
        labels.append(f"{name}\n(n={d['n']:,})" if show_n else name)

    fig, ax = plt.subplots(figsize=(7.6, 3.1), dpi=200)
    bxp_kw = dict(
        patch_artist=True,
        widths=0.52,
        showfliers=False,
        boxprops=dict(facecolor="#DCE6F2", edgecolor=NAVY, linewidth=1.1),
        whiskerprops=dict(color=NAVY, linewidth=1.0),
        capprops=dict(color=NAVY, linewidth=1.0),
        medianprops=dict(color=NAVY, linewidth=2.2),
    )
    try:  # matplotlib >= 3.10
        bxp = ax.bxp(stats, orientation="horizontal", **bxp_kw)
    except TypeError:  # 구버전 matplotlib 호환
        bxp = ax.bxp(stats, vert=False, **bxp_kw)
    for patch, name in zip(bxp["boxes"], order):
        if name == user_industry:
            patch.set_facecolor("#BBD3EE")
            patch.set_linewidth(2.0)

    for i, name in enumerate(order, start=1):
        d = bench[name]
        ax.text(
            d["median"],
            i - 0.40,
            f"중앙값 {d['median']:.1f}",
            color=NAVY,
            fontsize=7.5,
            ha="center",
            va="top",
            zorder=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8),
        )

    ax.axvline(user_value, color=RED, linestyle="--", linewidth=1.8, zorder=1)
    ax.annotate(
        f"우리 회사 {user_value:.1f}%p",
        xy=(user_value, len(order) + 0.62),
        xytext=(0, 0),
        textcoords="offset points",
        color=RED,
        fontsize=9,
        ha="center",
        va="bottom",
        fontweight="bold",
        zorder=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
    )
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(labels, fontsize=8.5 if show_n else 9)
    ax.set_ylim(0.35, len(order) + 1.15)
    ax.set_xlabel("연간 상실률(%p) = 12개월 상실가입자 ÷ 평균가입자", fontsize=9, color="#333")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color="#E6EAF0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C9D1DB")
    fig.tight_layout()
    return fig


def fig_factor_profile(df: pd.DataFrame):
    """5축 백분위 가로 막대(표본 45개사 기준)."""
    fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=200)
    labels = df["요인"].tolist()[::-1]
    vals = df["백분위"].tolist()[::-1]
    colors = [GREEN if v >= 60 else (RED if v <= 40 else BLUE) for v in vals]
    bars = ax.barh(labels, vals, color=colors, height=0.55, alpha=0.9)
    ax.axvline(50, color=GRAY, linestyle=":", linewidth=1.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("표본 45개사 내 백분위 (50 = 표본 중앙)", fontsize=8.5, color="#333")
    ax.tick_params(axis="both", labelsize=9)
    for bar, v in zip(bars, vals):
        ax.text(min(v + 2, 97), bar.get_y() + bar.get_height() / 2, f"{v:.0f}", va="center", fontsize=8.5, color="#333")
    ax.grid(axis="x", color="#E6EAF0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C9D1DB")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# 2. 사이드바
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🧭 피플애널리틱스\n**HR 진단·벤치마크 시뮬레이터**")
    st.caption("국민대 경영대학원 · 2026 가을학기 기말 프로젝트")
    st.divider()

    st.markdown("**이 앱이 하는 것**")
    st.markdown(
        "- 리뷰 텍스트로 **직원 인식**을 진단\n"
        "- 국민연금 **1,680개사** 업종×규모 벤치마크에 위치 확인\n"
        "- 검증되지 않은 **what-if**를 경고와 함께 탐색"
    )
    st.markdown("**이 앱이 하지 않는 것**")
    st.markdown(
        "- ❌ 우리 회사 **퇴사율 예측**\n"
        "- ❌ HR 정책의 **인과효과 추정**\n"
        "- ❌ 리뷰 원문·기업 실명 공개"
    )
    st.divider()
    st.markdown("**자료 규모**")
    c1, c2 = st.columns(2)
    c1.metric("분석 표본", "45개사")
    c2.metric("리뷰", "265건")
    c1.metric("모집단", "1,680개사")
    c2.metric("기간", "12개월")
    st.divider()
    st.caption(
        "출처: 공공데이터포털 「국민연금 가입 사업장 내역」(2025-11~2026-10), "
        "잡플래닛 기업리뷰(2026-12-10 수집, 학술 목적·비재배포). "
        "수치는 run_analysis.py(seed=20261210) 출력값입니다."
    )

# ----------------------------------------------------------------------------
# 3. 첫 화면 — 핵심 메시지 3줄
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="kicker">People Analytics · HR Diagnostic &amp; Benchmark</div>
      <h1>리뷰는 ‘인식’을 재고, 업종은 ‘10.5%’를 설명한다</h1>
      <p>임직원 리뷰 텍스트(잡플래닛 265건) × 국민연금 상실가입자 공공데이터(1,680개사 12개월)로
      “무엇이 측정되고, 무엇이 측정되지 않는가”를 화면 하나로 확인하는 진단·벤치마크 도구입니다.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="verdict">
      <b>한 문장 결론 —</b> 잡플래닛 리뷰의 텍스트·감성은 <b>직원 인식을 타당하게 측정</b>하지만
      (텍스트→추천 예측 AUC 0.689, 감성→인식 경로 a=+0.350·p=.012),
      이 표본(N=45, 단면)에서는 그 인식이 <b>실제 퇴사율 proxy를 유의하게 예측하지 못했습니다</b>(가설 기각).
      대신 <b>업종 구조 차이</b>가 상실률 순위 변동의 약 <b>10.5%</b>(η²=0.105)를 설명합니다.
      유의한 리뷰 효과가 없던 것보다는 크지만, 변동의 대부분은 아닙니다.
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3, gap="medium")
with col1:
    st.markdown(
        f"""
        <div class="card c1">
          <span class="tag">① 측정은 된다</span>
          <h4>리뷰 텍스트·감성은 직원 인식을 타당하게 측정한다</h4>
          <p>5대 불만요인이 언급된 리뷰는 해당 평점축이 일관되게 낮았고(5개 중 5개 p&lt;.05),
          사전 감성극성은 직원 인식과 유의하게 연결됩니다
          (<b>a=+0.350, p=.012</b>, 텍스트→추천 예측 <b>AUC 0.689</b>).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""
        <div class="card c2">
          <span class="tag">② 예측은 안 된다</span>
          <h4>단면 표본 N=45에서 퇴사율을 직접 예측하지 못한다(기각)</h4>
          <p>인식 → 연간상실률 경로는 유의하지 않고
          (<b>b=−0.137, p=.353</b>, 95% CI −0.409~+0.101),
          외표본 R²는 음수(−0.37), 고이직 분류 <b>AUC 0.464</b>(무정보 수준)입니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""
        <div class="card c3">
          <span class="tag">③ 업종은 중간 크기</span>
          <h4>업종 차이는 실재하지만 효과크기는 10.5% (모집단 1,680개사)</h4>
          <p>연간상실률 중앙값 <b>항공 20.7% &lt; 여행 32.4% &lt; 호텔·숙박·관광 52.5%p</b>
          (Kruskal-Wallis H=177.8, p=2.5e-39, <b>η²=0.105</b>). 우리 회사 이직률은
          <b>같은 업종·같은 규모 안에서</b> 읽어야 합니다(② 탭에서 규모 선택, 보고서 표 9·제언 ②).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")
st.caption(
    "👉 아래 탭 순서대로 보시면 됩니다. **①** 우리 회사 인식 진단 → **②** 업종 안에서의 위치 → "
    "**③** 정책 시나리오(탐색용, 경고 필수 확인) → **④** 방법론·한계·윤리. "
    "모든 화면의 수치는 재현 스크립트 출력값이며, 앱은 새로운 추정치를 만들지 않습니다."
)
st.divider()

# ----------------------------------------------------------------------------
# 4. 탭
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "① 직원 인식 진단",
        "② 업종별 퇴사율 벤치마크",
        "③ HR 정책 시나리오 (탐색용)",
        "④ 방법론·한계·윤리·사용법",
    ]
)

# ============================ TAB 1 =========================================
with tab1:
    st.markdown("### ① 직원 인식·추천율 진단")
    st.caption(
        "통계적으로 검증된 경로만 사용합니다: **5축 점수 → 표본 내 위치 진단**, "
        "**리뷰 텍스트 감성 → 직원 인식 예상**(SEM 경로 a=+0.350, p=.012)."
    )

    left, right = st.columns([1.05, 1.35], gap="large")

    with left:
        st.markdown("**1) 우리 회사 5대 HR 요인 점수** (5점 척도, 기본값 = 표본 평균)")
        vals = {}
        for key, label in FACTORS:
            ref = FR[key]
            vals[key] = st.slider(
                label,
                min_value=1.0,
                max_value=5.0,
                value=round(ref["mean"], 1),
                step=0.1,
                help=f"표본 45개사 평균 {ref['mean']:.2f} · 표준편차 {ref['sd']:.2f} · 관측범위 {ref['min']}~{ref['max']}",
            )
        st.markdown("**2) 리뷰 텍스트 감성 점수**")
        polarity = st.slider(
            "사전 기반 감성극성 (−1 전면 부정 ~ +1 전면 긍정)",
            min_value=-0.62,
            max_value=0.52,
            value=round(POL_MEAN, 2),
            step=0.01,
            help="리뷰 265건의 사전 기반 극성(부정어 반전 처리). 표본 평균 −0.03, SD 0.21, 관측범위 −0.62~+0.52.",
        )
        st.caption("감성 점수는 리뷰 원문이 아니라 **기업 단위 집계값**입니다(평균·표준편차만 사용).")

    with right:
        rows, zs = [], []
        for key, label in FACTORS:
            ref = FR[key]
            z = (vals[key] - ref["mean"]) / ref["sd"]
            zs.append(z)
            rows.append(
                {
                    "요인": label,
                    "입력": round(vals[key], 1),
                    "표본 평균": round(ref["mean"], 2),
                    "표본 SD": round(ref["sd"], 2),
                    "z": round(z, 2),
                    "백분위": round(pct_from_z(z), 0),
                }
            )
        df = pd.DataFrame(rows)
        comp_z = float(np.mean(zs))
        comp_pct = pct_from_z(comp_z)

        st.markdown("**진단 A — 표본 45개사 안에서의 위치**")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "5축 종합 백분위",
            f"{comp_pct:.0f}",
            delta=f"{fmt_signed(comp_z, 2, ' SD')}",
            delta_color="normal",
            help="5개 축 z점수의 단순평균을 정규분포로 환산한 백분위. 50=표본 중앙, 100=가장 좋음.",
        )
        m2.metric("표본 상위", f"{max(0, 100 - comp_pct):.0f}%", help="100 − 백분위 (높을수록 우수)")
        weakest = df.loc[df["백분위"].idxmin()]
        m3.metric("최저 요인", weakest["요인"], delta=f"{weakest['백분위']:.0f}점", delta_color="off")
        st.pyplot(fig_factor_profile(df), clear_figure=True)
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption(
            "※ 이 값은 **표본 내 상대 위치**입니다. 5축 점수→퇴사율 회귀는 표본에서 유의하지 않았으므로"
            "(M1 R²=0.061, p(F)=0.873) 백분위를 퇴사율 예측치로 읽지 않습니다."
        )

        st.divider()
        st.markdown("**진단 B — 예상 직원 인식 (SEM 검증 경로)**")
        st.caption(
            "텍스트 감성 → 인식 잠재요인(추천율·CEO지지율·사내문화) 경로는 유의했습니다"
            f"(a={SEM['a_x_to_attr_std']:.3f}, p=.012, R²(인식)=0.122). "
            "측정모형 부하량(추천 1.000 / CEO 0.820 / 사내문화 0.755)으로 세 지표를 환산합니다."
        )
        z_pol = (polarity - POL_MEAN) / POL_SD
        a = SEM["a_x_to_attr_std"]
        attr_z = a * z_pol

        b1, b2, b3 = st.columns(3)
        for col, (key, name, fmt, unit) in zip(
            (b1, b2, b3),
            [
                ("recommend_pct", "예상 추천율", "{:.1f}%", "%p"),
                ("ceo_support_pct", "예상 CEO지지율", "{:.1f}%", "%p"),
                ("score_culture", "예상 사내문화", "{:.2f}점", "점"),
            ],
        ):
            ref = FR[key]
            load = ATTR_LOADING[key]
            pred = ref["mean"] + ref["sd"] * load * attr_z
            e1 = ref["sd"] * load * a               # 감성 1 SD 개선 시 기대 변화
            e_lo = ref["sd"] * load * A_PATH_CI[0]
            e_hi = ref["sd"] * load * A_PATH_CI[1]
            col.metric(name, fmt.format(pred), delta=f"{fmt_signed(pred - ref['mean'], 1, unit)} vs 평균", delta_color="off")
            col.caption(f"감성 1 SD 개선 시 {fmt_signed(e1, 1, unit)} (95% CI {e_lo:+.1f} ~ {e_hi:+.1f})")

        st.markdown(
            f"""
            <div class="warn">
            <b>읽는 법</b> — 이 예상치는 “리뷰 감성이 1 SD 좋아질 때 인식이 어떻게 움직이는가”의
            <b>조건부 상관</b>입니다(인과 아님). 인식 잠재요인의 설명력 R²=0.122로,
            감성 외 요인이 인식 변동의 약 88%를 차지합니다. 또한 사내문화 슬라이더(진단 A)는
            <b>인식의 ‘원인’이 아니라 ‘지표’</b>이므로 이 예상치에 직접 대입하지 않았습니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ============================ TAB 2 =========================================
with tab2:
    st.markdown("### ② 업종별 퇴사율 벤치마크 — 국민연금 모집단 1,680개사 · 업종 × 규모(3×3)")
    st.caption(
        "결과변수는 국민연금 가입사업장 12개월 **연간 상실률**(상실가입자 합 ÷ 평균가입자 × 100)로, "
        "자발적 퇴사가 아닌 **퇴사율 proxy**입니다(기간제·일용직 계약만료·계열 이동 포함). "
        "규모는 **평균가입자수** 기준 30인 미만 / 30~99인 / 100인 이상으로 나누었습니다."
    )

    c_in1, c_in2, c_in3 = st.columns([1.15, 1.0, 1.0])
    with c_in1:
        industry = st.selectbox(
            "우리 회사 업종",
            INDUSTRIES,
            index=1,
            format_func=lambda x: INDUSTRY_LABEL[x],
            help="국민연금 업종코드는 법인 신고값이라 호텔·여행 구분이 깨져 있어, 3집단 비교는 모집단(1,680개사) 기준입니다.",
        )
    with c_in2:
        size_choice = st.selectbox(
            "우리 회사 규모",
            SIZE_OPTIONS,
            index=0,
            help="평균가입자수 기준입니다. '전체(모집단)'을 고르면 규모로 나누지 않은 업종 전체 분포(기존 화면)와 비교합니다.",
        )
    with c_in3:
        cur_rate = st.number_input(
            "현재 연간 상실률(%p)",
            min_value=0.0,
            max_value=300.0,
            value=float(OUT["median"]),
            step=0.5,
            help=f"모르면 표본 중앙값({OUT['median']}%p)으로 두고 보세요. 100%p 초과는 기간제·일용직 비중이 큰 사업장에서 흔합니다.",
        )

    size_key = None if size_choice == SIZE_ALL else size_choice
    if size_key is None:
        q = BENCH["by_industry"][industry]
        bench_map = BENCH["by_industry"]
        scope_label = f"{industry} 전체 규모"
    else:
        q = BENCH_SIZE["by_industry"][industry][size_key]
        bench_map = {ind: BENCH_SIZE["by_industry"][ind][size_key] for ind in INDUSTRIES}
        scope_label = f"{industry} · {size_key}"

    pctile = quantile_percentile(cur_rate, q)
    diff_med = cur_rate - q["median"]
    iqr = q["p75"] - q["p25"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "비교군 내 백분위",
        f"{pctile:.0f}",
        help="공표된 분위수(p10·p25·중앙값·p75·p90) 사이 선형 보간 근사치. 높을수록 이직이 많음.",
    )
    k2.metric("비교군 중앙값", f"{q['median']:.1f}%p", delta=f"{diff_med:+.1f} vs 중앙값", delta_color="inverse")
    k3.metric("사분위 범위(p25~p75)", f"{q['p25']:.1f}~{q['p75']:.1f}", help=f"IQR {iqr:.1f}%p")
    k4.metric("비교군", f"{q['n']:,}개사", help=f"비교군 평균 {q['mean']:.1f}%p · 비교군: {scope_label}")

    if size_key is not None:
        se = BENCH_SIZE["size_effect"]
        kw_i = se["kw_within_industry"][industry]
        n_all_ind = BENCH["by_industry"][industry]["n"]
        share = q["n"] / n_all_ind * 100
        st.markdown(
            f'<div class="note">비교군 = <b>{scope_label}</b> {q["n"]:,}개사'
            f' (같은 업종 전체 {n_all_ind:,}개사 중 {share:.0f}%). '
            "규모 자체는 상실률을 가르지 않습니다"
            f' — {industry} 안에서 규모 3구간 차이는 H={kw_i["H"]:.2f}, p={kw_i["p"]:.2f}로 비유의,'
            f' 모집단 전체 규모↔상실률 상관도 ρ={se["rho_size_vs_loss"]:+.3f}로 사실상 0입니다.'
            " 따라서 규모 구간은 ‘작은 회사라서 많이 나간다’가 아니라 <b>같은 규모의 비교군</b>을 보여주는 용도입니다.</div>",
            unsafe_allow_html=True,
        )

    if pctile >= 75:
        msg, box = (
            f"우리 회사는 <b>{scope_label}</b> 비교군 {q['n']:,}개사 중 <b>상위 {100 - pctile:.0f}%</b> 수준으로 이직이 많은 편입니다. "
            "같은 비교군 안에서도 구조적 상단에 있으므로, 채용·교육 재투자 비용을 먼저 계량하세요.",
            "danger",
        )
    elif pctile <= 25:
        msg, box = (
            f"우리 회사는 <b>{scope_label}</b> 비교군 {q['n']:,}개사 중 <b>하위 {pctile:.0f}%</b> 수준으로 이직이 적은 편입니다. "
            "같은 비교군 평균 대비 구조적 이점이 있으니, 이 수준을 유지하는 요인을 내부 데이터로 확인하세요.",
            "warn",
        )
    else:
        msg, box = (
            f"우리 회사는 <b>{scope_label}</b> 비교군의 <b>중간 영역(사분위 안)</b>에 있습니다. "
            "업종 차이는 실재하지만 변동의 약 10.5%를 설명하는 중간 크기이므로, 개선 여지는 ‘비교군 중앙값 대비’로 판단하세요.",
            "warn",
        )
    st.markdown(f'<div class="{box}">{msg}</div>', unsafe_allow_html=True)

    st.pyplot(fig_industry_bench(cur_rate, industry, bench_map, show_n=size_key is not None), clear_figure=True)
    if size_key is None:
        st.caption("상자 = 사분위(p25–p75), 굵은 선 = 중앙값, 수염 = p10–p90, 점선 = 우리 회사 입력값.")
    else:
        st.caption(
            "상자 = 사분위(p25–p75), 굵은 선 = 중앙값, 수염 = p10–p90, 점선 = 우리 회사 입력값. "
            f"**같은 규모층({size_key}) 안의 3개 업종**을 비교합니다(막대 옆 n = 그 칸의 사업장 수)."
        )

    st.markdown("#### 같은 업종 · 규모별 위치 (3×3의 한 줄)")
    pos_rows = []
    for s in SIZE_OPTIONS:
        d = BENCH["by_industry"][industry] if s == SIZE_ALL else BENCH_SIZE["by_industry"][industry][s]
        pos_rows.append(
            {
                "규모 구간": s,
                "선택": "✔" if s == size_choice else "",
                "n": d["n"],
                "평균(%p)": round(d["mean"], 1),
                "중앙값(%p)": d["median"],
                "p25~p75": f"{d['p25']:.1f}~{d['p75']:.1f}",
                "우리 위치(백분위)": round(quantile_percentile(cur_rate, d)),
            }
        )
    st.dataframe(pd.DataFrame(pos_rows), hide_index=True, width="stretch")
    _kw_i = BENCH_SIZE["size_effect"]["kw_within_industry"][industry]
    _meds = [BENCH_SIZE["by_industry"][industry][s]["median"] for s in SIZE_OPTIONS[1:]]
    st.caption(
        f"입력한 상실률({cur_rate:.1f}%p)이 각 비교군에서 차지하는 백분위입니다. `전체(모집단)` 행은 규모를 나누지 않은 "
        f"업종 전체 분포입니다. {industry}의 세 규모층 중앙값은 {min(_meds):.1f}~{max(_meds):.1f}%p로 차이가 작고 "
        f"업종 내 규모 차이도 비유의합니다(H={_kw_i['H']:.2f}, p={_kw_i['p']:.2f}) — **같은 업종·같은 규모**를 고르는 것은 "
        "비교군을 더 비슷하게 맞추는 작업이지, 규모가 퇴사율을 설명한다는 뜻이 아닙니다."
    )

    st.markdown("#### 이 화면에서 가져갈 실무 시사점 3가지")
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown(
            f"""
            <div class="card c3">
              <span class="tag">시사점 1</span>
              <h4>목표는 같은 비교군 중앙값으로 잡는다</h4>
              <p>전사 공통 목표(예: “상실률 30%”)보다 <b>{scope_label} 중앙값 {q['median']:.1f}%p</b> 대비
              상대 목표가 합리적입니다. 업종과 규모가 다르면 같은 수치도 의미가 달라집니다.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="card c1">
              <span class="tag">시사점 2</span>
              <h4>리뷰는 ‘진단’에, 퇴사율은 ‘구조’에</h4>
              <p>리뷰·평점은 직원 인식 진단에 타당하지만(AUC 0.689),
              퇴사율 예측 지표로 단정할 수 없습니다(외표본 R² 음수). 두 지표를 한 표에서
              <b>같은 축</b>으로 읽지 마세요.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="card c2">
              <span class="tag">시사점 3</span>
              <h4>고용형태 구성을 같이 봐야 한다</h4>
              <p>호텔·숙박·관광의 높은 상실률은 기간제·계약직 순환의 영향이 큽니다.
              정규직 자발적 퇴사와 구분해 읽으려면 <b>고용형태별 인원</b>을 내부 지표로 붙여야 합니다.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("3×3 벤치마크 표(업종 × 규모) · 검정 결과 · 표본(45개사) 비교", expanded=False):
        st.markdown("**모집단 1,680개사 — 업종 × 규모 3구간 (3×3)**")
        tbl33 = pd.DataFrame(
            [
                {
                    "업종": g,
                    "규모": s,
                    "n": d["n"],
                    "평균(%p)": round(d["mean"], 1),
                    "중앙값(%p)": d["median"],
                    "p25": d["p25"],
                    "p75": d["p75"],
                    "IQR": d["iqr"],
                    "우리 위치(백분위)": round(quantile_percentile(cur_rate, d)),
                }
                for g in INDUSTRIES + ["전체"]
                for s in SIZE_OPTIONS[1:]
                for d in [BENCH_SIZE["by_industry"][g][s]]
            ]
        )
        st.dataframe(tbl33, hide_index=True, width="stretch")
        st.caption(
            "출처: `analysis_results_v2.md` 표 4-1. `build_benchmark_sizes.py`가 원자료에서 다시 집계해 n·평균·중앙값·Q1·Q3·IQR **전 셀 일치**를 확인했습니다. "
            "우리 위치는 입력한 상실률의 백분위(분위수 선형보간)입니다."
        )
        _se = BENCH_SIZE["size_effect"]
        st.markdown(
            "**3×3을 읽는 두 가지 규칙**\n"
            f"- **규모층 안에서도 업종 차이는 유지됩니다**: 30인 미만 η²={_se['kw_within_size']['30인 미만']['eta2']:.3f}, "
            f"30~99인 η²={_se['kw_within_size']['30~99인']['eta2']:.3f}, 100인 이상 η²={_se['kw_within_size']['100인 이상']['eta2']:.3f} (모두 p<.001). "
            "→ 업종이 다르면 같은 규모라도 비교 대상이 아닙니다.\n"
            f"- **업종 안에서 규모 효과는 없습니다**: 항공 H={_se['kw_within_industry']['항공']['H']:.2f}(p={_se['kw_within_industry']['항공']['p']:.2f}), "
            f"여행 H={_se['kw_within_industry']['여행']['H']:.2f}(p={_se['kw_within_industry']['여행']['p']:.2f}), "
            f"호텔·숙박·관광 H={_se['kw_within_industry']['호텔·숙박·관광']['H']:.2f}(p={_se['kw_within_industry']['호텔·숙박·관광']['p']:.2f}), "
            f"전체 규모↔상실률 ρ={_se['rho_size_vs_loss']:+.3f}. → 규모 칸은 ‘같은 조건의 비교군’일 뿐, 규모가 원인이 아닙니다."
        )
        st.markdown("**모집단 — 업종 3집단(규모 구분 없음)**")
        tbl = pd.DataFrame(
            [
                {
                    "업종": name,
                    "n": d["n"],
                    "평균(%p)": round(d["mean"], 1),
                    "중앙값(%p)": d["median"],
                    "p25": d["p25"],
                    "p75": d["p75"],
                    "p10": d["p10"],
                    "p90": d["p90"],
                }
                for name, d in BENCH["by_industry"].items()
            ]
        )
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.markdown(
            "- Kruskal-Wallis **H=177.78, p=2.49e-39** / 일원배치 ANOVA F=74.95, p=6.67e-32\n"
            "- 3개 쌍 모두 Mann-Whitney 유의(Holm 보정 후 p<.001): 항공 < 여행 < 호텔·숙박·관광\n"
            "- 해석: 리조트·호텔의 계약·기간제 인력 순환이 반영된 결과로 보이나, 본 자료로는 **인과 확인 불가**"
        )
        st.markdown("**참고 — 분석 표본 45개사(잡플래닛 매칭) 내 요약**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"표본 업종": k, "n": v["n"], "중앙값(%p)": v["median"], "p25": v["p25"], "p75": v["p75"]}
                    for k, v in SAMPLE_BENCH.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("표본 45개사에서는 업종 간 상실률 차이가 유의하지 않았습니다(호텔 44.3 vs 여행 47.3%p, p=0.35). 규모가 큰 사업장 위주로 치우친 표본이기 때문입니다.")
        st.image(str(ASSETS / "fig1_industry_loss_box.png"), caption="그림 1. 업종별 연간상실률 분포(모집단 1,680개사)")

# ============================ TAB 3 =========================================
with tab3:
    st.markdown("### ③ HR 정책 시나리오 시뮬레이터 <span style='font-size:0.6em;color:#C0392B'>— 탐색용</span>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="danger">
        <b>⚠ 이 시뮬레이터는 예측기가 아닙니다 (validated_as_predictor = false)</b><br>
        · 선택 모형(M3)의 외표본 <b>LOOCV R² = −0.368</b>, RMSE 37.08%p —
          무정보 기준선(모든 기업을 평균으로 예측, RMSE 32.07%p)보다 <b>나쁩니다</b>.<br>
        · 모든 레버의 <b>95% 신뢰구간이 0을 포함</b>합니다(아래 계수표). 인과효과가 아니라 <b>조건부 상관</b>입니다.<br>
        · N=45 <b>단면</b> 관측자료이며 결과변수는 국민연금 상실가입자 <b>proxy</b>입니다.<br>
        · 따라서 이 화면은 <b>“정책 효과 예측”이 아니라 “민감도 예시”</b>로만 쓰고,
          인사 의사결정의 근거로 제시하지 않습니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim_left, sim_right = st.columns([1, 1.15], gap="large")

    with sim_left:
        st.markdown("**정책 레버 조정**")
        v_manage = st.slider("경영진 평점 (5점)", 1.0, 5.0, round(FR["score_management"]["mean"], 1), 0.1,
                             help="표본 평균 2.21, SD 0.33 — 0.5점 상승은 약 1.5 SD 이동입니다.")
        v_culture = st.slider("사내문화 평점 (5점)", 1.0, 5.0, round(FR["score_culture"]["mean"], 1), 0.1,
                              help="표본 평균 2.61, SD 0.33")
        v_rec = st.slider("추천율 (%)", 0.0, 100.0, float(FR["recommend_pct"]["mean"]), 1.0,
                          help="표본 평균 30.0%, SD 12.1")
        v_tone = st.slider("리뷰 텍스트 긍정톤 (0~1)", 0.40, 0.60, round(FR["text_tone"]["mean"], 3), 0.005,
                           help="OOF 예측 확률. 표본 관측범위 0.459~0.548 — 이 범위를 크게 벗어난 값은 외삽입니다.")
        v_subs = st.number_input("평균가입자수 (명)", min_value=1.0, max_value=20000.0,
                                 value=float(round(FR["avg_subscribers"]["mean"])), step=10.0)
        v_ind = st.radio("업종", ["호텔·리조트", "여행·OTA"], horizontal=True, index=1,
                         help="모형의 hotel_dummy: 호텔·리조트=1, 여행·OTA=0")
        hotel = 1.0 if v_ind == "호텔·리조트" else 0.0
        st.divider()
        cost_per_hire = st.number_input(
            "1인당 채용비용 (원)", min_value=0, max_value=100_000_000, value=0, step=500_000,
            help="자료에 없는 값이라 기본값 0(미적용)입니다. 임의 추정치를 넣지 않았습니다. 예: 500만원 → 5,000,000",
        )
        if cost_per_hire == 0:
            st.caption("단가를 입력하면 원화 절감액이 계산됩니다. 예: 5,000,000원")

    with sim_right:
        c = SIM["coefficients"]
        intercept = SIM["intercept"]
        log_sub = math.log(v_subs)

        def predict(manage, culture, rec, tone, log_s, hd) -> float:
            return (
                intercept
                + c["score_culture"] * culture
                + c["score_management"] * manage
                + c["recommend_pct"] * rec
                + c["text_tone"] * tone
                + c["log_subscribers"] * log_s
                + c["hotel_dummy"] * hd
            )

        base = predict(
            round(FR["score_management"]["mean"], 1),
            round(FR["score_culture"]["mean"], 1),
            float(FR["recommend_pct"]["mean"]),
            round(FR["text_tone"]["mean"], 3),
            log_sub,
            hotel,
        )
        scen = predict(v_manage, v_culture, v_rec, v_tone, log_sub, hotel)
        delta = scen - base

        r1, r2, r3 = st.columns(3)
        r1.metric(
            "기준선 예측",
            f"{base:.1f}%p",
            help="같은 규모·업종에서 레버를 표본 평균 수준(화면 기본값)으로 두었을 때의 모형 출력.",
        )
        r2.metric("시나리오 예측", f"{scen:.1f}%p", delta=f"{delta:+.1f}%p", delta_color="inverse")
        seps_delta = (scen - base) / 100.0 * v_subs
        r3.metric("연간 상실자수 변화", f"{seps_delta:+.1f}명", delta_color="off",
                  help=f"평균가입자 {v_subs:,.0f}명 기준. 현재 연간 상실자수 ≈ {v_subs * scen / 100:,.0f}명")

        lo_pred = scen - 1.96 * SIM["loocv_rmse"]
        hi_pred = scen + 1.96 * SIM["loocv_rmse"]
        st.markdown(
            f"""
            <div class="warn">
            <b>예측 불확실성</b> — LOOCV RMSE {SIM['loocv_rmse']:.1f}%p 기준 95% 구간은
            <b>{lo_pred:.1f}%p ~ {hi_pred:.1f}%p</b>입니다(±{1.96 * SIM['loocv_rmse']:.1f}%p).
            무정보 기준선의 구간(±{1.96 * VAL['baseline_rmse']:.1f}%p)보다 넓어,
            <b>개별 기업의 수준을 맞히는 도구로는 쓸 수 없습니다.</b> 방향과 민감도만 참고하세요.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if cost_per_hire > 0:
            krw = (base - scen) / 100.0 * v_subs * cost_per_hire
            verb = "절감" if krw >= 0 else "증가"
            st.markdown(
                f"**채용비용 환산** — 연간 상실자수 {base / 100 * v_subs:,.0f}명 → {scen / 100 * v_subs:,.0f}명, "
                f"1인당 {cost_per_hire:,.0f}원 적용 시 **연 {abs(krw):,.0f}원 {verb}**"
            )
            st.caption(
                f"계산식: (기준선 − 시나리오)/100 × 평균가입자 × 1인당 채용비용 "
                f"(model_params.json의 cost_model). 단가는 사용자 입력값입니다."
            )
        else:
            st.caption("1인당 채용비용을 입력하면 이 시나리오의 연간 원화 환산액을 계산합니다.")

        with st.expander("모형 계수·신뢰구간·p값 (선택 모형 M3)", expanded=False):
            coef_rows = []
            for k in ["score_culture", "score_management", "recommend_pct", "text_tone", "log_subscribers", "hotel_dummy"]:
                ci = SIM["coefficient_ci95"][k]
                coef_rows.append(
                    {
                        "변수": k,
                        "계수": round(c[k], 4),
                        "95% CI 하한": round(ci[0], 3),
                        "95% CI 상한": round(ci[1], 3),
                        "p": round(SIM["coefficient_p"][k], 3),
                        "CI가 0 포함": "✔",
                    }
                )
            st.dataframe(pd.DataFrame(coef_rows), hide_index=True, width="stretch")
            st.caption(
                f"절편 {intercept:.3f} · 표본 내 잔차 SD {SIM['residual_sd_in_sample']:.2f} · "
                f"모형 R² {VAL['r2_selected']:.3f} · LOOCV R² {VAL['loocv_r2_selected']:.3f}. "
                "5축 간 상호상관이 높아(경영진 VIF 6.1) 개별 계수의 부호·크기는 불안정합니다."
            )
            st.markdown(
                "**원식** — `annual_loss_rate = −28.722193 + 22.389094×사내문화 − 25.880496×경영진 "
                "− 0.250127×추천율 + 154.126252×텍스트톤 + 0.863007×ln(평균가입자) − 0.088826×호텔더미`"
            )

        st.caption(
            "※ 경고 문구는 `model_params.json`의 `validity.warnings` 원문을 그대로 반영했습니다. "
            "이 모형은 정책 결정의 근거가 아니라, “이 데이터로 무엇을 말할 수 없는가”를 보여주는 예시입니다."
        )

    st.divider()
    st.markdown("**왜 이 화면을 이렇게까지 경고하나**")
    st.markdown(
        f"""
        - 표본이 **45개사 단면**이라 시간 순서(정책 → 이직)를 확인할 수 없습니다.
        - 검정력이 낮아 **탐지 가능한 최소 상관이 |r|=0.41**인데, 관측 상관은 최대 |r|=0.24였습니다
          — 실제 효과가 있어도 검출되지 않았을 수 있습니다(H2 오류 가능).
        - 5축 표준편차가 0.33~0.45점에 불과해 **1점당 계수는 사실상 외삽**입니다.
        - 그래서 이 앱의 결론은 “정책을 이렇게 하면 퇴사가 줄어든다”가 아니라
          **“인식은 측정되지만, 이 표본으로는 퇴사율 예측·인과 추정이 불가하다”**입니다.
        """
    )

# ============================ TAB 4 =========================================
with tab4:
    st.markdown("### ④ 방법론 · 데이터 한계 · 윤리 · 사용법")

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.markdown(
            f"""
            <div class="card">
              <span class="tag">계열 1</span>
              <h4>텍스트 마이닝 · 감성 · 요인 점수화</h4>
              <p>리뷰 340건(매칭 265건). 형태소 분석기 없이 한글 음절 토큰 + 어간 접두매칭으로
              5대 HR 요인 사전을 구축(보상·경영진·업무강도·조직문화·성장).
              감성은 (a) 사전 기반 극성(부정어 앞 2토큰 반전), (b) TF-IDF + 로지스틱 회귀로
              ‘추천 여부’를 예측한 확률(기업 단위 StratifiedGroupKFold OOF)로 계산.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="card">
              <span class="tag">계열 2</span>
              <h4>통계 검증 — 회귀 · SEM · 부트스트래핑</h4>
              <p>이분산 강건표준오차(HC3) 회귀 6모형(M1~M5 + 지역통제 M4), 다중공선성(VIF),
              민감도 6종(winsorizing·극단치 제외·log 변환), semopy 구조방정식
              (측정모형 + 경로모형, 부트스트래핑 B=400).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="card">
              <span class="tag">계열 3</span>
              <h4>머신러닝 교차검증</h4>
              <p>Ridge·ElasticNet(LOOCV), RandomForest·GradientBoosting(5×3 CV),
              고이직(≥40%) 분류 AUC, permutation importance, SHAP.
              <b>결과: 어떤 모형도 무정보 기준선을 개선하지 못함</b>(외표본 R² 전부 음수).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("#### 핵심 수치 한눈에")
    st.dataframe(
        pd.DataFrame(
            [
                {"검증": "텍스트→추천 예측 (기업 단위 Group-CV)", "결과": "AUC 0.689 / AP 0.629", "판정": "타당 (측정 가능)"},
                {"검증": "5대 불만요인 → 해당 평점축", "결과": "5개 중 5개 p<.05 (−0.43~−0.85점)", "판정": "타당"},
                {"검증": "감성 → 인식(SEM, a 경로)", "결과": "a=+0.350, p=.012, 95% CI 0.085~0.603", "판정": "유의"},
                {"검증": "인식 → 연간상실률(SEM, b 경로)", "결과": "b=−0.137, p=.353, 95% CI −0.409~+0.101", "판정": "비유의 (기각)"},
                {"검증": "간접효과(a×b)", "결과": "−0.048, 95% CI −0.206~+0.045", "판정": "0 포함"},
                {"검증": "다중회귀 M1 (5축+규모+업종)", "결과": "R²=0.061, p(F)=0.873", "판정": "비유의"},
                {"검증": "ML 회귀 (LOOCV)", "결과": "R²=−0.06~−0.90", "판정": "무정보보다 나쁨"},
                {"검증": "고이직(≥40%) 분류", "결과": "AUC 0.464 (기준 0.5)", "판정": "무정보 수준"},
                {"검증": "업종 차이 (모집단 1,680개사)", "결과": "H=177.78, p=2.49e-39, 중앙값 20.7~52.5%p", "판정": "유의"},
                {"검증": "같은 규모층 안 업종 차이", "결과": "30인 미만 η²=0.088 / 30~99인 0.167 / 100인 이상 0.314 (p<.001)", "판정": "유의 (규모 교란 아님)"},
                {"검증": "같은 업종 안 규모 차이", "결과": "H=0.80~1.57, p=0.46~0.67, ρ(규모,상실률)=+0.084", "판정": "비유의 (규모 효과 없음)"},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    colA, colB = st.columns([1.1, 1], gap="large")

    with colA:
        st.markdown("#### 데이터 한계 (해석 전 반드시 확인)")
        st.markdown(
            """
            1. **측정 대상 불일치** — 리뷰·평점은 정규직 중심의 *주관적 인식*, 결과변수는 국민연금
               *상실가입자*(기간제·일용직 계약만료, 계열 전출 포함). ‘자발적 퇴사’가 아님.
            2. **표본 크기** — N=45, α=.05·power=.80에서 탐지 가능한 최소 |r|은 **0.41**.
               관측 상관은 최대 |r|=0.24 → 2종 오류 가능.
            3. **5축 변동폭이 작음** — 기업 간 SD 0.33~0.45점(5점 척도). 1점당 계수는 외삽.
            4. **극단치의 성격** — 상실률 100%p 초과 4개사는 기간제·일용직 비중이 큰 사업장.
               제외 시 R² 0.061→0.314로 오르지만 여전히 비유의(p=.272).
            5. **시간 불일치** — 리뷰 작성연월 2024~2026 vs 상실률 2025-11~2026-10. 패널 설계 아님.
            6. **다중비교** — 15개 상관·6개 회귀·6개 민감도 동시 수행. Bonferroni α=0.003 기준으로는 유의항 없음.
            7. **텍스트 표본의 대표성** — 기업당 5건(8개사 10건). 최신 리뷰만 수집한 선택 편향(표본 추천율 45.3% vs 기업 통계 30.0%).
            8. **업종 분류** — 국민연금 업종코드는 법인 신고값이라 호텔·여행 구분이 깨져 있어(예: 호텔롯데=골프장업),
               사업모델 기준으로 직접 재분류. 표본 60개사에 항공사 0개사 → 3집단 비교는 모집단으로 수행.
            9. **인과 아님** — 모든 계수는 조건부 상관. “경영진 점수를 올리면 퇴사가 준다”는 이 설계로 뒷받침되지 않음.
            """
        )

    with colB:
        st.markdown("#### 개인정보 · 연구윤리")
        st.markdown(
            """
            - **앱에 포함하지 않은 것**: 잡플래닛 리뷰 원문, 기업 실명 매핑 CSV, 개별 기업 행 자료.
              앱은 *기업 단위 집계 통계*(`model_params.json`)와 *익명화된 그림*만 사용합니다.
            - **개인 식별 정보 없음**: 리뷰 작성자 정보는 수집·저장하지 않았고, 분석 단위는 기업입니다.
            - **수집 목적**: 학술(수업 과제) 목적, 비재배포. 출처 표기: 공공데이터포털(공공누리), 잡플래닛(이용약관 내 학술 인용 범위).
            - **이용약관 준수**: 원문 재배포·2차 저작물화 금지 원칙에 따라, 인용은 통계 요약·계수로 한정.
            - **과잉 주장 금지**: `validated_as_predictor=false` 경고를 화면에 상시 노출하고,
              시뮬레이터를 ‘정책 효과 예측’으로 표기하지 않습니다.
            - **표본 편향 고지**: 60개사 중 45개사만 국민연금과 매칭(매칭 실패 15개사) — 무작위 표본이 아닙니다.
            """
        )
        st.markdown("#### AI 활용 (생성형 AI 사용 내역)")
        st.markdown(
            """
            - 분석 스크립트·앱 구현에 **Claude(Anthropic LLM)** 를 보조 도구로 사용했습니다
              (코드 작성·검토, 문헌 검증 정리).
            - **모든 수치는 `run_analysis.py`(seed=20261210)·`run_analysis_v2.py`의 실행 출력**이며, LLM이 수치를 생성하거나
              대체하지 않았습니다. 생성형 AI가 만들어낸 값은 0건입니다.
            - 리뷰 원문·개인정보를 외부 AI에 입력하지 않았습니다(집계 스크립트는 로컬 실행).
            - 프롬프트·검증 로그는 보고서 부록(프롬프트 로그)에 첨부합니다.
            """
        )

    st.divider()
    st.markdown("#### 사용법 (4단계)")
    st.markdown(
        """
        1. **① 직원 인식 진단** — 우리 회사 5축 점수와 리뷰 감성 점수를 넣고, 표본 45개사 내 백분위와
           SEM 기반 예상 인식(추천율·CEO지지율·사내문화)을 확인합니다.
        2. **② 업종 벤치마크** — 업종과 **규모 구간**(전체(모집단) / 30인 미만 / 30~99인 / 100인 이상), 현재 연간
           상실률을 넣어 1,680개사 안에서의 백분위를 봅니다. **여기서 나온 위치가 이 앱의 가장 단단한 실무 시사점입니다.**
        3. **③ 시나리오** — 레버를 움직여 민감도만 확인합니다. 붉은 경고를 반드시 함께 읽고,
           결과를 보고서·품의서의 근거 수치로 인용하지 않습니다.
        4. **④ 방법론** — 수치의 출처·한계·윤리 원칙을 확인합니다.
        """
    )

    st.markdown("#### 그림으로 보는 검증 결과")
    e1, e2, e3 = st.tabs(["그림 2 · 평점 ↔ 실제 상실률", "그림 3 · 구성타당도", "그림 4 · SEM 경로모형"])
    with e1:
        st.image(str(ASSETS / "fig2_scores_vs_loss.png"),
                 caption="그림 2. 평점 ↔ 실제 상실률(N=45). 회귀선은 단순 선형, ρ는 Spearman — 유의한 상관 없음.")
    with e2:
        st.image(str(ASSETS / "fig3_construct_validity.png"),
                 caption="그림 3. 텍스트 불만요인 vs 평점(구성타당도). 음수 = 해당 요인을 언급한 리뷰의 평점이 더 낮음(진한 색 p<.05).")
    with e3:
        st.image(str(ASSETS / "fig4_sem_path.png"),
                 caption="그림 4. SEM 경로모형(표준화 계수). 회색 화살표 = p≥.05(비유의) — 인식→상실률 경로가 회색.")

    st.divider()
    st.markdown("#### 산출물 · 재현")
    st.markdown(
        """
        | 파일 | 내용 |
        |---|---|
        | `app.py` | 이 Streamlit 앱 |
        | `assets/model_params.json` | 기업 단위 통계 요약치·회귀/SEM 계수·업종 벤치마크·경고 |
        | `assets/benchmark_population_sizes.json` | 모집단 업종×규모 3×3 벤치마크(탭 ② 규모 선택) — 표 4-1 전 셀 대조 확인 |
        | `assets/fig1~4.png` | 익명화된 집계 그림 |
        | `../pa_data/run_analysis.py` | 모든 수치를 생성하는 재현 스크립트(seed=20261210, 약 1.5분) |
        | `../pa_data/run_analysis_v2.py` | 보완 분석(v2: 시차모형·규모 벤치마크·클러스터 보정) 스크립트 |
        | `../pa_data/build_benchmark_sizes.py` | 3×3 벤치마크 JSON 생성·표 4-1 자동 대조 스크립트 |

        ```bash
        pip install -r requirements.txt
        streamlit run app.py
        ```
        """
    )

st.divider()
st.caption(
    "국민대학교 경영대학원 피플애널리틱스 기말 프로젝트 · Streamlit 웹앱 · "
    "자료: 공공데이터포털 국민연금 가입 사업장 내역(2025-11~2026-10) 및 잡플래닛 기업리뷰(2026-12-10 수집). "
    "본 앱은 학술 목적이며 인사 의사결정의 단일 근거로 사용할 수 없습니다."
)
