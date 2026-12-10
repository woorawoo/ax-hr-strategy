"""로컬 기능 검증 — Streamlit AppTest(헤드리스). 서버 없이 위젯 상호작용까지 확인한다.

확인 항목
1) 앱이 예외 없이 실행된다(4개 탭 전체 스크립트 실행).
2) 탭 ②에 업종·규모·상실률 위젯이 있고, 규모 옵션이 4개(전체(모집단)/30인 미만/30~99인/100인 이상)다.
3) 규모를 바꾸면 KPI·안내문·3×3 표가 그 칸의 값으로 바뀐다(analysis_results_v2.md 표 4-1 값과 대조).
4) '전체(모집단)'로 되돌리면 기존 업종 전체 분포 값으로 돌아온다.

실행: python3 _test_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent / "app.py")
fails: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  ✅ " if cond else "  ❌ ") + msg)
    if not cond:
        fails.append(msg)


at = AppTest.from_file(APP, default_timeout=180)
at.run()
print("[1] 앱 실행")
check(not at.exception, f"예외 없음 (exception={[e.value for e in at.exception]})")

labels = [s.label for s in at.selectbox]
print("[2] selectbox:", labels)
check("우리 회사 업종" in labels, "업종 selectbox 존재")
check("우리 회사 규모" in labels, "규모 selectbox 존재")
size_idx = labels.index("우리 회사 규모")
opts = at.selectbox[size_idx].options
print("    규모 옵션:", opts)
check(opts == ["전체(모집단)", "30인 미만", "30~99인", "100인 이상"], "규모 옵션 4개(전체+3구간)")


def metrics() -> dict:
    return {m.label: (m.value, m.delta) for m in at.metric}


def md_text() -> str:
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    parts += [str(e.label) for e in at.expander]
    return "\n".join(parts)


# 기본: 여행 + 전체(모집단)
m = metrics()
print("[3] 기본(여행·전체):", {k: m[k] for k in ("비교군 내 백분위", "비교군", "비교군 중앙값")})
check(m["비교군"][0] == "827개사", "전체(모집단) → 여행 827개사")
check("32.4" in m["비교군 중앙값"][0], "전체(모집단) → 여행 중앙값 32.4%p")

# 여행 · 30~99인  (표 4-1: n=53, 중앙값 32.90, Q1 21.30, Q3 45.80)
at.selectbox[size_idx].set_value("30~99인").run()
check(not at.exception, "규모 변경 후 예외 없음")
m = metrics()
print("[4] 여행·30~99인:", {k: m[k] for k in ("비교군 내 백분위", "비교군", "비교군 중앙값", "사분위 범위(p25~p75)")})
check(m["비교군"][0] == "53개사", "30~99인 → 53개사")
check(m["비교군 중앙값"][0] == "32.9%p", "30~99인 중앙값 32.9%p (표 4-1 32.90)")
check(m["사분위 범위(p25~p75)"][0] == "21.3~45.8", "30~99인 Q1~Q3 21.3~45.8 (표 4-1)")
t = md_text()
check("여행 · 30~99인" in t, "안내문에 '여행 · 30~99인' 비교군 표기")
check("H=0.80, p=0.67" in t, "규모 비유의 안내(여행 H=0.80, p=0.67)")
check("같은 업종 · 규모별 위치" in t, "'같은 업종 · 규모별 위치' 표 제목")
check("3×3 벤치마크 표" in t, "3×3 표 expander 제목")
# 3×3 표 값 확인
frames = [d.value for d in at.dataframe]
big = [f for f in frames if isinstance(f, pd.DataFrame) and "규모" in f.columns and "IQR" in f.columns]
check(bool(big), "3×3 데이터프레임 렌더링")
if big:
    df = big[0]
    row = df[(df["업종"] == "호텔·숙박·관광") & (df["규모"] == "100인 이상")].iloc[0]
    print("    호텔·100인 이상 행:", dict(row))
    check(int(row["n"]) == 66 and abs(float(row["중앙값(%p)"]) - 47.15) < 1e-9,
          "호텔·100인 이상 n=66·중앙값 47.15 (표 4-1)")
    row2 = df[(df["업종"] == "항공") & (df["규모"] == "100인 이상")].iloc[0]
    check(int(row2["n"]) == 27 and abs(float(row2["IQR"]) - 6.30) < 0.011, "항공·100인 이상 n=27·IQR 6.30")

# 여행 · 100인 이상 (n=21, 중앙값 25.60)
at.selectbox[size_idx].set_value("100인 이상").run()
m = metrics()
print("[5] 여행·100인 이상:", {k: m[k] for k in ("비교군", "비교군 중앙값")})
check(m["비교군"][0] == "21개사" and m["비교군 중앙값"][0] == "25.6%p", "100인 이상 → 21개사·25.6%p")

# 업종 변경 + 규모 유지 (호텔 · 100인 이상: n=66, 중앙값 47.15)
at.selectbox[labels.index("우리 회사 업종")].set_value("호텔·숙박·관광").run()
m = metrics()
print("[6] 호텔·100인 이상:", {k: m[k] for k in ("비교군", "비교군 중앙값")})
check(m["비교군"][0] == "66개사" and m["비교군 중앙값"][0] == "47.1%p", "업종 변경 시 규모 유지(호텔 66개사)")

# 전체(모집단) 복귀 (호텔 710개사, 중앙값 52.45)
at.selectbox[size_idx].set_value("전체(모집단)").run()
m = metrics()
print("[7] 호텔·전체 복귀:", {k: m[k] for k in ("비교군", "비교군 중앙값")})
check(m["비교군"][0] == "710개사" and m["비교군 중앙값"][0] == "52.5%p", "전체(모집단) 복귀 → 710개사·52.5%p(기존 화면)")
check("상자 = 사분위(p25~p75), 굵은 선 = 중앙값, 수염 = p10~p90, 점선 = 우리 회사 입력값." in md_text(),
      "전체 선택 시 기존 차트 캡션 유지")

print()
if fails:
    print(f"실패 {len(fails)}건:")
    for f in fails:
        print(" -", f)
    sys.exit(1)
print("전체 통과 ✅")
