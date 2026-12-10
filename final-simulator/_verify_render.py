"""로컬 Streamlit 앱 렌더링 검증 + 화면별 스크린샷 (Playwright headless Chromium).

탭 ②의 규모 선택 위젯(3×3 벤치마크)을 실제로 조작해 렌더링·상호작용까지 확인한다.
사용: 앱을 띄운 뒤 `python _verify_render.py`
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("downloads/pa_app/screenshots")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8501"
errors, console_errors, alerts = [], [], []

JS_SCROLL = """
([text, up]) => {
    const all = Array.from(document.querySelectorAll('div, p, span, h1,h2,h3,h4,h5,h6, label, summary, li'));
    const hits = all.filter(e => e.textContent && e.textContent.trim().includes(text));
    if (!hits.length) return null;
    const deepest = hits.filter(e => !Array.from(e.children).some(c => c.textContent && c.textContent.includes(text)));
    const el = deepest[0] || hits[hits.length - 1];
    el.scrollIntoView({block: 'start', behavior: 'instant'});
    const main = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
    if (up) main.scrollTop = Math.max(0, main.scrollTop - up);
    const r = el.getBoundingClientRect();
    return {top: Math.round(r.top), mainScroll: Math.round(main.scrollTop)};
}
"""


def goto_text(page, text, up=110):
    res = page.evaluate(JS_SCROLL, [text, up])
    print(f"[scroll] {text!r} -> {res}")
    page.wait_for_timeout(1100)
    return res


def shot(page, name):
    page.screenshot(path=str(OUT / name))
    print(f"[shot] {name}")


def pick_size(page, label):
    """탭 ②의 두 번째 selectbox(우리 회사 규모)에서 옵션 선택."""
    combos = page.locator("[data-testid='stSelectbox']")
    print("[select] stSelectbox count =", combos.count())
    combos.nth(1).click()
    page.wait_for_timeout(700)
    page.get_by_role("option", name=label, exact=False).first.click()
    page.wait_for_timeout(3000)


with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1480, "height": 1020}, device_scale_factor=1.5,
                              locale="ko-KR", timezone_id="Asia/Seoul")
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

    page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("[data-testid='stAppViewContainer']", timeout=60000)
    page.wait_for_timeout(7000)
    shot(page, "01_첫화면.png")

    # TAB 1
    page.get_by_role("tab", name="① 직원 인식 진단").click()
    page.wait_for_timeout(3500)
    goto_text(page, "진단 A — 표본 45개사 안에서의 위치", up=150)
    shot(page, "02_탭1_5축진단.png")
    goto_text(page, "진단 B — 예상 직원 인식", up=150)
    shot(page, "03_탭1_인식예상.png")

    # TAB 2 — 전체(모집단) 기본 화면
    page.get_by_role("tab", name="② 업종별 퇴사율 벤치마크").click()
    page.wait_for_timeout(3500)
    goto_text(page, "비교군 내 백분위", up=200)
    shot(page, "04_탭2_벤치마크.png")
    goto_text(page, "상자 = 사분위", up=700)
    shot(page, "05_탭2_분포차트.png")

    # TAB 2 — 규모 선택(30~99인) → 3×3 셀 벤치마크
    pick_size(page, "30~99인")
    body = page.inner_text("body")
    print("[check] 규모 선택 반영:", "30~99인" in body, "| 비교군 문구:", "비교군 =" in body)
    goto_text(page, "비교군 내 백분위", up=200)
    shot(page, "05b_탭2_규모30-99.png")
    goto_text(page, "같은 업종 · 규모별 위치", up=120)
    shot(page, "05c_탭2_규모표.png")

    # TAB 2 — 100인 이상(다른 칸) → 위젯 재선택 동작 확인
    pick_size(page, "100인 이상")
    body = page.inner_text("body")
    print("[check] 100인 이상 반영:", "100인 이상" in body)
    goto_text(page, "비교군 내 백분위", up=200)
    shot(page, "05d_탭2_규모100+.png")

    # 3×3 표 expander
    try:
        page.get_by_text("3×3 벤치마크 표(업종 × 규모)", exact=False).first.click()
        page.wait_for_timeout(1800)
        goto_text(page, "모집단 1,680개사 — 업종 × 규모 3구간 (3×3)", up=120)
        shot(page, "05e_탭2_3x3표.png")
        print("[check] 3×3 표:", "3×3" in page.inner_text("body"))
    except Exception as exc:  # noqa: BLE001
        print("[warn] expander 열기 실패:", exc)

    # TAB 3
    page.get_by_role("tab", name="③ HR 정책 시나리오 (탐색용)").click()
    page.wait_for_timeout(4000)
    goto_text(page, "이 시뮬레이터는 예측기가 아닙니다", up=150)
    shot(page, "06_탭3_경고.png")
    goto_text(page, "예측 불확실성", up=470)
    shot(page, "07_탭3_결과.png")

    # TAB 4
    page.get_by_role("tab", name="④ 방법론·한계·윤리·사용법").click()
    page.wait_for_timeout(4000)
    goto_text(page, "핵심 수치 한눈에", up=210)
    shot(page, "08_탭4_방법론.png")
    goto_text(page, "개인정보 · 연구윤리", up=160)
    shot(page, "09_탭4_윤리.png")

    for el in page.query_selector_all("[data-testid='stException'], [data-testid='stAlertContainer']"):
        txt = el.inner_text().strip()
        if txt:
            alerts.append(txt[:200])

    final_text = page.inner_text("body")
    browser.close()

print("=== 검증 ===")
print("page errors:", errors)
print("console errors:", [c for c in console_errors if "favicon" not in c.lower()][:10])
print("alerts:", alerts)
print("has 윤리 텍스트:", "AI 활용" in final_text)
print("has 규모 위젯 텍스트:", "우리 회사 규모" in final_text)
sys.exit(1 if errors or alerts else 0)
