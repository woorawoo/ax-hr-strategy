# 피플애널리틱스 HR 진단·벤치마크 시뮬레이터

국민대학교 경영대학원 「피플애널리틱스」 2026 가을학기 기말 프로젝트의 **Streamlit 웹앱** 산출물입니다.
임직원 리뷰 텍스트(잡플래닛 265건)와 국민연금 상실가입자 공공데이터(1,680개사·12개월)를 결합해,
**“무엇이 측정되고, 무엇이 측정되지 않는가”**를 한 화면에서 확인하는 진단·벤치마크 도구입니다.

## 실행 방법

```bash
cd final-simulator
pip install -r requirements.txt
streamlit run app.py
```

- 기본 주소: http://localhost:8501
- 검증 환경: Python 3.12.16 / Streamlit 1.68.0 / pandas 3.1.2 / matplotlib 3.11.2
- 포트를 직접 지정하려면: `streamlit run app.py --server.port 8501 --server.headless true`

## 실행 검증 (2026-12-10 / 2026-12-11 갱신)

- `streamlit run app.py --server.port 8501 --server.headless true` 로 기동 → `curl` HTTP 200 확인
- `python3 _test_app.py` (Streamlit AppTest, 헤드리스) — 4개 탭 스크립트 실행 예외 0건, 탭 ②의
  **규모 위젯 4개 옵션·규모 전환 시 KPI/3×3 표 값 변화·전체(모집단) 복귀**를 `analysis_results_v2.md` 표 4-1과 대조해 **전 항목 통과**
- 헤드리스 Chromium(Playwright)으로 4개 탭을 순회하며 렌더링 → **page error 0건 / console error 0건 / Streamlit 예외 0건**
- 화면 캡처는 `screenshots/` (01 첫화면 ~ 09 윤리, 05b~05e 규모 3×3), 재현 스크립트는 `_verify_render.py`
  (사용: 앱을 띄운 뒤 `python _verify_render.py`, Playwright 필요)

## 화면 구성

| 탭 | 내용 | 근거 |
|---|---|---|
| **첫 화면** | 핵심 메시지 3줄(측정은 된다 / 예측은 안 된다 / 업종은 10.5%를 설명한다) | 아래 표 참조 |
| **① 직원 인식 진단** | 5대 HR 요인·리뷰 감성 입력 → 표본 45개사 내 백분위 진단 + SEM 기반 예상 인식(추천율·CEO지지율·사내문화)과 a경로 95% CI 범위 | SEM 경로 a=+0.350(p=.012), 측정모형 부하 1.000/0.820/0.755, 기업 단위 Group-CV AUC 0.689 |
| **② 업종별 퇴사율 벤치마크** | 업종(항공/여행/호텔·숙박·관광) + **규모(전체(모집단)/30인 미만/30~99인/100인 이상)** + 현재 연간 상실률 입력 → 국민연금 1,680개사 **업종×규모 3×3** 안의 백분위·사분위 비교 차트 + 같은 업종 규모별 위치표 + 3×3 통계표 | 중앙값 항공 20.7 < 여행 32.4 < 호텔·숙박·관광 52.5%p, Kruskal-Wallis H=177.78 (p=2.49e-39) / 규모층 내 업종 η²=0.088~0.314, 업종 내 규모 H=0.80~1.57(p=0.46~0.67) |
| **③ HR 정책 시나리오 (탐색용)** | 경영진·사내문화·추천율·텍스트톤·규모·업종 슬라이더 → 모형 예측 민감도 + 채용비용 단가 입력 시 원화 환산. **`validated_as_predictor=false` 경고 상시 노출** | 선택 모형 M3, LOOCV R²=−0.368, 모든 레버 95% CI가 0 포함 |
| **④ 방법론·한계·윤리·사용법** | 3계열 방법론, 데이터 한계 9항목, 개인정보·윤리, AI 활용 내역, 사용법, 그림 2~4 | analysis_results.md |

## 핵심 주장(과잉 주장 금지 원칙)

1. **측정은 된다** — 리뷰 5대 불만요인은 해당 평점축을 일관되게 낮췄고(5/5 p<.05), 사전 감성극성은
   직원 인식과 유의하게 연결된다(a=+0.350, p=.012). 텍스트→추천 예측 AUC 0.689.
2. **예측은 안 된다** — N=45 단면 표본에서 인식 → 연간상실률 경로는 비유의(b=−0.137, p=.353),
   외표본 R² 음수, 고이직 분류 AUC 0.464. → 가설 기각.
3. **업종은 10.5%를 설명한다** — 업종 간 상실률 차이는 모집단에서 유의하지만 효과크기는 중간 수준
   (η²=0.105, 중앙값 20.7~52.5%p). 실무 시사점은 “우리 회사 이직률은 같은 업종·같은 규모 안에서 읽어야 한다”이다.
   단 **규모 자체는 상실률을 가르지 않는다**(업종 내 규모 3구간 H=0.80~1.57, p=0.46~0.67, ρ(규모,상실률)=+0.084) —
   규모 칸은 “같은 조건의 비교군”이고, 같은 규모층 안에서도 업종 차이는 유지된다(η²=0.088~0.314).

이 앱은 **개별 기업의 퇴사율을 예측하지 않고, HR 정책의 인과효과를 추정하지 않습니다.**
시뮬레이터(탭 ③)는 민감도 예시 전용이며 정책 결정의 근거로 쓸 수 없습니다.

## 자료·윤리

- **포함**: `assets/model_params.json`(기업 단위 통계 요약치·회귀/SEM 계수·업종 벤치마크·경고),
  `assets/benchmark_population_sizes.json`(모집단 업종×규모 3×3 벤치마크 — `analysis_results_v2.md` 표 4-1과 전 셀 대조 확인),
  `assets/fig1~4.png`(익명화된 집계 그림), 한글 폰트(`assets/NotoSansKR.ttf`, 차트 렌더링용).
- **미포함**: 잡플래닛 리뷰 원문, 기업 실명 매칭 CSV, 개별 기업 행 데이터(45행 데이터셋).
  → 이용약관·개인정보 보호를 위해 앱 폴더에는 **집계 통계만** 둡니다.
- 모든 수치는 `../pa_data/run_analysis.py`(seed=20261210)와 `../pa_data/run_analysis_v2.py`의 실행 출력이며,
  앱은 수치를 새로 추정하지 않습니다. 3×3 벤치마크 JSON은 `../pa_data/build_benchmark_sizes.py`가 원자료에서
  다시 집계해 표 4-1과 전 셀 일치를 확인한 뒤 생성합니다.
- 1인당 채용비용은 자료에 없어 `null`로 두고 **사용자 입력**으로 받습니다(임의 추정치 없음).

## 파일

```
final-simulator/
├── app.py                  # Streamlit 앱 (4탭)
├── requirements.txt
├── README.md
├── .streamlit/config.toml  # 테마·headless 설정
├── _test_app.py            # 기능 검증(Streamlit AppTest, 규모 위젯 포함)
├── _verify_render.py       # 렌더링 검증·스크린샷 스크립트(선택, Playwright)
├── assets/
│   ├── model_params.json
│   ├── benchmark_population_sizes.json
│   ├── fig1_industry_loss_box.png
│   ├── fig2_scores_vs_loss.png
│   ├── fig3_construct_validity.png
│   ├── fig4_sem_path.png
│   └── NotoSansKR.ttf
└── screenshots/
    ├── 01_첫화면.png
    ├── 02_탭1_5축진단.png
    ├── 03_탭1_인식예상.png
    ├── 04_탭2_벤치마크.png
    ├── 05_탭2_분포차트.png
    ├── 05b_탭2_규모30-99.png
    ├── 05c_탭2_규모표.png
    ├── 05d_탭2_규모100+.png
    ├── 05e_탭2_3x3표.png
    ├── 06_탭3_경고.png
    ├── 07_탭3_결과.png
    ├── 08_탭4_방법론.png
    └── 09_탭4_윤리.png
```
