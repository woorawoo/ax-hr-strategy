# IT 중소기업 직원 리뷰 감성과 이후 인력 이탈 (v3, 최종)

> **실데이터 연구입니다.** 이탈은 국민연금공단 「국민연금 가입 사업장 내역」(공공데이터포털, 이용허락 제한 없음), 리뷰는 공개 기업 리뷰 사이트의 2024~2025년 리뷰입니다. **리뷰 원문과 회사 식별 자료는 이 저장소에 없습니다.** 회사는 가명(F01~F35), 결과는 집계값만 올립니다.

국민대 경영대학원 AI기반 People Analytics 기말 프로젝트(2026년 가을학기). 직원 리뷰의 부정 감성이 이후(2026년) 국민연금 자격 상실률을 예측하는지, 이전 이탈을 통제한 시차 설계로 검증했습니다. 결과: IT 중소기업 35곳에서 예측력이 확인되지 않음(1 SD당 −0.1%p, 95% CI −4.2 ~ +3.9).

## 이탈 위험 점검기
**https://woorawoo.github.io/ax-hr-strategy/** (`app/diagnosis.html`, 서버 없이 브라우저에서 동작)

## 구성 (v3)
| 경로 | 내용 |
|---|---|
| `report/report.md` | 최종 보고서 |
| `report/00_pre_registration_v3.md` | 분석 전 판정 기준과 변경 기록 |
| `report/03_references_v3.md` | 참고문헌 확인표 |
| `src_v3/` | 국민연금 자료 처리, 표본 추출, 분석, 점검기 수치 추출 코드 |
| `outputs_v3/` | 결과(JSON), 가명 회사 집계표, 그림 |
| `ai_log_public.md` | AI 활용 기록 (공개용) |

이전 주제(v1 AX 인력전략, v2 마케팅 콘텐츠, 둘 다 가상데이터)는 중단했으며 기록으로 남겨 둡니다. 아래는 v1 설명입니다.

---

# 중소기업 AX 인력전략: 키울까, 뽑을까, 맡길까 (Build · Buy · Borrow)

> **이 저장소의 데이터는 전부 가상데이터입니다.** 실제 기업 데이터가 아닙니다. 일부 모수만 공개 통계로 보정했습니다.

AI를 도입하려는 중소기업이 AX 인력을 내부에서 육성할지(Build), 외부에서 채용할지(Buy), 외부에 위탁할지(Borrow)를 회사 특성에 따라 정하는 의사결정 규칙을 만들고, 그 규칙을 검증할 분석 절차가 올바르게 작동하는지 가상데이터 시나리오로 확인한 프로젝트입니다. 국민대 경영대학원 AI기반 People Analytics 기말 프로젝트(2026년 가을학기).

## 진단기
**https://woorawoo.github.io/ax-hr-strategy/** (`app/diagnosis.html`, 서버 없이 브라우저에서 동작)

## 구성
| 경로 | 내용 |
|---|---|
| `report/00_pre_registration.md` | 분석 전에 확정한 판정 기준과 변경 기록 |
| `report/01_data_generation.md` | 가상데이터 생성 규칙 전문 (보정 수치와 연구자 가정 구분) |
| `report/02_results.md` | 분석 결과, 절차 검증, 해석상 주의 |
| `src/generate.py` | 가상데이터 생성 (시드 20261210) |
| `src/analyze.py` | 분석 (다항 로짓, 엔트로피 균형 이중강건 추정, 조절 회귀, 구조방정식, 가정 점검, E-value) |
| `src/robustness.py` | 시나리오 3종 × 100회 절차 검증 |
| `src/export_app_params.py` | 진단기에 넣을 수치 추출 |
| `data/` | 관측 데이터 `obs_*.csv`, 참값 `truth_*.csv`(검증 전용), 생성 모수 |
| `outputs/` | 결과표·그림 |
| `ai_log_public.md` | AI 활용 기록 (공개용 사본) |

## 재현
```
pip install numpy pandas scipy scikit-learn statsmodels semopy matplotlib
python src/generate.py
python src/robustness.py
python src/analyze.py
```

## 이론 근거와 보정 자료
- Lepak, D. P., & Snell, S. A. (1999). The human resource architecture: Toward a theory of human capital allocation and development. *Academy of Management Review*, 24(1), 31–48. https://doi.org/10.2307/259035
- Cohen, W. M., & Levinthal, D. A. (1990). Absorptive capacity: A new perspective on learning and innovation. *Administrative Science Quarterly*, 35(1), 128–152. https://doi.org/10.2307/2393553
- Hainmueller, J. (2012). Entropy balancing for causal effects. *Political Analysis*, 20(1), 25–46. https://doi.org/10.1093/pan/mpr025
- VanderWeele, T. J., & Ding, P. (2017). Sensitivity analysis in observational research: Introducing the E-value. *Annals of Internal Medicine*, 167(4), 268–274. https://doi.org/10.7326/M16-2607
- 김기민 (2026). 사업체의 AI 도입 현황 및 영향에 대한 탐색적 분석. *KLI 패널브리프*, 제36호. 한국노동연구원. https://repository.kli.re.kr/handle/2021.oak/12127 (원문은 저장소에 포함하지 않음)

## 사용 원칙
진단 결과를 인원 감축이나 직원 평가의 근거로 쓰지 않습니다. 진단 대상은 역량 확보 방식이지 사람이 아닙니다.
