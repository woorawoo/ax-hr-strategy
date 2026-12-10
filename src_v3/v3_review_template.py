"""리뷰 기록 양식(비공개).  실행: python src_v3/v3_review_template.py → data_v3/reviews_private/reviews_input.xlsx"""
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
wb = Workbook()
g = wb.active; g.title = "guide"
lines = [
    "리뷰 기록 양식 (비공개: 이 파일은 저장소·보고서에 올리지 않음)",
    "",
    "1. candidates_it.xlsx에서 회사를 고르고 잡플래닛에서 이름으로 찾는다. 주소·업종이 맞는지 확인한다.",
    "2. quarters가 11인 회사를 우선 고른다. 2024-01~2025-12에 쓰인 리뷰가 10건 이상이면 review_count에 그 건수, include에 Y를 적는다. 목표 50곳(최소 40곳).",
    "3. 회사당 2024-01~2025-12에 쓰인 리뷰를 최근 것부터 최대 15건, reviews 시트에 한 줄씩 적는다. 2026년 리뷰는 적지 않는다(이후 이탈과 겹침).",
    "4. pros(장점)·cons(단점)는 원문을 붙여 넣는다. 이름·팀명·직급처럼 사람을 특정할 수 있는 말은 [삭제]로 바꾼다.",
    "5. 직군·지역·작성자 정보는 적지 않는다. 현직/전직만 적는다.",
    "6. 별점은 화면에 있으면 적고, 없으면 비워 둔다.",
    "7. 자동 수집(크롤링·매크로)은 쓰지 않는다. 원문은 이 폴더 밖으로 복사하지 않는다. 성적 공지 후 이 폴더를 삭제한다.",
    "",
    "규모별로 고르게: 30~49명 / 50~99명 / 100~199명 / 200~299명에서 가능한 한 고르게 고른다(리뷰 많은 큰 회사로 쏠림 방지).",
]
for i, t in enumerate(lines, 1):
    g.cell(i, 1, t).font = Font(bold=(i == 1))
g.column_dimensions["A"].width = 120

r = wb.create_sheet("reviews")
head = ["company_id", "review_ym", "employee_status", "rating_overall", "pros", "cons"]
desc = ["C0001 형식", "YYYY-MM", "현직 / 전직", "1~5 (없으면 빈칸)", "장점 원문", "단점 원문"]
for j, (h, s) in enumerate(zip(head, desc), 1):
    r.cell(1, j, h).font = Font(bold=True, color="FFFFFF")
    r.cell(1, j).fill = PatternFill("solid", fgColor="16212C")
    r.cell(2, j, s).font = Font(italic=True, color="888888")
for col, w in zip("ABCDEF", [12, 11, 14, 14, 60, 60]):
    r.column_dimensions[col].width = w
dv = DataValidation(type="list", formula1='"현직,전직"', allow_blank=True); r.add_data_validation(dv); dv.add("C3:C3000")
r.freeze_panes = "A3"
out = ROOT / "data_v3" / "reviews_private" / "reviews_input.xlsx"
wb.save(out); print(out)
