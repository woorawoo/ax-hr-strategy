"""붙여넣은 잡플래닛 리뷰 페이지 → 리뷰 단위 표.  ※ 비공개 자료만 다룸, 출력도 비공개 폴더
실행: python src_v3/v3_parse_pages.py
입력: data_v3/reviews_private/pages/NN_CXXXX.txt (페이지 전체 붙여넣기, 여러 페이지 이어 붙여도 됨)
출력: data_v3/reviews_private/reviews_clean.csv (기간 2024-01~2025-12, 중복 제거, 익명화)
      data_v3/reviews_private/parse_report.csv  (회사별 리뷰 수)

리뷰 블록 형식(2026-12 화면 기준):
  직종 / 현직원|전직원 / 지역 / 'YYYY. MM 작성' / 총점 / 항목 이름 5개 / 제목 / 장점 / … / 단점 / … /
  경영진에 바라는 점 / … / '1년 후 …' / '기업을 추천해요|추천하지 않아요' / 도움이 돼요 / 신고하기
직종·지역은 기록하지 않는다(작성자 특정 방지). 블록 사이 광고(다른 회사 리뷰 발췌)는 형식이 달라 잡히지 않는다.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data_v3" / "reviews_private"
WIN = ("2024-01", "2025-12")
TITLES = r"(대표님?|사장님?|이사님?|상무님?|전무님?|실장님?|본부장님?|팀장님?|부장님?|차장님?|과장님?|대리님?|파트장님?|리드님?|PM님?)"
NOT_NAME = {"우리", "이번", "현재", "기존", "새로운", "전임", "신임", "모든", "일부", "어떤", "직속", "각", "해당", "새", "전", "현",
            "회사", "본부", "팀", "부서", "개발", "기획", "사업", "영업", "인사", "그", "저희", "다른", "대부분", "젊은", "나이든"}
CATS = {"승진 기회", "복지/급여", "워라밸", "사내문화", "경영진"}


def redact(t):
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[삭제]", t)
    t = re.sub(r"\d{2,3}-\d{3,4}-\d{4}", "[삭제]", t)

    def name_title(m):
        return m.group(0) if m.group(1) in NOT_NAME else "[삭제] " + m.group(2)
    t = re.sub(r"([가-힣]{2,4})\s?" + TITLES, name_title, t)
    t = re.sub(r"\b([A-Z][a-z]+)\s?(님|팀장|대표)", r"[삭제] \2", t)
    return t


def parse(text):
    L = [x.strip() for x in text.splitlines()]
    out = []
    for i, x in enumerate(L):
        if x not in ("현직원", "전직원"):
            continue
        try:
            m = re.match(r"(\d{4})\.\s*(\d{1,2})\s*작성", L[i + 2])
            if not m:
                continue
            ym = f"{m.group(1)}-{int(m.group(2)):02d}"
            score = float(L[i + 3]) if re.fullmatch(r"\d(\.\d)?", L[i + 3]) else None
            j = i + 4
            while j < len(L) and (L[j] in CATS or L[j] == ""):
                j += 1
            title = L[j]
            k = L.index("장점", j)
            d = L.index("단점", k)
            w = L.index("경영진에 바라는 점", d)
            e = next(n for n in range(w, min(w + 40, len(L))) if L[n].startswith("1년 후"))
            rec = L[e + 1] if e + 1 < len(L) else ""
        except (ValueError, IndexError, StopIteration):
            continue
        if k - j > 3 or d - k > 40:  # 형식이 다르면(광고 등) 건너뜀
            continue
        join = lambda a, b: " ".join(s for s in L[a:b] if s)
        out.append({"employee_status": "현직" if x == "현직원" else "전직", "review_ym": ym, "rating_overall": score,
                    "title": title, "pros": join(k + 1, d), "cons": join(d + 1, w), "wish": join(w + 1, e),
                    "outlook": L[e], "recommend": {"기업을 추천해요": 1, "기업을 추천하지 않아요": 0}.get(rec)})
    return out


rows, rep = [], []
for f in sorted((P / "pages").glob("*.txt")):
    cid = f.stem.split("_")[1]
    txt = f.read_text(encoding="utf-8", errors="replace")
    body = "\n".join(l for l in txt.splitlines() if not l.startswith("#"))
    if not body.strip():
        continue
    r = pd.DataFrame(parse(body))
    n_all = len(r)
    if n_all:
        r = r.drop_duplicates(["review_ym", "title", "pros", "cons"])
        r["company_id"] = cid
        inwin = r[r.review_ym.between(*WIN)]
        rows.append(inwin)
    else:
        inwin = r
    rep.append({"file": f.name, "company_id": cid, "parsed": n_all, "unique": len(r), "in_window": len(inwin),
                "min_ym": r.review_ym.min() if n_all else None, "max_ym": r.review_ym.max() if n_all else None})

rep = pd.DataFrame(rep)
rep.to_csv(P / "parse_report.csv", index=False, encoding="utf-8-sig")
if rows:
    R = pd.concat(rows, ignore_index=True)
    for c in ["title", "pros", "cons", "wish"]:
        R[c] = R[c].fillna("").map(redact)
    R = R.sort_values(["company_id", "review_ym"], ascending=[True, False])
    R["review_id"] = R.company_id + "_" + (R.groupby("company_id").cumcount() + 1).astype(str).str.zfill(2)
    R.to_csv(P / "reviews_clean.csv", index=False, encoding="utf-8-sig")
print(rep.to_string(index=False))
