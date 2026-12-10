"""국민연금 가입 사업장 내역 과거 월 파일 내려받기 → IT·소프트웨어 업종 행만 남기고 원본 삭제.
출처: 공공데이터포털 15083277 (이용허락 제한 없음). 다운로드 한도 확인(check-limit)에서 보안문자가 필요하면 즉시 멈춘다.
실행: python src_v3/v3_download_nps.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_v3" / "raw_nps"
OUT = ROOT / "data_v3" / "nps_it_monthly"
OUT.mkdir(parents=True, exist_ok=True)
FILES = """20261022,FILE_000000007740322
20260923,FILE_000000007692952
20260825,FILE_000000007629828
20260723,FILE_000000003681205
20260623,FILE_000000003661170
20260521,FILE_000000003644400
20260423,FILE_000000003631347
20260323,FILE_000000003614792
20260223,FILE_000000003602190
20260123,FILE_000000003590996
20251223,FILE_000000003569855
20251124,FILE_000000003539630
20251024,FILE_000000003508797
20250923,FILE_000000003258024
20250826,FILE_000000003225993
20250724,FILE_000000003195518
20250623,FILE_000000003167253
20250522,FILE_000000003142010
20250422,FILE_000000003125831
20250325,FILE_000000003113171
20250224,FILE_000000003102254
20250123,FILE_000000003092383
20241223,FILE_000000003081018
20241121,FILE_000000003059563
20241021,FILE_000000003045465
20240924,FILE_000000003030942
20240822,FILE_000000002998510
20240722,FILE_000000002951840
20240621,FILE_000000002930369
20240521,FILE_000000002914278
20240418,FILE_000000002902625
20240321,FILE_000000002892162
20240219,FILE_000000002879712
20240119,FILE_000000002869248
20261123,FILE_000000007773090"""
IT_CODES = {"722000", "722001", "722002", "722003", "722004", "722005", "721000", "723000", "724000", "724002", "642004"}
UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://www.data.go.kr"
manifest = []

for line in FILES.splitlines():
    rel, fid = line.split(",")
    out = OUT / f"nps_it_{rel}.csv"
    if out.exists():
        print(rel, "skip"); continue
    req = urllib.request.Request(BASE + "/cmm/cmm/check-limit.json", data=urllib.parse.urlencode(
        {"atchFileId": fid, "fileDetailSn": "1"}).encode(), headers=UA)
    lim = json.loads(urllib.request.urlopen(req, timeout=60).read())
    if lim.get("needCaptcha"):
        print(rel, "보안문자 필요 → 중단"); sys.exit(2)
    raw = RAW / f"nps_{rel}.csv"
    if not raw.exists():
        url = f"{BASE}/cmm/cmm/fileDownload.do?atchFileId={fid}&fileDetailSn=1"
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(raw, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    size = raw.stat().st_size
    d = pd.read_csv(raw, encoding="cp949", dtype=str)
    ncol = d.shape[1]
    code_col = [c for c in d.columns if "업종코드" in c and "명" not in c][0]
    it = d[d[code_col].isin(IT_CODES)]
    it.to_csv(out, index=False, encoding="utf-8-sig")
    manifest.append({"release": rel, "file_id": fid, "bytes": size, "rows": len(d), "it_rows": len(it),
                     "ncol": ncol, "ym": sorted(d.iloc[:, 0].unique().tolist())})
    print(rel, size, len(d), len(it), ncol, manifest[-1]["ym"], flush=True)
    if rel != "20261123":
        raw.unlink()
    time.sleep(2)

m = OUT / "manifest.json"
old = json.loads(m.read_text(encoding="utf-8")) if m.exists() else []
m.write_text(json.dumps(old + manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print("done")
