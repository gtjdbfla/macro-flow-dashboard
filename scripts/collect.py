"""수집 진입점. 인자로 소스 지정(yahoo cftc fred), 없으면 전부. 요약은 data/coverage.json."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DATA_DIR, cboe, cftc, cloud, debt, dram, fred, french, gpurent, sec, ssga, tokenprice, twse, yahoo  # noqa: E402
from src.data.universe import CFTC, EW_PX, FRED_CREDIT, FRED_DAILY, FRED_VINTAGE, HOLDINGS_PX, KR_SECTOR_STOCKS, YAHOO  # noqa: E402

only = sys.argv[1:]
cov_path = DATA_DIR / "coverage.json"
cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}
now = datetime.now(timezone.utc).isoformat(timespec="seconds")

if not only or "yahoo" in only:
    cov["yahoo"] = {"updated": now, "series": yahoo.collect(YAHOO)}
if "yahoo_ai" in only:
    cov["yahoo_ai"] = {"updated": now, "series": yahoo.collect(HOLDINGS_PX + EW_PX)}
if "yahoo_kr" in only:
    cov["yahoo_kr"] = {"updated": now, "series": yahoo.collect(["^KS11", "^KQ11"])}
if not only or "cftc" in only:
    try:
        cov["cftc"] = {"updated": now, "series": cftc.collect(CFTC)}
    except Exception as e:
        cov["cftc"] = {"updated": now, "error": str(e)[:200], "series": {}}
if not only or "fred" in only:
    try:
        cov["fred"] = {"updated": now, "series": fred.collect({**FRED_DAILY, **FRED_CREDIT}, FRED_VINTAGE)}
    except Exception as e:
        cov["fred"] = {"updated": now, "error": str(e)[:200], "series": {}}

if "cboe" in only:  # 처음에는 2019-10부터 날짜별로 받아 오래 걸린다(기본 전체 수집에는 넣지 않고 run_daily가 지정)
    try:
        cov["cboe"] = {"updated": now, "series": {"putcall": cboe.collect()}}
    except Exception as e:
        cov["cboe"] = {"updated": now, "error": str(e)[:200], "series": {}}

if not only or "kis" in only:
    try:
        from src.data import kis
        cov["kis"] = {"updated": now, "series": kis.collect()}
    except Exception as e:
        cov["kis"] = {"updated": now, "error": str(e)[:200], "series": {}}

if not only or "kis_stocks" in only:
    try:
        from src.data import kis
        codes = [c for g in KR_SECTOR_STOCKS.values() for c in g]
        cov["kis_stocks"] = {"updated": now, "series": kis.collect_stocks(codes)}
    except Exception as e:
        cov["kis_stocks"] = {"updated": now, "error": str(e)[:200], "series": {}}

if not only or "sec" in only:
    cov["sec"] = {"updated": now, "series": sec.collect()}
if not only or "cloud" in only:
    cov["cloud"] = {"updated": now, "series": cloud.collect()}
if not only or "debt" in only:
    cov["debt"] = {"updated": now, "series": debt.collect()}
if not only or "twse" in only:
    try:
        cov["twse"] = {"updated": now, "series": {"snapshot": twse.collect()}}
    except Exception as e:
        cov["twse"] = {"updated": now, "series": {}, "error": str(e)[:200]}
if not only or "gpurent" in only:
    try:
        cov["gpurent"] = {"updated": now, "series": {"daily": gpurent.collect()}}
    except Exception as e:
        cov["gpurent"] = {"updated": now, "series": {}, "error": str(e)[:200]}
if not only or "dram" in only:
    try:
        cov["dram"] = {"updated": now, "series": {"spot": dram.collect()}}
    except Exception as e:
        cov["dram"] = {"updated": now, "series": {}, "error": str(e)[:200]}
if not only or "tokenprice" in only:
    try:
        cov["tokenprice"] = {"updated": now, "series": {"daily": tokenprice.collect()}}
    except Exception as e:
        cov["tokenprice"] = {"updated": now, "series": {}, "error": str(e)[:200]}
if not only or "ssga" in only:
    cov["ssga"] = {"updated": now, "series": ssga.collect()}
    try:
        cov["ssga"]["holdings"] = ssga.collect_holdings()
    except Exception as e:
        cov["ssga"]["holdings_error"] = str(e)[:200]

if not only or "french" in only:
    try:
        cov["french"] = {"updated": now, "series": french.collect()}
    except Exception as e:
        cov["french"] = {"updated": now, "series": {}, "error": str(e)[:200]}

cov_path.write_text(json.dumps(cov, ensure_ascii=False, indent=1), encoding="utf-8")
for src, v in cov.items():
    s = v.get("series", {})
    print(src, "ok", sum("error" not in x for x in s.values()), "err",
          sum("error" in x for x in s.values()), v.get("error", ""))
