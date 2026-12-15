"""메모리 현물가 — DRAMeXchange 첫 화면의 DRAM 칩·모듈 현물 평균가(USD).

현물가는 유통시장 호가라 제조사 계약가(분기 협상, 유료 자료)와 다르고, 계약가보다 먼저·크게 움직인다.
칩 표는 하루 여러 번, 모듈 표는 대개 주 1회(월요일 14:40 GMT+8) 갱신되며 건너뛰는 주도 있다.
사이트가 보여주는 'Last Update' 시각(GMT+8)을 날짜로 쓰고, 같은 시각·품목은 덮어써서 실제 갱신만 쌓는다.
2026-06-04~2026-12-15 이력은 stock_dashboard가 모은 파일을 한 번 가져왔다(import_csv)."""
import re
from datetime import datetime

import pandas as pd
import requests

from . import PARQUET

URL = "https://www.dramexchange.com/"
FILE = PARQUET / "dram_spot.parquet"
TABLES = {  # 표 id: (종류, 'Last Update' 앞의 제목, 품목)
    "tb_NationalDramSpotPrice": ("chip", "DRAM Spot Price", ("DDR5 16Gb (2Gx8) 4800/5600", "DDR5 16Gb (2Gx8) eTT",
                                                             "DDR4 16Gb (2Gx8) 3200", "DDR4 16Gb (2Gx8) eTT")),
    "tb_ModuleSpotPrice": ("module", "Module Spot Price", ("DDR5 RDIMM 32GB 4800/5600", "DDR5 UDIMM 16GB 4800/5600")),
}
ITEMS = {i: k for k, _, items in TABLES.values() for i in items}
COLS = ["date", "item", "kind", "price", "change_pct", "direction"]


def _text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def _last_update(page, title):
    m = re.search(re.escape(title) + r"\s*Last\s*Update:\s*([A-Za-z]{3})\.(\d{1,2})\s+(\d{4})\s+(\d{1,2}):(\d{2})", _text(page))
    if not m:
        return None
    mon, day, year, hh, mm = m.groups()
    return datetime(int(year), datetime.strptime(mon, "%b").month, int(day), int(hh), int(mm))


def parse(page: str) -> pd.DataFrame:
    rows = []
    for tid, (kind, title, items) in TABLES.items():
        i = page.find(f'id="{tid}"')
        if i < 0:
            continue
        when = _last_update(page, title)
        body = page[i:page.find("</tbody>", i)]
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, flags=re.S)[1:]:
            tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
            if len(tds) < 7 or _text(tds[0]) not in items or when is None:
                continue
            chg = _text(tds[6]).replace("%", "").strip()
            direction = "하락" if "down.gif" in tds[6] else ("상승" if "up.gif" in tds[6] else "보합")
            rows.append({"date": when, "item": _text(tds[0]), "kind": kind, "price": float(_text(tds[5]).replace(",", "")),
                         "change_pct": float(chg) if chg else 0.0, "direction": direction})
    return pd.DataFrame(rows, columns=COLS)


def _merge(new: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(FILE), new]) if FILE.exists() else new
    df = df.drop_duplicates(["date", "item"], keep="last").sort_values(["item", "date"])
    df.to_parquet(FILE)
    return df


def collect() -> dict:
    r = None
    for _ in range(2):  # 첫 응답이 가끔 20초 넘게 걸린다(stock_dashboard 경험)
        try:
            r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=(5, 30))
            r.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError):
            r = None
    if r is None:
        raise RuntimeError("DRAMeXchange 응답 없음")
    new = parse(r.text)
    if new.empty:
        raise RuntimeError("표를 읽지 못함(페이지 구조 변경 가능성)")
    df = _merge(new)
    return {"items": int(new.item.nunique()), "latest": str(new.date.max()), "rows": len(df)}


def import_csv(path) -> int:
    """stock_dashboard의 dram_spot_history.csv(날짜,품목,평균가(USD),변동률(%),방향)를 한 번 가져온다."""
    s = pd.read_csv(path, parse_dates=["날짜"])
    s = s[s.품목.isin(ITEMS)]
    new = pd.DataFrame({"date": s.날짜, "item": s.품목, "kind": s.품목.map(ITEMS), "price": s["평균가(USD)"],
                        "change_pct": s["변동률(%)"], "direction": s.방향})
    return len(_merge(new))
