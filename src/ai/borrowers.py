"""빚으로 짓는 쪽 6사(ORCL·CRWV + 2026-12-25 사전 등록한 IREN·APLD·WULF·CIFR)의 숫자 표(표시 전용, docs/AI_PROFITABILITY.md).
회사 전체 재무(SEC 10-Q), 금액 단위 억 달러. 리스 부채·미사용 한도·계약 자금은 반영하지 않는다. 회계 분기가 달라 기준 분기를 함께 적는다."""
import numpy as np
import pandas as pd

from src.ai import metrics as M
from src.data import PARQUET

NAMES = {"ORCL": "Oracle", "CRWV": "CoreWeave", "IREN": "IREN", "APLD": "Applied Digital", "WULF": "TeraWulf", "CIFR": "Cipher Digital"}


def _last(v, m):
    s = v[m].dropna() if m in v else pd.Series(dtype=float)
    return s.iloc[-1] if len(s) else np.nan


def _ttm(v, m, end):
    """기준 분기로 끝나는 연속 4개 분기의 합. 분기가 비면 더 옛날 분기를 끌어와 더하지 않고 빈 값으로 둔다."""
    s = v[m].dropna().loc[:end].tail(4) if m in v else pd.Series(dtype=float)
    ok = len(s) == 4 and s.index[-1] == end and (s.index[-1] - s.index[0]).days <= 290
    return s.sum() if ok else np.nan


def _debt(v, end=None):
    """차입금: 장기차입금(비유동)을 기본으로, 유동 차입금이 따로 있으면 더한다. 태그가 겹치는 경우(유동=비유동)는 한 번만 센다."""
    x = v.loc[:end] if end is not None else v
    nc = _last(x, "debt_nc") if "debt_nc" in x else np.nan
    if np.isnan(nc):
        nc = _last(x, "lt_debt")
    c = _last(x, "debt_c")
    cur = 0.0 if np.isnan(c) or (not np.isnan(nc) and abs(c - nc) < 1) else c
    base = nc if not np.isnan(nc) else _last(x, "debt_carry")
    return base + cur if not np.isnan(base) else np.nan


def table(d=None, prices=None) -> pd.DataFrame:
    d = M.load() if d is None else d
    rows = []
    for t, nm in NAMES.items():
        if t not in set(d.ticker):
            continue
        v, _ = M.wide(d, t)
        if v.empty:
            continue
        end = v["capex"].dropna().index.max() if "capex" in v else v.index.max()
        capex, ocf, rev = _ttm(v, "capex", end), _ttm(v, "ocf", end), _ttm(v, "revenue", end)
        debt = _debt(v, end)
        prev_end = v.index[v.index <= end - pd.Timedelta(days=350)].max() if (v.index <= end - pd.Timedelta(days=350)).any() else None
        debt_1y = _debt(v, prev_end) if prev_end is not None else np.nan
        cash = _last(v.loc[:end], "cash")
        need = capex - ocf                                     # 12개월 동안 영업현금흐름으로 못 덮은 투자액
        runway = np.nan if np.isnan(need) else (cash / need if need > 0 else np.inf)
        dd = np.nan
        if prices is not None and t in prices:
            p = prices[t].dropna()
            dd = float(p.iloc[-1] / p.tail(252).max() - 1)
        rows.append({"회사": nm, "기준 분기": f"{end:%Y-%m}", "12개월 매출": rev / 1e8, "12개월 CAPEX": capex / 1e8, "12개월 영업현금흐름": ocf / 1e8,
                     "CAPEX ÷ 영업현금흐름": (capex / ocf) if ocf > 0 else np.nan, "차입금": debt / 1e8, "차입금 1년 전 대비 %": (debt / debt_1y - 1) * 100 if debt_1y and debt_1y > 0 else np.nan,
                     "현금": cash / 1e8, "부족액(CAPEX−영업현금흐름)": need / 1e8, "현금으로 버티는 기간(년)": runway, "52주 고점 대비 %": dd * 100})
    return pd.DataFrame(rows)
