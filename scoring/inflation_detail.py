"""물가 세부 분해(표시 전용): 어디서 물가가 오르나. 주거·서비스(주거 제외)·근원 상품, 클리블랜드 연은 중앙값·절사평균 CPI, 댈러스 연은 절사평균 PCE.
CPI 구성 지수는 발표 당시 최신 값(수정 포함)으로 3·6개월 연율과 12개월 변화를 계산한다."""
import numpy as np
import pandas as pd

from src.data import PARQUET

INDEX_SERIES = (("근원 CPI", "CPILFESL"), ("주거(shelter)", "CUSR0000SAH1"), ("서비스(주거 제외)", "CUSR0000SASL2RS"), ("근원 상품", "CUSR0000SACL1E"))
CLEV_SERIES = (("중앙값 CPI", "MEDCPIM158SFRBCLE"), ("절사평균 CPI", "TRMMEANCPIM158SFRBCLE"))  # 전월비 연율 값(월별 변동 큼)


def _v(sid):
    f = PARQUET / f"fredv_{sid}.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(f).sort_values("available_at").drop_duplicates("date", keep="last")
    return d.set_index("date")["value"].sort_index()


def ann(s: pd.Series, months: int) -> float:
    return float(((s.iloc[-1] / s.iloc[-1 - months]) ** (12 / months) - 1) * 100) if len(s) > months else np.nan


def table() -> pd.DataFrame:
    rows = []
    for nm, sid in INDEX_SERIES:
        s = _v(sid).asfreq("MS")
        if len(s) < 14:
            continue
        rows.append({"항목": nm, "기준월": f"{s.index[-1]:%Y-%m}", "3개월 연율%": ann(s, 3), "6개월 연율%": ann(s, 6), "12개월%": ann(s, 12)})
    for nm, sid in CLEV_SERIES:
        s = _v(sid)
        if len(s) < 12:
            continue
        rows.append({"항목": nm, "기준월": f"{s.index[-1]:%Y-%m}", "3개월 연율%": float(s.tail(3).mean()), "6개월 연율%": float(s.tail(6).mean()), "12개월%": float(s.tail(12).mean())})
    tm = _v("PCETRIM12M159SFRBDAL")
    if len(tm):
        rows.append({"항목": "절사평균 PCE(12개월, 댈러스 연은)", "기준월": f"{tm.index[-1]:%Y-%m}", "3개월 연율%": np.nan, "6개월 연율%": np.nan, "12개월%": float(tm.iloc[-1])})
    return pd.DataFrame(rows)


def ann_history(sid: str, months=3, start="2022-01-01") -> pd.Series:
    s = _v(sid).asfreq("MS")
    return (((s / s.shift(months)) ** (12 / months) - 1) * 100).dropna().loc[start:]
