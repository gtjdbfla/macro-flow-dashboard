"""주가에 이미 반영된 것(표시 전용, docs/AI_PROFITABILITY.md 2026-12-18).

후행 PER = 시가총액 ÷ 최근 4개 분기 순이익(SEC 공시, 공시 시점 기준). 과거 큰 하락기 저점의 PER과 비교해 '그 배수가 정상이라면 지금 주가는 이익이 얼마나
변한다고 가정하는가'를 계산한다. 메모리(Micron)는 이익이 정점일 때 PER이 낮게 나오는 업종이라 같은 해석을 쓰지 않는다."""
import numpy as np
import pandas as pd

from src.ai import metrics as M
from src.data import PARQUET

# 과거 큰 하락기 저점(2012년 이후, 2026-12-18 계산 고정값): (구간, 저점일, 고점 대비 낙폭, 저점 후행 PER, 다음 회계연도 순이익 변화 메모)
NVDA_TROUGHS = (
    ("2012", "2012-11-16", "-31%", 15.0, "이후 1년 순이익 +18%"),
    ("2018~19 암호화폐 재고 조정", "2018-12-24", "-56%", 18.5, "다음 회계연도(FY2020) 순이익 약 −32%"),
    ("2022 긴축", "2022-10-14", "-66%", 36.5, "다음 회계연도(FY2023) 순이익 약 −55%"),
    ("2025 관세", "2025-04-04", "-37%", 32.1, "이후 1년 순이익 +65%"),
)
MU_TROUGHS = (
    ("2015~16", "2016-05-13", "-74%", 9.2, "이후 1년 순이익 −36%"),
    ("2018~19", "2018-12-24", "-54%", 2.5, "이후 1년 순이익 −55%"),
    ("2022", "2022-09-26", "-50%", 5.5, "이후 1년 적자 전환(−129%)"),
)
# 52주 고점 대비 −40%에 처음 닿은 날 이후(NVDA 1999~, SOXX 2001~). 2026-12-18 계산 고정값.
DRAWDOWN_STUDY = {
    "NVDA": {"n": 12, "further_median": -40, "further_range": (-79, -5), "m12_median": 31, "m12_range": (-68, 168), "m12_pos": 7},
    "SOXX": {"n": 4, "further_median": -26, "further_range": (-45, -2), "m12_median": 26, "m12_range": (-9, 136), "m12_pos": 3},
}


def trailing(ticker):
    """(후행 PER, 2012년 이후 백분위, 12개월 순이익, 시가총액, 기준일) 또는 None."""
    f = PARQUET / f"px_{ticker}.parquet"
    if not f.exists():
        return None
    p = pd.read_parquet(f)["close"].dropna().sort_index()
    d = M.load()
    v, avail = M.wide(d, ticker)
    o = M.derive(v)
    sh = v["shares_dil"].ffill()
    r = sh / sh.shift(1)
    for d_, k in r[(r > 1.8) & (r < 20)].items():      # 액면분할(2~10배)만 보정
        sh.loc[:d_ - pd.Timedelta(days=1)] *= round(k)
    start = r[r >= 20].index.max() if (r >= 20).any() else None   # 그 이전은 단위가 달라 쓰지 않음
    a = pd.concat([avail, pd.Series(o.index + pd.Timedelta(days=60), index=o.index)], axis=1).min(axis=1)  # 오래된 분기는 재공시일로 덮여 있어 분기말+60일로 제한
    t = pd.DataFrame({"ni": o.net_income_ttm, "sh": sh, "avail": a}).dropna()
    if start is not None:
        t = t[t.index >= start]
    t = t.set_index("avail").sort_index()
    t = t[~t.index.duplicated(keep="last")]
    ff = t.reindex(p.index.union(t.index)).ffill().reindex(p.index).dropna()
    pe = (p.reindex(ff.index) * ff.sh / ff.ni).where(ff.ni > 0).loc["2012":].dropna()
    if pe.empty:
        return None
    mcap = float(p.iloc[-1] * ff.sh.iloc[-1])
    return {"pe": float(pe.iloc[-1]), "pct": float((pe <= pe.iloc[-1]).mean()), "median": float(pe.median()), "ni": float(ff.ni.iloc[-1]), "mcap": mcap, "asof": pe.index[-1]}


def implied_change(pe_now, pe_trough):
    """지금 주가가 과거 저점 PER로 거래된다고 보면 가정하는 12개월 순이익 변화."""
    return pe_now / pe_trough - 1
