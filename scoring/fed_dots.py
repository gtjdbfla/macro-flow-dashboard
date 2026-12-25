"""FOMC 점도표(연말 정책금리 중앙값)와 시장 가격 비교, 10년물 분해(표시 전용, docs/AI_PROFITABILITY.md 2026-12-25).

점도표는 목표 범위의 중간값(예: 4.00~4.25% → 4.125%)이다. 대시보드의 '정책금리 상단'과 비교하려고 +0.125%p를 더해 '상단 기준'으로 바꿔 보여 준다.
FRED는 값이 바뀐 회의만 기록하므로 회의마다 가장 최근 값으로 이어 채운다."""
import numpy as np
import pandas as pd

from src.data import PARQUET

MID_TO_UPPER = 0.125


def _vint(sid):
    f = PARQUET / f"fredv_{sid}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def _fred(sid):
    f = PARQUET / f"fred_{sid}.parquet"
    return pd.read_parquet(f)["value"].dropna().sort_index() if f.exists() else pd.Series(dtype=float)


def dots() -> pd.DataFrame:
    """행 = 회의일, 열 = 대상 연도(연말)와 '장기'. 값은 점도표 중앙값(중간값 기준 %)."""
    v = _vint("FEDTARMD")
    lr = _vint("FEDTARMDLR")
    if v.empty:
        return pd.DataFrame()
    v = v.dropna(subset=["value"])
    meetings = sorted(set(pd.to_datetime(lr["date"])) if len(lr) else set(v.available_at.unique()))
    meetings = [m for m in meetings if m >= pd.Timestamp("2024-01-01")]
    rows = {}
    for m in meetings:
        seen = v[v.available_at <= m].sort_values("available_at").drop_duplicates("date", keep="last")
        row = {int(pd.Timestamp(d).year): float(x) for d, x in zip(seen.date, seen.value) if pd.Timestamp(d).year >= m.year}
        if len(lr):
            l_ = lr[pd.to_datetime(lr["date"]) <= m].sort_values("date")
            row["장기"] = float(l_["value"].iloc[-1]) if len(l_) else np.nan
        rows[m] = row
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def summary() -> dict:
    d = dots()
    if d.empty:
        return {}
    last, prev = d.iloc[-1], (d.iloc[-2] if len(d) > 1 else None)
    years = [c for c in d.columns if c != "장기" and pd.notna(last[c])]
    upper = {y: float(last[y]) + MID_TO_UPPER for y in years}
    peak_year = max(years, key=lambda y: upper[y])
    cut_year = next((y for y in sorted(years) if y > peak_year and upper[y] < upper[peak_year] - 1e-9), None)
    two = _fred("DGS2")
    out = {"meeting": d.index[-1], "last": last, "prev": prev, "years": years, "upper": upper, "peak_year": peak_year, "peak": upper[peak_year], "cut_year": cut_year,
           "lr_upper": float(last["장기"]) + MID_TO_UPPER if "장기" in last and pd.notna(last["장기"]) else np.nan,
           "lr_prev": float(prev["장기"]) if prev is not None and "장기" in prev and pd.notna(prev["장기"]) else np.nan, "table": d}
    ff = _fred("DFEDTARU")
    if len(ff):
        out["now_upper"] = float(ff.iloc[-1])
    if len(two) and len(years) >= 2:
        nxt = [y for y in sorted(years) if y >= d.index[-1].year + 1][:2]
        if len(nxt) == 2:
            out["market_2y"] = float(two.iloc[-1])
            out["dots_avg_2y"] = float(np.mean([upper[y] for y in nxt]))
            out["avg_years"] = nxt
    return out


def decompose_10y() -> pd.DataFrame:
    """10년물 = 기대 단기금리 경로 평균 + 기간프리미엄(ACM). 실질금리와 기대인플레로도 나눈다(DGS10 ≈ DFII10 + T10YIE)."""
    y, tp = _fred("DGS10"), _fred("THREEFYTP10")
    real, be, f55 = _fred("DFII10"), _fred("T10YIE"), _fred("T5YIFR")
    df = pd.DataFrame({"y10": y, "tp": tp, "real": real, "be": be, "f55": f55}).dropna(subset=["y10", "tp"])
    df["expected_path"] = df.y10 - df.tp
    return df
