"""연준 방향 조건(표시 전용). 규칙은 docs/AI_PROFITABILITY.md(2026-12-16 사전 등록). 예측이 아니라 어느 쪽 조건이 몇 개 켜졌는지 센다."""
import pandas as pd

from src.data import PARQUET

PCE_LOW, PCE_HIGH, PPI_HIGH, SAHM_LOW, HY_LOW_BP, CLAIMS_OK = 0.2, 0.3, 0.3, 0.5, 300, 250000


def _fred(sid):
    f = PARQUET / f"fred_{sid}.parquet"
    return pd.read_parquet(f)["value"].dropna().sort_index() if f.exists() else pd.Series(dtype=float)


def _mom(sid):
    f = PARQUET / f"fredv_{sid}.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(f).sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index().asfreq("MS")
    return (d.pct_change(1, fill_method=None) * 100).dropna()


def _c(side, cid, text, met, now, rule):
    return {"side": side, "id": cid, "text": text, "met": met, "now": now, "rule": rule}


def evaluate() -> list:
    out = []
    pce, ppi = _mom("PCEPILFE"), _mom("PPIFES")
    sahm, hy, two, up, cl = _fred("SAHMREALTIME"), _fred("BAMLH0A0HYM2"), _fred("DGS2"), _fred("DFEDTARU"), _fred("IC4WSA")
    p3 = pce.tail(3)
    out.append(_c("인하", "L1", "근원 PCE 전월비가 3개월 연속 0.2% 미만", None if len(p3) < 3 else bool((p3 < PCE_LOW).all()),
                  "—" if len(p3) < 3 else " · ".join(f"{v:.2f}" for v in p3) + "%", "3개월 모두 0.2% 미만"))
    out.append(_c("인하", "L2", "삼의 법칙 0.5 이상(고용 급락)", None if sahm.empty else bool(sahm.iloc[-1] >= SAHM_LOW), "—" if sahm.empty else f"{sahm.iloc[-1]:+.2f}", "0.5 이상"))
    gap = None if len(hy) < 253 else float((hy.iloc[-1] - hy.tail(252).min()) * 100)
    out.append(_c("인하", "L3", "하이일드 스프레드가 1년 최저보다 +300bp 이상(신용 사고)", None if gap is None else gap >= HY_LOW_BP, "—" if gap is None else f"+{gap:.0f}bp", "+300bp 이상"))
    out.append(_c("인상·동결", "H1", "근원 PCE 전월비가 최근 3개월 중 2개월 이상 0.3% 이상", None if len(p3) < 3 else int((p3 >= PCE_HIGH).sum()) >= 2,
                  "—" if len(p3) < 3 else f"3개월 중 {int((p3 >= PCE_HIGH).sum())}개월", "2개월 이상"))
    out.append(_c("인상·동결", "H2", "근원 PPI 전월비 0.3% 이상(최근 발표월)", None if ppi.empty else bool(ppi.iloc[-1] >= PPI_HIGH),
                  "—" if ppi.empty else f"{ppi.iloc[-1]:+.2f}% ({ppi.index[-1]:%Y-%m})", "0.3% 이상"))
    g2 = None if two.empty or up.empty else float(two.iloc[-1] - up.iloc[-1])
    out.append(_c("인상·동결", "H3", "2년물이 정책금리 상단보다 높음(추가 인상·장기 동결 반영)", None if g2 is None else g2 > 0, "—" if g2 is None else f"{g2:+.2f}%p", "0%p 초과"))
    out.append(_c("인상·동결", "H4", "4주 평균 실업수당 청구 25만 건 미만(고용 견조)", None if cl.empty else bool(cl.iloc[-1] < CLAIMS_OK),
                  "—" if cl.empty else f"{cl.iloc[-1] / 10000:.1f}만 건", "25만 건 미만"))
    return out


def counts(conds):
    return {s: {"met": sum(c["met"] is True for c in conds if c["side"] == s), "known": sum(c["met"] is not None for c in conds if c["side"] == s),
                "total": sum(c["side"] == s for c in conds)} for s in ("인하", "인상·동결")}


# 시장 반영(2년물 − 정책금리 상단) 구간별로 이후 6개월(126거래일) 안에 정책금리가 0.2%p 이상 움직인 비율. 1999-03~2026-12 검정의 고정값(2026-12-16, docs/AI_PROFITABILITY.md).
# (하한 초과, 상한 이하, 이름, 일수, 독립 덩어리, 인하%, 변화 없음%, 인상%)
MARKET_TABLE = (
    (-9.0, -0.5, "0.5%p 넘게 낮음(인하 반영)", 1052, 5, 74, 19, 8),
    (-0.5, -0.15, "0.15~0.5%p 낮음", 604, 8, 51, 41, 9),
    (-0.15, 0.15, "±0.15%p(변화 없음 반영)", 1585, 14, 14, 72, 14),
    (0.15, 0.5, "0.15~0.5%p 높음", 1682, 13, 16, 43, 41),
    (0.5, 9.0, "0.5%p 넘게 높음(인상 반영)", 1880, 8, 7, 33, 59),
)


def market_gap():
    """(차이 %p, 지금 구간의 MARKET_TABLE 행 인덱스, 2년물, 정책금리 상단) 또는 None."""
    two, up = _fred("DGS2"), _fred("DFEDTARU")
    if two.empty or up.empty:
        return None
    gap = float(two.iloc[-1] - up.iloc[-1])
    idx = next(i for i, r in enumerate(MARKET_TABLE) if r[0] < gap <= r[1])
    return gap, idx, float(two.iloc[-1]), float(up.iloc[-1])
