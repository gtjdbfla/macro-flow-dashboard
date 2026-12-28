"""AI 수익성 핵심 지표 6개. 고른 기준과 상태 규칙은 docs/AI_PROFITABILITY.md(2026-12-28 '핵심 지표 6개로 축소')."""
import pandas as pd

from src.ai import borrowers, status
from src.ai import cloud as C
from src.ai import metrics as M
from src.ai import numbers as N
from src.data import PARQUET


def better(now, before, higher_is_good=True) -> str:
    if pd.isna(now) or pd.isna(before):
        return "판단 보류"
    return "개선" if (now > before) == higher_is_good and now != before else "악화"


def cloud_state(g, g0, m, m0) -> str:
    if any(pd.isna(v) for v in (g, g0, m, m0)):
        return "판단 보류"
    up = int(g > g0) + int(m > m0)  # numpy 불리언끼리 더하면 2가 아니라 True가 된다
    return {2: "개선", 1: "혼재", 0: "악화"}[up]


def cloud_table(d=None, h=None) -> pd.DataFrame:
    """AWS+Google Cloud 합산(두 회사가 모두 있는 분기): 성장률, 마진, 12개월 이익 증가 ÷ 1년 전 두 회사 12개월 CAPEX."""
    d = M.load() if d is None else d
    h = C.history() if h is None else h
    h = h[h.ticker.isin(["AMZN", "GOOGL"])].assign(p=lambda x: pd.PeriodIndex(x.quarter_end, freq="Q"))
    p = h.pivot_table(index="p", columns="ticker", values=["cloud_rev", "cloud_rev_prior", "cloud_opinc"]).dropna()
    t = p.T.groupby(level=0).sum().T
    t = t.reindex(pd.period_range(t.index.min(), t.index.max(), freq="Q"))
    capex = pd.concat([N._q(d, x, "capex") for x in ("AMZN", "GOOGL")], axis=1).dropna().sum(axis=1).sort_index()
    capex = capex.reindex(pd.period_range(capex.index.min(), capex.index.max(), freq="Q")).rolling(4).sum()
    inc = t.cloud_opinc.rolling(4).sum().diff(4) * 1e6
    return pd.DataFrame({"growth": t.cloud_rev / t.cloud_rev_prior - 1, "margin": t.cloud_opinc / t.cloud_rev, "ret": inc / capex.shift(4).reindex(t.index)}).dropna(subset=["growth"])


def gpu_prices() -> dict:
    f = PARQUET / "gpu_rental.parquet"
    if not f.exists():
        return {}
    g = pd.read_parquet(f, columns=["day", "index", "ma7"]).dropna().sort_values("day")
    return {k: float(x.ma7.iloc[-1]) for k in ("B200", "B300") if len(x := g[g["index"] == f"{k}.OD.GLB.ALL"])}


def rows(hist: pd.DataFrame, fl: dict) -> list:
    """[(지표, 지금, 비교, 상태, 뜻)]. hist는 ai_history(BIG4 행 사용), fl은 신호 사전."""
    b = hist[hist.ticker == "BIG4"].sort_values("period_end").dropna(subset=["capex_ocf"])
    n, y = b.iloc[-1], b.iloc[-5]
    c = cloud_table()
    cn = c.iloc[-1]
    cy = c.loc[c.index[-1] - 4] if c.index[-1] - 4 in c.index else pd.Series(dtype=float).reindex(c.columns)
    ret = "" if pd.isna(cn.ret) or pd.isna(cy.ret) else f" 투자 100달러당 클라우드 이익 증가는 {cy.ret * 100:.0f}→{cn.ret * 100:.0f}달러"
    tag = status.quarter_tag(c.index[-1], pd.Period(n.period_end, freq="Q"))
    f15 = fl.get("F15", {})
    lv = {k: v["level"] for k, v in fl.items()}
    gv, gp = f15.get("values") or {}, gpu_prices()
    gpu = {"정상": "양호", "보류": "판단 보류", None: "판단 보류"}.get(f15.get("level"), "하락")
    run = borrowers.table(prices={})["현금으로 버티는 기간(년)"]
    o = ((fl.get("F9") or {}).get("values") or {}).get("ORCL") or {}
    return [
        ("투자 부담", f"번 돈의 {n.capex_ocf:.0%}를 투자", f"1년 전 {y.capex_ocf:.0%}", better(n.capex_ocf, y.capex_ocf, False), "100%를 넘으면 빚이나 쌓아둔 현금으로 투자"),
        ("남는 현금", f"{n.fcf_ttm / 1e8:,.0f}억 달러", f"1년 전 {y.fcf_ttm / 1e8:,.0f}억", better(n.fcf_ttm, y.fcf_ttm), "빅테크 4사가 투자하고 남긴 12개월 현금"),
        ("클라우드 수익", f"매출 {cn.growth:+.0%} · 마진 {cn.margin:.0%}{tag}", f"1년 전 {cy.growth:+.0%} · {cy.margin:.0%}", cloud_state(cn.growth, cy.growth, cn.margin, cy.margin),
         f"AWS·Google Cloud 합산. AI가 돈을 버는지 가장 직접 보여줌.{ret}"),
        ("투자 대비 이익", f"100달러당 {n.opinc_per_capex * 100:.0f}달러", f"1년 전 {y.opinc_per_capex * 100:.0f}달러", better(n.opinc_per_capex, y.opinc_per_capex), "1년 전 투자액에 비해 늘어난 회사 전체 영업이익"),
        ("GPU 임대가격", " · ".join(f"{k} {v:.1f}달러" for k, v in gp.items()) or "—", "4주 전보다 " + " · ".join(f"{v:+.0%}" for v in gv.values()) if gv else "—", gpu, "시간당 가격. 떨어지면 GPU가 남아돈다는 신호"),
        ("빚으로 짓는 쪽", f"현금 {run.min():.1f}~{run.max():.1f}년치", f"Oracle 가산금리 {o['bp']:.0f}bp{'(추정)' if o.get('est') else ''}" if "bp" in o else "—", status.funding(lv), "6사가 새로 빌리지 못할 때 버티는 기간"),
    ]
