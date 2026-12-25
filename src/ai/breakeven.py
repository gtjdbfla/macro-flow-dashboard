"""투자 대비 AI 매출 '본전 계산'(표시 전용, 가정 명시, docs/AI_PROFITABILITY.md 2026-12-25).

핵심 식: 지금까지 쌓인 AI 관련 CAPEX를 K라 하면, 이를 소유하는 연간 비용은 K × (1/수명 + 자본비용)이다(감가상각 + 투자자가 요구하는 수익).
이 비용을 AI 서비스의 현금 마진(감가상각·자본비용 이전)으로 덮으려면 필요한 연 매출은 K × (1/수명 + 자본비용) ÷ 현금마진이다.
수명·자본비용·현금마진·AI 비중은 공시 값이 아니라 가정이다. 정상 상태(오래된 자산과 새 자산이 섞인 평균) 단순화이고, 매출이 투자보다 늦게 나오는 시차는 반영하지 않는다."""
import numpy as np
import pandas as pd

from src.ai import end_demand, numbers


def required_revenue(k, life=6.0, cost_of_capital=0.10, cash_margin=0.50):
    """연 필요 매출(억 달러)."""
    return k * (1.0 / life + cost_of_capital) / cash_margin


def cumulative_capex(since=2023) -> dict:
    """빅테크 4사 + Oracle·CoreWeave의 달력 연도별 CAPEX 합계(억 달러). 올해는 공시된 분기까지."""
    a = numbers.annual()
    a["y"] = a["연도"].astype(str).str[:4].astype(int)
    a = a[a.y >= since]
    return {"total": float(a["합계"].sum()), "by_year": {int(r.y): float(r["합계"]) for _, r in a.iterrows()}, "last": str(a["연도"].iloc[-1])}


def disclosed_ai_revenue() -> list:
    """회사가 직접 밝힌 AI 관련 연환산 매출(억 달러). 서로 겹칠 수 있고 OpenAI·Google·Meta 등은 빠져 있어 하한에 가깝다."""
    out = []
    for ticker, end, run_rate, text, source in end_demand.AI_REVENUE:
        out.append({"회사": {"MSFT": "Microsoft", "AMZN": "Amazon"}.get(ticker, ticker), "기준": end, "연환산 매출": float(run_rate), "비고": text, "출처": source})
    # 같은 회사의 오래된 공개치는 최신 값만
    latest = {}
    for r in out:
        latest[r["회사"]] = r if r["회사"] not in latest or r["기준"] > latest[r["회사"]]["기준"] else latest[r["회사"]]
    rows = list(latest.values())
    aq = end_demand.anthropic_quarters()
    if len(aq):
        rows.append({"회사": "Anthropic", "기준": f"{aq.quarter_end.iloc[-1]:%Y-%m-%d}", "연환산 매출": float(aq.revenue.iloc[-1] / 100 * 4), "비고": "최근 분기 매출 × 4(분기 값은 변동이 큼)", "출처": ""})
    return rows


def grid(k, lives=(5, 6, 8), margins=(0.4, 0.5, 0.6), r=0.10) -> pd.DataFrame:
    return pd.DataFrame({f"현금마진 {int(m * 100)}%": [required_revenue(k, L, r, m) for L in lives] for m in margins}, index=[f"수명 {L}년" for L in lives])
