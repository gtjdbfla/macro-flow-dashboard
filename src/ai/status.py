"""핵심 현황과 AI 수익성 페이지가 함께 쓰는 상태 판정과 결론 문구. 규칙과 과거 점검은 docs/AI_PROFITABILITY.md(2026-12-28)에 있다."""
import pandas as pd

KIND = {"개선": "good", "악화": "bad", "양호": "good", "하락": "bad", "강함": "good", "보통": "mid", "혼재": "mid", "약함": "bad", "취약": "bad", "주의": "warn", "가속": "warn", "둔화": "mid", "감소": "mid", "판단 보류": "mid"}
PHASE = {"긴축 진행": "긴축이 진행 중입니다", "고점 동결(긴축 유지)": "금리 인상은 멈췄지만 긴축 상태가 이어지고 있습니다",
         "완화 진행": "금리 인하가 진행 중입니다", "저점 동결(완화 유지)": "금리 인하를 멈추고 완화 상태가 이어지고 있습니다"}
# 2000-08~2026-06 매월 말, 그때까지 나온 자료로 근거를 다시 센 결과(backtest/headline_replay.py). (6개월 안 인상%, 변화 없음%, 인하%, 독립 덩어리)
SIDE_RECORD = {"긴축 쪽": (64, 30, 6, 9), "중립": (14, 64, 22, 23), "인하 쪽": (1, 48, 51, 16)}


def side(inc, cut):
    return "긴축 쪽" if inc > cut else ("인하 쪽" if cut > inc else "중립")


def demand(lv):
    a, b = lv.get("F6"), lv.get("F7")
    if a is None or b in (None, "보류"):
        return "판단 보류"
    if a == "강함" and b == "긍정":
        return "강함"
    return "약함" if a == "둔화" and b == "둔화" else "혼재"


def recoup(lv):
    return "약함" if "경고" in (lv.get("F1"), lv.get("F2")) else "보통"


def funding(lv):
    s = {lv.get(i) for i in ("F9", "F10", "F11", "F12", "F13")}
    return "취약" if "경고" in s else ("주의" if "주의" in s else "보통")


def invest(yoy: pd.Series):
    y = yoy.dropna()
    if len(y) and y.iloc[-1] < 0:
        return "감소"  # 감소폭이 줄어든 것을 가속이라 부르지 않는다
    return "가속" if len(y) > 1 and y.iloc[-1] > y.iloc[-2] else "둔화"


def recoup_why(neg, opinc_yoy, fcf_chg, state):
    """회수 상태가 왜 그런지 한 줄. 이익 탓인지 투자 규모 탓인지 실제 증감으로 가른다."""
    a = f"최근 분기 4곳 중 {neg}곳이 적자. " if neg else "최근 분기 4곳 모두 흑자. "
    if opinc_yoy <= 0:
        return a + "영업이익 자체가 줄어 투자 규모만의 문제가 아닙니다"
    if fcf_chg < 0:
        return a + "영업이익은 늘어, 이익보다 투자 규모의 영향이 큽니다"
    return a + ("현금은 늘었지만 투자액에 비해 영업이익이 과거보다 낮은 편입니다" if state == "약함" else "영업이익과 현금이 함께 늘었습니다")


def macro_headline(phase, inc, cut, total):
    """국면(마지막 금리 변경의 방향)에 따라 '풀리나'와 '다시 조이나'를 바꿔 묻는다."""
    tight = "긴축" in phase
    against, along = (cut, inc) if tight else (inc, cut)
    turn = "풀린다" if tight else "다시 조인다"
    if against == 0:
        tail = f"{turn}는 신호는 아직 없습니다"
    elif against < along:
        tail = f"{turn}는 근거도 일부 있지만 아직 적습니다"
    elif against == along:
        tail = "방향이 엇갈립니다"
    elif phase == "완화 진행":  # 과거 이런 달 12개월 중 인상으로 이어진 적이 없다
        tail = "인상 쪽 근거가 더 많지만, 과거 인하 도중에는 이 신호가 인상으로 이어진 적이 없습니다"
        return f"{PHASE[phase]}. 연준 방향 근거 {total}개 중 인상·동결 쪽 {inc}개, 인하 쪽 {cut}개입니다. {tail}."
    else:
        tail = f"{turn}는 쪽 근거가 더 많습니다"
    return f"{PHASE.get(phase, phase)}. 연준 방향 근거 {total}개 중 인상·동결 쪽 {inc}개, 인하 쪽 {cut}개로 {tail}."


def ai_headline(d, opinc_yoy, fcf_chg, capex_yoy, ocf_yoy, f):
    """수요는 등급으로, 이익과 현금은 최근 12개월의 실제 증감으로 말한다."""
    a = {"강함": "수요는 강합니다.", "약함": "수요가 약해졌습니다.", "혼재": "수요 신호는 엇갈립니다.", "판단 보류": "클라우드 실적이 다 모이지 않아 수요 판단은 미룹니다."}[d]
    up, cash_up = opinc_yoy > 0, fcf_chg > 0
    profit = f"빅테크 영업이익은 {abs(opinc_yoy):.0%} " + ("늘었" if up else "줄었")
    why = "투자가 번 돈보다 빨리 늘어 " if not cash_up and capex_yoy > ocf_yoy else ""
    b = f"{profit}{'고' if up == cash_up else '지만'}, {why}투자하고 남는 현금은 {'늘었습니다' if cash_up else '줄었습니다'}."
    c = {"취약": " 빚으로 짓는 쪽은 자금 사정이 취약합니다.", "주의": " 빚으로 짓는 쪽의 자금 사정은 주의 단계입니다.", "보통": ""}[f]
    return f"{a} {b}{c}"


def stale(items, today=None) -> list:
    """[(이름, 자료의 마지막 날짜, 허용 일수)] 중 허용 일수를 넘긴 것."""
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    return [f"{n}({pd.Timestamp(d):%Y-%m-%d})" for n, d, lim in items if (today - pd.Timestamp(d)).days > lim]


def quarter_tag(q, base) -> str:
    """기준 분기와 다른 분기의 숫자면 '(2026년 3분기)'를 붙인다."""
    q, base = pd.Period(q, freq="Q"), pd.Period(base, freq="Q")
    return "" if q == base else f"({q.year}년 {q.quarter}분기)"


def moved(v, up="올랐", down="내렸", flat="거의 그대로였", eps=0.05):
    return up if v > eps else (down if v < -eps else flat)


def fcf_text(fcf: pd.Series):
    """최근 분기 잉여현금흐름(억 달러)과, 적자라면 자료 시작 이후 몇 번째 적자 분기인지."""
    s = fcf.dropna()
    v, neg = s.iloc[-1], int((s < 0).sum())
    out = f"{s.index[-1].year}년 {s.index[-1].quarter}분기 잉여현금흐름 {v:,.0f}억 달러"
    if v < 0:
        out += f"({s.index[0].year}년 {s.index[0].quarter}분기 이후 " + ("첫 분기 적자)" if neg == 1 else f"{neg}번째 분기 적자)")
    return out
