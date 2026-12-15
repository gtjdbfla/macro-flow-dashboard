"""매크로 상세: 매크로 판정 카드·시장 스트레스·코스피(risk_view), 조기경보 전체와 추세 상태판, 주요 지표 3년 추이.
핵심 현황의 '매크로 흐름' 5줄을 받쳐 주는 근거 페이지다."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import risk_view
import ui
from ui import load, load_parquet_dir, plot

meta = load("views/meta.json")
st.title("매크로 상세")
try:
    ui.freshness(meta)
except Exception:
    pass
try:
    risk_view.render(meta)
except Exception as e:
    st.caption(f"매크로 카드를 표시하지 못했습니다: {type(e).__name__}")


def _fred(sid):
    d = load_parquet_dir(f"fred_{sid}.parquet")
    return d["value"].dropna().sort_index() if d is not None else pd.Series(dtype=float)


st.markdown("#### 3년 추이")
since = pd.Timestamp.now() - pd.DateOffset(years=3)
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**금리** (%)")
    fig = go.Figure()
    for sid, name in (("DGS2", "2년물"), ("DGS10", "10년물"), ("DFEDTARU", "정책금리 상단"), ("DFII10", "10년 실질")):
        s = _fred(sid).loc[since:]
        fig.add_scatter(x=s.index, y=s.values, name=name, mode="lines", line=dict(shape="hv") if sid == "DFEDTARU" else None)
    plot(fig, 280, key="macro_rates")
with c2:
    st.markdown("**신용 스프레드** (%p)")
    fig = go.Figure()
    for sid, name in (("BAMLH0A0HYM2", "하이일드"), ("BAMLH0A3HYC", "CCC 이하"), ("BAMLC0A4CBBB", "BBB")):
        s = _fred(sid).loc[since:]
        fig.add_scatter(x=s.index, y=s.values, name=name, mode="lines")
    plot(fig, 280, key="macro_credit")
ui.note("FRED 일별 자료. 하이일드·CCC·BBB는 ICE BofA 옵션 조정 스프레드입니다.")

ew_ = load("results/ai_early_warning.json")
if ew_:
    dot = {"green": "🟢", "yellow": "🟡", "red": "🔴", "na": "⚪"}
    st.markdown(f"#### 조기경보 패널 — 빨강 {ew_['red']} · 노랑 {ew_['yellow']} · 초록 {ew_['green']}")
    sg = ew_.get("stage")
    if sg:
        st.markdown(f"**시장 단계: {sg['name']}** — {sg['why']}")
    st.caption("Threads 게시물(@_dplabs_)의 체크리스트 중 우리 데이터로 계산되는 지표입니다. 임계값은 게시물의 값이고 검증되지 않았습니다(표시 전용, 합계에 예측력 주장 없음). "
               "규칙은 docs/AI_PROFITABILITY.md(2026-11-24 사전 등록).")
    e1, e2 = st.columns([1.6, 1], gap="large")
    with e1:
        et = pd.DataFrame([{"": dot[i["level"]], "지표": i["name"], "상태": i["detail"], "과거 −10% 비율": "미검증" if i.get("hist_hit") is None else f"{i['hist_hit']:.0%}" + (f" ({i['hist_note']})" if i.get("hist_note") else ""),
                           "기준일": i.get("asof") or ""} for i in ew_["indicators"]])
        st.dataframe(et, hide_index=True, width="stretch", height=410)
    with e2:
        a = ew_.get("aux", {})
        st.markdown("**보조 지표**")
        if "vix" in a:
            st.write(f"VIX {a['vix']['value']:.1f} · 25 이상 연속 {a['vix']['run_ge25']}일 · 30 이상 연속 {a['vix']['run_ge30']}일")
        if "spx" in a:
            x = a["spx"]
            st.write(f"S&P 500: 50일선 대비 {x['pct_vs_50d']:+.1%} · 200일선 대비 {x['pct_vs_200d']:+.1%} · "
                     f"{'50일선이 200일선 아래(데스크로스)' if x['death_cross'] else '50일선이 200일선 위'}")
        if "nfci" in a:
            st.write(f"시카고 연준 금융여건지수 {a['nfci']['value']:+.2f} (0보다 크면 평균보다 긴축)")
        ui.note(f"'과거 −10% 비율'은 2000년 이후 이 신호가 켜진 날 뒤 63거래일 안에 QQQ가 10% 이상 빠진 비율입니다(아무 날이나 고르면 {ew_.get('base_rate', 0.238):.0%}). "
                "사후 분석이고 독립 사건이 적어 참고용입니다. 빨강이 많다고 하락이 온다는 뜻은 아닙니다. ")
        ui.note("지표별 기준일이 다릅니다. 코스피와 외국인 수급은 한국 장 마감 후 갱신돼 하루 늦을 수 있습니다. 미입력 항목(빅테크 CAPEX 가이던스)은 수기 입력이 필요합니다.")
    st.markdown("**추세 상태판** — 200일선 아래 3거래일 연속 마감하면 '이탈', 위로 3거래일 연속이면 '복귀'")
    tt = pd.DataFrame([{"보유": "★" if t["owned"] else "", "대상": t["name"], "상태": t["state"], "전환일": t.get("since") or "",
                        "200일선 대비": None if t.get("pct_vs_200d") is None else round(t["pct_vs_200d"] * 100, 1),
                        "아래 연속": t.get("run_below"), "위 연속": t.get("run_above")} for t in ew_["trend"]])
    st.dataframe(tt, hide_index=True, width="stretch")
    ui.note("규칙은 데이터 시작 시점에 '보유'로 시작해 전환일이 실제 거래 신호가 아닐 수 있습니다. 과거 백테스트에서 이런 규칙은 낙폭은 줄였지만 수익률을 높인다는 보장은 없습니다. "
            "상장 200거래일 미만 종목은 '자료 부족'입니다.")

