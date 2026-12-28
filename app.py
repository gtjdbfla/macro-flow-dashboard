"""Macro & AI Profitability — 매크로 흐름과 AI 투자의 수익성을 보고, 지금 숫자로 앞으로의 갈래를 가늠하는 대시보드.
페이지: 핵심 현황(첫 화면: 매크로 결론 → AI 수익성 결론 → 다음 일정) · 상세(AI 수익성 · 매크로 · 보유 종목) · 참고(월가 자금 · 근거·방법 · 갱신 현황).
구성 원칙은 docs/AI_PROFITABILITY.md(2026-12-28 두 질문으로 축소)."""
import streamlit as st

import ui

st.set_page_config(page_title="Macro & AI", layout="wide", initial_sidebar_state="collapsed")
ui.css()
pages = {
    "": [st.Page("views/core.py", title="핵심 현황", default=True)],
    "상세": [
        st.Page("views/ai.py", title="AI 수익성"),
        st.Page("views/macro.py", title="매크로"),
        st.Page("views/holdings.py", title="보유 종목"),
    ],
    "참고": [
        st.Page("views/flows.py", title="월가 자금"),
        st.Page("views/evidence.py", title="근거·방법"),
        st.Page("views/updates.py", title="갱신 현황"),
    ],
}
st.navigation(pages, position="top").run()
