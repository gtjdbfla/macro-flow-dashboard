"""핵심 현황: 두 질문에만 답한다 — 매크로는 어디로 가나, AI 투자는 돈이 되나. 질문마다 결론 한 문장·표 하나·차트 하나.
결론과 상태 규칙은 src/ai/status.py, 배치 원칙은 docs/AI_PROFITABILITY.md(2026-12-28)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from scoring import fed_dots, fed_summary, policy_cycle
from src.ai import events, fedpath, keys, status
from src.ai import numbers as ai_numbers
from ui import badge, load, load_parquet_dir, plot

meta = load("views/meta.json")
fl = {f["id"]: f for f in (load("results/ai_flags.json") or {"flags": []})["flags"]}
lv = {k: v["level"] for k, v in fl.items()}
latest = load("results/ai_latest.parquet")
cloud = load("results/ai_cloud_latest.parquet")
LT = latest.set_index("ticker") if latest is not None else None

st.title("핵심 현황")
try:
    ui.freshness(meta)
except Exception:
    pass
_run = load("status.json")
if _run and not _run.get("ok", True):
    st.warning("마지막 자동 갱신에 문제가 있었습니다. '갱신 현황' 페이지를 확인하세요.")


def _fred(sid):
    d = load_parquet_dir(f"fred_{sid}.parquet")
    return d["value"].dropna().sort_index() if d is not None else pd.Series(dtype=float)


def _vintage(sid, months):
    d = load_parquet_dir(f"fredv_{sid}.parquet")
    if d is None:
        return pd.Series(dtype=float)
    s = d.sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index().asfreq("MS")
    return (s.pct_change(months, fill_method=None) * 100).dropna()


def _chg3(s):
    past = s.loc[:s.index[-1] - pd.DateOffset(months=3)]
    return s.iloc[-1] - past.iloc[-1] if len(past) else float("nan")


def _ym(d):
    return f"{d.year}년 {d.month}월"


# ── 1. 매크로 ──────────────────────────────────────────────────────────────
st.markdown("### 1. 매크로 — 긴축인가, 언제 풀리나")
try:
    pc = policy_cycle.summary()
    dots = fed_dots.summary()
    fr = fed_summary.rows()
    cn = fed_summary.counts(fr)
    inc, cut = cn[fed_summary.INC] + cn[fed_summary.HOLD], cn[fed_summary.CUT]
    n_dir = sum(r["근거"] != "과거 사이클 위치" for r in fr)  # 사이클 위치는 방향 근거가 아니라 참고라 세지 않는다
    st.markdown(f'<div class="verdict"><b>{status.macro_headline(pc["phase"], inc, cut, n_dir)}</b></div>', unsafe_allow_html=True)

    upper, two, ten, hy = _fred("DFEDTARU"), _fred("DGS2"), _fred("DGS10"), _fred("BAMLH0A0HYM2")
    gap = (two - upper.reindex(two.index, method="ffill")).dropna()
    cpi, pce = _vintage("CPILFESL", 1), _vintage("PCEPILFE", 12)
    late = status.stale([("국채 금리", two.index[-1], 8), ("하이일드", hy.index[-1], 8), ("근원 CPI", cpi.index[-1], 80), ("근원 PCE", pce.index[-1], 100)])
    if late:
        st.warning("자료가 늦어 아래 해석이 지금과 다를 수 있습니다: " + ", ".join(late))
    mt = fedpath.MARKET_TABLE[fedpath.market_gap()[1]]
    hy_bp = (hy.iloc[-1] - hy.tail(252).min()) * 100
    gdir = fed_summary.dir_market(gap.iloc[-1])
    word = "인상" if pc["dir"] > 0 else "인하"
    rows = [
        ("정책금리(상단)", f"{upper.iloc[-1]:.2f}%", f"{_chg3(upper):+.2f}%p", pc["phase"], "bad" if pc["dir"] > 0 else "good",
         f"{pc['first']:%Y-%m}부터 {word} {pc['n']}회({pc['bp']:+d}bp)"),
        ("시장 반영(2년물 − 정책금리)", f"{gap.iloc[-1]:+.2f}%p", f"{_chg3(gap):+.2f}%p", gdir, {fed_summary.INC: "bad", fed_summary.HOLD: "warn", fed_summary.CUT: "good"}.get(gdir, "mid"),
         f"과거 이 구간에서 6개월 안 인상 {mt[7]}%, 인하 {mt[5]}%"),
        ("물가(근원 CPI 전월비)", f"{cpi.iloc[-1]:+.2f}%", f"{_chg3(cpi):+.2f}%p", "부담" if cpi.iloc[-1] >= 0.2 else "완화", "bad" if cpi.iloc[-1] >= 0.2 else "good",
         f"월 0.2% 이상이면 부담. 근원 PCE는 전년비 {pce.iloc[-1]:.1f}%(목표 2%)"),
        ("10년물 국채", f"{ten.iloc[-1]:.2f}%", f"{_chg3(ten):+.2f}%p", "부담" if ten.iloc[-1] >= 5 else "중립", "bad" if ten.iloc[-1] >= 5 else "mid", "5% 이상이면 부담"),
        ("신용(하이일드 스프레드)", f"{hy.iloc[-1]:.2f}%", f"{_chg3(hy):+.2f}%p", "부담" if hy_bp >= 100 else "중립", "bad" if hy_bp >= 100 else "mid",
         f"1년 최저보다 {hy_bp:+.0f}bp. +100bp 이상이면 부담" + (" (경계 근처)" if abs(hy_bp - 100) <= 10 else "")),
    ]
    st.markdown(ui.key_table(["지표", "지금", "3개월 변화", "상태", "뜻"], [(a, b, c, badge(s, k), m) for a, b, c, s, k, m in rows]), unsafe_allow_html=True)
    when = [f"연준 점도표의 첫 인하는 **{dots['cut_year']}년**입니다." if dots and dots["cut_year"] else "연준 점도표에는 아직 인하가 없습니다."]
    if pc["dir"] > 0 and "if_last" in pc:
        first = "지금" if pc["if_last"][0] <= two.index[-1] else _ym(pc["if_last"][0])
        when.append(f"{_ym(pc['last'])} 인상이 마지막이라고 가정하면 과거 사이클로는 **{first}~{_ym(pc['if_last'][2])}**입니다. 더 올리면 그만큼 늦어집니다.")
    if pc["dir"] > 0:
        st.markdown("**언제 풀리나(참고 범위, 예측 아님)** · " + " ".join(when))
    fig = go.Figure()
    u, t2 = upper.loc["2022-01":], two.loc["2022-01":]
    fig.add_scatter(x=u.index, y=u.values, name="정책금리(상단)", mode="lines", line=dict(shape="hv", width=2.8, color="#e5484d"))
    fig.add_scatter(x=t2.index, y=t2.values, name="2년물(시장)", mode="lines", line=dict(width=1.4, color="#5b8def"))
    if dots:
        fig.add_scatter(x=[pd.Timestamp(f"{y}-12-31") for y in dots["years"]], y=[dots["upper"][y] for y in dots["years"]], name="연준 점도표(연말)", mode="lines+markers",
                        line=dict(dash="dot", color="#e08a1e"), marker=dict(size=8))
    fig.update_yaxes(ticksuffix="%")
    plot(fig, 280, key="core_macro")
    sd = status.side(inc, cut)
    rec = status.SIDE_RECORD[sd]
    odd = "" if pc["phase"] != "완화 진행" or sd != "긴축 쪽" else " 다만 인하가 진행 중일 때의 '긴축 쪽'은 12개월 중 인상으로 이어진 적이 없어 믿기 어렵습니다."
    ui.note(f"기준일: 금리 {two.index[-1]:%Y-%m-%d}, 신용 {hy.index[-1]:%Y-%m-%d}, CPI {cpi.index[-1]:%Y-%m}, PCE {pce.index[-1]:%Y-%m}. 점도표는 연준 위원 예상의 중앙값이며 약속이 아닙니다. "
            f"과거 {word} 사이클은 {pc['past_n']}번뿐입니다. 2000년 이후를 매월 다시 계산하면 근거가 지금처럼 '{sd}'일 때 6개월 안에 인상 {rec[0]}%, 변화 없음 {rec[1]}%, 인하 {rec[2]}%였습니다"
            f"(전체 평균 인상 29%, 인하 26%. 독립 구간 {rec[3]}번뿐이고 정확한 시점을 맞힌 것은 아닙니다).{odd} 근거별 표와 과거 비교는 '매크로' 페이지에 있습니다.")
except Exception as e:
    st.caption(f"매크로 요약을 만들지 못했습니다: {type(e).__name__}")

# ── 2. AI 수익성 ────────────────────────────────────────────────────────────
st.markdown("### 2. AI 수익성 — 투자한 돈이 돌아오고 있나")
try:
    d_, f_ = status.demand(lv), status.funding(lv)
    B = LT.loc["BIG4"]
    cash = ai_numbers.big4_cash()
    ocf12 = cash.ocf.tail(4).sum() / cash.ocf.iloc[-8:-4].sum() - 1
    if status.stale([("", cash.index[-1].end_time, 140)]):
        st.warning(f"빅테크 최신 실적이 아직 {cash.index[-1].year}년 {cash.index[-1].quarter}분기입니다. 새 실적이 들어오면 아래 해석이 바뀔 수 있습니다.")
    st.markdown(f'<div class="verdict"><b>{status.ai_headline(d_, B.opinc_yoy, B.fcf_chg, B.capex_yoy, ocf12, f_)}</b><br>빅테크 4사의 {status.fcf_text(cash.fcf)}입니다.</div>', unsafe_allow_html=True)
    base = cash.index[-1]  # 네 회사가 모두 발표한 마지막 분기. 실적 시즌 중간에도 빈 값이 나오지 않게 여기에 맞춘다
    c = cloud.set_index("ticker")
    behind = [n for t, n in (("AMZN", "AWS"), ("GOOGL", "Google Cloud")) if pd.Period(c.loc[t, "quarter_end"], freq="Q") < base]
    if behind:
        st.warning(f"{', '.join(behind)} 실적이 {base.year}년 {base.quarter}분기까지 들어오지 않았습니다. 수요 판단이 늦을 수 있습니다.")
    st.markdown(ui.key_table(["지표", "지금", "비교", "상태", "뜻"], [(a, b, x, badge(s, status.KIND[s]), m) for a, b, x, s, m in keys.rows(load("results/ai_history.parquet"), fl)]), unsafe_allow_html=True)
    w = cash.tail(16)
    x = [f"{p.year}Q{p.quarter}" for p in w.index]
    fig = go.Figure()
    fig.add_bar(x=x, y=w.fcf, name="잉여현금흐름", marker_color=["#e5484d" if v < 0 else "#94a3b8" for v in w.fcf])
    fig.add_scatter(x=x, y=w.ocf, name="영업현금흐름(번 돈)", mode="lines+markers", line=dict(color="#22a55a", width=2.4))
    fig.add_scatter(x=x, y=w.capex, name="CAPEX(투자)", mode="lines+markers", line=dict(color="#f97316", width=2.4))
    plot(fig, 300, key="core_ai")
    ui.note("차트 단위는 억 달러, 빅테크 4사(MSFT·GOOGL·AMZN·META) 분기 합입니다. 회사 전체 재무(SEC 공시)라 AI에만 쓴 금액이 아닙니다. 결론 문장의 수요 판단에는 클라우드 외에 NVIDIA 매출도 씁니다. 적자 분기 수는 네 회사 자료가 모두 있는 2016년 4분기부터 셌고 2017년 2분기는 자료가 비어 있습니다. "
            "현금 기간은 현금 ÷ (12개월 CAPEX − 영업현금흐름)이며 미사용 한도와 만기는 반영하지 않았습니다. 6사는 Oracle·CoreWeave·IREN·Applied Digital·TeraWulf·Cipher입니다. "
            "Oracle 가산금리 추정은 발행 수익률 − 같은 만기 국채 금리입니다. 개선·악화는 1년 전과 비교한 것이고, 상태는 지금을 설명하는 값이며, 주가 하락 시점을 미리 알려 준다는 근거는 과거 점검에서 확인되지 않았습니다.")
except Exception as e:
    st.caption(f"AI 수익성 요약을 만들지 못했습니다: {type(e).__name__}")

# ── 3. 다음 확인 ────────────────────────────────────────────────────────────
st.markdown("### 3. 결론을 바꿀 다음 일정")
st.markdown(ui.key_table(["시점", "사건", "볼 것"], events.upcoming(("macro", "ai"), n=3).values.tolist()), unsafe_allow_html=True)
