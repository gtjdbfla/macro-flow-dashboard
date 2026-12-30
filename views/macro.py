"""매크로 상세: 매크로 판정 카드·시장 스트레스·코스피(risk_view), 연준 방향 근거표와 사이클, 근거별 상세(접힘).
핵심 현황의 매크로 결론을 받쳐 주는 근거 페이지다."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import risk_view
import ui
from scoring import inflation_detail, taylor
from src.ai import audit_grades, status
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


def _yoy(sid):
    d = load_parquet_dir(f"fredv_{sid}.parquet")
    if d is None:
        return pd.DataFrame()
    v = d.sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index().asfreq("MS")
    return pd.DataFrame({"yoy": v.pct_change(12, fill_method=None) * 100, "mom": v.pct_change(1, fill_method=None) * 100}).dropna()

from scoring import fed_summary
try:
    _fr = fed_summary.rows()
    _cn = fed_summary.counts(_fr)
    st.markdown("#### 연준 방향 한눈에 — 근거별로 어디를 가리키나")
    st.markdown(f"인상·동결 쪽 **{_cn[fed_summary.INC] + _cn[fed_summary.HOLD]}개**, 인하 쪽 **{_cn[fed_summary.CUT]}개**, 그 밖(중립·엇갈림·위치) {_cn['그 밖']}개. 합산 점수는 만들지 않았습니다.")
    _dk = {fed_summary.INC: "bad", fed_summary.HOLD: "warn", fed_summary.CUT: "good", "인하 압박": "good"}
    st.markdown(ui.key_table(["근거", "지금", "가리키는 방향", "믿을 만한가"],
                             [(r_["근거"], r_["지금"], ui.badge(r_["가리키는 방향"], _dk.get(r_["가리키는 방향"], "mid")), r_["믿을 만한가"]) for r_ in _fr]), unsafe_allow_html=True)
    ui.note("같은 숫자를 근거별 한 줄로 모았습니다. 방향 판정 규칙은 화면에 올리기 전에 docs/AI_PROFITABILITY.md(2026-12-26)에 정했고, 오른쪽 열에 각 근거가 과거에 얼마나 믿을 만했는지(독립 표본 수, 예측 못한 부분)를 적었습니다. "
            "세부 내용은 아래 섹션(사이클, 점도표, 테일러 규칙, 물가 세부)에 있습니다. 인상 쪽 근거가 여러 개 모여 있어도 연준이 언제 어떻게 움직일지를 맞히는 것은 아닙니다.")
except Exception as e:
    st.caption(f"연준 방향 근거표를 만들지 못했습니다: {type(e).__name__}")

st.markdown("#### 연준 사이클 — 1989년 이후 인상·인하 국면")
from scoring import policy_cycle
_rate = policy_cycle.policy_rate()
_cy = policy_cycle.cycles(_rate)
_rr = policy_cycle.real_rate()
_pc = policy_cycle.summary()
if _pc:
    _kind = {"긴축 진행": "bad", "고점 동결(긴축 유지)": "warn", "완화 진행": "good", "저점 동결(완화 유지)": "mid"}.get(_pc["phase"], "mid")
    _word = "인상" if _pc["dir"] > 0 else "인하"
    _lines = [f"**지금**: 정책금리 상단 {_pc['rate']:.2f}%. {_pc['first']:%Y-%m-%d}부터 {_word} {_pc['n']}회({_pc['bp']:+d}bp), 마지막 {_word} {_pc['last']:%Y-%m-%d}."]
    lo, md, hi = _pc["past_months"]
    _lines.append(f"**과거 {_word} 사이클 {_pc['past_n']}번(1989년 이후)**: 기간 {lo:.0f}~{hi:.0f}개월(중앙 {md:.0f}), 횟수 {_pc['past_moves'][0]}~{_pc['past_moves'][2]}회(중앙 {_pc['past_moves'][1]}), "
                  f"폭 {_pc['past_bp'][0]}~{_pc['past_bp'][2]}bp(중앙 {_pc['past_bp'][1]}). 이번은 {_pc['months_in_cycle']:.0f}개월, {_pc['n']}회, {abs(_pc['bp'])}bp.")
    if "real" in _pc:
        ends = _pc.get("real_at_end", [])
        _lines.append(f"**실질 정책금리**(현재 상단 − 근원 PCE 전년비 {_pc['real_asof']:%Y-%m}분): {_pc['real']:+.2f}%p(1990년 이후 {_pc['real_pct'] * 100:.0f}백분위)"
                      + (f". 과거 {_word} 사이클이 끝날 때 {min(ends):+.1f}~{max(ends):+.1f}%p, 최근 두 번은 {ends[-2]:+.1f}·{ends[-1]:+.1f}%p." if len(ends) >= 2 else "."))
    if "if_last" in _pc and _pc["dir"] > 0:
        h, d_ = _pc["hold"], _pc["if_last"]
        _lines.append(f"**언제 풀리나(참고)**: {_pc['last']:%Y-%m} 인상이 마지막이라면, 과거 마지막 인상 뒤 첫 인하까지 {h[0]:.0f}~{h[2]:.0f}개월(중앙 {h[1]:.0f}) → "
                      f"{d_[0]:%Y-%m}~{d_[2]:%Y-%m}(중앙 {d_[1]:%Y-%m}). 인상이 더 이어지면 그만큼 늦어집니다.")
    elif "if_last" in _pc:
        h, d_ = _pc["hold"], _pc["if_last"]
        _lines.append(f"**다음 인상까지(참고)**: 과거 마지막 인하 뒤 첫 인상까지 {h[0]:.0f}~{h[2]:.0f}개월(중앙 {h[1]:.0f}) → {d_[0]:%Y-%m}~{d_[2]:%Y-%m}.")
    if "bs_13w" in _pc:
        _lines.append(f"**연준 자산**: 13주 {_pc['bs_13w']:+.1%} " + ("(축소 중)" if _pc["bs_13w"] < -0.005 else ("(확대 중)" if _pc["bs_13w"] > 0.005 else "(거의 그대로)")) + ".")
    st.markdown("<br>".join("· " + x for x in _lines), unsafe_allow_html=True)
if len(_cy):
    fig = go.Figure()
    for _, c in _cy.iterrows():
        x1 = c["next_first"] if pd.notna(c["next_first"]) else _rate.index[-1]
        fig.add_vrect(x0=c["first"], x1=c["last"] if c["last"] > c["first"] else c["first"] + pd.Timedelta(days=20),
                      fillcolor="rgba(229,72,77,0.15)" if c["dir"] > 0 else "rgba(34,165,90,0.15)", line_width=0)
    r_ = _rate.loc["1989-06":]
    fig.add_scatter(x=r_.index, y=r_.values, name="정책금리(상단)", mode="lines", line=dict(shape="hv", width=2.4, color="#334155"))
    t2 = _fred("DGS2").loc["1989-06":]
    fig.add_scatter(x=t2.index, y=t2.values, name="2년물", mode="lines", line=dict(width=1.2, color="#5b8def"))
    if len(_rr):
        fig.add_scatter(x=_rr.index, y=_rr.core_pce, name="근원 PCE 전년비", mode="lines", line=dict(width=1.2, color="#e08a1e", dash="dot"))
    plot(fig, 320, key="macro_policy_cycle")
    tb = _cy.assign(방향=_cy.dir.map({1: "인상", -1: "인하"}), 시작=_cy["first"].dt.strftime("%Y-%m"), 끝=_cy["last"].dt.strftime("%Y-%m"),
                    다음_반대방향=_cy["next_first"].dt.strftime("%Y-%m").fillna("—"))
    tb = tb.rename(columns={"n": "횟수", "bp": "폭(bp)", "start_rate": "시작 금리", "end_rate": "끝 금리", "months": "기간(개월)", "hold_months": "끝→반대 방향(개월)"})
    st.dataframe(tb[["방향", "시작", "끝", "횟수", "폭(bp)", "시작 금리", "끝 금리", "기간(개월)", "다음_반대방향", "끝→반대 방향(개월)"]].iloc[::-1], hide_index=True, width="stretch")
    ui.note("빨간 띠는 인상 기간, 초록 띠는 인하 기간입니다. 같은 방향의 연속된 변경을 한 사이클로 묶었습니다(2008년까지 목표금리, 이후 목표 범위 상단). "
            "'끝→반대 방향'은 사이클의 마지막 변경 뒤 반대 방향 첫 변경까지 걸린 기간으로, 핵심 현황의 '언제 풀리나' 참고 범위가 여기서 나옵니다. 1997년 인상은 1회뿐인 짧은 사이클입니다.")

from scoring import fed_dots
from src.ai import fedpath
_fd = fed_dots.summary()

with st.expander("연준 점도표 — 연준이 직접 말하는 경로"):
    if _fd:
        up_, yrs_ = _fd["upper"], _fd["years"]
        fig = go.Figure()
        r_ = _rate.loc["2023-06":]
        fig.add_scatter(x=r_.index, y=r_.values, name="정책금리(상단)", mode="lines", line=dict(shape="hv", width=2.6, color="#334155"))
        t2_ = _fred("DGS2").loc["2023-06":]
        fig.add_scatter(x=t2_.index, y=t2_.values, name="2년물(시장)", mode="lines", line=dict(width=1.3, color="#5b8def"))
        fig.add_scatter(x=[pd.Timestamp(f"{y}-12-31") for y in yrs_], y=[up_[y] for y in yrs_], name="점도표(상단 기준)", mode="lines+markers", line=dict(dash="dot", color="#e5484d"), marker=dict(size=8))
        if not pd.isna(_fd["lr_upper"]):
            fig.add_hline(y=_fd["lr_upper"], line_dash="dash", line_color="#8a99a3", annotation_text=f"장기 중립 {_fd['lr_upper']:.2f}%", annotation_position="bottom right")
        plot(fig, 300, key="macro_dots")
        tb_ = _fd["table"].copy()
        tb_.index = [f"{d:%Y-%m-%d}" for d in tb_.index]
        keep = [c for c in sorted((x for x in tb_.columns if x != "장기")) + ["장기"] if c == "장기" or (isinstance(c, int) and c >= 2026)]
        tb_ = tb_[keep].loc[[i for i in tb_.index if i >= "2026-01-01"]].rename(columns=lambda c: f"{c} 말" if isinstance(c, int) else "장기 중립")
        st.dataframe(tb_.round(2).reset_index().rename(columns={"index": "FOMC 회의"}), hide_index=True, width="stretch")
        msg = (f"점도표(상단 기준 +0.125%p 보정)는 **{_fd['peak_year']}년 말 {_fd['peak']:.2f}%에서 정점**, "
               + (f"**{_fd['cut_year']}년부터 인하**" if _fd["cut_year"] else "인하 시점은 아직 점도표에 없음") + f"입니다. 장기 중립금리는 {_fd['lr_prev']:.1f}% → {_fd['last']['장기']:.1f}%입니다(중간값, 직전 회의 → 이번). ")
        if "market_2y" in _fd:
            msg += f"시장 2년물은 {_fd['market_2y']:.2f}%로 점도표 {_fd['avg_years'][0]}·{_fd['avg_years'][1]}년 말 평균 {_fd['dots_avg_2y']:.2f}%보다 {_fd['market_2y'] - _fd['dots_avg_2y']:+.2f}%p 차이입니다."
        st.markdown(msg)
        ui.note("점도표는 위원 19명이 각자 예상하는 연말 정책금리의 중앙값(목표 범위의 중간값)이고 회의마다 크게 바뀔 수 있습니다. "
                "연준 스스로의 예상일 뿐 약속이 아니며, 과거에도 점도표는 경제 흐름에 따라 자주 틀렸습니다. 2년물은 기간프리미엄이 섞여 있어 점도표 평균과 정확히 같을 필요는 없습니다. 표는 발표된 중간값 그대로입니다.")

with st.expander("시장이 반영한 경로 — 2년물과 정책금리의 차이"):
    _mg = fedpath.market_gap()
    if _mg:
        gap, gi, two_now, up_now = _mg
        st.markdown(f"정책금리 상단 **{up_now:.2f}%**, 2년물 **{two_now:.2f}%** → 차이 **{gap:+.2f}%p**. "
                    + ("2년물이 정책금리보다 높아 시장은 앞으로 **추가 인상 또는 장기 동결**을 가격에 반영하고 있습니다." if gap > 0.15
                       else ("2년물이 정책금리보다 낮아 시장은 **인하**를 가격에 반영하고 있습니다." if gap < -0.15 else "시장은 정책금리가 **거의 그대로**일 것으로 반영하고 있습니다.")))
        mt = pd.DataFrame([{"": "◀ 지금" if i == gi else "", "2년물 − 정책금리": r[2], "일수": r[3], "독립 덩어리": r[4], "6개월 안 인하%": r[5], "변화 없음%": r[6], "인상%": r[7]}
                           for i, r in enumerate(fedpath.MARKET_TABLE)])
        st.dataframe(mt, hide_index=True, width="stretch")
        ui.note("과거(1999~2026)에 이 차이가 각 구간이었을 때, 이후 6개월 안에 정책금리가 0.2%p 이상 오르거나 내린 비율입니다. 시장이 반영한 방향은 대체로 맞았지만 "
                "시점과 폭을 맞힌 것은 아니고, 독립 덩어리가 5~14개뿐입니다. 지금 값이 구간 경계에 가까우면 이웃 구간과 함께 봐야 합니다. 구간별 표는 2026-12-16 검정의 고정값입니다. "
                "정확한 FOMC 회의별 확률은 선물시장(CME FedWatch)에서 보며 이 대시보드는 수집하지 않습니다.")

_fed = (load("results/ai_guide.json") or {}).get("snapshot", {}).get("fed")
if _fed:
    fc = fedpath.counts(_fed)
    with st.expander(f"방향 조건 — 인하 쪽 {fc['인하']['met']}/{fc['인하']['total']} · 인상·동결 쪽 {fc['인상·동결']['met']}/{fc['인상·동결']['total']} 충족 (검정 결과: 인하 쪽 예측력 없음)"):
        fc1, fc2 = st.columns(2, gap="large")
        for col, side, head in ((fc1, "인하", "**인하 쪽 조건 — 참고, 과거 인하 예측력 없음**"), (fc2, "인상·동결", "**인상·동결 쪽 조건 — 단서, 독립 표본 2~4개**")):
            with col:
                st.markdown(head)
                st.dataframe(pd.DataFrame([{"": "✅" if c["met"] else ("–" if c["met"] is None else "·"), "조건": c["text"], "지금": c["now"], "기준": c["rule"]}
                                           for c in _fed if c["side"] == side]), hide_index=True, width="stretch")
        st.caption("인하 신호가 켜졌을 때 6개월 안 인하 비율은 23%로 꺼졌을 때(27%)와 같거나 낮았습니다. 인상 쪽은 켜졌을 때 91%가 인상으로 이어졌지만 새 인상 사이클을 미리 켠 사례는 2022·2026 두 번뿐입니다. "
                   "조건 계산은 매일 장부에 기록해 앞으로의 표본 밖 검증에 씁니다(docs/AI_PROFITABILITY.md 2026-12-16).")

with st.expander("테일러 규칙 — 물가와 고용 기준으로 금리는 얼마여야 하나"):
    _tt = taylor.table()
    _ti = taylor.inputs()
    if len(_tt):
        st.dataframe(_tt.round(2), hide_index=True, width="stretch")
        core_ = _tt[_tt["물가 지표"].str.startswith("근원")]
        trim_ = _tt[_tt["물가 지표"].str.startswith("절사")]
        st.markdown(f"근원 PCE({_ti['pi_core']:.2f}%) 기준 규칙 금리는 **{core_['규칙 금리(%)'].min():.1f}~{core_['규칙 금리(%)'].max():.1f}%**로 실제(중간값 {_ti['actual_mid']:.2f}%)보다 **{core_['격차(%p)'].min():+.1f}~{core_['격차(%p)'].max():+.1f}%p** 차이입니다"
                    f"(실업률 {_ti['u']:.1f}%, 자연실업률 {_ti['ustar']:.2f}%). 절사평균 PCE({_ti['pi_trim']:.2f}%)로 바꾸면 {trim_['규칙 금리(%)'].min():.1f}~{trim_['규칙 금리(%)'].max():.1f}%로 격차가 {trim_['격차(%p)'].min():+.1f}~{trim_['격차(%p)'].max():+.1f}%p입니다. "
                    "**규칙이 '더 올려야 한다'고 하는지는 어떤 물가를 쓰느냐에 달려 있습니다.**")
        bt_ = taylor.BACKTEST["hike_gap1"]
        st.markdown(f"과거(2000-08~2026) 규칙(근원 PCE, r*=1.0)이 실제보다 +1%p 이상 높았던 날({bt_['on_pct']}%, 독립 {bt_['blocks']}번) 뒤 6개월 안에 **인상 {bt_['hike_on']}%**(그 외 {bt_['hike_off']}%, 배율 {bt_['lift']:.1f}), +2%p 이상이면 {bt_['hike_on_gap2']}%였습니다. "
                    f"반대로 규칙이 실제보다 1%p 낮았을 때는 인상 {taylor.BACKTEST['easy_gap-1']['hike_on']}%(그 외 {taylor.BACKTEST['easy_gap-1']['hike_off']}%)였지만 인하 확률은 {taylor.BACKTEST['easy_gap-1']['cut_on']}%로 평소(25%)와 비슷해 **인상 쪽 방향만 맞았고 인하는 예측하지 못했습니다.**")
        th_ = taylor.history()
        fig = go.Figure()
        fig.add_scatter(x=th_.index, y=th_.actual, name="실제(중간값)", mode="lines", line=dict(shape="hv", width=2.4, color="#334155"))
        fig.add_scatter(x=th_.index, y=th_.taylor, name="테일러 규칙(r*=1.0)", mode="lines", line=dict(color="#e5484d"))
        fig.add_scatter(x=th_.index, y=th_.balanced, name="균형 접근", mode="lines", line=dict(color="#e08a1e", dash="dot"))
        plot(fig, 290, key="macro_taylor")
        ui.note("규칙 금리 = r* + π + 0.5(π − 2) − w(실업률 − 자연실업률), w=1(테일러), 2(균형 접근). π는 근원 PCE 전년비 또는 절사평균 PCE, 자연실업률은 CBO. r*는 가정값(1.0%, 장기 점도표 − 2)입니다. 차트는 최신 개정치로 계산해 발표 당시 값과 조금 다릅니다. "
                "과거 점검의 독립 사건은 5번뿐이고 2010년대 제로금리 시기가 많이 섞여 있어(그때는 규칙이 올리라고 했지만 연준은 몇 년 늦게 올렸습니다) 시점을 맞힌 것은 아닙니다. 2000~2009년에는 켜진 날이 101일뿐이고 인상이 없었습니다. 물가와 실업률은 발표 당시 값이지만 자연실업률은 2011년 전의 당시 값이 없어 나중에 추정한 값을 썼습니다. 규칙은 연준이 따르는 공식이 아니라 하나의 기준선입니다.")

with st.expander("물가 — CPI·PPI, 주거·서비스·상품"):
    PR = (("근원 CPI", "CPILFESL"), ("CPI 전체", "CPIAUCSL"), ("근원 PCE", "PCEPILFE"), ("근원 PPI(식품·에너지 제외)", "PPIFES"), ("PPI 전체", "PPIFIS"))
    pr = {n: _yoy(sid) for n, sid in PR}
    rows = [{"지표": n, "기준월": f"{d.index[-1]:%Y-%m}", "전월비%": round(d.mom.iloc[-1], 2), "전년비%": round(d.yoy.iloc[-1], 2),
             "3개월 전 전년비%": round(d.yoy.iloc[-4], 2), "방향": "▲" if d.yoy.iloc[-1] > d.yoy.iloc[-4] else "▼"} for n, d in pr.items() if len(d) > 4]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        pc1, pc2 = st.columns(2, gap="large")
        since_p = pd.Timestamp.now() - pd.DateOffset(years=3)
        with pc1:
            st.markdown("**전년비** (%)")
            fig = go.Figure()
            for n, d in pr.items():
                if n in ("근원 CPI", "근원 PPI(식품·에너지 제외)", "PPI 전체", "근원 PCE") and len(d):
                    fig.add_scatter(x=d.loc[since_p:].index, y=d.loc[since_p:].yoy, name=n, mode="lines")
            plot(fig, 280, key="macro_infl_yoy")
        with pc2:
            st.markdown("**전월비** (%, 월 변화율)")
            fig = go.Figure()
            for n in ("근원 CPI", "근원 PPI(식품·에너지 제외)"):
                d = pr.get(n)
                if d is not None and len(d):
                    fig.add_scatter(x=d.loc[since_p:].index, y=d.loc[since_p:].mom, name=n, mode="lines")
            plot(fig, 280, key="macro_infl_mom")
        ui.note("PPI는 기업이 받는 가격(도매)이라 소비자 물가(CPI·PCE)보다 먼저 움직이는 경향이 있다고 알려져 있지만, 이 대시보드에서 선행성을 검증하지는 않았습니다. "
                "PPI는 발표 당시 값(수정 전)으로 계산했고, 연준이 목표로 보는 물가는 근원 PCE입니다. 개별 월 값은 변동이 커서 3개월 방향과 함께 봐야 합니다.")
    st.markdown("#### 물가는 어디서 오르나 — 주거·서비스·상품")
    _idt = inflation_detail.table()
    if len(_idt):
        st.dataframe(_idt.round(2), hide_index=True, width="stretch")
        _sh = _idt.set_index("항목")
        if {"주거(shelter)", "서비스(주거 제외)", "근원 상품"} <= set(_sh.index):
            st.markdown(f"3개월 연율로 **주거 {_sh.loc['주거(shelter)', '3개월 연율%']:.1f}%, 서비스(주거 제외) {_sh.loc['서비스(주거 제외)', '3개월 연율%']:.1f}%, 근원 상품 {_sh.loc['근원 상품', '3개월 연율%']:.1f}%**입니다. "
                        f"6개월 연율(주거 {_sh.loc['주거(shelter)', '6개월 연율%']:.1f}%, 서비스 {_sh.loc['서비스(주거 제외)', '6개월 연율%']:.1f}%, 상품 {_sh.loc['근원 상품', '6개월 연율%']:.1f}%)와 비교하면 최근 3개월은 **" + ", ".join(f"{n_} {status.moved(_sh.loc[k_, '3개월 연율%'] - _sh.loc[k_, '6개월 연율%'], '빨라짐', '느려짐', '비슷함', 0.3)}" for n_, k_ in (("주거", "주거(shelter)"), ("서비스", "서비스(주거 제외)"), ("상품", "근원 상품"))) + "**입니다.")
        fig = go.Figure()
        for nm_, sid_ in (("주거", "CUSR0000SAH1"), ("서비스(주거 제외)", "CUSR0000SASL2RS"), ("근원 상품", "CUSR0000SACL1E"), ("근원 CPI", "CPILFESL")):
            h_ = inflation_detail.ann_history(sid_)
            fig.add_scatter(x=h_.index, y=h_.values, name=nm_, mode="lines")
        plot(fig, 280, key="macro_infl_detail")
        ui.note("구성 지수의 3개월 연율 = (최근 지수 ÷ 3개월 전)^4 − 1. 중앙값·절사평균 CPI는 클리블랜드 연은이 개별 품목의 극단값을 덜어낸 전월비 연율의 3·6·12개월 평균입니다(월별 변동이 큽니다). 절사평균 PCE는 댈러스 연은 12개월 값입니다. "
                "서비스가 상품보다 높으면 임금·주거 같은 끈적한 부분이, 상품이 높으면 관세·공급 쪽이 물가를 이끌 가능성이 큽니다. 이 표만으로 원인을 확정할 수는 없습니다. 발표 당시 값 기준이 아니라 현재 개정치입니다.")

with st.expander("10년물 — 기대 경로와 기간프리미엄"):
    _dc = fed_dots.decompose_10y()
    if len(_dc):
        d3 = _dc.loc["2024-01":]
        c1_, c2_ = st.columns(2, gap="large")
        with c1_:
            st.markdown("**10년물 = 기대 단기금리 경로 + 기간프리미엄(ACM)**")
            fig = go.Figure()
            fig.add_scatter(x=d3.index, y=d3.expected_path, name="기대 경로", stackgroup="a", line=dict(width=0.5, color="#5b8def"))
            fig.add_scatter(x=d3.index, y=d3.tp, name="기간프리미엄", stackgroup="a", line=dict(width=0.5, color="#e08a1e"))
            plot(fig, 270, key="macro_y10_a")
        with c2_:
            st.markdown("**10년물 ≈ 실질금리 + 기대인플레(손익분기)**")
            fig = go.Figure()
            d4 = d3.dropna(subset=["real", "be"])
            fig.add_scatter(x=d4.index, y=d4.real, name="실질금리", stackgroup="b", line=dict(width=0.5, color="#22a55a"))
            fig.add_scatter(x=d4.index, y=d4.be, name="기대인플레(10년)", stackgroup="b", line=dict(width=0.5, color="#e5484d"))
            plot(fig, 270, key="macro_y10_b")
        base = _dc.loc["2025-06-01":"2025-06-30"].mean()
        now = _dc.iloc[-1]
        chg = pd.DataFrame([{"항목": k, "2025-06 평균": base[c], f"지금({_dc.index[-1]:%m-%d})": now[c], "변화(%p)": now[c] - base[c]} for k, c in
                            (("10년물", "y10"), ("기대 단기금리 경로", "expected_path"), ("기간프리미엄", "tp"), ("실질금리", "real"), ("기대인플레(10년)", "be"), ("5년 후 5년 기대인플레", "f55")) if c in now and not pd.isna(now[c])]).round(2)
        st.dataframe(chg, hide_index=True, width="stretch")
        tp_pct = float((_dc.tp.loc["2023":] <= now.tp).mean() * 100)
        st.markdown(f"2025년 6월 이후 10년물은 {now.y10 - base.y10:+.2f}%p {status.moved(now.y10 - base.y10)}고, 그중 **기간프리미엄이 {now.tp - base.tp:+.2f}%p**, 기대 경로가 {now.expected_path - base.expected_path:+.2f}%p입니다. "
                    f"**실질금리는 {now.real - base.real:+.2f}%p, 기대인플레는 {now.be - base.be:+.2f}%p** 움직였습니다. 기간프리미엄 {now.tp:.2f}%는 2023년 이후 {tp_pct:.0f}백분위입니다.")
        ui.note("기간프리미엄은 뉴욕 연은 ACM 모형 추정이고 모형에 따라 값이 다릅니다. '기대 경로'는 10년물 − 기간프리미엄이라 시장 참여자의 실제 예상이 아니라 모형 값입니다. 국채 수익률은 FRED(하루 이틀 지연, ACM은 약 1주 지연)입니다. "
                "실질금리와 기대인플레는 TIPS 기준이고 서로 독립적이지 않습니다. 이 분해가 10년물의 방향을 미리 알려 준다는 근거는 없고, 지금 5%의 성격을 보는 용도입니다.")

with st.expander("돈줄 — 은행 대출 태도와 금융 스트레스"):
    _sl = {nm_: _fv.sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()
           for nm_, sid_ in (("대기업 C&I 순긴축%", "DRTSCILM"), ("중소기업 C&I 순긴축%", "DRTSCIS"), ("대기업 C&I 대출 수요%", "DRSDCILM"))
           if (_fv := load_parquet_dir(f"fredv_{sid_}.parquet")) is not None}
    if _sl:
        sc1_, sc2_ = st.columns(2, gap="large")
        with sc1_:
            st.markdown("**은행 대출 태도·수요**(양수 = 긴축·수요 증가한 은행이 더 많음)")
            fig = go.Figure()
            for nm_, s_ in _sl.items():
                fig.add_scatter(x=s_.loc["2000":].index, y=s_.loc["2000":].values, name=nm_, mode="lines")
            plot(fig, 270, key="macro_sloos")
        with sc2_:
            st.markdown("**세인트루이스 연은 금융스트레스**(0 = 평균)")
            fs_ = _fred("STLFSI4").loc["2000":]
            fig = go.Figure(go.Scatter(x=fs_.index, y=fs_.values, mode="lines", line=dict(color="#e5484d")))
            plot(fig, 270, legend=False, key="macro_fsi")
        last_ = {k: float(v.iloc[-1]) for k, v in _sl.items()}
        st.markdown(f"최신({max(v.index[-1] for v in _sl.values()):%Y-%m} 조사): 대기업 순긴축 **{last_.get('대기업 C&I 순긴축%', float('nan')):.1f}%**, 중소기업 {last_.get('중소기업 C&I 순긴축%', float('nan')):.1f}%, 대기업 대출 수요 {last_.get('대기업 C&I 대출 수요%', float('nan')):+.1f}%. "
                    f"금융스트레스 {_fred('STLFSI4').iloc[-1]:+.2f}(0보다 낮으면 평균보다 편안). " + ("은행이 돈줄을 조이는 신호가 있습니다(순긴축 20% 이상)." if last_.get('대기업 C&I 순긴축%', 0) >= 20 else "은행이 돈줄을 조이는 신호(순긴축 20% 이상)는 없습니다."))
        ui.note("SLOOS는 연준이 분기마다 은행 대출 담당자에게 묻는 조사입니다(순긴축 = 조이는 은행 비율 − 푸는 은행 비율). 과거 점검(2026-12-26): 순긴축 20% 이상은 닷컴·금융위기 때(1999~2009) QQQ −10% 하락 확률을 2.3배로 높였지만 2010년 이후에는 켜진 적이 없거나 효과가 없어 **구분력 '없음'**(독립 4번뿐), "
                "금융스트레스 0 초과도 2.1배였지만 2010년 이후 구간에서는 0.7배라 '없음'입니다. 두 지표 모두 큰 위기 때만 켜지는 지표로 보는 편이 맞습니다.")

with st.expander("금리·신용 3년 추이"):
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

with st.expander("지표 구분력 점검표 전체 (2026-12-17)"):
    at = pd.DataFrame([{"등급": a[8], "지표": a[0], "켜진 날%": a[1], "독립 덩어리": a[2], "켜졌을 때 −10%↓ %": a[3], "꺼졌을 때 %": a[4], "배율": a[5],
                        "구간별 배율(1999~2009/2010~2019/2020~)": a[6], "이후 6개월 QQQ 수익률 켜짐/꺼짐 %": a[7]} for a in audit_grades.AUDIT.values()])
    st.dataframe(at, hide_index=True, width="stretch")
    ui.note("신호가 켜진 날 뒤 63거래일 안에 QQQ가 −10% 이하로 빠진 비율(전체 평균 23.9%)을 꺼진 날과 비교했습니다. 검증됨은 배율 1.3 이상·세 구간 모두 1.2 이상·독립 덩어리 8 이상, 단서는 배율 1.3 이상이고 두 구간 이상에서 1 초과입니다. "
            "200일선 이탈과 ETF 호흡은 이미 내려온 뒤 켜지는 지표라 하락을 미리 알린 것이 아닙니다. 실업률·삼의 법칙·청구는 2020년 이후 반대였고(코로나가 빠르게 회복), VIX는 높을 때 이후 6개월 수익률이 오히려 높았습니다. "
            "하이일드는 FRED가 3년치만 줘서 검정하지 못했습니다. 같은 과거로 기준을 보고 검정했으므로 표본 밖 검증이 아닙니다.")
