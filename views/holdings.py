"""보유 종목: 주가 위치, 개별 일정, 업종 비교, 메모리 현물가, 포트폴리오 위험. 매크로·AI 수익성 분석과 분리한다."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.ai import events, holdings, memory, portfolio
from ui import load, load_parquet_dir, plot

ew = load("results/ai_early_warning.json") or {}
hf = load("results/ai_holdings_fundamentals.parquet")
hp = load("results/ai_holdings_prices.parquet")
# 보유 종목이 어느 연결 고리에 묶여 있나(표시용 설명)
EXPOSURE = {"NVDA": "네오클라우드 조달 → 매출 인식 시점, 수요의 질(F16)", "000660.KS": "메모리 가격(현물·계약), NVIDIA·빅테크 CAPEX",
            "0173Y0.KS": "빅테크 CAPEX(데이터센터 네트워크)", "AIPO": "데이터센터 건설 속도·전력", "BE": "데이터센터 건설 속도·현장 전력",
            "FRMI": "개별 사건(착공 통지·임차인·자금 조달)"}

st.title("보유 종목")


def _fred(sid):
    d = load_parquet_dir(f"fred_{sid}.parquet")
    return d["value"].dropna().sort_index() if d is not None else pd.Series(dtype=float)


if hp is not None:
    trend = {t["ticker"]: t["state"] for t in ew.get("trend", [])}
    h = hp[hp.owned]
    pt = pd.DataFrame({"종목": h.name, "고점 대비%": (h.dd_52w * 100).round(1), "1개월%": (h.ret_1m * 100).round(1),
                       "200일선 추세": h.ticker.map(trend).fillna("-"), "묶여 있는 연결 고리": h.ticker.map(EXPOSURE).fillna("")})
    st.dataframe(pt.sort_values("고점 대비%"), hide_index=True, width="stretch")
    st.caption(f"기준일 {pd.to_datetime(hp.last_date).max():%Y-%m-%d}, 수정주가 종가. 같은 AI 투자 사슬에 묶여 있어 같은 신호에 영향을 받지만, 종목끼리의 상관은 아래처럼 중간 수준입니다. "
               "일반 정보이며 투자 조언이 아닙니다.")

_ev = events.upcoming(("holding",))
if len(_ev):
    st.markdown("#### 개별 일정")
    st.dataframe(_ev, hide_index=True, width="stretch")
with st.expander("Fermi — 확인된 사실 (10-Q 2026-09-30)"):
    fm = pd.DataFrame(holdings.FERMI_FACTS, columns=["기준", "항목", "내용"])
    st.dataframe(fm, hide_index=True, width="stretch")
    st.markdown(f"[Fermi 10-Q 원문]({holdings.FERMI_10Q})")
    st.caption("다른 보유 종목과 달리 매출이 없는 개발 단계 회사입니다. 업종 신호보다 임차인 계약, 자금 조달, 토지 임대 착공 통지 기한 같은 개별 사건이 중요합니다.")

if hp is not None:
    @st.cache_data(show_spinner=False, ttl=3600)
    def _port_returns(_stamp):
        return portfolio.krw_returns(lambda t: load_parquet_dir(f"px_{t}.parquet"))

    with st.expander("포트폴리오 위험 — 비중을 넣어 보세요(입력값은 저장되지 않습니다)"):
        try:
            R = _port_returns(str(hp.last_date.max()) if hasattr(hp.last_date, "max") else "")
            st.caption("비중은 서로의 상대 비율만 쓰므로 합이 100이 아니어도 됩니다. 기본값은 동일 비중(예시일 뿐 보유 비중이 아닙니다).")
            wcols = st.columns(len(R.columns))
            w = pd.Series({c: wc.number_input(c, 0.0, 1000.0, 1.0 if True else 0.0, step=1.0, key=f"pw_{c}") for c, wc in zip(R.columns, wcols)})
            if w.sum() > 0:
                r = portfolio.stats(R, w)
                st.markdown(f"비중 기준 **연 변동성 {r['vol']:.0%}** (종목 평균 {r['avg_vol']:.0%}, 분산 효과 {(r['avg_vol'] - r['vol']) * 100:.0f}%p) · "
                            f"**최대 낙폭 {r['maxdd']:.0%}** · 최악 5% 날 평균 **{r['worst_day']:.1%}**(하루, {r['worst_n']}일) · "
                            f"실질 독립 베팅 약 **{r['effective_bets']:.1f}개**(6종목 중) · 가장 큰 공통 요인이 변동의 {r['pc1']:.0%} 설명")
                rs = pd.DataFrame({"비중%": (r["weights"] * 100).round(0), "위험 기여%": (r["risk_share"] * 100).round(0),
                                   "연 변동성%": (R.std() * np.sqrt(252) * 100).round(0), "공통 구간 최대낙폭%": [round(((1 + R[c]).cumprod() / (1 + R[c]).cumprod().cummax() - 1).min() * 100) for c in R.columns]})
                st.dataframe(rs, width="stretch")
                st.markdown("**상관계수**(원화 환산 일간 수익률)")
                st.dataframe(R.corr().round(2), width="stretch")
                hy_s = _fred("BAMLH0A0HYM2")
                if len(hy_s):
                    hy_s = hy_s[hy_s.index > hy_s.index[-1] - pd.DateOffset(years=3)]
                    st.markdown("**신용 스프레드가 움직일 때**(20거래일 수익률 평균, 지난 3년)")
                    st.dataframe(portfolio.stress_20d(lambda t: load_parquet_dir(f"px_{t}.parquet"), hy_s), hide_index=True, width="stretch")
                st.caption(f"공통 구간 {r['span'][0]:%Y-%m-%d}~{r['span'][1]:%Y-%m-%d}({r['span'][2]}거래일, 가장 늦게 상장한 KODEX 미국AI광통신 기준)로 짧아서 최대 낙폭·최악의 날은 대략적인 값입니다. "
                           "한국 종목은 미국 장이 열리기 전에 마감해 한국–미국 같은 날 상관이 낮게 나오는 경향이 있습니다. 위험 기여는 비중×공분산 기준입니다. "
                           "신용 스프레드 표는 겹치는 구간이라 독립 사건이 3~5개뿐이고 같은 시기에 함께 움직인 관계이지 신용이 먼저 움직인다는 뜻은 아닙니다. 투자 조언이 아닙니다.")
            st.markdown("**과거 약세장에서 얼마나 빠졌나**(원화 환산, 시작→끝. 2026-12-17 점검, 고정값)")
            st.dataframe(pd.DataFrame(portfolio.STRESS_EPISODES, columns=portfolio.STRESS_COLS), hide_index=True, width="stretch")
            st.markdown("**낙폭 −40% 이상 에피소드와 회복 기간**")
            st.dataframe(pd.DataFrame(portfolio.DRAWDOWN_HISTORY, columns=["종목", "고점", "저점", "낙폭", "고점→저점(일)", "회복"]), hide_index=True, width="stretch")
            st.caption("광통신·전력 열은 보유 종목(KODEX·AIPO)의 역사가 짧아 비슷한 개별 종목 평균(LITE·COHR·CIEN / VRT·ETN·PWR)으로 대신한 것이고 실제 보유 종목이 아닙니다. Fermi는 역사가 짧아 점검하지 못했습니다. "
                       "원화 환산이라 달러 기준 숫자와 다릅니다(원화가 강해지면 미국 종목 손실이 커짐). 과거 낙폭이 앞으로의 낙폭을 정해 주지는 않습니다.")
        except Exception as e:
            st.caption(f"포트폴리오 위험을 계산하지 못했습니다: {type(e).__name__}")

if hf is not None and hp is not None:
    with st.expander("업종 비교 — 메모리 · 광통신 · 전력 인프라"):
        h1, h2 = st.columns([1.35, 1], gap="large")
        with h1:
            st.markdown("**회사별 최신 분기 실적** (SEC 공시)")
            ft = pd.DataFrame({"업종": hf.group, "회사": hf.name, "분기말": pd.to_datetime(hf.quarter_end).dt.strftime("%Y-%m-%d"),
                               "매출 전년비%": hf.yoy * 100, "가속도(%p)": hf.accel * 100, "매출총이익률%": hf.gm * 100,
                               "마진 변화(%p)": hf.gm_chg * 100, "수주잔고 전년비%": hf.rpo_yoy * 100})
            st.dataframe(ft.round(1), hide_index=True, width="stretch", height=480)
            ui.note("가속도는 매출 전년비가 1년 전보다 얼마나 빨라졌는지입니다. Micron 매출총이익률은 메모리 가격의 대용으로 SK하이닉스 실적보다 먼저 나옵니다. "
                    "수주잔고(RPO)는 공시하는 회사만 표시합니다. 회계 분기말이 서로 달라 단순 비교는 조심해야 합니다. "
                    "SK하이닉스와 한국 전력·광통신 종목은 SEC 재무가 없어 주가만 표시합니다.")
        with h2:
            st.markdown("**주가는 지금 어디에 있나** (52주 고점 대비 · 최근 수익률)")
            pt = pd.DataFrame({"보유": np.where(hp.owned, "★", ""), "종목": hp.name, "고점 대비%": hp.dd_52w * 100, "1개월%": hp.ret_1m * 100,
                               "3개월%": hp.ret_3m * 100})
            st.dataframe(pt.sort_values(["보유", "고점 대비%"], ascending=[False, True]).round(1), hide_index=True, width="stretch", height=480)
            ui.note(f"★는 직접 보유한다고 알려주신 종목입니다. 기준일 {pd.to_datetime(hp.last_date).max():%Y-%m-%d}. 수정주가 종가, 거래일 기준입니다. "
                    "실적은 좋아지는데 주가가 크게 내려 있다는 것은, 시장이 지금의 실적보다 앞으로의 투자 지속성이나 조달 위험을 보고 있을 가능성을 뜻합니다. "
                    "이유를 이 표만으로 단정할 수는 없습니다.")

dr = memory.history()
if len(dr):
    with st.expander("메모리 현물가 (DRAMeXchange, USD)"):
        ms = memory.summary(dr)
        m1, m2 = st.columns([1.35, 1], gap="large")
        with m1:
            st.dataframe(ms.assign(기준일=ms.기준일.dt.strftime("%Y-%m-%d"), 고점일=ms.고점일.dt.strftime("%Y-%m-%d")).round(2),
                         hide_index=True, width="stretch")
        with m2:
            dd = memory.daily(dr[dr.kind == "chip"])
            fig = go.Figure()
            for item, g in dd.groupby("item"):
                fig.add_scatter(x=g.day, y=g.price, name=item.replace(" (2Gx8)", ""), mode="lines")
            plot(fig, 260, key="ai_dram_spot")
        ui.note(f"현물가는 유통시장 호가라 제조사 계약가(분기 협상, 유료 자료)와 다르고 먼저·크게 움직입니다. 칩은 하루 여러 번, 모듈은 대개 주 1회 갱신되며 "
                f"표는 하루 마지막 값을 씁니다. 관측 고점은 수집 시작({memory.daily(dr).day.min():%Y-%m-%d}) 이후 값입니다. HBM 가격은 공개 자료가 없습니다. "
                "표시만 하며 판정은 하지 않습니다(현물가가 계약가·실적을 앞선다는 가설은 아직 검증하지 않았습니다).")
