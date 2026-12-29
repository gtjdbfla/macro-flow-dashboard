"""AI 수익성: 핵심 지표 6개(src/ai/keys.py)를 먼저 보이고 나머지는 '더 보기'에 둔다."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai_view
import ui
from src.ai import demand_quality
from src.ai import audit_grades, borrowers, breakeven, capex_guide, circular, dep_wall, end_demand, keys, status
from src.ai import numbers as ai_numbers
from src.ai.scenario import SCENARIOS, counts
from src.ai.end_demand import GEMINI_TOKENS as ED_TOKENS
from ui import badge, level_kind, load, load_parquet_dir, plot

meta = load("views/meta.json")
latest = load("results/ai_latest.parquet")
hist = load("results/ai_history.parquet")
cloud_latest = load("results/ai_cloud_latest.parquet")
slt = load("views/ai_safety_latest.parquet")
agg = load("results/ai_cloud_agg.parquet")
spreads = load("results/ai_credit_spreads.parquet")
issu = load("results/ai_credit_issuance.parquet")
tw = load_parquet_dir("twse_monthly.parquet")
disc = load_parquet_dir("ai_disclosures.parquet")
fobj = json.loads(open(ui.DATA_DIR / "results/ai_flags.json", encoding="utf-8").read())
fl = {f["id"]: f for f in fobj["flags"]}
B = latest[latest.ticker == "BIG4"].iloc[0]
LT = latest.set_index("ticker")

lv = {k: v["level"] for k, v in fl.items()}
QT = ai_numbers.quarterly()

st.title("AI 수익성 상세")
ui.freshness(meta)

n_tw = 0
if tw is not None and len(tw):
    m = tw[tw.ticker.isin(["2330", "2317", "2382", "6669", "3231", "2356", "2376", "2345"])].sort_values("month").groupby("ticker").tail(1)
    n_tw = int((m.yoy > 20).sum())
g10 = spreads[(spreads.ticker == "GOOGL") & (spreads.bucket == "10Y") & (spreads.currency == "USD") & (spreads.filed >= "2025-01-01")].sort_values("filed")
g10_txt = f"{g10.spread_bp.iloc[0]:.0f}→{g10.spread_bp.iloc[-1]:.0f}bp" if len(g10) >= 2 else "—"
_cash = ai_numbers.big4_cash()
_ocf12 = _cash.ocf.tail(4).sum() / _cash.ocf.iloc[-8:-4].sum() - 1
st.markdown(f"**{status.ai_headline(status.demand(lv), B.opinc_yoy, B.fcf_chg, B.capex_yoy, _ocf12, status.funding(lv))}** 빅테크 4사의 {status.fcf_text(_cash.fcf)}입니다.")
st.markdown(ui.key_table(["지표", "지금", "비교", "상태", "뜻"], [(a, b, x, badge(s, status.KIND[s]), m) for a, b, x, s, m in keys.rows(hist, fl)]), unsafe_allow_html=True)
ui.note("투자한 돈이 돌아오는지 직접 보여주는 6개만 골랐습니다. 개선·악화는 1년 전과 비교한 것입니다. 회사 전체 재무라 AI만의 숫자가 아닙니다. NVIDIA 매출과 대만 월매출은 빅테크가 쓴 돈의 반대편이라 뺐고, 나머지 지표는 아래 '더 보기'에 있습니다.")

_fp = load("views/ai_forecast.parquet")
if _fp is not None:
    _Pf = _fp.set_index("metric")
    _fc = _Pf.loc["fcf"]
    _fx = (f"지금 증가율이 이어지면 다음 12개월에 CAPEX <b>{_Pf.loc['capex'].proj/1e8:,.0f}억 달러</b>({_Pf.loc['capex'].growth*100:+.0f}%), 매출 {_Pf.loc['revenue'].proj/1e8:,.0f}억({_Pf.loc['revenue'].growth*100:+.0f}%), "
           f"영업현금흐름 {_Pf.loc['ocf'].proj/1e8:,.0f}억({_Pf.loc['ocf'].growth*100:+.0f}%), 잉여현금흐름은 {_fc.now_ttm/1e8:,.0f}억 → 약 {_fc.proj/1e8:,.0f}억 달러입니다.")
else:
    _fx = ""

# ── 과거 ────────────────────────────────────────────────────────────────────
ui.stage("과거", "투자와 수익은 어떻게 변해 왔나", "최근 12개월 기준 전년 대비")

c1, c2 = st.columns(2, gap="large")
b4l = hist[hist.ticker == "BIG4"].sort_values("period_end")
b4l = b4l[b4l.period_end >= "2018-01-01"]
with c1:
    st.markdown("**번 돈과 쓰는 돈** (Big4 12개월 합, 억 달러)")
    fig = go.Figure()
    fig.add_scatter(x=b4l.period_end, y=b4l.ocf_ttm / 1e8, name="영업현금흐름", mode="lines", line=dict(color="#22a55a", width=2.6))
    fig.add_scatter(x=b4l.period_end, y=b4l.capex_ttm / 1e8, name="CAPEX", mode="lines", line=dict(color="#f97316", width=2.6),
                    fill="tonexty", fillcolor="rgba(238,85,85,0.18)")
    plot(fig, 280)
    ui.note("두 선 사이 간격이 투자하고 남는 현금(잉여현금흐름)입니다. 간격이 좁을수록 여유가 줄고, CAPEX 선이 위로 올라가면 번 돈보다 많이 투자한다는 뜻입니다.")
with c2:
    st.markdown("**영업이익 증가액 ÷ 1년 전 CAPEX** (Big4, 회사 전체)")
    fig = go.Figure()
    _r = hist[hist.ticker == "BIG4"].dropna(subset=["opinc_per_capex"]).sort_values("period_end")
    fig.add_scatter(x=_r.period_end, y=_r.opinc_per_capex, name="이익 증가액 ÷ 이전 CAPEX", mode="lines", line=dict(color="#5b8def", width=2.6))
    fig.add_hline(y=float(_r.opinc_per_capex.quantile(1 / 3)), line_dash="dot", line_color="#ee5555", annotation_text="자기 이력 하위 1/3 (F2 경고선)", annotation_position="bottom right")
    plot(fig, 280, legend=False)
    ui.note("회사 전체 영업이익의 전년 대비 증가액을 1년 전 12개월 CAPEX로 나눈 값입니다. AI 투자로 발생한 이익을 분리할 수 없어, 점선은 이 비율의 과거 하위 3분위 경계로만 읽습니다.")

with st.expander("분기별 숫자 — CAPEX · 약정 · 현금흐름 · 매출 · 수주잔고"):
    _an = ai_numbers.annual()
    _tw = ai_numbers.taiwan_monthly(3)
    st.markdown("**연간 CAPEX**(억 달러, 달력 연도) — 빅테크 4사(MSFT·GOOGL·AMZN·META)와 빚으로 짓는 쪽(Oracle·CoreWeave)")
    st.dataframe(_an.round(0), hide_index=True, width="stretch")
    _qt = QT
    st.markdown("**분기별 숫자**(억 달러, %는 전년 대비)")
    _fmt = _qt.copy().astype(object)
    for i in _qt.index:
        _fmt.loc[i] = [("" if pd.isna(v) else (f"{v:+.0f}%" if "%" in i else f"{v:,.0f}")) for v in _qt.loc[i]]
    st.dataframe(_fmt, width="stretch")
    if len(_tw):
        st.markdown("대만 AI 서버·부품 공급망 " + str(int(_tw.n.iloc[-1])) + "사 월매출 전년 대비: " + " · ".join(f"{i:%Y-%m} {r['전년 대비 %']:+.0f}%" for i, r in _tw.iterrows()))
    ui.note("모두 회사 전체 재무(SEC 공시)라 AI에만 쓴 금액이 아닙니다. 빅테크 CAPEX에는 일반 데이터센터·물류 등이 섞입니다. 회계 분기가 다른 회사(Oracle·NVIDIA·Micron)는 분기 중간 시점이 속한 달력 분기에 넣었습니다. "
            "장부 밖 약정 줄은 회사마다 포함 범위가 달라 서로 더하거나 비교하지 마세요. '수기'는 10-Q 본문에서 옮긴 값이고 빈칸은 확인하지 못한 분기입니다(Microsoft 2026Q2는 2차 출처). "
            "수주잔고는 MSFT·GOOGL·ORCL·CRWV 합(Amazon·Meta는 공시 형식이 달라 제외). BEA는 정부 국민계정의 미국 컴퓨터·주변기기 설비투자(연율)입니다. 대만 공급망은 TWSE 월매출(Quanta·Wiwynn 등). "
            "올해 연간 수치는 공시된 분기까지의 합이고, 전년 대비는 작년 같은 분기 수와 비교했습니다.")

with st.expander("앞으로의 세 갈래 — 어느 조건이 충족됐나"):
    conds = ((load("results/ai_guide.json") or {}).get("snapshot") or {}).get("scenario") or []
    if conds:
        mark = {True: "✅", False: "·", None: "–"}
        for col, (k, (name, desc)) in zip(st.columns(3, gap="medium"), SCENARIOS.items()):
            v = counts(conds)[k]
            with col:
                st.markdown(f"**{k}. {name}** — {v['met']}/{v['known']} 충족"
                            + (f" <span class='muted'>(판정 불가 {v['total'] - v['known']})</span>" if v["total"] > v["known"] else ""), unsafe_allow_html=True)
                st.caption(desc)
                t = pd.DataFrame([{"": mark[x["met"]], "조건": x["text"], "지금": x["now"], "기준": x["rule"] + (f" · {x['gap']}" if x["gap"] else ""),
                                   "과거 점검": audit_grades.SCENARIO_GRADE.get(x["id"], "").split("(")[0]}
                                  for x in conds if x["scenario"] == k])
                st.dataframe(t, hide_index=True, width="stretch")
    else:
        st.caption("시나리오 조건이 아직 계산되지 않았습니다(다음 자동 갱신 때 채워집니다).")
    st.markdown("**시장이 가정한 숫자 vs 손익분기** — 2027년 빅테크 CAPEX 증가율")
    be = [B.ocf_ttm * (1 + g) / B.capex_ttm - 1 for g in (0.10, 0.20)]
    gnow = next((i for i in (load("results/ai_early_warning.json") or {}).get("indicators", []) if i["id"] == "EW10"), {})
    st.markdown(ui.kpis([
        ("잉여현금흐름이 0이 되는 증가율", f"{be[0]:+.0%} ~ {be[1]:+.0%}", "영업현금흐름 +10~20% 가정"),
        ("증권가 추정", " / ".join(f"{x[3]:+d}%" for x in capex_guide.STREET), " · ".join(f"{x[0]}({x[1]}, {x[2]})" for x in capex_guide.STREET)),
        ("회사 가이던스", "미입력" if gnow.get("value") is None else f"{gnow['value']:+.0f}%", "1월 말~2월 초 4분기 실적에서 발표"),
    ]), unsafe_allow_html=True)
    st.caption("증권가 추정이 손익분기 범위 안이나 위에 있으면, 시장은 이미 '빅테크도 남는 현금이 거의 없어지는 해'를 가정하고 있다는 뜻입니다. "
               "가이던스가 이보다 높으면 빅테크도 외부 조달이 늘어 금리에 더 민감해지고, 크게 낮으면 공급망(NVIDIA·메모리·전력) 매출 전망이 내려갑니다. "
               "증권가 추정은 범위와 집계 시점이 서로 달라 참고용입니다.")
    ui.note("조건 충족 개수는 예측이 아니라 어느 갈래의 조건이 켜져 있는지 세는 것입니다. A와 B는 동시에 진행될 수 있습니다. '과거 점검'은 1999~2026 QQQ 하락 점검(또는 2010~ SOXX 점검) 결과이고, 검정 불가는 자료가 3년 이하라는 뜻입니다. "
            "조건과 기준은 docs/AI_PROFITABILITY.md(2026-12-15)에 먼저 등록했습니다.")

st.divider()
FULL = st.toggle("더 보기 — 나머지 지표와 자료 전체", value=False, key="ai_full")
if FULL:
    ai_view.fundamentals(latest, cloud_latest, slt)
    with st.expander("최근 실적 발표(10-Q 공시 전 회사 발표치)"):
        _rl = pd.DataFrame(ai_numbers.RECENT_RELEASES, columns=["회사", "분기", "항목", "내용", "출처"])
        st.dataframe(_rl, hide_index=True, width="stretch", column_config={"출처": st.column_config.LinkColumn("원문", display_text="열기")})

    with st.expander("빚으로 짓는 쪽 6사 — 현금으로 얼마나 버티나"):
        _bpx = {}
        for _t in borrowers.NAMES:
            _d = load_parquet_dir(f"px_{_t}.parquet")
            if _d is not None:
                _bpx[_t] = (_d["adjclose"] if "adjclose" in _d else _d["close"])
        _bt = borrowers.table(prices=_bpx)
        _bfmt = _bt.copy()
        for c_ in ("12개월 매출", "12개월 CAPEX", "12개월 영업현금흐름", "차입금", "현금", "부족액(CAPEX−영업현금흐름)"):
            _bfmt[c_] = _bt[c_].map(lambda v: "-" if pd.isna(v) else f"{v:,.0f}")
        _bfmt["CAPEX ÷ 영업현금흐름"] = _bt["CAPEX ÷ 영업현금흐름"].map(lambda v: "영업현금 적자" if pd.isna(v) else f"{v:.1f}배")
        _bfmt["차입금 1년 전 대비 %"] = _bt["차입금 1년 전 대비 %"].map(lambda v: "-" if pd.isna(v) else f"{v:+.0f}%")
        _bfmt["현금으로 버티는 기간(년)"] = _bt["현금으로 버티는 기간(년)"].map(lambda v: "-" if pd.isna(v) else ("여유" if np.isinf(v) else f"{v:.1f}년"))
        _bfmt["52주 고점 대비 %"] = _bt["52주 고점 대비 %"].map(lambda v: "-" if pd.isna(v) else f"{v:+.0f}%")
        st.dataframe(_bfmt, hide_index=True, width="stretch")
        ui.note("'현금으로 버티는 기간'은 현금 ÷ (12개월 CAPEX − 영업현금흐름)로, 신규 조달 없이 지금 속도의 부족액을 메울 수 있는 기간입니다(리스 부채·미사용 한도·계약 자금·12개월 내 만기는 반영하지 않아 단순합니다). "
                "IREN·Applied Digital·TeraWulf·Cipher는 암호화폐 채굴·호스팅에서 AI 임대로 전환한 회사로 Oracle·CoreWeave와 규모·사업이 다릅니다. "
                "12개월 매출은 연속 4개 분기가 모두 공시된 회사만 표시하고, 빠진 분기가 있으면 '-'로 둡니다. 선정 기준(2026-12-25 사전 등록)과 제외한 회사(Nebius는 10-Q가 없어 자동 수집 불가, Core Scientific은 CAPEX 기준 미달 등)는 docs/AI_PROFITABILITY.md에 있습니다. "
                "회계 분기가 달라 기준 분기를 함께 적었습니다(Applied Digital은 8월 결산).")

    with st.expander("주가에 이미 반영된 것 — AI 수익성 우려를 가격이 얼마나 담았나"):
        try:
            from src.ai import priced
            _v = load("results/ai_valuation.parquet")
            _hp2 = load("results/ai_holdings_prices.parquet")
            grp = []
            if _v is not None:
                V = _v.set_index("ticker")
                grp.append(("돈을 쓰는 쪽(빅테크 4사 평균)", f"{V.loc[['MSFT', 'GOOGL', 'AMZN', 'META'], 'dd52'].mean():+.0%}", "MSFT·GOOGL·AMZN·META"))
                _bdd = {}
                for _t in borrowers.NAMES:
                    _d = load_parquet_dir(f"px_{_t}.parquet")
                    if _d is not None:
                        _s = (_d["adjclose"] if "adjclose" in _d else _d["close"]).dropna()
                        _bdd[borrowers.NAMES[_t]] = float(_s.iloc[-1] / _s.tail(252).max() - 1)
                if _bdd:
                    grp.append(("빚으로 짓는 쪽(6사 평균)", f"{np.mean(list(_bdd.values())):+.0%}", " · ".join(f"{k} {v:+.0%}" for k, v in _bdd.items())))
            if _hp2 is not None:
                H2 = _hp2.set_index("ticker")
                sup = [t for t in ("NVDA", "MU") if t in H2.index]
                grp.append(("돈을 받는 쪽(NVIDIA·Micron)", f"{H2.loc[sup, 'dd_52w'].mean():+.0%}", " · ".join(f"{t} {H2.loc[t, 'dd_52w']:+.0%}" for t in sup)))
            if grp:
                st.dataframe(pd.DataFrame(grp, columns=["구분", "52주 고점 대비(평균)", "종목"]), hide_index=True, width="stretch")
            nv = priced.trailing("NVDA")
            if nv:
                rows_ = [{"비교 기준(과거 저점)": f"{lab} {d}", "그때 후행 PER": pe, "지금 주가가 가정하는 12개월 순이익 변화": f"{priced.implied_change(nv['pe'], pe):+.0%}", "그 뒤 실제": memo}
                         for lab, d, _, pe, memo in priced.NVDA_TROUGHS]
                st.markdown(f"NVIDIA 후행 PER **{nv['pe']:.1f}배**({nv['asof']:%Y-%m-%d}, 2012년 이후 하위 {nv['pct'] * 100:.0f}%, 중앙값 {nv['median']:.0f}배). "
                            "과거 큰 하락기 저점의 PER로 거래된다고 보면 지금 주가가 가정하는 이익 변화:")
                st.dataframe(pd.DataFrame(rows_), hide_index=True, width="stretch")
            ds = priced.DRAWDOWN_STUDY["NVDA"]
            st.caption(f"과거 NVIDIA가 52주 고점 대비 −40%에 처음 닿은 {ds['n']}번: 그 뒤 추가 최대 하락 중앙값 {ds['further_median']}%(범위 {ds['further_range'][0]}~{ds['further_range'][1]}%), "
                       f"12개월 뒤 수익률 중앙값 +{ds['m12_median']}%(범위 {ds['m12_range'][0]}~+{ds['m12_range'][1]}%, 오른 경우 {ds['m12_pos']}번). 이익이 실제로 무너진 2001~02년·2008년은 더 빠졌고, "
                       "이익이 유지·회복된 경우는 1년 뒤 올랐습니다. Micron 같은 메모리는 이익 정점에서 PER이 낮게 나오는 업종이라 이 계산을 쓰지 않습니다(과거 저점 PER 2.5~9.2배, 그 뒤 순이익 −36~−129%). "
                       "후행 PER은 SEC 10-Q 기준이라 Micron의 12월 발표 분기는 아직 빠져 있습니다. 예측이 아닙니다.")
        except Exception as e:
            st.caption(f"반영 정도를 계산하지 못했습니다: {type(e).__name__}")

    with st.expander("본전 계산 — 쌓인 투자를 회수하려면 연 매출이 얼마나 필요한가(가정을 바꿔 보세요)"):
        bk = breakeven.cumulative_capex()
        dr = breakeven.disclosed_ai_revenue()
        g1, g2, g3, g4 = st.columns(4)
        share = g1.slider("AI 관련 비중(%)", 20, 100, 60, 5, key="be_share") / 100
        life = g2.slider("수명(년)", 4, 10, 6, 1, key="be_life")
        coc = g3.slider("자본비용(%)", 6, 14, 10, 1, key="be_coc") / 100
        mar = g4.slider("현금마진(%)", 30, 70, 50, 5, key="be_mar") / 100
        K = bk["total"] * share
        need = breakeven.required_revenue(K, life, coc, mar)
        have = sum(x["연환산 매출"] for x in dr)
        st.markdown(f"누적 CAPEX(2023~{bk['last']}, 6사) **{bk['total']:,.0f}억** × AI 비중 {share:.0%} = **{K:,.0f}억 달러** → 필요한 연 매출 **{need:,.0f}억 달러**. "
                    f"회사가 직접 공개한 AI 연환산 매출 합 **{have:,.0f}억**은 필요액의 **{have / need:.0%}**입니다.")
        st.dataframe(pd.DataFrame(dr)[["회사", "기준", "연환산 매출", "비고"]], hide_index=True, width="stretch")
        st.markdown("**필요한 연 매출(억 달러)** — 수명과 현금마진을 바꿀 때(AI 비중·자본비용은 위 값)")
        st.dataframe(breakeven.grid(K, r=coc).round(0), width="stretch")
        ui.note("식: 필요 연 매출 = 누적 AI CAPEX × (1/수명 + 자본비용) ÷ 현금마진. 앞의 두 항은 이 자산을 소유하는 연간 비용(감가상각 + 투자자가 요구하는 수익)이고, 현금마진은 AI 서비스 매출에서 감가상각·자본비용 이전에 남는 비율입니다. "
                "비중·수명·자본비용·마진은 **공시 값이 아니라 가정**이고 결과를 크게 좌우합니다. 정상 상태 단순화라 투자와 매출의 시차, 이미 감가된 자산, 빅테크 CAPEX 중 AI가 아닌 부분, 광고·검색 등 AI가 다른 사업을 키운 효과(공개치에 안 잡힘)는 반영하지 않았습니다. "
                "공개치는 Microsoft(2026-03), Amazon(2026-06)의 AI 연환산 매출과 Anthropic 최근 분기 × 4이고 서로 겹칠 수 있으며 OpenAI·Google·Meta는 빠져 있어 하한입니다. 이 계산은 거품 여부의 판정이 아니라 '필요한 규모'를 숫자로 보는 용도입니다.")

    with st.expander("감가상각 벽 — 이미 쓴 CAPEX가 앞으로 얼마나 비용으로 흘러들어오나(가정을 바꿔 보세요)"):
        w1, w2, w3, w4 = st.columns(4)
        g27 = w1.slider("2027 CAPEX 증가율(%)", 0, 80, 25, 5, key="dw_g27") / 100
        g28 = w2.slider("2028(%)", -10, 40, 10, 5, key="dw_g28") / 100
        g29 = w3.slider("2029(%)", -10, 40, 5, 5, key="dw_g29") / 100
        rg = w4.slider("매출 증가율(연, %)", 5, 35, 19, 1, key="dw_rg") / 100
        base_ = dep_wall.base_2026()
        pa, pb = dep_wall.project(g27, g28, g29, base_), dep_wall.project(g27, g28, g29, base_, new_life=6)
        revb = float(B.revenue_ttm) / 1e9 if "revenue_ttm" in B.index else float(B.capex_ttm / B.capex_rev) / 1e9
        def _fmt(df, nm):
            t = (df.loc[2025:2029, ["Microsoft", "Alphabet", "Amazon", "Meta", "합계"]] * 10).round(0).T
            t.columns = [f"{y}{'(모형)' if y == 2025 else 'E'}" for y in t.columns]
            t.insert(0, "방식", nm)
            return t
        st.dataframe(pd.concat([_fmt(pa, "과거 구조 유지"), _fmt(pb, "신규 투자 6년 상각")]), width="stretch")
        ha, hb = dep_wall.margin_headwind(pa.loc[2025, "합계"], pa.loc[2029, "합계"], revb, rg), dep_wall.margin_headwind(pb.loc[2025, "합계"], pb.loc[2029, "합계"], revb, rg)
        st.markdown(f"감가상각 합계(억 달러): 2025 모형 **{pa.loc[2025, '합계'] * 10:,.0f}** → 2029 **{pa.loc[2029, '합계'] * 10:,.0f}**(과거 구조) ~ **{pb.loc[2029, '합계'] * 10:,.0f}**(신규 투자 6년 상각). "
                    f"매출이 연 {rg:.0%} 늘면 감가상각 ÷ 매출은 {ha['2025']:.1%} → **{ha['2029']:.1%}~{hb['2029']:.1%}**, 감가상각 외 비용이 매출에 비례한다면 영업이익률을 **{ha['change_pp']:.1f}~{hb['change_pp']:.1f}%p** 누릅니다(현재 4사 영업이익률 {float(B.op_margin):.1%}).")
        fits = {dep_wall.NAMES[t]: dep_wall.fit(t) for t in dep_wall.CAPEX}
        st.caption("과거 연간 자료에서 맞춘 평균 상각 연수: " + " · ".join(f"{k} {v[0]}년" for k, v in fits.items()) + ". 2025년 실제 합 1,275억(유형자산 감가상각 기준).")
        ui.note("회사별로 2016~2025년 연간 CAPEX와 감가상각(SEC 10-K, 회계연도 기준)에서 평균 상각 연수를 맞춘 뒤(직선법), 그 구조로 CAPEX 경로에서 감가상각을 계산했습니다. 연수가 12~15년으로 길게 나오거나 격자 끝에 걸린 경우는 수명이 정확히 식별되지 않았다는 뜻입니다. 표본 밖 점검(2022년까지 맞춰 2023~25년 예측)의 평균 오차는 Meta 9%, Microsoft 16%, Amazon 21%였고 Amazon은 모형이 실제보다 높게 나왔습니다(회사가 서버 수명을 늘림). "
                "'과거 구조 유지'는 건물·토지가 섞인 과거 평균 수명(12~15년)을 유지해 하한에 가깝고, '신규 투자 6년 상각'은 앞으로 투자가 서버 중심이라 수명이 짧아지는 경우를 가정한 상한에 가깝습니다. 실제는 그 사이이거나 회사가 수명을 다시 늘리면 아래로 갑니다. "
                "MSFT는 6월 결산이라 달력과 반 년 어긋나고, MSFT·GOOGL은 무형자산 상각이 빠져 있어 총 감가상각(대시보드 분기표, 12개월 약 1,706억)보다 작습니다. 2026년 CAPEX는 공시된 3개 분기 합 + 마지막 분기를 한 번 더 더한 값이며 회사 가이던스와 정의가 다릅니다. "
                "영업이익률 압박은 감가상각 외 비용이 매출에 비례한다는 단순 가정이고, AI 매출이 늘어나는 효과는 매출 증가율 슬라이더로만 반영됩니다. 예측이 아니라 '이 속도로 투자하면 비용이 얼마나 쌓이는가'를 보는 계산입니다.")


    with st.expander("순환 구조 — 공시로 확인한 돈의 연결고리"):
        st.caption("공급자·클라우드가 AI 기업에 투자하거나 지원하면, 그 돈이 다시 그 회사의 칩과 클라우드를 사는 데 쓰이는 구조입니다. 위법이라는 뜻이 아니라 "
                   "매출 일부가 외부 고객이 아닌 공급자 자신의 자본에서 나올 수 있다는 점을 보는 항목입니다. 회사 공시 값만 옮겼고 판정은 하지 않습니다. 금액 단위는 억 달러입니다.")
        ft = circular.facts()
        st.dataframe(ft.drop(columns="출처").assign(출처=ft.출처), hide_index=True, width="stretch",
                     column_config={"출처": st.column_config.LinkColumn("원문", display_text="열기")})
        ui.note("NVIDIA 고객 지원성 약정(보증·네오클라우드·지분투자·클라우드 서비스)과 Anthropic 약정은 위 표 대신 수요의 질(F16)과 최종 수요 섹션에 있습니다. "
                "OpenAI, 소프트뱅크, CoreWeave 대출자의 약정은 아직 추적하지 않습니다. Amazon의 평가이익은 실제 현금이 아니라 Anthropic 신규 투자 가격에 맞춘 장부상 이익이며, "
                "Anthropic이 상장한 뒤 주가에 따라 달라집니다.")

    with st.expander("AI 지표 구분력 점검 — 이후 6개월 반도체(SOXX) 수익률 (2026-12-17)"):
        from src.ai import audit_grades
        st.dataframe(pd.DataFrame([{"신호": a[0], "켜진 분기": a[1], "꺼진 분기": a[2], "SOXX 6개월 켜짐%": a[3], "꺼짐%": a[4], "차이%p": a[5], "90% 구간%p": a[6], "판정": a[7]}
                                   for a in audit_grades.AI_AUDIT]), hide_index=True, width="stretch")
        ui.note("빅테크 4사 분기 공시(공시일 다음 거래일부터)에서 신호를 만들고 이후 126거래일 SOXX 수익률을 켜짐/꺼짐으로 비교했습니다(2010년 이후 49개 분기 안팎). "
                "90% 구간은 분기를 다시 뽑아(부트스트랩) 만든 차이의 구간으로, 0을 포함하면 우연과 구분되지 않습니다. 분기 단위라 독립 표본이 매우 적고 같은 과거로 만든 검정입니다. "
                "점검 결과 AI 지표가 반도체 하락을 미리 알린다는 근거는 없었습니다. 이 지표들은 번 돈과 쓰는 돈의 상태를 보는 용도입니다.")

    _bea = load("results/ai_bea_computers.parquet")
    if _bea is not None and len(_bea):
        st.markdown("#### 미국 컴퓨터·서버 설비투자 — 정부 통계로 본 AI 하드웨어 투자")
        _b = _bea[_bea.date >= "2022-01-01"]
        _fig = go.Figure()
        _fig.add_bar(x=_b.date, y=_b.value * 10, name="설비투자(억 달러, 연율)", marker_color="#5b8def")
        _fig.add_scatter(x=_b.date, y=_b.yoy * 100, name="전년비(%, 오른쪽)", yaxis="y2", mode="lines+markers", line=dict(color="#f97316", width=2.4))
        _fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
        plot(_fig, 280, key="bea_comp")
        ui.note("BEA 국민계정의 '컴퓨터·주변기기' 비주거 설비투자입니다(FRED B935RC1Q027SBEA). 미국 안에서 기업이 산 서버·컴퓨터 전체라 AI 투자만의 값은 아니지만, 빅테크 공시와 독립적으로 집계된 값입니다. "
                "분기 후 약 1개월에 나오고 이후 개정되며 표시는 가장 최근 공표본입니다. 표시만 하며 판정 규칙은 없습니다(2026-12-05 등록).")
    # ── 더 보기 (원본 47~74행)
    ui.howto(
        info_md=(
            "**과거 — 투자와 수익이 어떻게 변해 왔나**\n"
            "- Microsoft·Alphabet·Amazon·Meta(Big4)와 Oracle·CoreWeave의 **분기 CAPEX·영업현금흐름·매출·영업이익**(SEC 공시 원문, **공시된 날 이후에만** 사용, 정정 전 최초 값), 2008년~.\n"
            "- 클라우드 3사(AWS·Google Cloud·Microsoft)의 **부문 매출·영업이익**(실적 발표문 표를 읽음).\n\n"
            "**현재 — 지금 상태는 어떤가**\n"
            "- ① 투자: 12개월 CAPEX와 증가율 · ② 수요: 클라우드 매출·마진, **수주잔고(RPO)**, NVIDIA 매출, 대만 AI 공급망 월매출 · "
            "③ 이익·현금: 영업이익·FCF, CAPEX 1달러당 이익 증가 · ④ 조달: CAPEX/영업현금흐름, 빅테크 신규 채권 **가산금리**, CoreWeave 쿠폰.\n"
            "- 위 지표를 **사전에 고정한 규칙의 신호 18개**(경고·주의·긍정·강함)로 판정합니다. 종합 점수는 가중치를 검증할 표본이 없어 만들지 않았습니다.\n"
            "- **안전성(빚 감당 능력)**: 순부채, 이자보상배율, 12개월 유동성 런웨이, 원금 상환 일정, 계약잔고(RPO) ÷ 부채, 증분 ROIC, 주가 기반 신용 스트레스(Merton), 신용등급대별 시장 스프레드, 밸류에이션.\n\n"
            "**알 수 없는 것**: 재무는 **회사 전체 기준**이라 AI만의 수치가 아니고(신뢰 등급 C), CAPEX의 **구성**(서버·건물·칩)은 공시에 없습니다. "
            "**CDS 시세와 유통시장 채권 수익률은 무료 데이터가 없어** 위 안전성 지표들로 대신합니다. HBM 가격도 없습니다.\n\n"
            "<span class='muted'>갱신: 분기 실적 시즌(1·4·7·10월 말)에 새 공시를 확인하면 자동 재계산, 대만 월매출은 매월 10일경, 채권은 발행 시.</span>"
        ),
        pred_md=(
            "**1. 기준선 전망 (" + badge("단서", "warn") + ")**: \"최근 분기의 전년동기비 증가율이 최근 4분기 합계에 그대로 이어진다\"는 한 줄 규칙으로 **다음 12개월 합계**를 계산합니다. "
            "합계 그대로·최근 분기×4·연간 증가율 지속 등 5개 단순 방법을 Big4 분기 자료에서 같은 방식으로 비교해 가장 덜 치우친 것을 골랐고, 그 방법의 과거 오차를 **범위**로 씁니다 "
            "(매출 ±6%, 영업현금흐름 ±15%, 영업이익 ±22%, CAPEX ±23%). " + _fx + "\n\n"
            "**한계**: 4분기 창이 겹쳐 독립 표본이 약 9개이고, 방법을 5개 중 최선으로 골랐습니다. CAPEX는 2023년 이후 실제가 전망보다 약 15% 컸고(위쪽 위험), "
            "FCF 전망은 최근 실제보다 높게 나오는 경향이 있습니다. 추세가 꺾이는 시점(투자 철회, 금리 충격)은 못 잡습니다.\n\n"
            "**2. 시나리오 슬라이더**: 사용자가 CAPEX·영업현금흐름 증가율을 직접 넣으면 12개월 뒤 FCF와 CAPEX/영업현금흐름을 단순 곱셈으로 보여줍니다(감가상각·투자 시점 지연 미반영). 예측이 아니라 \"이 가정이면 이렇다\"입니다.\n\n"
            "**3. 자금 조달 경로 시나리오(Oracle·CoreWeave)**: 현재 속도(FCF 적자)와 상환 일정이 5년 이어지면 신규 조달·부채·이자보상이 어떻게 되는지 산식으로 보여줍니다. 가정은 슬라이더로 바꾸며 예측이 아닙니다. 차입 의존 기업의 스트레스가 이후 반도체·NVIDIA 수익을 **앞서가는지**도 검정했지만 선행 관계는 없었고(같은 날 동행만 있음) 참고 등급입니다.\n\n"
            "**4. 안전성은 예측이 아니라 상태 판정**: 런웨이·이자보상배율·ROIC 등은 \"지금 이 기업이 얼마나 버틸 수 있나\"를 숫자로 보여주고, 경고 기준(런웨이 1년, 이자보상 1.5배 등)은 사전에 고정했습니다. 과거에 이 지표가 부도·급락을 미리 알렸는지는 사건이 너무 적어 검증하지 못했으므로, **이 지표들의 등급은 전부 \"현황\"**이며 전향 장부(신호 이력)에 기록해 앞으로 확인합니다. 주가 기반 신용 추정(Merton)은 실제 발행 조건과 비교해 수준이 맞지 않아 참고 등급입니다.\n\n"
            "**5. 선행 지표 체크리스트**: 대만 공급망 월매출, 분기 공시(10월 말), 신규 채권 가산금리를 다음에 확인할 항목으로 둡니다. 예측력이 확인된 지표는 아닙니다.\n\n"
            "**검증해 보고 탈락한 방법(" + badge("참고", "mid") + ")**: 수주잔고 격차(순위 상관 +0.03), NVIDIA 매출이 CAPEX를 앞선다(표본외 개선 불일치), "
            "증가율 평균회귀(1분기 앞에서 \"지속\"보다 나쁨), CAPEX 기반 감가상각 계산. **주가 예측**도 이벤트 스터디에서 CAPEX 가속·감속이 반도체 수익을 구분하지 못해 하지 않습니다."
        ),
    )
    # ── 더 보기 (원본 110~126행)
    b4 = hist[hist.ticker == "BIG4"].dropna(subset=["capex_yoy"]).sort_values("period_end").tail(12)
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**투자는 매출·이익보다 빠르다** (Big4, 최근 12개월 기준 전년 대비 %)")
        fig = go.Figure()
        for c, n, col in [("capex_yoy", "CAPEX", "#f97316"), ("rev_yoy", "매출", "#5b8def"), ("opinc_yoy", "영업이익", "#22a55a")]:
            fig.add_scatter(x=b4.period_end, y=b4[c] * 100, name=n, mode="lines+markers", line=dict(color=col, width=2.4))
        plot(fig, 300)
    with b:
        st.markdown("**클라우드 3사 과거 합계** (AWS·Google Cloud·구 Microsoft Intelligent Cloud)")
        ca = agg.tail(10)
        fig = go.Figure()
        fig.add_bar(x=ca.quarter_end, y=ca.yoy * 100, name="매출 증가율(%)", marker_color="#5b8def", opacity=.8)
        fig.add_scatter(x=ca.quarter_end, y=ca.margin * 100, name="영업이익률(%)", mode="lines+markers", line=dict(color="#f59e0b", width=2.4))
        plot(fig, 300)
        if len(ca):
            st.caption(f"{ca.quarter_end.iloc[-1]:%Y-%m}까지 비교 가능한 3사 분기. Microsoft 부문 개편 이후 최신 수치는 상단에서 별도로 표시합니다.")
    # ── 더 보기 (원본 152~177행)
    c, d = st.columns([1.25, 1], gap="large")
    with c:
        st.markdown("**회사별 현황**")
        order = ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "CRWV", "NVDA", "BIG4"]
        t = latest.set_index("ticker").loc[order].reset_index()
        loss = t.op_margin < 0
        tab = pd.DataFrame({"회사": t["name"], "CAPEX(억$)": t.capex_ttm / 1e8, "CAPEX 증가%": t.capex_yoy * 100, "매출 증가%": t.rev_yoy * 100,
                            "영업이익 증가%": np.where(loss, np.nan, t.opinc_yoy * 100), "FCF(억$)": t.fcf_ttm / 1e8,
                            "CAPEX/OCF": np.where(t.ticker == "NVDA", np.nan, t.capex_ocf)})
        st.dataframe(tab.round(1), hide_index=True, width="stretch", height=330,
                     column_config={"CAPEX(억$)": st.column_config.NumberColumn(format="%.0f"), "FCF(억$)": st.column_config.NumberColumn(format="%.0f")})
        ui.note('<p class="note">NVIDIA는 투자를 받는 쪽이라 CAPEX/OCF를 비웠고, 적자 기업(코어위브)의 영업이익 증가율은 비웠습니다.</p>')
    with d:
        @st.fragment
        def spread_chart():
            st.markdown("**빅테크 신규 채권 가산금리** (벤치마크 대비 bp)")
            bk = st.segmented_control("만기", ["10Y", "5Y", "30Y"], default="10Y", label_visibility="collapsed", key="sp_bk")
            sq = spreads[(spreads.bucket == (bk or "10Y")) & (spreads.filed >= "2023-01-01") & (spreads.currency == "USD")]
            fig = go.Figure()
            for tk, g in sq.groupby("ticker"):
                fig.add_scatter(x=g.filed, y=g.spread_bp, name=tk, mode="lines+markers")
            plot(fig, 270)
        spread_chart()
        crwv = issu[issu.ticker == "CRWV"].sort_values("filed")
        if len(crwv):
            ui.note('<p class="note">코어위브(하이일드) 신규 채권 쿠폰: ' + ", ".join(f"{r.coupon:.2f}% {r.currency}" for r in crwv.itertuples()) + "</p>")
    # ── 더 보기 (원본 178~322행)

    dq = load("results/ai_demand_quality.parquet")
    if dq is not None and "F16" in fl:
        f16 = fl["F16"]
        st.markdown("#### 수요의 질 — NVIDIA 매출은 현금으로 들어오나 " + badge(f16["level"], level_kind(f16["level"])), unsafe_allow_html=True)
        st.markdown(f16["text"])
        h = dq[dq.period_end >= "2023-01-01"]
        q1, q2 = st.columns(2, gap="large")
        with q1:
            st.markdown("**매출채권 회수 기간(DSO, 일)과 현금 전환**")
            fig = go.Figure()
            fig.add_scatter(x=h.period_end, y=h.dso, name="DSO(일, 왼쪽)", mode="lines+markers", line=dict(color="#5b8def", width=2.4))
            fig.add_scatter(x=h.period_end, y=h.cash_conv, name="영업현금흐름÷순이익(12개월, 오른쪽)", mode="lines+markers", yaxis="y2",
                            line=dict(color="#22a55a", width=2.4))
            fig.add_hline(y=demand_quality.CASH_CONV, yref="y2", line_dash="dot", line_color="#ee5555")
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
            plot(fig, 280)
            ui.note("점선은 현금 전환 기준(0.8)입니다. DSO는 4분기 전보다 10일 이상 늘면 악화로 봅니다. 10-Q 제출 전 분기는 비어 있습니다.")
        with q2:
            st.markdown("**고객 지원성 약정** (억 달러, CFO 코멘터리)")
            cm = pd.DataFrame([{"분기말": c.period, "보증 최대 노출": c.guarantees, "네오클라우드 약정": c.neocloud, "지분투자 약정": c.equity,
                                "클라우드 서비스 약정": c.cloud_service, "참고: 공급 약정": c.supply, "참고: 미개시 리스": c.dc_leases,
                                "원문": c.source} for c in demand_quality.COMMITMENTS])
            ratio = dq.set_index("period_end").support_ratio
            cm["약정 ÷ 12개월 매출"] = [ratio.get(pd.Timestamp(c.period)) for c in demand_quality.COMMITMENTS]
            st.dataframe(cm, hide_index=True, width="stretch", column_config={
                "원문": st.column_config.LinkColumn(display_text="보기"),
                "약정 ÷ 12개월 매출": st.column_config.NumberColumn(format="percent")})
            ui.note("보증·네오클라우드·지분투자·클라우드 서비스 약정만 고객 금융으로 더합니다. 보증은 공시된 최대 노출이며 "
                    "SB Energy(OpenAI 전용 부지) 1,050억 달러는 2029 회계연도부터 단계적으로 발효됩니다. "
                    "공급 약정과 리스는 NVIDIA 자신의 지출이라 참고로만 표시합니다.")
        p1, p2 = st.columns(2, gap="large")
        with p1:
            st.markdown("**누가 GPU를 사나** (NVIDIA 데이터센터 매출, 억 달러)")
            mix = demand_quality.platform()
            fig = go.Figure()
            fig.add_bar(x=mix.period_end, y=mix.hyperscale, name="하이퍼스케일", marker_color="#5b8def")
            fig.add_bar(x=mix.period_end, y=mix.ai_clouds, name="AI 클라우드·산업·기업", marker_color="#f97316")
            fig.add_scatter(x=mix.period_end, y=mix.ai_clouds_share * 100, name="AI 클라우드 등 비중(%, 오른쪽)", mode="lines+markers",
                            yaxis="y2", line=dict(color="#8a99a3", width=2))
            fig.update_layout(barmode="stack", yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 100]))
            plot(fig, 280)
            ui.note("AI 클라우드·산업·기업에는 네오클라우드(CoreWeave 등)와 AI 기업이 들어갑니다. 이 비중이 커질수록 차입 의존 고객의 조달 신호(F10·F11)가 "
                    "NVIDIA 매출에 더 중요해집니다. NVIDIA가 2026년 8월 고객 분류를 소급 변경해, 변경 후 기준으로 다시 공시된 분기만 표시합니다.")
        with p2:
            st.markdown("**이익은 어디에 쌓이나** (영업이익률 %)")
            sec_q = load_parquet_dir("sec_quarterly.parquet")
            fig = go.Figure()
            if sec_q is not None:
                nv = sec_q[(sec_q.ticker == "NVDA") & sec_q.metric.isin(["revenue", "op_income"])]
                nv = nv.pivot_table(index="end", columns="metric", values="value").dropna().sort_index()
                nv = nv[nv.index >= "2023-01-01"]
                fig.add_scatter(x=nv.index, y=nv.op_income / nv.revenue * 100, name="NVIDIA", mode="lines+markers",
                                line=dict(color="#22a55a", width=2.6))
            ch = load("results/ai_cloud_history.parquet")
            if ch is not None:
                for tk, nm, col in [("AMZN", "AWS", "#f59e0b"), ("GOOGL", "Google Cloud", "#5b8def")]:
                    g = ch[(ch.ticker == tk) & (ch.quarter_end >= "2023-01-01")].sort_values("quarter_end")
                    fig.add_scatter(x=g.quarter_end, y=g.margin * 100, name=nm, mode="lines+markers", line=dict(color=col, width=2))
            plot(fig, 280)
            ui.note("AI 수익성이 아래로 퍼지면 NVIDIA 마진은 내려오고 클라우드 마진은 올라오는 모습이 됩니다. NVIDIA는 회사 전체, "
                    "AWS·Google Cloud는 부문 영업이익률이며 회계 분기말이 다릅니다. NVIDIA 최신 분기는 10-Q 제출 후 표시됩니다.")

    ramp = load("results/ai_end_ramp.parquet")
    sw = load("results/ai_end_software.parquet")
    if ramp is not None and sw is not None and "F17" in fl and "F18" in fl:
        st.markdown("#### 최종 수요 — 기업이 AI에 돈을 내는가 " + badge(fl["F17"]["level"], level_kind(fl["F17"]["level"]))
                    + badge(fl["F18"]["level"], level_kind(fl["F18"]["level"])), unsafe_allow_html=True)
        st.markdown(f'**F17 도입** · {fl["F17"]["text"]}  \n**F18 매출화** · {fl["F18"]["text"]}')
        e1, e2 = st.columns(2, gap="large")
        with e1:
            st.markdown("**AI에 지출한 미국 기업 비율** (Ramp AI Index, %)")
            fig = go.Figure()
            for name, col, w in [("전체", "#22a55a", 2.8), ("소기업", "#8a99a3", 1.6), ("중견기업", "#5b8def", 1.6), ("대기업", "#f97316", 1.6)]:
                if name in ramp:
                    fig.add_scatter(x=ramp.date, y=ramp[name] * 100, name=name, mode="lines", line=dict(color=col, width=w))
            plot(fig, 280)
            ui.note("Ramp 고객 8.5만여 곳의 카드·청구서 거래에서 AI 모델·구독·API 지출이 있는 기업 비율입니다. 지출 여부만 재고 금액은 아닙니다. "
                    "Ramp가 2026년 10월 방법을 바꿔 과거 값을 소급 수정했고, 화면과 판정 모두 최신 공표본 하나를 씁니다.")
        with e2:
            st.markdown("**AI 기능을 파는 소프트웨어 10곳** (회사별 최신 분기)")
            tb = pd.DataFrame({"회사": sw.name, "분기말": pd.to_datetime(sw.quarter_end).dt.strftime("%Y-%m-%d"),
                               "매출 전년비": sw.yoy * 100, "1년 전": sw.yoy_prev * 100, "가속도(%p)": sw.accel * 100,
                               "매출총이익률": sw.gm * 100, "마진 변화(%p)": sw.gm_chg * 100})
            st.dataframe(tb.round(1), hide_index=True, width="stretch", height=390)
            ui.note("가속도는 매출 전년비가 1년 전보다 얼마나 빨라졌는지입니다. 마진 하락은 AI 추론 비용 부담을 뜻할 수 있습니다. "
                    "Intuit·Workday는 표준 매출원가 공시가 없어 마진이 비어 있습니다. 바스켓은 재무를 보기 전에 고정했고 AI 이외의 요인도 섞입니다.")
        cov = load("results/ai_end_revenue_coverage.parquet")
        tpi = load("results/ai_token_price_index.parquet")
        tnm = load("results/ai_token_new_models.parquet")
        e3, e4 = st.columns(2, gap="large")
        with e3:
            st.markdown("**AI 매출은 투자를 얼마나 따라왔나** (회사 발표 AI 연환산 매출 ÷ 12개월 현금 CAPEX)")
            if cov is not None:
                ct = pd.DataFrame({"회사": cov.ticker, "분기말": pd.to_datetime(cov.period_end).dt.strftime("%Y-%m"),
                                   "AI 연환산 매출(억$)": cov.run_rate, "12개월 CAPEX(억$)": cov.capex_ttm.round(0),
                                   "매출 ÷ CAPEX": cov.coverage, "원문": cov.source})
                st.dataframe(ct, hide_index=True, width="stretch", column_config={
                    "원문": st.column_config.LinkColumn(display_text="보기"),
                    "매출 ÷ CAPEX": st.column_config.NumberColumn(format="%.2f")})
            gem = pd.DataFrame(ED_TOKENS, columns=["period_end", "tokens", "source"])
            fig = go.Figure()
            fig.add_scatter(x=pd.to_datetime(gem.period_end), y=gem.tokens, name="Gemini API", mode="lines+markers",
                            line=dict(color="#5b8def", width=2.6))
            plot(fig, 200, legend=False)
            ui.note("위 표: 회사가 밝힌 AI 연환산 매출을 CAPEX 전체와 나눈 비율이라 AI 투자만의 회수율은 아닙니다. 연환산(최근 분기·월 기준)과 "
                    "12개월 합을 비교해 기준이 다르고, Microsoft는 2026년 9월 분기부터 이 수치를 내지 않습니다. "
                    "아래 선: Google이 밝힌 Gemini API 처리량(분당 10억 토큰, 근사값)으로, 사용량이지 매출은 아닙니다.")
        with e4:
            st.markdown("**AI 모델 토큰 가격** (OpenRouter 게시가격, 출력 100만 토큰당 달러)")
            fig = go.Figure()
            if tnm is not None and len(tnm):
                fig.add_bar(x=tnm.month, y=tnm.median_completion, name="출시 월별 모델 가격 중앙값", marker_color="#8a99a3",
                            customdata=tnm.models, hovertemplate="%{y:.2f}달러 · 모델 %{customdata}개<extra></extra>")
            if tpi is not None and len(tpi) > 1:
                fig.add_scatter(x=tpi.fetched, y=tpi["index"], name="같은 모델 가격 지수(오른쪽)", yaxis="y2", mode="lines",
                                line=dict(color="#f97316", width=2.4))
                fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
            plot(fig, 280)
            days = len(tpi) if tpi is not None else 0
            ui.note(f"막대는 지금 목록에 남은 모델을 출시 월로 묶은 중앙값이라 생존 편향이 있습니다. 같은 모델 가격 지수는 기존 모델의 가격 인하만 재며 "
                    f"2026-11-18부터 매일 쌓습니다(현재 {days}일). OpenRouter를 거치는 API 정가라 시장 일부이고 대량 계약 할인은 빠집니다. 판정은 하지 않습니다.")

        a1, a2 = st.columns(2, gap="large")
        with a1:
            st.markdown("**Anthropic은 돈을 벌고 있나** (S-1 분기 실적, 억 달러)")
            aq = end_demand.anthropic_quarters()
            fig = go.Figure()
            fig.add_bar(x=aq.quarter_end, y=aq.revenue / 100, name="매출", marker_color="#5b8def")
            fig.add_bar(x=aq.quarter_end, y=aq.compute / 100, name="컴퓨팅·인프라 비용", marker_color="#f97316")
            fig.add_scatter(x=aq.quarter_end, y=aq.compute_ratio * 100, name="비용 ÷ 매출(%, 오른쪽)", yaxis="y2", mode="lines+markers",
                            line=dict(color="#8a99a3", width=2))
            fig.update_layout(barmode="group", yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 160]))
            plot(fig, 280)
            facts = pd.DataFrame(end_demand.ANTHROPIC_FACTS, columns=["항목", "억 달러", "비고"])
            st.dataframe(facts, hide_index=True, width="stretch", column_config={"억 달러": st.column_config.NumberColumn(format="%,.0f")})
            st.markdown(f"[최종 투자설명서 424B4 원문 (2026-11-19)]({end_demand.ANTHROPIC_S1})")
            ui.note("AI 연구소 중 처음으로 1차 재무가 공개됐습니다. GAAP 영업손익은 2026년 2분기 +9.7억, 3분기 -5.7억으로 손익분기 부근입니다. "
                    "최종 투자설명서(상장 확정, 2026-11-19) 기준입니다. 상장 후 첫 10-Q나 실적 공시가 나오면 갱신합니다. OpenAI 등 다른 연구소는 공시가 없어 이 한 곳이 AI 연구소 전체를 대표하지는 않습니다. 판정은 하지 않습니다.")
        with a2:
            st.markdown("**CoreWeave 유통시장 신용 스트레스** (언론 보도, 판정 없음)")
            cs = pd.DataFrame(end_demand.CRWV_STRESS, columns=["일자", "수치", "내용", "출처"])
            st.dataframe(cs, hide_index=True, width="stretch", column_config={"출처": st.column_config.LinkColumn(display_text="보기")})
            ui.note("F10은 신규 발행 쿠폰(9.625%)만 봐서 유통시장에서의 스트레스를 반영하지 못합니다. 아래 수치는 CNBC가 Deutsche Bank를 인용해 보도한 값을 "
                    "원문에서 확인해 옮겼으며, 자동으로 갱신되지 않고 숫자가 확인되는 새 보도가 있을 때만 추가합니다. 2026-11-06 보도에 따르면 NVIDIA CDS 약 139bp, Oracle 약 298bp입니다.")
    # ── 더 보기 (원본 400~412행)

    sc_ = load("results/ai_scorecard.json")
    if sc_:
        with st.expander(f"전향 성적표 — 기록 {sc_['snapshots']}일, 결과 확정 {sc_['matured']}일"):
            st.caption("지금까지의 시험은 모두 사후 분석이라, 매일 기록한 신호를 이후 실제 결과로 채점합니다. 결과는 기록일 이후 63거래일 안에 QQQ가 10% 이상 빠졌는지이고, "
                       "63거래일이 지나야 확정됩니다. 확정일이 60일 미만이면 판단하지 않습니다(docs/AI_PROFITABILITY.md 2026-11-25 사전 등록).")
            if not sc_["matured"]:
                st.info(f"아직 확정된 날이 없습니다. 첫 기록일 {sc_['first_snapshot']}의 결과는 약 3개월 뒤에 확정됩니다.")
            else:
                stt = pd.DataFrame([{"신호": k, "켜진 확정일": v["on"], "−10% 이어진 비율": None if v["rate"] is None else round(v["rate"] * 100)}
                                    for k, v in sc_["signals"].items()])
                st.dataframe(stt, hide_index=True, width="stretch")
                ui.note(f"기준률(모든 확정일) {sc_['base_rate']:.0%}. 날짜가 겹쳐 독립 표본이 아닙니다." + ("" if sc_["enough"] else " 확정일이 아직 적어 판단하지 않습니다."))
    # ── 더 보기 (원본 436~705행)

    # ── 안전성(신용) ───────────────────────────────────────────────────────────
    if slt is not None:
        srcc = load("views/ai_roic_company.parquet")
        sm = load("views/ai_merton_history.parquet")
        sv = load("views/ai_merton_vs_issued.parquet")
        soas = load("views/ai_credit_oas.parquet")
        st.markdown("#### 안전성 — 빚을 감당할 수 있나 (CDS를 대신하는 신용 지표)")
        st.markdown(ui.safety_table(slt, srcc), unsafe_allow_html=True)
        ui.note('<p class="note">억 달러. <b>CDS 시세는 무료 데이터가 없어</b> 공시(부채·리스·현금·이자)와 가격으로 대신 계산합니다. '
                    '<b>유동성 런웨이</b> = 현금 ÷ (FCF 적자 + 12개월 내 원금 만기): 신규 조달 없이 버틸 수 있는 기간(미사용 한도·계약 자금 미반영). '
                    '<b>RPO ÷ 부채</b>: 계약 매출잔고가 부채+리스의 몇 배인가(고객 신용도는 반영 안 됨). '
                    '<b>세후 영업이익 증가 ÷ 추가 CAPEX</b>는 2022년 대비 회사 전체 변화의 비율입니다.</p>')
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**주가로 추정한 신용 스트레스** (Merton 5년 내재 스프레드, bp · CDS 아님)")
            if sm is not None:
                fig = go.Figure()
                for tk, nm in (("ORCL", "Oracle"), ("CRWV", "CoreWeave")):
                    g = sm[sm.ticker == tk].dropna(subset=["spread_bp"]).sort_values("date")
                    fig.add_scatter(x=g.date, y=g.spread_bp, name=nm, mode="lines+markers")
                fig.update_yaxes(type="log", title="bp (로그)")
                plot(fig, 300)
            ui.note('<p class="note">주식가치·변동성·부채·리스로 계산한 모형값입니다. 실제 신규 발행과 비교하면 수준이 맞지 않아(Oracle은 낮게, CoreWeave는 2배 이상 높게) '
                        '<b>수준이 아니라 방향만 참고</b>하세요. 빅테크 4사는 거의 0이라 그리지 않았습니다.</p>')
        with g2:
            st.markdown("**신용등급대별 시장 스프레드** (ICE BofA OAS, bp · 최근 3년 범위)")
            if soas is not None and len(soas):
                fig = go.Figure()
                fig.add_bar(x=soas.bucket, y=soas.max3y - soas.min3y, base=soas.min3y, name="3년 범위", marker_color="rgba(100,116,139,0.35)")
                fig.add_scatter(x=soas.bucket, y=soas.now, mode="markers+text", name="지금", marker=dict(size=13, color="#f59e0b"),
                                text=[f"{v:,.0f} ({p:.0f}백분위)" for v, p in zip(soas.now, soas.pct)], textposition="middle right")
                plot(fig, 300)
            _hi = soas.sort_values("pct", ascending=False).iloc[0] if soas is not None and len(soas) else None
            ui.note('<p class="note">Oracle은 BBB급, CoreWeave는 HY(BB~B)급에 가까운 조달 환경입니다.' + ("" if _hi is None else f" 지금 3년 범위에서 가장 높은 쪽은 {_hi.bucket}({_hi.pct:.0f}백분위)입니다.") + '</p>')

        shs = load("views/ai_safety_history.parquet")
        simp = load("views/ai_safety_impact.parquet")
        if shs is not None and simp is not None and len(simp):
            st.markdown("#### 추세 — 좋아지고 있나, 나빠지고 있나 (1년 전 대비)")
            st.markdown(ui.trend_table(simp), unsafe_allow_html=True)
            k1, k2, k3 = st.columns(3, gap="large")
            colr = {"BIG4": "#5b8def", "ORCL": "#e08a1e", "CRWV": "#ee5555"}
            nmr = {"BIG4": "Big4 합계", "ORCL": "Oracle", "CRWV": "CoreWeave"}
            with k1:
                st.markdown("**순부채(리스 포함) ÷ 영업현금흐름** (배)")
                fig = go.Figure()
                for tk in ("BIG4", "ORCL", "CRWV"):
                    g = shs[(shs.ticker == tk)].dropna(subset=["nd_ocf"])
                    fig.add_scatter(x=g.pe, y=g.nd_ocf.clip(upper=25), name=nmr[tk], mode="lines+markers", line=dict(color=colr[tk]))
                plot(fig, 270)
            with k2:
                st.markdown("**이자비용 ÷ 영업이익** (%, 이익이 이자로 나가는 몫)")
                fig = go.Figure()
                for tk in ("BIG4", "ORCL"):
                    g = shs[(shs.ticker == tk)].dropna(subset=["int_ebit"])
                    fig.add_scatter(x=g.pe, y=g.int_ebit * 100, name=nmr[tk], mode="lines+markers", line=dict(color=colr[tk]))
                plot(fig, 270)
                ui.note('<p class="note">CoreWeave는 영업적자라 비율을 낼 수 없습니다(이자가 이익을 전부 넘음).</p>')
            with k3:
                st.markdown("**유동성 런웨이** (년, 로그 눈금)")
                fig = go.Figure()
                for tk in ("BIG4", "ORCL", "CRWV"):
                    g = shs[(shs.ticker == tk)].replace([np.inf], np.nan).dropna(subset=["runway"])
                    fig.add_scatter(x=g.pe, y=g.runway, name=nmr[tk], mode="lines+markers", line=dict(color=colr[tk]))
                fig.update_yaxes(type="log")
                plot(fig, 270)
            ib, io, ic = (simp.set_index("ticker").loc[t] for t in ("BIG4", "ORCL", "CRWV"))
            st.markdown("#### 이 금융 조건이 AI 수익성에 주는 영향")
            ui.explain(
                f"- **빅테크 4사**: 이자비용은 1년 전보다 {ib.interest_yoy*100:+.0f}%이고 영업이익의 {ib.int_ebit*100:.1f}%입니다. "
                f"지난 1년 CAPEX 중 외부 자금(순부채 증가)으로 댄 몫은 {ib.debt_funded*100:.0f}%입니다.\n"
                f"- **Oracle (이익의 약 {io.int_ebit*100:.0f}%가 이자)**: 이자비용 {io.interest_yoy*100:+.0f}%, 영업이익 {io.ebit_yoy*100:+.0f}%, 이자보상은 {io.cov_1y:.1f}배 → {io['cov']:.1f}배입니다. "
                f"지난 1년 CAPEX의 {io.debt_funded*100:.0f}%를 빚·리스로 조달했습니다. 현금 런웨이는 {io.runway:.1f}년으로 신규 조달에 계속 의존합니다.\n"
                f"- **CoreWeave (이자가 이익을 모두 삼킴)**: 영업이익이 적자라 이자보상배율이 마이너스입니다. 이자는 +{ic.interest_yoy*100:.0f}% 늘었고(자산화된 이자 제외 보고치), 부채가 빠르게 늘어 순부채÷영업현금흐름은 개선됐지만({ic.nd_ocf_1y:.0f}배 → {ic.nd_ocf:.1f}배) 이는 영업현금흐름이 커진 덕입니다. "
                f"런웨이 {ic.runway:.2f}년으로 조달 시장이 닫히면 가장 먼저 영향을 받습니다.\n"
                "- **전달 경로**: 조달 금리 상승 → 이자비용 증가 → 영업이익 대비 이자 부담 상승 → 투자 속도 조절 압력. 빅테크는 이 경로가 약하고, 차입 의존 기업은 강합니다.")
            ui.note('<p class="note">이자·부채는 SEC 공시 값이며, CoreWeave는 이자 일부를 자산으로 처리해(자본화) 보고 이자가 실제 금리보다 낮게 나옵니다.</p>')

        smat = load("views/ai_debt_maturity.parquet")
        sval = load("views/ai_valuation.parquet")
        h1, h2 = st.columns(2, gap="large")
        with h1:
            st.markdown("**상환 일정 — 언제 얼마를 갚아야 하나** (공시된 원금 만기, 억 달러)")
            if smat is not None and len(smat):
                fig = go.Figure()
                cols = {"1년 이내": "#ee5555", "2년차": "#e08a1e", "3년차": "#e0b41e", "4년차": "#8bc34a", "5년차": "#5b8def", "5년 초과": "#64748b"}
                for tk, nm in (("ORCL", "Oracle"), ("CRWV", "CoreWeave")):
                    g = smat[smat.ticker == tk]
                    for bk, col in cols.items():
                        v = g[g.bucket == bk].amount
                        fig.add_bar(name=bk, x=[nm], y=[float(v.iloc[0]) / 1e8 if len(v) else 0.0], marker_color=col, showlegend=(tk == "ORCL"), legendgroup=bk)
                fig.update_layout(barmode="stack")
                plot(fig, 320)
                _o = smat[(smat.ticker == "ORCL") & (smat.bucket != "5년 초과")].amount.sum() / 1e8
                ui.note(f'<p class="note">Oracle은 앞으로 5년 안에 약 {_o:,.0f}억 달러, 그 뒤 {smat[(smat.ticker=="ORCL")&(smat.bucket=="5년 초과")].amount.iloc[0]/1e8:,.0f}억 달러가 만기입니다. '
                            '대부분 차환(새 빚으로 갚기)이 전제라, 시장이 닫히면 이 사다리가 부담이 됩니다. 기준일은 각 회사의 최신 10-K입니다.</p>')
        with h2:
            st.markdown("**시장은 이 회사들을 어떻게 값매기나** (밸류에이션·시장 스트레스)")
            if sval is not None and len(sval):
                st.markdown(ui.valuation_table(sval), unsafe_allow_html=True)
                ui.note('<p class="note">시총 = 최근 종가 × 최근 희석 주식수. FCF 수익률이 마이너스면 잉여현금흐름이 적자라는 뜻입니다. '
                            '<b>CAPEX ÷ 시총</b>이 클수록 시총에 비해 투자 규모가 크다는 뜻으로, Oracle·CoreWeave에서 두드러집니다. '
                            '주가가 52주 고점에서 내려온 폭(Oracle ' + f"{sval[sval.ticker=='ORCL'].dd52.iloc[0]*100:.0f}%, CoreWeave {sval[sval.ticker=='CRWV'].dd52.iloc[0]*100:.0f}%" + ')만큼 시장이 이 투자·차입 구조를 낮게 평가하고 있을 수 있습니다.</p>')
        if sv is not None and len(sv):
            with st.expander("주가 기반 추정은 실제 발행 조건과 얼마나 맞나 (검증)"):
                vv = sv.copy()
                vv["비율(추정÷실제)"] = vv.merton_bp / vv.issued_bp
                st.dataframe(pd.DataFrame({"회사": vv.ticker, "발행일": pd.to_datetime(vv.date).dt.strftime("%Y-%m-%d"), "실제 발행 스프레드 bp(CoreWeave는 쿠폰−UST 5Y)": vv.issued_bp.round(0),
                                           "같은 시점 Merton bp": vv.merton_bp.round(0), "비율(추정÷실제)": vv["비율(추정÷실제)"].round(2)}), hide_index=True, width="stretch")
                ui.note('<p class="note">표본이 5건뿐이라 상관을 내지 못합니다. Oracle은 실제보다 훨씬 낮게(과거 부채가 적게 반영된 시점), CoreWeave는 약 2.3배 높게 나왔습니다. '
                            '그래서 이 지표는 <b>참고</b> 등급이며, 같은 회사의 추세 변화만 봅니다.</p>')

    # ── 다음 ────────────────────────────────────────────────────────────────────
    ui.stage("다음", "향후 12개월 가정별 시나리오와 점검 지표")
    fp = load("views/ai_forecast.parquet")
    fe = load("views/ai_forecast_eval.parquet")
    fn = load("views/ai_forecast_negatives.parquet")
    if fp is not None:
        P = fp.set_index("metric")
        _e = pd.Timestamp(P.loc["capex"].last_q_end)
        st.markdown(badge("최근 증가율 지속 가정", "info") + badge("단서", "warn") + f"**Big4 다음 12개월 ({(_e + pd.offsets.MonthBegin(1)):%Y-%m} ~ {(_e + pd.DateOffset(months=12)):%Y-%m})**", unsafe_allow_html=True)
        fc = P.loc["fcf"]
        ui.explain(f'<p class="lede">지금 증가율이 그대로 이어지면 다음 12개월에 Big4는 <b>CAPEX {P.loc["capex"].proj/1e8:,.0f}억 달러({P.loc["capex"].growth*100:+.0f}%)</b>, '
                    f'매출 {P.loc["revenue"].proj/1e8:,.0f}억({P.loc["revenue"].growth*100:+.0f}%), 영업현금흐름 {P.loc["ocf"].proj/1e8:,.0f}억({P.loc["ocf"].growth*100:+.0f}%)입니다. '
                    f'그러면 <b>잉여현금흐름은 {fc.now_ttm/1e8:,.0f}억 → 약 {fc.proj/1e8:,.0f}억 달러</b>(범위 {fc.lo/1e8:,.0f} ~ {fc.hi/1e8:,.0f})로 계산됩니다. '
                    f'가장 최근 분기({_e:%Y-%m})만 보면 이미 영업현금흐름 {P.loc["ocf"].last_q/1e8:,.0f}억 − CAPEX {P.loc["capex"].last_q/1e8:,.0f}억 = 약 {fc.last_q/1e8:,.0f}억 달러입니다. <b>이 계산은 전망이 아니라 최근 속도를 그대로 늘린 값입니다.</b> 증권가의 2027년 CAPEX 증가율 추정은 {" · ".join(f"{x[3]:+d}%({x[0]})" for x in capex_guide.STREET)}로 이보다 훨씬 낮습니다.</p>', "ⓘ 전망 해설")
        f1, f2 = st.columns([1.25, 1], gap="large")
        with f1:
            st.markdown(ui.forecast_table(fp), unsafe_allow_html=True)
            ui.note('<p class="note"><b>방법</b>: 최근 분기의 전년동기비 증가율이 최근 4분기 합계에 그대로 이어진다고 가정. 5개 단순 방법을 같은 원점에서 비교해 가장 덜 치우친 것을 골랐고, '
                        '그 방법의 과거 오차(RMSE)를 범위 폭으로 씁니다. 4분기 창이 겹쳐 독립 표본은 약 9개라 범위는 거친 추정입니다. '
                        '<b>CAPEX는 2023년 이후 실제가 전망보다 약 15% 컸고</b>(위쪽 위험), FCF 전망은 최근 실제보다 높게 나오는 경향(12%p)이 있어 아래쪽 위험이 있습니다.</p>')
        with f2:
            fig = go.Figure()
            _h = hist[hist.ticker == "BIG4"].sort_values("period_end")
            _h = _h[_h.period_end >= "2021-01-01"]
            _t1 = _e + pd.DateOffset(months=12)
            for k, nm, col, ycol in [("capex", "CAPEX", "#f97316", "capex_ttm"), ("ocf", "영업현금흐름", "#22a55a", "ocf_ttm"), ("fcf", "잉여현금흐름", "#5b8def", "fcf_ttm")]:
                fig.add_scatter(x=_h.period_end, y=_h[ycol] / 1e8, name=nm, mode="lines", line=dict(color=col, width=2.6))
                fig.add_scatter(x=[_e, _t1], y=[P.loc[k].now_ttm / 1e8, P.loc[k].proj / 1e8], name=nm + " 전망", mode="lines+markers", showlegend=False,
                                line=dict(color=col, width=2.2, dash="dot"),
                                error_y=dict(type="data", symmetric=False, visible=True, array=[0, (P.loc[k].hi - P.loc[k].proj) / 1e8], arrayminus=[0, (P.loc[k].proj - P.loc[k].lo) / 1e8]))
            fig.add_vline(x=_e, line_dash="dot", line_color="rgba(138,153,163,.6)")
            plot(fig, 300)
            ui.note("실선은 공시된 12개월 합, 점선은 최근 증가율 지속 가정(과거 오차 범위 막대)입니다. 세로 점선이 마지막 공시 분기입니다.")
        if fn is not None:
            with st.expander("더 정교한 예측 변수는 기준선을 넘지 못했습니다 (수주잔고·NVIDIA 매출·평균회귀 모델)"):
                st.dataframe(pd.DataFrame({"검정": fn.test, "표본": fn.n, "결과": fn.result, "판정": fn.verdict, "이유": fn.why}), hide_index=True, width="stretch")
        ui.note('<p class="note">아래 두 도구는 이 기준선 대신 <b>직접 가정</b>을 넣어 보는 시나리오(왼쪽)와, 다음에 확인될 선행 지표(오른쪽)입니다.</p>')

    ui.note('<p class="note">이 지표들은 주가를 예측한 적이 없습니다(이벤트 스터디에서 CAPEX 가속·감속이 반도체 수익을 구분하지 못함). '
                '대신 가정을 직접 넣어 결과를 보는 산식 시나리오와, 다음에 확인될 선행 지표를 제공합니다.</p>')

    fin_in = load("views/ai_fin_inputs.parquet")
    trans = load("views/ai_transmission.parquet")
    if fin_in is not None and len(fin_in):
        @st.fragment
        def fin_sim():
            from src.ai import safety as SF
            st.markdown(badge("산식 시나리오", "info") + "**자금 조달 경로 — 지금 속도가 5년 이어지면 (Oracle·CoreWeave)**", unsafe_allow_html=True)
            pick = st.segmented_control("회사", ["Oracle", "CoreWeave"], default="Oracle", key="fin_pick", label_visibility="collapsed")
            row = fin_in[fin_in.name == (pick or "Oracle")].iloc[0].to_dict()
            hs_ = shs[shs.ticker == row["ticker"]].sort_values("pe")
            e_chg = float(hs_.ebit.iloc[-1] - hs_.ebit.iloc[-5]) / 1e8 if len(hs_) >= 5 else 0.0
            c1, c2, c3 = st.columns(3)
            with c1:
                fcf_y = st.slider("연 FCF (억 달러) — 기본: 최근 분기×4", -800, 300, int(round(row["fcf_runrate"] / 1e8)), key=f"fs_f_{row['ticker']}")
                imp_f = st.slider("FCF 연간 개선 (억 달러)", 0, 300, 0, key=f"fs_i_{row['ticker']}")
            with c2:
                nr = st.slider("신규 조달 금리 (%) — 기본: 최근 발행 쿠폰", 3.0, 14.0, round(row["new_rate"] * 100, 1), 0.1, key=f"fs_n_{row['ticker']}")
                e_imp = st.slider("영업이익 연간 증가 (억 달러)", -50, 300, 0, key=f"fs_e_{row['ticker']}")
            with c3:
                mc = st.slider("유지할 최소 현금 (억 달러)", 0, 800, int(round(row["cash"] / 1e8)), key=f"fs_c_{row['ticker']}")
                st.caption(f"참고: 최근 1년 영업이익 변화 {e_chg:+,.0f}억/년 · 기존 부채 금리 {row['old_rate']*100:.1f}%")
            o = SF.simulate(row, fcf_y * 1e8, imp_f * 1e8, nr / 100, None, e_imp * 1e8, mc * 1e8)
            fig = go.Figure()
            fig.add_bar(x=[f"{k}년 뒤" for k in o.year], y=o.debt / 1e8, name="총부채", marker_color="#5b8def")
            fig.add_bar(x=[f"{k}년 뒤" for k in o.year], y=o.borrow / 1e8, name="그해 신규 조달", marker_color="#ee5555")
            fig.add_scatter(x=[f"{k}년 뒤" for k in o.year], y=o["cov"], name="이자보상배율(오른쪽)", mode="lines+markers", yaxis="y2", line=dict(color="#f59e0b", width=3))
            fig.update_layout(barmode="group", yaxis2=dict(overlaying="y", side="right", title="배", showgrid=False))
            a, b = st.columns([1.2, 1], gap="large")
            with a:
                plot(fig, 300)
            with b:
                tb = pd.DataFrame({"연차": [f"{k}년" for k in o.year], "FCF": (o.fcf / 1e8).round(0), "원금 만기": (o.maturity / 1e8).round(0), "신규 조달": (o.borrow / 1e8).round(0),
                                   "총부채": (o.debt / 1e8).round(0), "이자": (o.interest / 1e8).round(0), "이자보상": o["cov"].round(1)})
                st.dataframe(tb, hide_index=True, width="stretch", height=230)
            tot = o.borrow.sum() / 1e8
            last = o.iloc[-1]
            lc = float(last["cov"])
            cov_txt = "적자" if (lc != lc or lc < 0) else "%.1f배" % lc
            st.markdown(f"**{pick}**: 이 가정이면 5년간 **신규 조달 약 {tot:,.0f}억 달러**가 필요하고, 부채는 {row['debt']/1e8:,.0f}억 → {last.debt/1e8:,.0f}억, 이자는 {row['interest']/1e8:,.0f}억 → {last.interest/1e8:,.0f}억, "
                        f"이자보상은 {cov_txt}가 됩니다 (영업이익 연 {e_imp:+,}억 달러 가정).")
            ui.note('<p class="note">예측이 아니라 산식입니다. 기본값은 \"현재 속도 유지\"(영업이익 정체)라 보수적이며, 영업이익이 최근처럼 늘면(위 참고치를 슬라이더에 입력) 결과가 크게 달라집니다. '
                        '미사용 신용한도·자산 매각·증자·고객 선급금은 반영하지 않았고, 조달 시장이 열려 있다는 전제입니다.</p>')
        fin_sim()
    if trans is not None and len(trans):
        with st.expander("차입 의존 기업·신용시장의 스트레스는 AI 공급망을 앞서가나 (검증 결과: 아니오)"):
            cj = load("views/ai_transmission.json") or {}
            tt = trans.copy()
            st.dataframe(pd.DataFrame({"신호": tt.signal, "결과": tt.target, "표본": tt.n, "유효표본": tt.n_eff.round(0), "상관": tt["corr"].round(2), "t(겹침 보정)": tt.t.round(1),
                                       "전반": tt.corr_h1.round(2), "후반": tt.corr_h2.round(2)}), hide_index=True, width="stretch")
            ui.note(f'<p class="note">어떤 조합도 |t|가 2에 못 미쳐 <b>선행 관계는 확인되지 않았습니다(참고)</b>. 반면 같은 날 움직임은 꽤 같이 갑니다'
                        f'(2025-04~ 일별 상관: CoreWeave–NVIDIA {cj.get("CRWV-NVIDIA", float("nan")):.2f}, Oracle–NVIDIA {cj.get("ORCL-NVIDIA", float("nan")):.2f}). '
                        '즉 신용 스트레스가 공급망 약세를 미리 알려 주기보다, 같은 \"AI 트레이드\" 안에서 함께 움직입니다. CoreWeave 표본은 유효 14개뿐입니다.</p>')

    e1, e2 = st.columns(2, gap="large")
    with e1:
        @st.fragment
        def scenario():
            st.markdown(badge("산식 시나리오", "info") + "**12개월 뒤 Big4의 CAPEX와 영업현금흐름**", unsafe_allow_html=True)
            cur_c = float(np.clip(B.capex_yoy * 100, -20, 120))
            ocf_y = hist[hist.ticker == "BIG4"].dropna(subset=["ocf_yoy"]).sort_values("period_end").iloc[-1].ocf_yoy * 100
            cg = st.slider("CAPEX 증가율 (%)", -20, 120, int(round(cur_c)), key="sc_c")
            og = st.slider("영업현금흐름 증가율 (%)", -20, 80, int(round(float(np.clip(ocf_y, -20, 80)))), key="sc_o")
            cx, ox = B.capex_ttm * (1 + cg / 100), B.ocf_ttm * (1 + og / 100)
            m1, m2, m3 = st.columns(3)
            m1.metric("CAPEX", f"{cx/1e8:,.0f}억 달러", f"{(cx-B.capex_ttm)/1e8:+,.0f}")
            m2.metric("영업현금흐름", f"{ox/1e8:,.0f}억 달러", f"{(ox-B.ocf_ttm)/1e8:+,.0f}")
            m3.metric("잉여현금흐름", f"{(ox-cx)/1e8:,.0f}억 달러", f"{((ox-cx)-B.fcf_ttm)/1e8:+,.0f}")
            ratio = cx / ox
            st.markdown(f"CAPEX/영업현금흐름 <b>{B.capex_ocf*100:.0f}% → {ratio*100:.0f}%</b>. "
                        + ("영업현금흐름보다 투자가 커져 부채·증자 의존이 늘어납니다." if ratio > 1 else
                           "영업현금흐름으로 감당 가능한 범위입니다." if ratio < 0.85 else "여유가 거의 없는 구간입니다."), unsafe_allow_html=True)
            ui.note('<p class="note">슬라이더 기본값은 최근 12개월의 실제 증가율입니다. 단순 곱셈이라 투자 시점 지연·감가상각·자사주 매입은 반영하지 않습니다.</p>')
        scenario()
    with e2:
        st.markdown(badge("선행 지표", "info") + "**대만 AI 공급망 월매출** (전년 동월 대비 %)", unsafe_allow_html=True)
        if tw is not None and len(tw):
            lm = tw.sort_values("month").groupby("ticker").tail(1).sort_values("yoy")
            fig = go.Figure(go.Bar(x=lm.yoy, y=lm["name"].str.split("(").str[0], orientation="h", marker_color=np.where(lm.yoy >= 20, "#22a55a", "#e08a1e"),
                                   text=[f"{v:+.0f}%" for v in lm.yoy], textposition="outside"))
            fig.update_xaxes(range=[0, max(130, lm.yoy.max() * 1.15)])
            plot(fig, 300, legend=False)
            ui.note(f'<p class="note">{lm.month.max().strftime("%Y-%m")}월 기준. 하이퍼스케일러 투자가 공급사 매출로 가는 속도를 분기 공시보다 1~2개월 먼저 보여줍니다. '
                        f'이력은 수집을 시작한 시점부터 쌓입니다. 다음 확인: 매월 10일경, 분기 공시는 1·4·7·10월 말.</p>')

    gpu_p = load("results/ai_gpu_rental.parquet")
    gpu_l = load("results/ai_gpu_latest.parquet")
    if gpu_p is not None and gpu_l is not None and len(gpu_l):
        ui.stage("현재", "GPU 임대가격은 공급과잉을 말하고 있나", "게시가격 기준 · 공급과잉 3가지를 구분")
        f15 = fl.get("F15")
        if f15:
            st.markdown(badge(f15["level"], level_kind(f15["level"])) + f"**F15 {f15['title']}** — {f15['text']}", unsafe_allow_html=True)
        g1, g2 = st.columns([1, 1.2], gap="large")
        with g1:
            st.markdown("**GPU별 시간당 임대가격** (달러, 전 세계 공급업체 평균)")
            st.dataframe(pd.DataFrame({"GPU": gpu_l.gpu, "온디맨드": gpu_l.od.round(2), "7일 변화%": (gpu_l.od_7d * 100).round(1), "스팟": gpu_l.spot.round(2),
                                       "스팟/온디맨드%": (gpu_l.spot_ratio * 100).round(0), "1년 약정 호가": gpu_l.yr1.round(2)}), hide_index=True, width="stretch")
        with g2:
            st.markdown("**온디맨드 가격 추이** (수집 시작 시점 = 100)")
            gp = gpu_p.set_index("day")
            fig = go.Figure()
            for g, col in [("H100", "#8a99a3"), ("H200", "#5b8def"), ("B200", "#f97316"), ("B300", "#ee5555")]:
                sr = gp[f"{g}|OD"].dropna()
                fig.add_scatter(x=sr.index, y=sr / sr.iloc[0] * 100, name=g, mode="lines+markers", line=dict(color=col, width=2.4))
            plot(fig, 260)
        ui.note("<p class=\"note\">공급과잉은 세 가지로 나뉩니다. <b>① 생산 과잉</b>(만든 GPU를 안 사감) · <b>② 가동 과잉</b>(팔렸지만 데이터센터에서 놀고 있음) · "
            "<b>③ 투자 과잉</b>(가동률은 높아도 AI 수익으로 투자비를 못 갚음). 임대가격은 ②를 가장 직접 보여주고, ③은 위 CAPEX·FCF·조달 신호가, ①은 HBM·GPU 주문(무료 데이터 없음)이 봅니다.<br>"
            "<b>한계</b>: 이 값은 공급업체가 <b>게시한 가격</b>이지 체결가가 아닙니다. 1년 약정 호가(약 5달러)는 실제 계약가(SemiAnalysis 조사 H100 1년 계약 2.35달러, 유료)와 큰 차이가 있어 수준이 아니라 <b>방향</b>만 봅니다. "
            "공개 일별 이력이 2026-10-26부터라 35일이 쌓이기 전에는 F15를 판정하지 않으며(보류), 가동률·공급업체 차입 조건은 무료 데이터가 없습니다.</p>")

    with st.expander("경영진이 직접 공개한 AI 수치 (원문, 신뢰 등급 A)"):
        dd = disc.sort_values("filed", ascending=False).head(10)
        st.dataframe(pd.DataFrame({"회사": dd.ticker, "분기": dd.quarter_end.dt.strftime("%Y-%m"), "원문": dd.text}), hide_index=True, width="stretch")
    with st.expander("신호 규칙과 현재 판정"):
        for i in sorted(fl, key=lambda x: int(x[1:])):
            f = fl[i]
            st.markdown(badge(f["level"], level_kind(f["level"])) + f"**{i} {f['title']}** — {f['text']}", unsafe_allow_html=True)
