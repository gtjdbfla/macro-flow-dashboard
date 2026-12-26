"""핵심 현황: 결론 → 매크로 흐름 → AI 수익성 4줄 → 연결 → 앞으로 → 보유 종목.
한 지표는 한 곳에만 둔다. 숫자마다 현재 값·방향·기준선을 붙이고, 기준선이 없는 숫자는 상세 페이지로 보낸다(docs/AI_PROFITABILITY.md 2026-12-15)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.ai import audit_grades, borrowers, breakeven, capex_guide, dep_wall, memory, portfolio
from src.ai.scenario import SCENARIOS, counts
from ui import badge, level_kind, load, load_parquet_dir, plot

meta = load("views/meta.json")
guide = load("results/ai_guide.json") or {}
snap, chg = guide.get("snapshot", {}), guide.get("changes", {})
ew = load("results/ai_early_warning.json") or {}
risk = load("results/risk_gauge.json") or {}
fobj = load("results/ai_flags.json") or {"flags": []}
fl = {f["id"]: f for f in fobj["flags"]}
lv = {k: v["level"] for k, v in fl.items()}
latest = load("results/ai_latest.parquet")
hist = load("results/ai_history.parquet")
cloud = load("results/ai_cloud_latest.parquet")
LT = latest.set_index("ticker") if latest is not None else None
B = LT.loc["BIG4"] if LT is not None and "BIG4" in LT.index else None
conds = snap.get("scenario") or []
OUTLOOK = {"caution": ("신중", "warn"), "mixed": ("혼재", "mid"), "supportive": ("우호", "good"), "pending": ("판단 보류", "mid")}

# 직접 관리하는 일정(날짜가 바뀌면 손으로 고친다). 마지막 칸은 이 일정이 확인하는 시나리오 조건.
EVENTS = (
    ("2026-12-31", "Fermi 착공 통지 기한", "보유 종목 개별 사건", "—"),
    ("2027-01 말~02 초", "빅테크 4사 4분기 실적", "2027 CAPEX 가이던스 vs FCF 0이 되는 증가율, 영업현금흐름. 가장 중요한 분기점", "A4"),
    ("2027-1분기", "Nscale Monarch 금융 마감(회사 기대 시점)", "NVIDIA 보증 여부, Anthropic 계약 유지. 지연되면 네오클라우드 자금 경색 신호", "B3"),
    ("2027-02 말", "NVIDIA 4분기 실적", "고객 지원성 약정 비율, 매출채권 회수 기간, 내부통제 결함 개선", "A3"),
    ("2027-03 하순", "Micron 회계 2분기 실적", "가이던스(매출 680억±15억·마진 87%) 달성, DRAM 계약가 방향 vs 현물가 하락", "B4"),
)
EVENTS = tuple(tuple(e) + ("—",) * (4 - len(e)) for e in EVENTS)  # 관련 조건을 빠뜨린 3칸 행도 표시되게
NEXT_EVENT = 1  # 결론 상자에 보여 줄 다음 분기점(EVENTS 순번, 손으로 고친다)
# 보유 종목이 어느 연결 고리에 묶여 있나(표시용 설명)
EXPOSURE = {"NVDA": "네오클라우드 조달 → 매출 인식 시점, 수요의 질(F16)", "000660.KS": "메모리 가격(현물·계약), NVIDIA·빅테크 CAPEX",
            "0173Y0.KS": "빅테크 CAPEX(데이터센터 네트워크)", "AIPO": "데이터센터 건설 속도·전력", "BE": "데이터센터 건설 속도·현장 전력",
            "FRMI": "개별 사건(착공 통지·임차인·자금 조달)"}

st.title("핵심 현황")
try:
    ui.freshness(meta)
except Exception:
    pass


# ── 0. 결론 ────────────────────────────────────────────────────────────────
def _change_lines():
    out = []
    names = {x["id"]: x["name"] for x in ew.get("indicators", [])}
    word = {"green": "초록", "yellow": "노랑", "red": "빨강", "na": "미입력"}
    for c in chg.get("scenario_changes", []):
        out.append(f"시나리오 {c['id']} {c['text']}: {'충족' if c['to'] else ('판정 불가' if c['to'] is None else '해제')}")
    for c in chg.get("flag_changes", []):
        out.append(f"{c['id']} {fl.get(c['id'], {}).get('title', '')}: {c['from']} → {c['to']}")
    mname = {"rates": "실질금리", "credit": "신용", "liquidity": "유동성", "labor": "고용", "inflation": "물가"}
    mword = {"adverse": "부담", "neutral": "중립", "supportive": "우호", "stale": "지연", "missing": "자료 부족"}
    for c in chg.get("macro_changes", []):
        out.append(f"매크로 {mname.get(c['name'], c['name'])}: {mword.get(c['from'], c['from'])} → {mword.get(c['to'], c['to'])}")
    for c in chg.get("early_changes", []):
        if c.get("kind") == "지표":
            out.append(f"조기경보 {names.get(c['id'], c['id'])}: {word.get(c['from'], c['from'])} → {word.get(c['to'], c['to'])}")
    m = chg.get("market", {})
    if m.get("spx"):
        out.append(f"S&P 500 {m['spx']['from']:,.0f} → {m['spx']['to']:,.0f} ({m['spx']['to'] / m['spx']['from'] - 1:+.1%})"
                   + (f" · VIX {m['vix']['from']:.1f} → {m['vix']['to']:.1f}" if m.get("vix") else ""))
    return out


sg = ew.get("stage", {})
mo = OUTLOOK.get((snap.get("macro") or {}).get("outlook", "pending"))
cn = counts(conds) if conds else {}
sc_txt = " · ".join(f"{k} {SCENARIOS[k][0]} <b>{v['met']}/{v['known']}</b>"
                    + (f" <span class='muted'>(판정 불가 {v['total'] - v['known']})</span>" if v["total"] > v["known"] else "") for k, v in cn.items())
lines = _change_lines()
nx = EVENTS[min(NEXT_EVENT, len(EVENTS) - 1)]
st.markdown(
    f'<div class="sum"><div><span class="t">지금</span> {badge("시장 단계 " + sg.get("name", "-"), "warn" if sg.get("code", 0) >= 2 else "mid")} '
    f'{badge("매크로 " + mo[0], mo[1])} <span class="muted">{sg.get("why", "")}</span></div>'
    + (f'<div><span class="t">시나리오 조건 충족</span> {sc_txt}</div>' if sc_txt else "")
    + f'<div><span class="t">지난 비교일({chg.get("base") or "-"}) 이후 바뀐 것</span><br>'
    + ("<br>".join("· " + x for x in lines[:6]) if lines else "· 상태가 바뀐 항목 없음") + "</div>"
    + f'<div><span class="t">다음 분기점</span> {nx[0]} {nx[1]} → 조건 {nx[3]} 확인</div></div>', unsafe_allow_html=True)
ui.note("'과거 점검' 열: 검증됨·없음은 1999~2026 QQQ 하락 점검(또는 2010~ SOXX 점검) 결과, 검정 불가는 자료가 3년 이하라 점검하지 못한 것입니다(대부분 AI 전용 자료). "
        "시나리오 조건 충족 개수는 예측이 아니라 어느 갈래의 조건이 켜져 있는지 세는 것입니다. A(수요 유지)와 B(자금 경색·가격 하락)는 동시에 진행될 수 있습니다. "
        "판정 불가는 자료가 아직 없는 조건입니다(예: 1월 말 발표될 CAPEX 가이던스). 조건과 기준은 docs/AI_PROFITABILITY.md(2026-12-15)에 먼저 등록했습니다.")


# ── 1. 매크로 흐름 ──────────────────────────────────────────────────────────
def _fred(sid):
    d = load_parquet_dir(f"fred_{sid}.parquet")
    return d["value"].dropna().sort_index() if d is not None else pd.Series(dtype=float)


def _core_cpi():
    d = load_parquet_dir("fredv_CPILFESL.parquet")
    if d is None:
        return pd.Series(dtype=float)
    s = d.sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index().asfreq("MS")
    return (s.pct_change(12, fill_method=None) * 100).dropna()


def _core_cpi_mom():
    d = load_parquet_dir("fredv_CPILFESL.parquet")
    if d is None:
        return pd.Series(dtype=float)
    s = d.sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index().asfreq("MS")
    return (s.pct_change(1, fill_method=None) * 100).dropna()


def _ago(s, months):
    past = s.loc[:s.index[-1] - pd.DateOffset(months=months)]
    return past.iloc[-1] if len(past) else np.nan


hy, two, upper, ten, claims = _fred("BAMLH0A0HYM2"), _fred("DGS2"), _fred("DFEDTARU"), _fred("DGS10"), _fred("IC4WSA")
spread2 = (two - upper.reindex(two.index, method="ffill")).dropna() if len(two) and len(upper) else pd.Series(dtype=float)
sahm = _fred("SAHMREALTIME")
hy_low = hy.tail(252).min() if len(hy) else np.nan
ROWS = [  # (이름, 시계열, 값 형식, 변화 형식, 기준선, 기준을 넘었나)
    ("근원 CPI 전월비", _core_cpi_mom(), "{:+.2f}%", "{:+.2f}%p", "월 0.2% 이상이면 부담, 0.3% 이상이면 빨강(조기경보 EW9)", lambda s: s.iloc[-1] >= 0.2),
    ("2년물 − 정책금리 상단", spread2, "{:+.2f}%p", "{:+.2f}%p", "0보다 크면 시장이 추가 인상 쪽을 반영", lambda s: s.iloc[-1] > 0),
    ("10년물 국채", ten, "{:.2f}%", "{:+.2f}%p", "5% 넘으면 경고(조기경보 EW1)", lambda s: s.iloc[-1] >= 5.0),
    ("하이일드 스프레드", hy, "{:.2f}%", "{:+.2f}%p", f"1년 최저 {hy_low:.2f}%보다 +1.0%p면 악화 신호, +1.5%p면 시나리오 B1", lambda s: s.iloc[-1] - hy_low >= 1.0),
    ("실업수당 청구(4주 평균)", claims / 10000, "{:.1f}만 건", "{:+.1f}만",
     f"삼의 법칙 0.5 이상이면 침체 신호(현재 {sahm.iloc[-1]:+.2f})" if len(sahm) else "삼의 법칙 0.5 이상이면 침체 신호",
     lambda s: bool(len(sahm)) and sahm.iloc[-1] >= 0.3),
]
st.markdown("### 1. 매크로 사이클과 흐름")
from scoring import policy_cycle
from src.ai import fedpath
_pc = policy_cycle.summary()
_mg = fedpath.market_gap()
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
    from scoring import fed_dots as _fdots
    _fs = _fdots.summary()
    if _fs:
        _dcm = _fdots.decompose_10y()
        if len(_dcm):
            _b, _n = _dcm.loc["2025-06-01":"2025-06-30"].mean(), _dcm.iloc[-1]
            _lines.append(f"**10년물 {_n.y10:.2f}%**: 기대 경로 {_n.expected_path:.2f} + 기간프리미엄 {_n.tp:.2f}. 2025-06 이후 {_n.y10 - _b.y10:+.2f}%p 중 기간프리미엄 {_n.tp - _b.tp:+.2f}, 실질금리 {_n.real - _b.real:+.2f}, 기대인플레 {_n.be - _b.be:+.2f}.")
    if "bs_13w" in _pc:
        _lines.append(f"**연준 자산**: 13주 {_pc['bs_13w']:+.1%} " + ("(축소 중)" if _pc["bs_13w"] < -0.005 else ("(확대 중)" if _pc["bs_13w"] > 0.005 else "(거의 그대로)")) + ".")
    st.markdown(f"**연준 사이클** {badge(_pc['phase'], _kind)}<br>" + "<br>".join("· " + x for x in _lines), unsafe_allow_html=True)
    try:
        from scoring import fed_summary as _fsum
        _fr = _fsum.rows()
        _cn = _fsum.counts(_fr)
        st.markdown(f"**연준 방향 근거표** — 인상·동결 쪽 {_cn[_fsum.INC] + _cn[_fsum.HOLD]}개 · 인하 쪽 {_cn[_fsum.CUT]}개 · 그 밖 {_cn['그 밖']}개 <span class='muted'>(합산 점수 없음)</span>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(_fr), hide_index=True, width="stretch")
    except Exception as _e:
        st.caption(f"연준 방향 근거표를 만들지 못했습니다: {type(_e).__name__}")
    ui.note("국면 이름은 마지막 금리 변경의 방향과 그 뒤 지난 기간으로 정합니다(4개월 넘게 움직이지 않으면 '동결'). 정책금리는 2008년까지 목표금리, 이후 목표 범위 상단입니다. "
            "'언제 풀리나'는 과거 사이클 길이를 이번 마지막 변경일에 더한 참고 범위이지 예측이 아닙니다. 과거 인상 사이클은 6번뿐이고 시대마다 중립금리 수준이 달라 실질금리 비교도 대략적입니다. "
            "사이클 전체 표와 차트는 '매크로' 페이지에 있습니다.")
st.caption("다섯 지표 모두 올라갈수록 주식과 AI 투자 자금에 불리합니다. 3개월 변화가 방향이고, 오른쪽 기준선을 넘으면 판단이 바뀝니다.")
W = [1.5, 0.9, 0.9, 2.0, 2.6, 0.9]
for c, t in zip(st.columns(W), ["지표", "지금", "3개월", "12개월 추이", "기준선", "하락 구분력"]):
    c.markdown(f"<span class='muted'>{t}</span>", unsafe_allow_html=True)
for i, (name, s, fmt, dfmt, rule, crossed) in enumerate(ROWS):
    if len(s) < 2:
        continue
    d3 = s.iloc[-1] - _ago(s, 3)
    col = "#e5484d" if d3 > 0 else "#22a55a"
    c1, c2, c3, c4, c5, c6 = st.columns(W, vertical_alignment="center")
    c1.markdown(f"**{name}**")
    c2.markdown(f"{fmt.format(s.iloc[-1])}<br><span class='muted' style='font-size:.75rem'>{s.index[-1]:%Y-%m-%d}</span>", unsafe_allow_html=True)
    c3.markdown(f"<span style='color:{col}'>{'▲' if d3 > 0 else '▼'} {dfmt.format(d3)}</span>", unsafe_allow_html=True)
    with c4:
        w = s.loc[s.index[-1] - pd.DateOffset(months=12):]
        fig = go.Figure(go.Scatter(x=w.index, y=w.values, mode="lines", line=dict(color=col, width=2)))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        plot(fig, 52, legend=False, key=f"core_spark_{i}")
    c5.markdown((badge("기준 넘음", "bad") + " " if crossed(s) else "") + rule, unsafe_allow_html=True)
    _g = audit_grades.grade(audit_grades.MACRO_ROW_KEY.get(name)) or audit_grades.UNTESTED
    if name == "하이일드 스프레드":
        _g = f"{_g}(Baa 대용)"   # 하이일드 지수는 3년치뿐이라 Baa−10년 스프레드로 대신 점검
    c6.markdown(badge(_g, {"검증됨": "good", "단서": "warn"}.get(_g.split("(")[0], "mid")), unsafe_allow_html=True)
_spx = next((t for t in ew.get("trend", []) if t["ticker"] == "^GSPC"), None)
_br = next((i for i in ew.get("indicators", []) if i["id"] == "EW7"), None)
if _spx and _br:
    st.markdown("시장 위험 신호(과거 구분력 확인): "
                f"S&P 500 200일선 {'이탈' if _spx['state'] == '이탈' else '위'} ({_spx['pct_vs_200d']:+.1%}) {badge('검증됨', 'good')} · "
                f"ETF 200일선 위 비율 {_br['value']:.0%} {badge('검증됨', 'good')} "
                "<span class='muted'>(이미 내려온 뒤 켜지는 지표라 하락을 미리 알린 것은 아님)</span>", unsafe_allow_html=True)
lv_tbl = load("results/risk_gauge_levels.parquet")
if risk and lv_tbl is not None and risk.get("level") in set(lv_tbl.level):
    r = lv_tbl.set_index("level").loc[risk["level"]]
    base = (lv_tbl.p_bad * lv_tbl.days).sum() / lv_tbl.days.sum()
    st.markdown(f"시장 스트레스 **{risk['level']}**({risk['score'] * 100:.0f}/100, S&P 500 고점 대비 {risk['spx_dd']:+.1%}, VIX {risk['vix']:.1f}). "
                f"과거 이 구간에서 6개월 뒤 평균 수익률은 {r.ret6_mean:+.1%}로 평소와 비슷했지만, 그사이 평균 최대 낙폭은 {r.dd_mean:.1%}였고 "
                f"15% 넘게 빠진 경우가 {r.p_bad:.0%}(전체 {base:.0%})였습니다. **방향보다 흔들림이 커지는 구간**입니다.")
ui.note("'하락 구분력'은 과거(1999~2026)에 이 지표가 켜진 날 뒤 63거래일 안에 QQQ가 −10% 이하로 빠진 비율을 꺼진 날과 비교한 점검 결과입니다(검증됨·단서·없음, 규칙과 전체 표는 '매크로' 페이지). "
        "'없음'은 하락 시점을 알려 주지 못했다는 뜻이고, 물가·금리처럼 연준 경로를 설명하는 역할까지 없다는 뜻은 아닙니다. 하이일드는 FRED가 3년치만 줘서 검정하지 못했습니다. "
        "물가·금리·고용은 FRED, 하이일드는 ICE BofA 지수입니다. 근원 CPI는 발표 당시 값(수정 전)으로 계산합니다. 시장 스트레스 통계는 겹치는 기간이 많고 독립 급락 사례가 적어 "
        "구분력이 제한적입니다(AUC 약 0.56). 조기경보 전체, 코스피·외국인 수급, 금융여건지수는 '매크로 상세'에 있습니다.")


# ── 2. AI 수익성 4줄 ────────────────────────────────────────────────────────
def _worst(ids):
    order = {"경고": 3, "주의": 2, "중립": 1}
    return max((lv.get(i, "정상") for i in ids), key=lambda x: order.get(x, 0))


st.markdown("### 2. AI 투자 숫자")
from src.ai import numbers as ai_numbers
try:
    _an = ai_numbers.annual()
    _qt = ai_numbers.quarterly()
    _tw = ai_numbers.taiwan_monthly(3)
    st.markdown("**연간 CAPEX**(억 달러, 달력 연도) — 빅테크 4사(MSFT·GOOGL·AMZN·META)와 빚으로 짓는 쪽(Oracle·CoreWeave)")
    st.dataframe(_an.round(0), hide_index=True, width="stretch")
    _bk = breakeven.cumulative_capex()
    _dr = breakeven.disclosed_ai_revenue()
    _K = _bk["total"] * 0.6
    _need = breakeven.required_revenue(_K, 6, 0.10, 0.50)
    _have = sum(x["연환산 매출"] for x in _dr)
    st.markdown(f"**본전 계산(가정 기본값)**: 2023년~{_bk['last']} 6사 누적 CAPEX {_bk['total']:,.0f}억 달러 중 60%가 AI라면 {_K:,.0f}억. 수명 6년·자본비용 10%·현금마진 50%를 가정하면 "
                f"이를 소유하는 데 연 **{_need:,.0f}억 달러** 매출이 필요합니다. 회사가 직접 공개한 AI 연환산 매출 합은 **{_have:,.0f}억**(" + " · ".join(f"{x['회사']} {x['연환산 매출']:,.0f}" for x in _dr)
                + f")으로 그 {_have / _need:.0%}입니다. OpenAI·Google·Meta 등은 공개치가 없어 빠져 있어 이 비율은 하한입니다. 가정을 바꿔 보려면 'AI 수익성' 페이지의 '본전 계산'을 보세요.")
    try:
        _bs = dep_wall.base_2026()
        _a, _b = dep_wall.project(0.25, 0.10, 0.05, _bs), dep_wall.project(0.25, 0.10, 0.05, _bs, new_life=6)
        _rv = float(LT.loc["BIG4", "capex_ttm"] / LT.loc["BIG4", "capex_rev"]) / 1e9
        _ha, _hb = dep_wall.margin_headwind(_a.loc[2025, "합계"], _a.loc[2029, "합계"], _rv, 0.19), dep_wall.margin_headwind(_b.loc[2025, "합계"], _b.loc[2029, "합계"], _rv, 0.19)
        st.markdown(f"**감가상각 벽**(예: 2027 CAPEX +25%, 이후 +10%·+5%, 매출 연 +19%): 4사 감가상각이 2025 모형 {_a.loc[2025, '합계'] * 10:,.0f}억 → 2029 **{_a.loc[2029, '합계'] * 10:,.0f}~{_b.loc[2029, '합계'] * 10:,.0f}억 달러**"
                    f"(과거 구조 유지~신규 투자 6년 상각)로 늘어, 감가상각 ÷ 매출이 {_ha['2025']:.1%} → {_ha['2029']:.1%}~{_hb['2029']:.1%}입니다. 감가상각 외 비용이 매출에 비례한다면 영업이익률을 {_ha['change_pp']:.0f}~{_hb['change_pp']:.0f}%p 누르는 규모입니다(현재 {float(LT.loc['BIG4', 'op_margin']):.1%}). "
                    "가정과 한계는 'AI 수익성' 페이지의 '감가상각 벽'에서 바꿔 볼 수 있습니다.")
    except Exception as _e:
        st.caption(f"감가상각 벽을 계산하지 못했습니다: {type(_e).__name__}")
    st.markdown("**분기별 숫자**(억 달러, %는 전년 대비)")
    _fmt = _qt.copy().astype(object)
    for i in _qt.index:
        _fmt.loc[i] = [("" if pd.isna(v) else (f"{v:+.0f}%" if "%" in i else f"{v:,.0f}")) for v in _qt.loc[i]]
    st.dataframe(_fmt, width="stretch")
    st.markdown("**빚으로 짓는 쪽 6사**(억 달러) — Oracle·CoreWeave와 12개월 CAPEX 20억 달러 이상인 AI 데이터센터 건설사")
    _bpx = {}
    for _t in borrowers.NAMES:
        _d = load_parquet_dir(f"px_{_t}.parquet")
        if _d is not None:
            _bpx[_t] = (_d["adjclose"] if "adjclose" in _d else _d["close"])
    _bt = borrowers.table(prices=_bpx)
    _bfmt = _bt.copy()
    for c_ in ("12개월 매출", "12개월 CAPEX", "12개월 영업현금흐름", "차입금", "현금", "부족액(CAPEX−영업현금흐름)"):
        _bfmt[c_] = _bt[c_].map(lambda v: "-" if pd.isna(v) else f"{v:,.0f}")
    _bfmt["CAPEX ÷ 영업현금흐름"] = _bt["CAPEX ÷ 영업현금흐름"].map(lambda v: "영업적자" if pd.isna(v) else f"{v:.1f}배")
    _bfmt["차입금 1년 전 대비 %"] = _bt["차입금 1년 전 대비 %"].map(lambda v: "-" if pd.isna(v) else f"{v:+.0f}%")
    _bfmt["현금으로 버티는 기간(년)"] = _bt["현금으로 버티는 기간(년)"].map(lambda v: "여유" if np.isinf(v) else f"{v:.1f}년")
    _bfmt["52주 고점 대비 %"] = _bt["52주 고점 대비 %"].map(lambda v: "-" if pd.isna(v) else f"{v:+.0f}%")
    st.dataframe(_bfmt, hide_index=True, width="stretch")
    ui.note("'현금으로 버티는 기간'은 현금 ÷ (12개월 CAPEX − 영업현금흐름)로, 신규 조달 없이 지금 속도의 부족액을 메울 수 있는 기간입니다(리스 부채·미사용 한도·계약 자금·12개월 내 만기는 반영하지 않아 단순합니다). "
            "IREN·Applied Digital·TeraWulf·Cipher는 암호화폐 채굴·호스팅에서 AI 임대로 전환한 회사로 Oracle·CoreWeave와 규모·사업이 다릅니다. "
            "선정 기준(2026-12-25 사전 등록)과 제외한 회사(Nebius는 10-Q가 없어 자동 수집 불가, Core Scientific은 CAPEX 기준 미달 등)는 docs/AI_PROFITABILITY.md에 있습니다. "
            "회계 분기가 달라 기준 분기를 함께 적었습니다(Applied Digital은 8월 결산).")
    if len(_tw):
        st.markdown("대만 AI 서버·부품 공급망 " + str(int(_tw.n.iloc[-1])) + "사 월매출 전년 대비: " + " · ".join(f"{i:%Y-%m} {r['전년 대비 %']:+.0f}%" for i, r in _tw.iterrows()))
    with st.expander("최근 실적 발표(10-Q 공시 전 회사 발표치)", expanded=True):
        _rl = pd.DataFrame(ai_numbers.RECENT_RELEASES, columns=["회사", "분기", "항목", "내용", "출처"])
        st.dataframe(_rl, hide_index=True, width="stretch", column_config={"출처": st.column_config.LinkColumn("원문", display_text="열기")})
    ui.note("모두 회사 전체 재무(SEC 공시)라 AI에만 쓴 금액이 아닙니다. 빅테크 CAPEX에는 일반 데이터센터·물류 등이 섞입니다. 회계 분기가 다른 회사(Oracle·NVIDIA·Micron)는 분기 중간 시점이 속한 달력 분기에 넣었습니다. "
            "수주잔고는 MSFT·GOOGL·ORCL·CRWV 합(Amazon·Meta는 공시 형식이 달라 제외). BEA는 정부 국민계정의 미국 컴퓨터·주변기기 설비투자(연율)입니다. 대만 공급망은 TWSE 월매출(Quanta·Wiwynn 등). "
            "올해 연간 수치는 공시된 분기까지의 합이고, 전년 대비는 작년 같은 분기 수와 비교했습니다.")
except Exception as e:
    st.caption(f"AI 숫자판을 만들지 못했습니다: {type(e).__name__}")
st.markdown("**상태 요약**")
rows, chip = [], None
if B is not None:
    c = cloud.set_index("ticker") if cloud is not None else pd.DataFrame()
    cl = " · ".join(f"{n} {c.loc[t, 'yoy']:+.0%}" for t, n in (("AMZN", "AWS"), ("GOOGL", "Google Cloud")) if t in c.index and pd.notna(c.loc[t, "yoy"]))
    rows.append(("수요", f"NVIDIA 12개월 매출 {LT.loc['NVDA', 'rev_yoy']:+.0%} · 클라우드 {cl}",
                 "강함" if lv.get("F6") == "강함" and lv.get("F7") == "긍정" else "혼재", "컴퓨팅이 남는다는 증거는 없습니다"))
    b4 = hist[hist.ticker == "BIG4"].sort_values("period_end") if hist is not None else None
    fcf_1y = b4.fcf_ttm.iloc[-5] if b4 is not None and len(b4) >= 5 else np.nan
    rows.append(("회수", f"빅테크 CAPEX {B.capex_yoy:+.0%} vs 매출 {B.rev_yoy:+.0%} · 잉여현금흐름 {B.fcf_ttm / 1e8:,.0f}억 달러(1년 전 {fcf_1y / 1e8:,.0f}억)",
                 "약함" if "경고" in (lv.get("F1"), lv.get("F2")) else "보통", "투자가 매출보다 훨씬 빨리 늘어 남는 현금이 줄고 있습니다"))
    o = fl.get("F9", {}).get("values", {}).get("ORCL")
    runway = fl.get("F11", {}).get("values", {}).get("CRWV")
    fund = ([f"Oracle 신규 회사채 가산금리 {o['bp']:.0f}bp{'(추정)' if o['est'] else ''}"] if o else []) \
        + ([f"하이일드 1년 최저 대비 {(hy.iloc[-1] - hy_low) * 100:+.0f}bp"] if len(hy) else []) \
        + ([f"CoreWeave 런웨이 {runway:.1f}년"] if runway is not None else [])
    w = _worst(["F9", "F10", "F11", "F12", "F13"])
    rows.append(("자금", " · ".join(fund), "악화" if w == "경고" else ("주의" if w == "주의" else "보통"), "빚으로 짓는 쪽부터 조달 비용이 오릅니다"))
dr = memory.history()
gpu = fl.get("F15", {}).get("values", {})
if len(dr):
    ms = memory.summary(dr).set_index("품목")
    chip = ms.loc["DDR5 16Gb (2Gx8) 4800/5600"] if "DDR5 16Gb (2Gx8) 4800/5600" in ms.index else None
    mod = ms.loc["DDR5 RDIMM 32GB 4800/5600"] if "DDR5 RDIMM 32GB 4800/5600" in ms.index else None
    px = (["GPU 임대 4주 " + " · ".join(f"{k} {v:+.0%}" for k, v in gpu.items())] if gpu else []) \
        + ([f"DDR5 칩 현물 1개월 {chip['1개월%']:+.0f}%"] if chip is not None else []) \
        + ([f"서버 DRAM 모듈 고점 대비 {mod['고점 대비%']:+.0f}%"] if mod is not None else [])
    up = bool(gpu) and min(gpu.values()) > 0
    down = chip is not None and chip["1개월%"] < -5
    rows.append(("가격", " · ".join(px), "엇갈림" if up and down else ("하락" if down else "보통"),
                 "GPU 임대가는 오르는데 메모리 유통가는 꺾였습니다" if up and down else "공급망 가격 방향"))
KIND = {"강함": "good", "보통": "mid", "혼재": "mid", "약함": "bad", "악화": "bad", "주의": "warn", "엇갈림": "warn", "하락": "bad"}
st.markdown("<table class='bt'><tr><th style='width:8%'>층</th><th>핵심 숫자</th><th style='width:9%'>상태</th><th style='width:30%'>의미</th></tr>"
            + "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{badge(s, KIND.get(s, 'mid'))}</td><td>{m}</td></tr>" for a, b, s, m in rows)
            + "</table>", unsafe_allow_html=True)
ui.note("수요: NVIDIA·클라우드는 SEC 공시. 회수: 빅테크 4사(MSFT·GOOGL·AMZN·META) 최근 12개월 합. 자금: Oracle 가산금리는 공시에 값이 없어 "
        "발행 수익률 − 같은 만기 국채 금리로 추정, CoreWeave 런웨이는 현금 ÷ (FCF 적자 + 12개월 만기). 가격: GPU 임대가는 06.ai 게시가격, "
        "메모리는 DRAMeXchange 현물가(계약가·HBM 아님). 이 줄들은 상태를 설명하는 값이며, 공시 분기 기준 AI 지표(FCF 감소, CAPEX÷영업현금흐름 등)가 이후 반도체(SOXX) 하락을 "
        "미리 알린다는 근거는 2010년 이후 자료에서 확인되지 않았습니다(AI 수익성 페이지 점검표). 회사별 상세, 점검표, 순환 구조는 'AI 수익성' 페이지에 있습니다.")

# ── 3. 연결 ────────────────────────────────────────────────────────────────
st.markdown("### 3. 연결 — 매크로가 AI 투자에 닿는 경로")
mm = (snap.get("macro") or {}).get("metrics", {})
rate_bad = any(mm.get(k, {}).get("state") == "adverse" for k in ("rates", "inflation"))
credit_bad = mm.get("credit", {}).get("state") == "adverse"
chip_1m = None if chip is None else chip["1개월%"]
nodes = [
    ("물가·금리", "부담" if rate_bad else "중립", "bad" if rate_bad else "mid"),
    ("신용 스프레드", "부담" if credit_bad else "중립", "bad" if credit_bad else "mid"),
    ("AI 발행 가산금리(F9)", lv.get("F9", "-"), level_kind(lv.get("F9", "-"))),
    ("차입 의존 기업(F11·F12)", _worst(["F11", "F12"]), level_kind(_worst(["F11", "F12"]))),
    ("NVIDIA 수요의 질(F16)", lv.get("F16", "-"), level_kind(lv.get("F16", "-"))),
    ("메모리 가격", "-" if chip_1m is None else f"1개월 {chip_1m:+.0f}%", "bad" if chip_1m is not None and chip_1m < -5 else "mid"),
]
st.markdown('<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:.3rem 0 .6rem">'
            + ' <span class="muted">→</span> '.join(f'<span style="border:1px solid #64748b44;border-radius:10px;padding:6px 10px;font-size:.88rem">{n}<br>{badge(t, k)}</span>'
                                                  for n, t, k in nodes) + "</div>", unsafe_allow_html=True)
st.caption("금리가 높게 유지되면 빚으로 데이터센터를 짓는 쪽(Oracle·네오클라우드)의 조달 비용이 먼저 오르고, 그다음 NVIDIA의 매출 인식과 현금 회수, "
           "메모리 같은 공급망 가격으로 번질 수 있다는 경로입니다. 과거 자료에서는 같은 날 함께 움직였을 뿐, 앞 칸이 뒤 칸을 미리 알려 준다는 근거는 없었습니다.")

# ── 4. 앞으로 ──────────────────────────────────────────────────────────────
st.markdown("### 4. 앞으로 — 어느 갈래로 가고 있나")
if conds:
    mark = {True: "✅", False: "·", None: "–"}
    for col, (k, (name, desc)) in zip(st.columns(3, gap="medium"), SCENARIOS.items()):
        v = cn[k]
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

if B is not None:
    st.markdown("**시장이 가정한 숫자 vs 손익분기** — 2027년 빅테크 CAPEX 증가율")
    be = [B.ocf_ttm * (1 + g) / B.capex_ttm - 1 for g in (0.10, 0.20)]
    gnow = next((i for i in ew.get("indicators", []) if i["id"] == "EW10"), {})
    st.markdown(ui.kpis([
        ("잉여현금흐름이 0이 되는 증가율", f"{be[0]:+.0%} ~ {be[1]:+.0%}", "영업현금흐름 +10~20% 가정"),
        ("증권가 추정", " / ".join(f"{x[3]:+d}%" for x in capex_guide.STREET), " · ".join(f"{x[0]}({x[1]}, {x[2]})" for x in capex_guide.STREET)),
        ("회사 가이던스", "미입력" if gnow.get("value") is None else f"{gnow['value']:+.0f}%", "1월 말~2월 초 4분기 실적에서 발표"),
    ]), unsafe_allow_html=True)
    st.caption("증권가 추정이 손익분기 범위 안이나 위에 있으면, 시장은 이미 '빅테크도 남는 현금이 거의 없어지는 해'를 가정하고 있다는 뜻입니다. "
               "가이던스가 이보다 높으면 빅테크도 외부 조달이 늘어 금리에 더 민감해지고, 크게 낮으면 공급망(NVIDIA·메모리·전력) 매출 전망이 내려갑니다. "
               "증권가 추정은 범위와 집계 시점이 서로 달라 참고용입니다.")

st.markdown("**주가에 이미 반영된 것** — AI 수익성 우려를 가격이 얼마나 담았나")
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

st.markdown("**다음 확인 일정**")
st.dataframe(pd.DataFrame(EVENTS, columns=["시점", "사건", "볼 것", "관련 조건"]), hide_index=True, width="stretch")

# ── 5. 보유 종목 ───────────────────────────────────────────────────────────
hp = load("results/ai_holdings_prices.parquet")
if hp is not None:
    st.markdown("### 5. 내 보유 종목")
    trend = {t["ticker"]: t["state"] for t in ew.get("trend", [])}
    h = hp[hp.owned]
    pt = pd.DataFrame({"종목": h.name, "고점 대비%": (h.dd_52w * 100).round(1), "1개월%": (h.ret_1m * 100).round(1),
                       "200일선 추세": h.ticker.map(trend).fillna("-"), "묶여 있는 연결 고리": h.ticker.map(EXPOSURE).fillna("")})
    st.dataframe(pt.sort_values("고점 대비%"), hide_index=True, width="stretch")
    st.caption(f"기준일 {pd.to_datetime(hp.last_date).max():%Y-%m-%d}, 수정주가 종가. 같은 AI 투자 사슬에 묶여 있어 같은 신호에 영향을 받지만, 종목끼리의 상관은 아래처럼 중간 수준입니다. "
               "일반 정보이며 투자 조언이 아닙니다.")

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
