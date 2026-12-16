"""핵심 현황: 결론 → 매크로 흐름 → AI 수익성 4줄 → 연결 → 앞으로 → 보유 종목.
한 지표는 한 곳에만 둔다. 숫자마다 현재 값·방향·기준선을 붙이고, 기준선이 없는 숫자는 상세 페이지로 보낸다(docs/AI_PROFITABILITY.md 2026-12-15)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from src.ai import capex_guide, memory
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
    ("2026-12 중순~말", "Oracle 2분기 10-Q", "RPO 감소 사유(상무부 원격 접속 규정으로 빠진 계약), 미개시 리스, 공급사 금융·고객 선결제", "B2"),
    ("2026-12-17", "Micron 회계 1분기 실적(미국 장 마감 후)", "가이던스(매출 615억±15억 달러·총마진 약 86%) 달성, 다음 분기 가이던스, 계약가 발언", "B4"),
    ("2026-12-31", "Fermi 착공 통지 기한", "보유 종목 개별 사건", "—"),
    ("2027-01 말~02 초", "빅테크 4사 4분기 실적", "2027 CAPEX 가이던스 vs FCF 0이 되는 증가율, 영업현금흐름. 가장 중요한 분기점", "A4"),
    ("2027-1분기", "Nscale Monarch 금융 마감(회사 기대 시점)", "NVIDIA 보증 여부, Anthropic 계약 유지. 지연되면 네오클라우드 자금 경색 신호", "B3"),
    ("2027-02 말", "NVIDIA 4분기 실적", "고객 지원성 약정 비율, 매출채권 회수 기간, 내부통제 결함 개선", "A3"),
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
ui.note("시나리오 조건 충족 개수는 예측이 아니라 어느 갈래의 조건이 켜져 있는지 세는 것입니다. A(수요 유지)와 B(자금 경색·가격 하락)는 동시에 진행될 수 있습니다. "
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


def _ago(s, months):
    past = s.loc[:s.index[-1] - pd.DateOffset(months=months)]
    return past.iloc[-1] if len(past) else np.nan


hy, two, upper, ten, claims = _fred("BAMLH0A0HYM2"), _fred("DGS2"), _fred("DFEDTARU"), _fred("DGS10"), _fred("IC4WSA")
spread2 = (two - upper.reindex(two.index, method="ffill")).dropna() if len(two) and len(upper) else pd.Series(dtype=float)
sahm = _fred("SAHMREALTIME")
hy_low = hy.tail(252).min() if len(hy) else np.nan
ROWS = [  # (이름, 시계열, 값 형식, 변화 형식, 기준선, 기준을 넘었나)
    ("근원 CPI 전년비", _core_cpi(), "{:.2f}%", "{:+.2f}%p", "3개월 +0.2%p 이상 오르면 부담", lambda s: s.iloc[-1] - _ago(s, 3) >= 0.2),
    ("2년물 − 정책금리 상단", spread2, "{:+.2f}%p", "{:+.2f}%p", "0보다 크면 시장이 추가 인상 쪽을 반영", lambda s: s.iloc[-1] > 0),
    ("10년물 국채", ten, "{:.2f}%", "{:+.2f}%p", "5% 넘으면 경고(조기경보 EW1)", lambda s: s.iloc[-1] >= 5.0),
    ("하이일드 스프레드", hy, "{:.2f}%", "{:+.2f}%p", f"1년 최저 {hy_low:.2f}%보다 +1.0%p면 악화 신호, +1.5%p면 시나리오 B1", lambda s: s.iloc[-1] - hy_low >= 1.0),
    ("실업수당 청구(4주 평균)", claims / 10000, "{:.1f}만 건", "{:+.1f}만",
     f"삼의 법칙 0.5 이상이면 침체 신호(현재 {sahm.iloc[-1]:+.2f})" if len(sahm) else "삼의 법칙 0.5 이상이면 침체 신호",
     lambda s: bool(len(sahm)) and sahm.iloc[-1] >= 0.3),
]
st.markdown("### 1. 매크로 흐름")
st.caption("다섯 지표 모두 올라갈수록 주식과 AI 투자 자금에 불리합니다. 3개월 변화가 방향이고, 오른쪽 기준선을 넘으면 판단이 바뀝니다.")
W = [1.5, 0.9, 0.9, 2.0, 2.6]
for c, t in zip(st.columns(W), ["지표", "지금", "3개월", "12개월 추이", "기준선"]):
    c.markdown(f"<span class='muted'>{t}</span>", unsafe_allow_html=True)
for i, (name, s, fmt, dfmt, rule, crossed) in enumerate(ROWS):
    if len(s) < 2:
        continue
    d3 = s.iloc[-1] - _ago(s, 3)
    col = "#e5484d" if d3 > 0 else "#22a55a"
    c1, c2, c3, c4, c5 = st.columns(W, vertical_alignment="center")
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
from src.ai import fedpath
_mg = fedpath.market_gap()
if _mg:
    _gap, _gi, _t2, _up = _mg
    _r = fedpath.MARKET_TABLE[_gi]
    st.markdown(f"연준: 2년물 {_t2:.2f}% − 정책금리 상단 {_up:.2f}% = **{_gap:+.2f}%p**. 과거 이 구간에서 6개월 안에 인하 {_r[5]}% · 변화 없음 {_r[6]}% · 인상 {_r[7]}%였습니다 "
                "<span class='muted'>(시장이 반영한 방향은 대체로 맞았지만 시점은 못 맞힘, '매크로' 페이지)</span>", unsafe_allow_html=True)
lv_tbl = load("results/risk_gauge_levels.parquet")
if risk and lv_tbl is not None and risk.get("level") in set(lv_tbl.level):
    r = lv_tbl.set_index("level").loc[risk["level"]]
    base = (lv_tbl.p_bad * lv_tbl.days).sum() / lv_tbl.days.sum()
    st.markdown(f"시장 스트레스 **{risk['level']}**({risk['score'] * 100:.0f}/100, S&P 500 고점 대비 {risk['spx_dd']:+.1%}, VIX {risk['vix']:.1f}). "
                f"과거 이 구간에서 6개월 뒤 평균 수익률은 {r.ret6_mean:+.1%}로 평소와 비슷했지만, 그사이 평균 최대 낙폭은 {r.dd_mean:.1%}였고 "
                f"15% 넘게 빠진 경우가 {r.p_bad:.0%}(전체 {base:.0%})였습니다. **방향보다 흔들림이 커지는 구간**입니다.")
ui.note("물가·금리·고용은 FRED, 하이일드는 ICE BofA 지수입니다. 근원 CPI는 발표 당시 값(수정 전)으로 계산합니다. 시장 스트레스 통계는 겹치는 기간이 많고 독립 급락 사례가 적어 "
        "구분력이 제한적입니다(AUC 약 0.56). 조기경보 전체, 코스피·외국인 수급, 금융여건지수는 '매크로 상세'에 있습니다.")


# ── 2. AI 수익성 4줄 ────────────────────────────────────────────────────────
def _worst(ids):
    order = {"경고": 3, "주의": 2, "중립": 1}
    return max((lv.get(i, "정상") for i in ids), key=lambda x: order.get(x, 0))


st.markdown("### 2. AI 수익성")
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
        "메모리는 DRAMeXchange 현물가(계약가·HBM 아님). 회사별 상세, 점검표, 순환 구조는 'AI 수익성 상세'에 있습니다.")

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
            t = pd.DataFrame([{"": mark[x["met"]], "조건": x["text"], "지금": x["now"], "기준": x["rule"] + (f" · {x['gap']}" if x["gap"] else "")}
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
    st.caption(f"기준일 {pd.to_datetime(hp.last_date).max():%Y-%m-%d}, 수정주가 종가. 모두 같은 AI 투자 사슬에 묶여 있어 같은 신호에 함께 움직입니다. "
               "일반 정보이며 투자 조언이 아닙니다.")
