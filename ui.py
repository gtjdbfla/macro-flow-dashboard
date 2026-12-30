"""공통 UI: 스타일, 요약 카드·KPI 타일·근거 카드, 데이터 로더(수정시각 기준 캐시), 차트 스타일.
앱은 data/views(작은 요약)와 data/results(작은 분석 결과)만 읽는다.

레이아웃 원칙(PC 우선): 본문 16px · 한 줄 70자 안팎 · 문단 대신 '큰 숫자 + 짧은 설명' 카드 · 같은 줄의 카드는 높이를 맞춘다 ·
표는 잘리지 않을 폭에 둔다 · 경고·한계는 하나의 callout으로 모은다."""
import functools
import json
import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.data import DATA_DIR

CSS = """
<style>
html{font-size:16px}
.block-container{max-width:1440px;padding:5rem 2.6rem 4rem}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-size:1rem;line-height:1.72}
h1{font-size:2.1rem!important;margin-bottom:.2rem!important}
h2{font-size:1.5rem!important;margin:1.6rem 0 .6rem!important}
h3{font-size:1.2rem!important;margin:1.2rem 0 .5rem!important}
.lede{font-size:1.08rem;line-height:1.7;margin:.1rem 0 .8rem;max-width:62rem}
.muted,.note{color:#8a99a3;font-size:.88rem;line-height:1.6}
.b{display:inline-block;padding:2px 10px;border-radius:10px;font-size:.78rem;font-weight:700;margin-right:6px;white-space:nowrap}
.b.good{background:#15803d22;color:#22a55a;border:1px solid #22a55a55}
.b.warn{background:#d9770622;color:#e08a1e;border:1px solid #e08a1e66}
.b.bad{background:#dc262622;color:#ee5555;border:1px solid #ee555566}
.b.mid{background:#64748b22;color:#8a99a3;border:1px solid #64748b55}
.b.info{background:#2563eb22;color:#5b8def;border:1px solid #5b8def66}
/* 요약 카드 한 쌍: grid로 높이를 맞춘다 */
.duo{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:.4rem 0 1rem}
.sum{border:1px solid #64748b44;border-radius:14px;padding:22px 26px;display:flex;flex-direction:column;gap:14px;min-width:0}
.sum .t{font-size:1.05rem;font-weight:700;letter-spacing:-.01em}
.sum .head{font-size:1.14rem;line-height:1.62;font-weight:500}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:auto}
.kpi{background:#64748b14;border-radius:10px;padding:12px 14px;min-width:0}
.kpi .l{font-size:.8rem;color:#8a99a3}
.kpi .v{font-size:1.5rem;font-weight:800;line-height:1.3;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.kpi .s{font-size:.82rem;color:#8a99a3}
.macro-factors.kpis{grid-template-columns:repeat(5,minmax(0,1fr));margin:.65rem 0}
.macro-factors .b{margin-top:.35rem}
@media(max-width:1100px){.macro-factors.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:650px){.macro-factors.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
/* 근거 카드(등급 배지 + 한 줄 결론 + 큰 숫자 + 구간별 줄 + 칩) */
.trio{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:.4rem 0 1rem}
.ev{border:1px solid #64748b44;border-radius:14px;padding:20px 22px;display:flex;flex-direction:column;gap:10px;min-width:0}
.ev .title{font-size:1.06rem;font-weight:700;line-height:1.45}
.ev .big{font-size:2.1rem;font-weight:800;line-height:1.15;font-variant-numeric:tabular-nums}
.ev .bigl{font-size:.84rem;color:#8a99a3;margin-top:-6px}
.ev .rows{display:grid;grid-template-columns:1fr auto auto;gap:3px 12px;font-size:.9rem;font-variant-numeric:tabular-nums;border-top:1px solid #64748b33;padding-top:10px}
.ev .rows span:nth-child(3n+2),.ev .rows span:nth-child(3n){text-align:right}
.ev .chipl{font-size:.8rem;color:#8a99a3;margin-top:4px}
.chip{display:inline-block;padding:3px 10px;border-radius:8px;font-size:.88rem;margin:2px 6px 2px 0}
.chip.up{background:#22a55a22;color:#3fc57a}.chip.dn{background:#ee555522;color:#f07575}.chip.nu{background:#64748b22;color:#aab6bd}
.callout{border-left:4px solid #e08a1e;background:#e08a1e12;padding:12px 16px;border-radius:0 8px 8px 0;margin:.6rem 0 1rem;font-size:.95rem;line-height:1.65}
.callout.info{border-left-color:#5b8def;background:#5b8def12}
.fresh{display:flex;flex-wrap:wrap;gap:4px 22px;font-size:.84rem;color:#8a99a3;margin:.2rem 0 .6rem}
.fresh b{color:#c0cbd2}
.mini{width:100%;border-collapse:collapse;font-size:.92rem;font-variant-numeric:tabular-nums}
.mini th{text-align:left;color:#8a99a3;font-weight:600;font-size:.8rem;padding:4px 8px;border-bottom:1px solid #64748b44}
.mini td{padding:5px 8px;border-bottom:1px solid #64748b22}
.mini td.r,.mini th.r{text-align:right}
.key{width:100%;border-collapse:collapse;font-size:.95rem;font-variant-numeric:tabular-nums;margin:.2rem 0 .8rem}
.key th{text-align:left;color:#8a99a3;font-weight:600;font-size:.8rem;padding:6px 10px;border-bottom:1px solid #64748b44}
.key td{padding:9px 10px;border-bottom:1px solid #64748b22;line-height:1.5}.key td:first-child{font-weight:700}
.hold td{padding:8px;vertical-align:top;line-height:2}.hold .chip{margin:2px 4px 2px 0}
.chain{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;align-items:stretch}
.step{border:1px solid #64748b44;border-radius:12px;padding:16px 18px;min-width:0}
.step .n{font-size:.76rem;color:#8a99a3;font-weight:700;letter-spacing:.06em}
.step .t{font-size:1.04rem;font-weight:700;margin:2px 0 8px}
.step .kv{font-size:.9rem;line-height:1.6}
.step.good{border-top:3px solid #22a55a}.step.warn{border-top:3px solid #e08a1e}.step.bad{border-top:3px solid #ee5555}.step.mid{border-top:3px solid #64748b}
/* 과거 → 현재 → 다음: 모든 페이지가 같은 순서로 읽히도록 단계 표지를 쓴다 */
.stage{display:flex;align-items:center;gap:12px;font-size:1.3rem;font-weight:700;margin:2.2rem 0 .7rem;padding-top:1.1rem;border-top:1px solid #64748b33;letter-spacing:-.01em}
.stage .s{font-size:.82rem}
.tag{display:inline-block;padding:3px 12px;border-radius:8px;font-size:.82rem;font-weight:800;letter-spacing:.02em;white-space:nowrap}
.tag.past{background:#64748b33;color:#b4c0c8}.tag.now{background:#2563eb2e;color:#7fa6f5}.tag.next{background:#e08a1e2e;color:#f0a53c}
.purpose{border:1px solid #64748b44;border-radius:14px;padding:20px 24px;margin:.2rem 0 1rem;display:flex;flex-direction:column;gap:12px}
.purpose .q{font-size:1.25rem;font-weight:800;letter-spacing:-.01em}
.purpose .a{font-size:1.06rem;line-height:1.62}
.flow3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.flow3 div.c{background:#64748b12;border-radius:10px;padding:10px 14px;font-size:.92rem;line-height:1.55;color:#c0cbd2}
.flow3 div.c .tag{margin-bottom:5px}
.legend{display:flex;flex-wrap:wrap;gap:6px 22px;align-items:center;font-size:.86rem;color:#8a99a3;margin:.1rem 0 .6rem}
div[data-testid="stMetricValue"]{font-size:1.6rem}
[data-testid="stPopover"] button{padding:.15rem .7rem;min-height:0;font-size:.82rem;opacity:.8}
.verdict{border:1px solid #64748b44;border-radius:14px;padding:16px 20px;margin:.2rem 0 .8rem;font-size:1.05rem;line-height:1.65}
@media (max-width:1100px){.duo,.trio,.chain,.flow3{grid-template-columns:1fr}.kpis{grid-template-columns:1fr}}
/* 모바일: 여백·글자 줄이고, 넓은 표는 가로 스크롤, 카드는 한 줄씩 */
@media (max-width:760px){
.block-container{padding:3.4rem .9rem 3rem}
h1{font-size:1.55rem!important}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-size:.95rem;line-height:1.62}
.lede{font-size:1rem}
.stage{flex-wrap:wrap;font-size:1.12rem;gap:6px 10px;margin-top:1.6rem}
.purpose{padding:14px 15px}.purpose .q{font-size:1.08rem}.purpose .a{font-size:.97rem}
.sum,.ev{padding:15px 16px}.ev .big{font-size:1.7rem}.kpi .v{font-size:1.25rem}
.mini{display:block;overflow-x:auto;white-space:nowrap;font-size:.85rem}
.verdict{font-size:.97rem;padding:13px 14px}
.step{padding:13px 14px}
.key thead{display:none}.key tr{display:block;padding:9px 0;border-bottom:1px solid #64748b44}
.key td{display:block;border:0;padding:1px 2px}.key td[data-l="3개월 변화"]::before{content:"3개월 변화 ";color:#8a99a3}
}
</style>
"""


def safe_tilde(text):
    """한 문단에 물결표가 둘 이상이면 Streamlit 마크다운이 그 사이를 취소선으로 바꾸고 물결표를 지운다("25~525bp" → "25525bp").
    문자 참조로 바꿔 글자 그대로 보이게 한다. 코드(`…`)와 의도한 취소선(~~)은 건드리지 않는다."""
    if not isinstance(text, str) or text.count("~") < 2:
        return text
    return "".join(p if i % 2 else re.sub(r"(?<!~)~(?!~)", "&#126;", p) for i, p in enumerate(re.split(r"(`[^`]*`)", text)))


def _guard_tilde():
    """st.markdown·st.caption과 열(column) 객체의 같은 함수에 safe_tilde를 한 번만 씌운다."""
    from streamlit.delta_generator import DeltaGenerator

    def wrap(fn, method):
        if getattr(fn, "_tilde", False):
            return fn

        @functools.wraps(fn)
        def inner(*a, **k):
            i = 1 if method else 0
            if len(a) > i:
                a = a[:i] + (safe_tilde(a[i]),) + a[i + 1:]
            elif "body" in k:
                k["body"] = safe_tilde(k["body"])
            return fn(*a, **k)
        inner._tilde = True
        return inner

    for nm in ("markdown", "caption"):
        setattr(st, nm, wrap(getattr(st, nm), False))
        setattr(DeltaGenerator, nm, wrap(getattr(DeltaGenerator, nm), True))


_guard_tilde()


def css():
    st.markdown(CSS, unsafe_allow_html=True)


def badge(text, kind="mid"):
    return f'<span class="b {kind}">{text}</span>'


LEVEL = {"경고": "bad", "주의": "warn", "긍정": "good", "강함": "good", "정상": "good", "일치": "good", "중립": "mid", "보통": "mid", "둔화": "warn"}


def level_kind(level: str) -> str:
    if "괴리" in level:
        return "warn"
    return LEVEL.get(level, "mid")


@st.cache_data(show_spinner=False, max_entries=64)
def _read(path: str, mtime: float):
    import pandas as pd
    if path.endswith(".json"):
        return json.loads(open(path, encoding="utf-8").read())
    return pd.read_parquet(path)


def load(rel: str):
    """rel 예: 'views/state.json', 'results/ai_latest.parquet'. 파일이 바뀌면(mtime) 자동으로 다시 읽는다."""
    p = DATA_DIR / rel
    if not p.exists():
        return None
    return _read(str(p), p.stat().st_mtime)


def load_parquet_dir(rel: str):
    from src.data import PARQUET
    p = PARQUET / rel
    if not p.exists():
        return None
    return _read(str(p), p.stat().st_mtime)


def fig_style(fig: go.Figure, h: int = 300, legend=True) -> go.Figure:
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=8, b=0), showlegend=legend,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), hovermode="x unified", font=dict(size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(100,116,139,0.18)", zeroline=False)
    return fig


def plot(fig: go.Figure, h: int = 300, legend=True, key=None):
    st.plotly_chart(fig_style(fig, h, legend), width="stretch", key=key, config={"displayModeBar": False, "responsive": True})


def kpis(items):
    """[(라벨, 값, 보조)] -> KPI 타일 HTML."""
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>' for l, v, s in items) + "</div>"


GOOD_BG, BAD_BG, GRAY_FG = "background-color: rgba(34,165,90,0.28); font-weight: 600", "background-color: rgba(229,57,53,0.28); font-weight: 600", "color: #8a99a3"
_MARK = {True: "예", False: "아니오", None: "판정 불가"}


def _colored(df, flags, hit_css):
    """flags[i]가 True인 행 전체에 hit_css, None(판정 불가)인 행은 회색 글씨."""
    def row_css(row):
        f = flags[row.name]
        return [hit_css if f is True else GRAY_FG if f is None else ""] * len(row)
    return df.style.apply(row_css, axis=1)


def _since_text(item):
    """켜진 날(장부 기준). 장부가 2026-11-20부터라 그 이전에 켜졌을 수 있는 항목은 '이전부터'로 적는다."""
    d = item.get("since")
    if item.get("ok") is not True or not d:
        return ""
    md = d[5:]
    return {"exact": f"{md}부터", "record": f"{md} 이전부터", "new": f"{md} 신설",
            "obs": f"{d[:7]}월분부터", "release": f"{md}부터(발표)"}.get(item.get("since_kind"), f"{md}부터")


BUBBLE_GROUPS = {"A": "현금 회수", "B": "최종 수요", "C": "금융", "D": "시장 분위기(합계 제외)"}
COUNTED = ("A", "B", "C")
_BT_CSS = """<style>
.bt{width:100%;table-layout:fixed;border-collapse:collapse;font-size:.83rem;line-height:1.3;margin:0 0 .4rem 0}
.bt th:nth-child(1){width:11%}.bt th:nth-child(2){width:33%}.bt th:nth-child(3){width:6%}.bt th:nth-child(4){width:11%}
.bt th{text-align:left;font-weight:600;color:#8a99a3;padding:3px 8px;border-bottom:1px solid rgba(128,128,128,.35);white-space:nowrap}
.bt td{padding:3px 8px;border-bottom:1px solid rgba(128,128,128,.15);vertical-align:top}
.bt tr.g td{background:rgba(34,165,90,.28);font-weight:600}
.bt tr.r td{background:rgba(229,57,53,.28);font-weight:600}
.bt tr.n td{color:#8a99a3}
.bt td.k{white-space:nowrap;color:#8a99a3}.bt td.s{white-space:nowrap;font-size:.72rem;opacity:.85}
.bt tr.g td.k,.bt tr.r td.k{color:inherit}
.bt td.m{color:#8a99a3;font-size:.78rem;white-space:nowrap}
</style>"""


def bubble_counts(bb):
    """(해소 충족, 해소 전체, 악화 발생, 악화 전체). 해소 조건은 A·B·C만 센다(D 시장 분위기는 합계에서 뺀다)."""
    res = [i for i in bb["resolution"] if i["group"] in COUNTED]
    return sum(i["ok"] is True for i in res), len(res), sum(i["ok"] is True for i in bb["warning"]), len(bb["warning"])


def _bt_html(rows, headers, hit_class):
    """rows: [(ok, [셀...], 켜진 날 셀 위치)]. 충족·발생이면 hit_class(g/r), 판정 불가면 n 행 색."""
    import html as _h
    head = "".join(f"<th>{_h.escape(x)}</th>" for x in headers)
    body = []
    for ok, cells, kinds in rows:
        cls = hit_class if ok is True else "n" if ok is None else ""
        tds = "".join(f'<td class="{k}">{_h.escape(c)}</td>' if k else f"<td>{_h.escape(c)}</td>" for c, k in zip(cells, kinds))
        body.append(f'<tr class="{cls}">{tds}</tr>')
    return f'<table class="bt"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def bubble_tables(bb, group_labels=None):
    """거품론 점검표: 해소 조건(충족=초록) 아래에 악화 신호(발생=빨강)를 놓는다. 스크롤 없이 전부 보이도록 HTML 표로 그린다. bb는 guide.snapshot['bubble']."""
    n_ok, n_res, n_w, n_warn = bubble_counts(bb)
    legend = '<span style="background:rgba(34,165,90,0.28);padding:1px 8px;border-radius:4px">초록 = 해소 조건 충족</span> <span style="background:rgba(229,57,53,0.28);padding:1px 8px;border-radius:4px">빨강 = 악화 신호 발생</span> <span style="color:#8a99a3">회색 글씨 = 판정 불가 · 켜진 날은 연속으로 켜진 시작일</span>'
    st.markdown(_BT_CSS + legend, unsafe_allow_html=True)
    res_rows = [(i["ok"], [BUBBLE_GROUPS[i["group"]], i["text"], _MARK[i["ok"]], _since_text(i), i["detail"]], ["m", "", "k", "s", ""]) for i in bb["resolution"]]
    st.markdown(f"**해소 조건** — {n_ok}/{n_res} 충족 <span style='color:#8a99a3;font-size:.8rem'>(시장 분위기 2개는 합계에서 제외)</span>", unsafe_allow_html=True)
    st.markdown(_bt_html(res_rows, ["묶음", "조건", "충족", "켜진 날", "근거"], "g"), unsafe_allow_html=True)
    warn_rows = [(i["ok"], ["악화", i["text"], _MARK[i["ok"]], _since_text(i), i["detail"]], ["m", "", "k", "s", ""]) for i in bb["warning"]]
    st.markdown(f"**악화 신호** — {n_w}/{n_warn} 발생", unsafe_allow_html=True)
    st.markdown(_bt_html(warn_rows, ["묶음", "신호", "발생", "켜진 날", "근거"], "r"), unsafe_allow_html=True)
    st.caption("'켜진 날'은 연속으로 켜진 시작일입니다. 점검표 기록이 2026-11-20부터라 그 이전부터일 수 있는 항목은 '이전부터', 원자료로 거슬러 계산한 항목은 '○○월분부터'(자료의 관측월) 또는 '부터(발표)'(실적 발표일)로 적었습니다.")


def summary_card(title, badges, headline, items):
    return (f'<div class="sum"><div><span class="t">{title}</span></div><div>{badges}</div>'
            f'<div class="head">{headline}</div>{kpis(items)}</div>')


def duo(a: str, b: str):
    st.markdown(f'<div class="duo">{a}{b}</div>', unsafe_allow_html=True)


def ev_card(badge_html, title, big, big_label, rows, chips_html=""):
    """rows: [(라벨, 값, 표시)] — 구간별 결과 줄. chips_html: 후보 칩."""
    r = "".join(f"<span>{a}</span><span>{b}</span><span>{c}</span>" for a, b, c in rows)
    return (f'<div class="ev"><div>{badge_html}</div><div class="title">{title}</div><div class="big">{big}</div>'
            f'<div class="bigl">{big_label}</div><div class="rows">{r}</div>{chips_html}</div>')


def trio(a, b, c):
    st.markdown(f'<div class="trio">{a}{b}{c}</div>', unsafe_allow_html=True)


def key_table(headers, rows):
    """핵심 표. 휴대폰에서는 행마다 카드로 쌓여 가로 스크롤이 생기지 않는다."""
    return ('<table class="key"><thead><tr>' + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f'<td data-l="{h}">{c}</td>' for h, c in zip(headers, r)) + "</tr>" for r in rows) + "</tbody></table>")


def chips(label, names, kind):
    return f'<div class="chipl">{label}</div><div>' + "".join(f'<span class="chip {kind}">{n}</span>' for n in names) + "</div>"


def callout(text, kind=""):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


TAGS = {"과거": "past", "현재": "now", "다음": "next"}


def stage(tag: str, title: str, sub: str = ""):
    """단계 표지: [과거|현재|다음] + 제목(+ 부연). 페이지마다 같은 순서(과거 → 현재 → 다음)로 쓴다."""
    s = f'<span class="s muted">{sub}</span>' if sub else ""
    st.markdown(f'<div class="stage"><span class="tag {TAGS[tag]}">{tag}</span><span>{title}</span>{s}</div>', unsafe_allow_html=True)


def purpose(question: str, answer: str, steps, badges: str = ""):
    """페이지 맨 위 목적 배너: 질문 → 한 줄 답. 과거/현재/다음 안내(steps=[(태그, 설명)])는 '설명' 버튼을 눌러야 보인다."""
    st.markdown(f'<div class="purpose"><div class="q">{question}</div><div>{badges}</div><div class="a">{answer}</div></div>', unsafe_allow_html=True)
    cells = "".join(f'<div class="c"><span class="tag {TAGS[t]}">{t}</span><br>{d}</div>' for t, d in steps)
    explain(f'<div class="flow3">{cells}</div>', "ⓘ 이 페이지 구성")


def explain(md: str, label: str = "ⓘ 설명"):
    """긴 설명은 평소에 숨기고 버튼을 눌렀을 때만 보인다(모바일에서 화면이 설명으로 차는 것을 막는다)."""
    with st.popover(label):
        st.markdown(md, unsafe_allow_html=True)


def note(html: str):
    """각주·한계·읽는 법. 본문에 늘어놓지 않고 버튼 뒤에 둔다."""
    explain(html, "ⓘ 설명")


def legend():
    st.markdown('<div class="legend"><span>근거 등급</span>' + badge("검증됨", "good") + "세 구간(2005–18·2019–22·2023~)에서 같은 방향" + badge("단서", "warn") +
                "방향은 보이나 약함" + badge("참고", "mid") + "근거 부족·현황만</div>", unsafe_allow_html=True)


_STRIP = re.compile(r"(?<![A-Za-z])(INC|CORP|CORPORATION|CO|PLC|LTD|HOLDINGS?|CLASS [A-C]|CL [A-C]|THE|COMPANY|SHARES)(?![A-Za-z])\.?", re.I)


def short_name(n: str) -> str:
    """ETF 보유 종목명의 법인 접미사·주식 종류를 떼어 짧게."""
    t = _STRIP.sub(" ", n.replace("/", " ").replace("+", "&")).strip(" &")
    ws = t.split()
    if len(ws) > 1 and ws[-1] in ("A", "B", "C"):
        ws = ws[:-1]
    out = []
    for w in ws:
        out.append(w.lower() if w in ("OF", "AND") else w.capitalize() if len(w) > 3 else w)
    return re.sub(r" S(?![A-Za-z])", "'s", " ".join(out))


def holdings_table(hd, sector_order):
    """섹터별 대표 종목 표. hd: sector_holdings 뷰, sector_order: 표시 순서(섹터명 리스트)."""
    rows = []
    for sec_name in sector_order:
        g = hd[hd.sector == sec_name].sort_values("rank")
        if g.empty:
            continue
        cells = "".join(f'<span class="chip nu"><b>{r.ticker}</b> {short_name(r.name)} {r.weight:.1f}%</span>' for r in g.head(5).itertuples())
        rows.append(f"<tr><td><b>{sec_name}</b><br><span class='muted'>{g.etf.iloc[0]} · 보유 {int(g.top_n.iloc[0])}종목</span></td>"
                    f"<td>{cells}</td><td class='r'>{g.head(5).weight.sum():.0f}%</td></tr>")
    return ("<table class='mini hold'><tr><th>섹터</th><th>대표 종목 (ETF 내 비중)</th><th class='r'>상위 5 합</th></tr>" + "".join(rows) + "</table>")


GRADE_KIND = {"검증됨": "good", "단서": "warn", "참고": "mid"}
FACTOR_KO = {"Mkt-RF": "시장", "SMB": "소형주", "HML": "가치", "RMW": "수익성(퀄리티)", "CMA": "보수적 투자", "Mom": "모멘텀"}
IND_KO = {"Agric": "농업", "Food": "식품", "Soda": "음료", "Beer": "주류", "Smoke": "담배", "Toys": "장난감", "Fun": "오락", "Books": "출판", "Hshld": "가정용품",
          "Clths": "의류", "Hlth": "의료서비스", "MedEq": "의료기기", "Drugs": "제약", "Chems": "화학", "Rubbr": "고무·플라스틱", "Txtls": "섬유", "BldMt": "건자재",
          "Cnstr": "건설", "Steel": "철강", "FabPr": "금속가공", "Mach": "기계", "ElcEq": "전기장비", "Autos": "자동차", "Aero": "항공우주", "Ships": "조선",
          "Guns": "무기", "Gold": "금", "Mines": "광업", "Coal": "석탄", "Oil": "석유가스", "Util": "유틸리티", "Telcm": "통신", "PerSv": "개인서비스",
          "BusSv": "사업서비스", "Hardw": "컴퓨터 하드웨어", "Softw": "소프트웨어", "Chips": "반도체", "LabEq": "계측장비", "Paper": "종이", "Boxes": "용기",
          "Trans": "운송", "Whlsl": "도매", "Rtail": "소매", "Meals": "외식", "Banks": "은행", "Insur": "보험", "RlEst": "부동산", "Fin": "기타 금융", "Other": "기타"}


def split_rows(r, fmt="{:+.3f}", expect=None):
    """evidence_tests 한 행 -> ev_card용 구간별 줄. expect: 기대 부호(+1/-1)가 있으면 ✓/✗ 표시."""
    out = []
    for k, lab in (("train", r["lab_train"]), ("val", r["lab_val"]), ("test", r["lab_test"])):
        m, t = r[f"{k}_mean"], r[f"{k}_t"]
        if m != m:
            out.append((lab, "표본 부족", ""))
            continue
        mk = "" if expect is None else ("✓ 같은 방향" if m * expect > 0 else "✗ 반대")
        out.append((lab, f"{fmt.format(m)}  (t {t:+.1f})", mk))
    return out


def grade_table(tests, only_primary=True):
    """모든 주장의 등급표(HTML). 구간별 t를 한눈에 본다."""
    d = tests[tests.primary] if only_primary else tests
    names = {"us_flow_contrarian": "미국 섹터 ETF 자금이 몰리면 이후 덜 오른다(역방향)", "us_sector_momentum": "미국 섹터 ETF 가격 모멘텀(2005~)",
             "kr_foreign_persistence": "한국 종목: 외국인이 많이 산 종목이 이후에도 더 오른다", "industry_momentum": "산업 모멘텀(49산업, 1927~)",
             "factor_momentum": "팩터 모멘텀(시장·소형·가치·수익성·투자, 1963~)", "ai_capex_leadlag": "AI 빅테크: CAPEX가 클수록 4분기 뒤 매출이 더 는다"}
    rows = []
    for r in d.itertuples():
        cells = "".join(f"<td class='r'>{getattr(r, k + '_t'):+.1f}</td>" if getattr(r, k + "_t") == getattr(r, k + "_t") else "<td class='r'>—</td>"
                        for k in ("train", "val", "test", "all"))
        note = (r.recent + " · " if r.recent else "") + r.why
        rows.append(f"<tr><td>{names.get(r.claim, r.claim)}</td><td>{badge(r.grade, GRADE_KIND[r.grade])}</td>{cells}<td class='muted'>{note}</td></tr>")
    return ("<table class='mini'><tr><th>주장</th><th>등급</th><th class='r'>1구간 t</th><th class='r'>2구간 t</th><th class='r'>3구간 t</th><th class='r'>전체 t</th><th>판정 근거</th></tr>"
            + "".join(rows) + "</table>")


FC_NAMES = {"capex": "CAPEX (투자)", "ocf": "영업현금흐름", "fcf": "잉여현금흐름 (영업현금흐름 − CAPEX)", "revenue": "매출", "op_income": "영업이익"}


def forecast_table(fp):
    """Big4 다음 12개월 기준선 전망 표(HTML)."""
    rows = []
    for m in ("revenue", "op_income", "ocf", "capex", "fcf"):
        r = fp[fp.metric == m].iloc[0]
        g = "—" if r.growth != r.growth else f"{r.growth*100:+.0f}%"
        bias = f"{r.bias_recent*100:+.0f}%" + ("p" if m == "fcf" else "")
        rows.append(f"<tr><td>{FC_NAMES[m]}</td><td class='r'>{r.now_ttm/1e8:,.0f}</td><td class='r'><b>{r.proj/1e8:,.0f}</b></td><td class='r'>{g}</td>"
                    f"<td class='r'>{r.lo/1e8:,.0f} ~ {r.hi/1e8:,.0f}</td><td class='r'>{bias}</td></tr>")
    return ("<table class='mini'><tr><th>Big4 합계 (억 달러)</th><th class='r'>최근 12개월</th><th class='r'>다음 12개월 전망</th><th class='r'>증가율</th>"
            "<th class='r'>범위(과거 오차 ±1배)</th><th class='r'>최근 편향(2023~)</th></tr>" + "".join(rows) + "</table>")


def howto(info_md: str, pred_md: str, title: str = "ⓘ 이 탭으로 알 수 있는 것 · 미래를 어떻게 예측하나", expanded: bool = False):
    """탭 상단 설명: 왼쪽 '알 수 있는 정보(데이터·한계)', 오른쪽 '미래 예측 방식(방법·정확도·한계)'. 마크다운 + 배지 HTML."""
    with st.expander(title, expanded=expanded):
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("#### 알 수 있는 정보\n" + info_md, unsafe_allow_html=True)
        with b:
            st.markdown("#### 미래를 예측하는 방식\n" + pred_md, unsafe_allow_html=True)


def safety_table(lt, rc):
    """회사별 신용 안전성 표(HTML). 차입 의존 기업(Oracle·CoreWeave)을 맨 위에 둔다."""
    order = ["ORCL", "CRWV", "AMZN", "MSFT", "META", "GOOGL", "NVDA"]
    r_ = rc.set_index("ticker") if rc is not None else None
    k = lambda kind, v: f"<span class='b {kind}'>{v}</span>" if kind else v  # noqa: E731
    rows = []
    for t in order:
        x = lt[lt.ticker == t]
        if x.empty:
            continue
        x = x.iloc[0]

        def run_cell(v):
            if not np.isfinite(v):
                return "제한 없음"
            return k("bad" if v < 1 else ("warn" if v < 2 else ""), f"{v:.1f}년")
        cov = "적자" if x.ebit_cov != x.ebit_cov or x.ebit_cov < 0 else f"{x.ebit_cov:.1f}배"
        cov_kind = "bad" if (x.ebit_cov != x.ebit_cov or x.ebit_cov < 1.5) else ("warn" if x.ebit_cov < 4 else "")
        roic = ""
        if r_ is not None and t in r_.index and np.isfinite(r_.loc[t, "roic"]):
            rv = r_.loc[t, "roic"]
            roic = k("bad" if rv < 0.05 else ("warn" if rv < 0.10 else ""), f"{rv*100:.0f}%")
        nd = f"{x.net_debt_ocf:.1f}배" if x.net_debt_ocf == x.net_debt_ocf else "—"
        rd = f"{x.rpo_debt:.1f}배" if x.rpo_debt == x.rpo_debt else "—"
        rows.append(f"<tr><td><b>{x['name']}</b></td><td class='r'>{x.debt/1e8:,.0f} <span class='muted'>(+리스 {x.leases/1e8:,.0f})</span></td><td class='r'>{x.cash/1e8:,.0f}</td>"
                    f"<td class='r'>{x.net_debt/1e8:,.0f}</td><td class='r'>{nd}</td><td class='r'>{k(cov_kind, cov)}</td><td class='r'>{x.due12/1e8:,.0f}</td>"
                    f"<td class='r'>{x.fcf_ttm/1e8:,.0f}</td><td class='r'>{run_cell(x.runway_y)}</td><td class='r'>{run_cell(x.runway_rr_y)}</td>"
                    f"<td class='r'>{rd}</td><td class='r'>{roic}</td></tr>")
    return ("<table class='mini'><tr><th>회사</th><th class='r'>총부채 (+리스)</th><th class='r'>현금·단기투자</th><th class='r'>순부채(리스 포함)</th>"
            "<th class='r'>순부채 ÷ 영업현금흐름</th><th class='r'>이자보상 (영업이익÷이자)</th><th class='r'>12개월 내 만기</th><th class='r'>FCF (12개월)</th>"
            "<th class='r'>현금만 (12개월 실적)</th><th class='r'>현금만 (최근 분기 속도)</th><th class='r'>RPO ÷ 부채</th><th class='r'>세후 이익 증가 ÷ 추가 CAPEX</th></tr>" + "".join(rows) + "</table>")


def valuation_table(v):
    """시장이 AI 수익을 얼마나 반영했나(밸류에이션·시장 스트레스)."""
    order = ["ORCL", "CRWV", "AMZN", "MSFT", "META", "GOOGL", "NVDA"]
    rows = []
    for t in order:
        x = v[v.ticker == t]
        if x.empty:
            continue
        x = x.iloc[0]
        dd = f"<span class='b {'bad' if x.dd52 < -0.4 else ('warn' if x.dd52 < -0.2 else 'mid')}'>{x.dd52*100:.0f}%</span>"
        fy = f"<span class='b {'bad' if x.fcf_yield < -0.05 else ('warn' if x.fcf_yield < 0 else 'mid')}'>{x.fcf_yield*100:+.1f}%</span>"
        rows.append(f"<tr><td><b>{x['name']}</b></td><td class='r'>{x.mcap/1e8:,.0f}</td><td class='r'>{x.ps:.1f}배</td><td class='r'>{fy}</td>"
                    f"<td class='r'>{x.capex_mcap*100:.0f}%</td><td class='r'>{dd}</td><td class='r'>{x.vol*100:.0f}%</td></tr>")
    return ("<table class='mini'><tr><th>회사</th><th class='r'>시가총액 (억 달러)</th><th class='r'>시총 ÷ 매출</th><th class='r'>FCF 수익률</th>"
            "<th class='r'>CAPEX ÷ 시총</th><th class='r'>52주 고점 대비</th><th class='r'>연 변동성</th></tr>" + "".join(rows) + "</table>")


def trend_table(imp):
    """안전성·금융비용 지표의 1년 전 대비 방향(개선/악화/보합). imp: ai_safety_impact."""
    spec = [("이자보상배율", "cov", "cov_1y", True, "{:.1f}배"), ("유동성 런웨이", "runway", "runway_1y", True, "{:.1f}년"),
            ("순부채 ÷ 영업현금흐름", "nd_ocf", "nd_ocf_1y", False, "{:.1f}배"), ("이자 ÷ 영업이익", "int_ebit", "int_ebit_1y", False, "{:.0%}"),
            ("실효 금리(이자÷평균 부채)", "eff_rate", "eff_rate_1y", False, "{:.1%}")]
    head = "".join(f"<th class='r'>{n}</th>" for n, *_ in spec)
    rows = []
    for r in imp.itertuples():
        cells = []
        for n, a, b, up_good, fmt in spec:
            va, vb = getattr(r, a), getattr(r, b)
            if va != va:
                cells.append("<td class='r'>적자·해당 없음</td>")
                continue
            now = fmt.format(va)
            if vb != vb or not np.isfinite(vb) or vb == 0:
                cells.append(f"<td class='r'>{now}</td>")
                continue
            ch = va / vb - 1 if vb > 0 else 0.0
            better = (ch > 0.1) if up_good else (ch < -0.1)
            worse = (ch < -0.1) if up_good else (ch > 0.1)
            if np.isinf(va):
                better, worse = True, False
            tag = "<span class='b good'>개선</span>" if better else ("<span class='b bad'>악화</span>" if worse else "<span class='b mid'>보합</span>")
            cells.append(f"<td class='r'>{now} <span class='muted'>(1년 전 {fmt.format(vb)})</span> {tag}</td>")
        rows.append(f"<tr><td><b>{r.name}</b></td>{''.join(cells)}</tr>")
    return f"<table class='mini'><tr><th>회사</th>{head}</tr>{''.join(rows)}</table>"


def freshness(meta: dict):
    items = [("미국 마감", meta["us_close"]), ("한국 수급", meta["kis_last"]), ("SEC 최신 공시", meta["sec_filed"]),
             ("재무 기준 분기", meta["sec_period"]), ("대만 월매출", meta["twse_month"][:7])]
    st.markdown('<div class="fresh">' + "".join(f"<span>{k} <b>{v}</b></span>" for k, v in items) + "</div>", unsafe_allow_html=True)


def pct(v, d=0, sign=True):
    if v is None or v != v:
        return "—"
    return f"{v:+.{d}f}%" if sign else f"{v:.{d}f}%"
