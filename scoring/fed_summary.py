"""연준 방향 근거표(표시 전용, docs/AI_PROFITABILITY.md 2026-12-26 사전 등록). 같은 숫자를 근거별 한 줄 + 가리키는 방향으로 모은다. 합산 점수·확률·시점 예측은 만들지 않는다."""
import numpy as np
import pandas as pd

from scoring import fed_dots, policy_cycle, taylor
from src.ai import fedpath

INC, HOLD, CUT, MIX, NEU = "인상 쪽", "동결·인상", "인하 쪽", "엇갈림", "중립"


def dir_dots(now_upper, peak, next_year_level):
    if peak > now_upper + 0.10:
        return INC
    if next_year_level is not None and next_year_level < now_upper - 0.10:
        return CUT
    return HOLD


def dir_market(gap):
    if gap > 0.50:
        return INC
    if gap > 0.15:
        return HOLD
    if gap >= -0.15:
        return "동결"
    return CUT


def dir_taylor(core_gaps, trim_gaps):
    c = all(g >= 1.0 for g in core_gaps)
    t = all(g >= 1.0 for g in trim_gaps)
    if c and t:
        return INC
    if all(g <= -1.0 for g in core_gaps) and all(g <= -1.0 for g in trim_gaps):
        return CUT
    if c and not t:
        return MIX
    return NEU


def dir_conditions(fed_rows):
    inc = sum(1 for r in fed_rows if r["side"] == "인상·동결" and r["met"])
    cut = sum(1 for r in fed_rows if r["side"] == "인하" and r["met"])
    if inc >= 3 and cut < 2:
        return HOLD, inc, cut
    if cut >= 2 and inc < 3:
        return CUT, inc, cut
    return NEU, inc, cut


def dir_credit(hy_vs_low_bp, sloos_large, fsi):
    return "인하 압박" if (hy_vs_low_bp >= 300 or sloos_large >= 20 or fsi > 1.0) else "인하 압박 없음"


def dots_trend(ds) -> str:
    """올해 회의들에서 정점 연도의 점도표가 어떻게 바뀌었나."""
    t = ds["table"]
    y = ds["peak_year"]
    v = t.loc[t.index.year == t.index[-1].year, y].dropna() if y in t else []
    return "" if len(v) < 2 else f" {t.index[-1].year}년 회의마다 {y}년 말 값: " + " → ".join(f"{x:.1f}" for x in v) + "%"


def rows() -> list:
    out = []
    ds = fed_dots.summary()
    pc = policy_cycle.summary()
    now = ds.get("now_upper") if ds else None
    if ds and now is not None:
        nxt = ds["upper"].get(ds["years"][1]) if len(ds["years"]) > 1 else None
        d = dir_dots(now, ds["peak"], ds["upper"].get(ds["cut_year"]) if ds.get("cut_year") else nxt)
        txt = f"{ds['peak_year']}년 말 {ds['peak']:.2f}%에서 정점, " + (f"첫 인하 {ds['cut_year']}년" if ds["cut_year"] else "인하 아직 없음") + f", 장기 중립 {ds['lr_prev']:.1f}→{ds['last']['장기']:.1f}%"
        out.append({"근거": "연준 점도표", "지금": txt, "가리키는 방향": d, "믿을 만한가": "연준 자신의 예상(약속 아님)." + dots_trend(ds)})
    mg = fedpath.market_gap()
    if mg:
        r = fedpath.MARKET_TABLE[mg[1]]
        out.append({"근거": "시장 반영(2년물 − 상단)", "지금": f"{mg[0]:+.2f}%p → 과거 6개월 안 인상 {r[7]}%·동결 {r[6]}%·인하 {r[5]}%", "가리키는 방향": dir_market(mg[0]),
                    "믿을 만한가": f"방향은 대체로 맞았고 시점은 못 맞힘(독립 {r[4]}개 구간)"})
    try:
        tt = taylor.table()
        core = tt[tt["물가 지표"].str.startswith("근원")]["격차(%p)"].tolist()
        trim = tt[tt["물가 지표"].str.startswith("절사")]["격차(%p)"].tolist()
        bt = taylor.BACKTEST["hike_gap1"]
        out.append({"근거": "테일러 규칙", "지금": f"근원 PCE 기준 격차 {min(core):+.1f}~{max(core):+.1f}%p, 절사평균 PCE 기준 {min(trim):+.1f}~{max(trim):+.1f}%p", "가리키는 방향": dir_taylor(core, trim),
                    "믿을 만한가": f"격차 +1%p 이상이면 6개월 안 인상 {bt['hike_on']}% vs {bt['hike_off']}%(독립 {bt['blocks']}번, 인하는 예측 못함). 물가 지표에 따라 결론이 갈림"})
    except Exception:
        pass
    fr = fedpath.evaluate()
    d, inc, cut = dir_conditions(fr)
    out.append({"근거": "물가·고용 조건(방향 조건)", "지금": f"인상·동결 쪽 {inc}/4, 인하 쪽 {cut}/3", "가리키는 방향": d, "믿을 만한가": "인상 쪽만 근거(독립 2~4번), 인하 쪽은 과거 예측력 없음"})
    try:
        hy = fedpath._fred("BAMLH0A0HYM2")
        hy_low = float((hy.iloc[-1] - hy.tail(252).min()) * 100) if len(hy) > 252 else 0.0
        s1 = pd.read_parquet(fedpath.PARQUET / "fredv_DRTSCILM.parquet").sort_values("available_at").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()
        fsi = fedpath._fred("STLFSI4")
        d2 = dir_credit(hy_low, float(s1.iloc[-1]), float(fsi.iloc[-1]))
        out.append({"근거": "돈줄(신용·대출·금융스트레스)", "지금": f"하이일드 1년 최저 +{hy_low:.0f}bp, SLOOS 대기업 순긴축 {s1.iloc[-1]:.1f}%, 금융스트레스 {fsi.iloc[-1]:+.2f}", "가리키는 방향": d2,
                    "믿을 만한가": "큰 위기 때만 켜지는 지표(구분력 '없음'~'단서')"})
    except Exception:
        pass
    if pc and "past_months" in pc:
        pos = "진행 초반" if pc["months_in_cycle"] < pc["past_months"][1] else "진행 후반"
        out.append({"근거": "과거 사이클 위치", "지금": f"{pc['phase']}, {pc['months_in_cycle']:.0f}개월·{pc['n']}회·{abs(pc['bp'])}bp(과거 {pc['past_months'][0]:.0f}~{pc['past_months'][2]:.0f}개월·중앙 {pc['past_moves'][1]}회)",
                    "가리키는 방향": pos, "믿을 만한가": "참고(과거 같은 방향 사이클 6번, 시대마다 달라 방향 근거는 아님)"})
    return out


def counts(rs: list) -> dict:
    c = {INC: 0, HOLD: 0, CUT: 0, "그 밖": 0}
    for r in rs:
        d = r["가리키는 방향"]
        if d in (INC, HOLD, CUT):
            c[d] += 1
        elif d in ("인하 압박",):
            c[CUT] += 1
        else:
            c["그 밖"] += 1
    return c
