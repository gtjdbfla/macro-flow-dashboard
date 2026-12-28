"""앞으로의 세 갈래(시나리오)와 각 갈래를 확인하는 조건. 규칙은 docs/AI_PROFITABILITY.md(2026-12-15 사전 등록)에 있다.

예측이 아니다. 조건마다 지금 값과 기준까지의 거리를 보여주고, 갈래별로 몇 개가 충족됐는지만 센다(가중치·합산 점수 없음).
A·B는 동시에 진행될 수 있다(수요는 유지되는데 자금·가격이 나빠지는 경우). 기준값은 기존 플래그·조기경보의 사전 등록 값을 그대로 쓰고,
새로 정한 값(B1 150bp, B3 95백분위, B4 −20%, A3 +30%)은 관례적 값이며 검증되지 않았다."""
import json

import numpy as np
import pandas as pd

from src.data import PARQUET

SCENARIOS = {
    "A": ("수요 유지", "AI 투자 수요가 이어진다(자금 조달이 늦어져도 수요는 꺾이지 않음)"),
    "B": ("자금 경색·가격 하락 확산", "빚으로 짓는 쪽의 조달이 막히고 공급망 가격이 꺾인다"),
    "C": ("금융 여건 완화", "금리·신용이 풀려 밸류에이션 부담이 줄어든다(반등 조건)"),
}
HY_B1_BP, F9_B2, MERTON_B3, DRAM_B4 = 150, 3, 95, -20.0
NVDA_A3, CAPEX_A4 = 0.30, 20
REAL_C1, HY_C2, CPI_C4 = -25, -20, 0.20
DRAM_ITEM = "DDR5 16Gb (2Gx8) 4800/5600"


def _c(sc, cid, text, met, now, rule, gap=""):
    return {"scenario": sc, "id": cid, "text": text, "met": met, "now": now, "rule": rule, "gap": gap}


def evaluate(x: dict) -> list:
    """x: inputs()가 만든 값. 값이 없으면 met=None(판정 불가)."""
    g = x.get
    out = []
    lv = g("levels", {})
    out.append(_c("A", "A1", "클라우드 성장·수익성(F7)이 긍정", None if "F7" not in lv else lv["F7"] == "긍정", lv.get("F7", "—"), "긍정"))
    out.append(_c("A", "A2", "신형 GPU 임대가격(F15)에 하락 신호 없음", None if lv.get("F15") in (None, "보류") else lv["F15"] == "정상",
                  g("gpu_text", lv.get("F15", "—")), "4주 전 대비 −10% 이하 0개"))
    r = g("nvda_rev_yoy")
    out.append(_c("A", "A3", "NVIDIA 12개월 매출 전년비 +30% 이상", None if r is None else r >= NVDA_A3, "—" if r is None else f"{r:+.0%}", f"+{NVDA_A3:.0%} 이상",
                  "" if r is None else f"{(r - NVDA_A3) * 100:+.0f}%p"))
    cg = g("capex_guide")
    out.append(_c("A", "A4", "빅테크 다음 해 CAPEX 가이던스 중앙값 +20% 이상", None if cg is None else cg >= CAPEX_A4, "미입력(1월 말 발표)" if cg is None else f"{cg:+.0f}%",
                  f"+{CAPEX_A4}% 이상"))

    h = g("hy_vs_low_bp")
    out.append(_c("B", "B1", "하이일드 스프레드가 1년 최저보다 +150bp 이상", None if h is None else h >= HY_B1_BP, "—" if h is None else f"+{h:.0f}bp",
                  f"+{HY_B1_BP}bp", "" if h is None or h >= HY_B1_BP else f"{HY_B1_BP - h:.0f}bp 남음"))
    n = g("f9_wide")
    out.append(_c("B", "B2", "빅테크 신규 발행 가산금리 확대(F9) 3곳 이상", None if n is None else n >= F9_B2, "—" if n is None else f"4곳 중 {n}곳" + g("f9_note", ""),
                  f"{F9_B2}곳 이상"))
    m = g("merton_pct") or {}
    ok = None if len(m) < 2 else all(v >= MERTON_B3 for v in m.values())
    out.append(_c("B", "B3", "Oracle·CoreWeave 주가 기반 신용 스트레스 모두 자기 이력 95백분위 이상", ok,
                  " · ".join(f"{k} {v:.0f}" for k, v in m.items()) or "—", f"둘 다 {MERTON_B3} 이상"))
    d = g("dram_dd")
    out.append(_c("B", "B4", "DDR5 16Gb 칩 현물가가 수집 이후 고점 대비 −20% 이하", None if d is None else d <= DRAM_B4, "—" if d is None else f"{d:.0f}%",
                  f"{DRAM_B4:.0f}%", "" if d is None or d <= DRAM_B4 else f"{d - DRAM_B4:.0f}%p 남음"))

    rr = g("real_20d_bp")
    out.append(_c("C", "C1", "10년 실질금리 20거래일 변화 −25bp 이하", None if rr is None else rr <= REAL_C1, "—" if rr is None else f"{rr:+.0f}bp", f"{REAL_C1}bp"))
    hy = g("hy_20d_bp")
    out.append(_c("C", "C2", "하이일드 스프레드 20거래일 변화 −20bp 이하", None if hy is None else hy <= HY_C2, "—" if hy is None else f"{hy:+.0f}bp", f"{HY_C2}bp"))
    s = g("spx_trend")
    out.append(_c("C", "C3", "S&P 500이 200일선 위로 복귀(3거래일 연속)", None if s in (None, "자료 부족") else s == "보유",
                  "—" if s is None else (("선 위로 올라왔지만 3거래일 미충족" if g("spx_above") else "200일선 아래") if s == "이탈" else "200일선 위") + g("spx_gap", ""), "복귀"))
    cpi = g("core_cpi_mom")
    out.append(_c("C", "C4", "근원 CPI 전월비 0.2% 미만", None if cpi is None else cpi < CPI_C4, "—" if cpi is None else f"{cpi:+.2f}%", f"{CPI_C4}% 미만"))
    return out


def counts(conds: list) -> dict:
    res = {}
    for k in SCENARIOS:
        c = [x for x in conds if x["scenario"] == k]
        res[k] = {"met": sum(x["met"] is True for x in c), "known": sum(x["met"] is not None for x in c), "total": len(c)}
    return res


def changes(cur: list, prev: list) -> list:
    """직전 스냅샷 대비 충족 여부가 바뀐 조건."""
    p = {x["id"]: x["met"] for x in prev or []}
    return [{"id": x["id"], "text": x["text"], "from": p[x["id"]], "to": x["met"]} for x in cur if x["id"] in p and p[x["id"]] != x["met"]]


def _fred(sid):
    f = PARQUET / f"fred_{sid}.parquet"
    return pd.read_parquet(f)["value"].dropna() if f.exists() else pd.Series(dtype=float)


def inputs(results_dir) -> dict:
    """결과 파일에서 조건 입력을 모은다. 못 읽은 값은 넣지 않는다(해당 조건은 판정 불가)."""
    x = {}
    try:
        fl = {f["id"]: f for f in json.loads((results_dir / "ai_flags.json").read_text(encoding="utf-8"))["flags"]}
        x["levels"] = {k: v["level"] for k, v in fl.items()}
        if "values" in fl.get("F15", {}):
            x["gpu_text"] = " · ".join(f"{k} {v:+.0%}" for k, v in fl["F15"]["values"].items()) + " (4주)"
        if "n_wide" in fl.get("F9", {}):
            x["f9_wide"] = fl["F9"]["n_wide"]
            if fl["F9"].get("values", {}).get("ORCL"):
                o = fl["F9"]["values"]["ORCL"]
                x["f9_note"] = f" (Oracle {o['bp']:.0f}bp{' 추정' if o['est'] else ''})"
        if "values" in fl.get("F13", {}):
            x["merton_pct"] = {k: v["pctile"] for k, v in fl["F13"]["values"].items()}
    except Exception:
        pass
    try:
        lt = pd.read_parquet(results_dir / "ai_latest.parquet").set_index("ticker")
        x["nvda_rev_yoy"] = float(lt.loc["NVDA", "rev_yoy"])
    except Exception:
        pass
    try:
        ew = json.loads((results_dir / "ai_early_warning.json").read_text(encoding="utf-8"))
        ind = {i["id"]: i for i in ew["indicators"]}
        if ind.get("EW10", {}).get("value") is not None:
            x["capex_guide"] = float(ind["EW10"]["value"])
        if ind.get("EW9", {}).get("value") is not None:
            x["core_cpi_mom"] = float(ind["EW9"]["value"])
        spx = next((t for t in ew["trend"] if t["ticker"] == "^GSPC"), None)
        if spx:
            x["spx_trend"] = spx["state"]
            if spx.get("pct_vs_200d") is not None:
                x["spx_above"] = bool(spx["pct_vs_200d"] > 0)
                x["spx_gap"] = f" {spx['pct_vs_200d']:+.1%}"
    except Exception:
        pass
    hy, rr = _fred("BAMLH0A0HYM2"), _fred("DFII10")
    if len(hy) > 252:
        x["hy_vs_low_bp"] = float((hy.iloc[-1] - hy.tail(252).min()) * 100)
        x["hy_20d_bp"] = float((hy.iloc[-1] - hy.iloc[-21]) * 100)
    if len(rr) > 21:
        x["real_20d_bp"] = float((rr.iloc[-1] - rr.iloc[-21]) * 100)
    try:
        from src.ai import memory
        s = memory.summary(memory.history()).set_index("품목")
        if DRAM_ITEM in s.index:
            x["dram_dd"] = float(s.loc[DRAM_ITEM, "고점 대비%"])
    except Exception:
        pass
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in x.items()}
